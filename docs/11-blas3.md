# 第 11 步：矩阵乘积与 BLAS Level 3（v0.11）

Level 3 是 BLAS 中唯一"计算量远大于数据量"的一层：n² 个数据上做 n³ 次运算。
因此这一层的核心问题不是"算什么"，而是**怎样让数据留在缓存里**。本步给出三个层次的答案：

| 层次 | 接口 | 算法 |
|---|---|---|
| 表达式 | `prod(A, B)`、`prec_prod(A, B)` | 惰性，逐元素点积 |
| 显式算法 | `axpy_prod`、`opb_prod`、`block_prod`（operation.hpp） | 用户选择循环顺序 / 分块 |
| BLAS | `blas_3::gmm / smm / hmm / srk / hrk / sr2k / hr2k / tmm / tsm` | 分块打包内核 + 分块三角求解 |

| 文件 | 内容 |
|---|---|
| `include/mublas/matrix_expression.hpp` | `matrix_matrix_binary`；`prod(A, B)`、`prec_prod(A, B)` |
| `include/mublas/detail/gemm_kernel.hpp` | `gemm_blocking`、`pack_a / pack_b / micro_kernel`、`gemm_blocked`、`gemm_visit`、`gemm` |
| `include/mublas/operation.hpp` | `axpy_prod`（3 种）、`opb_prod`、`block_prod` |
| `include/mublas/blas.hpp` | `detail::gemm_temp / scale_and_add / blocked_trsm`；`blas_3` |
| `tests/test_blas3.cpp` | 单元测试 |

## 1. prod(A, B)：惰性表达式

```cpp
template <class E1, class E2, class Acc>
class matrix_matrix_binary {
    value_type operator()(size_type i, size_type j) const {
        Acc s = Acc();
        e1_.visit_row(i, [&](size_type k, const auto& a) { s += Acc(a) * Acc(e2_(k, j)); });
        return value_type(s);
    }
};
```

与第 8 步的 `prod(A, x)` 完全同构：一个元素 = 一次内积，`visit_row` 让三角/带状的 A 只访问结构非零元。

它的问题在于**局部性**：`C = prod(A, B)` 按 C 的布局逐个元素求值，每个元素把 A 的一行和 B 的一列
从头读一遍。n = 1000 时 B 有 8MB，远大于缓存，于是每个元素都要从内存重新读 B 的一列——
运算量 O(n³)，内存访问量也是 O(n³)。

Boost 的选择（也是这里的选择）是：`prod` 保持简单、可组合（`prod(A, B) + C`、`prod(A, B)(i, j)`），
把性能交给显式的函数。

## 2. 三种循环顺序（operation.hpp）

C = A B 的三重循环 `for i, j, k: C(i,j) += A(i,k) B(k,j)` 有 6 种排列，归结为三种形式：

```
内积形式 (i, j, k)   C(i,j)   = A(i,:) · B(:,j)          prod(A, B)
行 axpy  (i, k, j)   C(i,:)  += A(i,k) · B(k,:)          axpy_prod(A, B, C)    —— 行主序/按行稀疏友好
外积形式 (k, i, j)   C       += A(:,k) · B(k,:)          opb_prod(A, B, C)     —— A 列主序、B 行主序友好
```

三者都用访问者实现：axpy 形式中 `A(i,k) == 0` 时整行 B(k,:) 被跳过，
外积形式中 A 第 k 列的零元同样被跳过，所以对稀疏矩阵（第 12 步）代价与非零元个数成正比。

向量版本：

```cpp
axpy_prod(A, x, y);   // y = A x，列 axpy 形式：y += A(:,j)·x(j)   （prod(A, x) 是点积形式）
axpy_prod(x, A, y);   // y = xᵀA，行 axpy 形式
```

`init = false` 时累加而不清零。这些函数直接写入目标、**不处理别名**（和 Boost 一样）。

## 3. 分块 + 打包：gemm_blocked

这是 GotoBLAS（Kazushige Goto, 2008）提出、BLIS 系统化的结构，今天所有高性能 BLAS 都以它为骨架：

```
for jc (步长 NC):                       B 的 KC×NC 块   → 打包进 bp（放在 L3）
  for pc (步长 KC):
    pack B[pc:+kc, jc:+nc]
    for ic (步长 MC):                   A 的 MC×KC 块   → 打包进 ap（放在 L2）
      pack A[ic:+mc, pc:+kc]
      for jr (步长 NR):                 bp 的一条 KC×NR 竖条（L1）
        for ir (步长 MR):               ap 的一条 MR×KC 横条
          micro_kernel: MR×NR 的 C 小块在寄存器中累加 kc 次秩 1 更新
```

### 3.1 打包格式

```
ap（MR = 4）：把 A 块切成高 4 的横条，每条按 k 方向为主序
   横条 0: a(0,0) a(1,0) a(2,0) a(3,0) | a(0,1) a(1,1) a(2,1) a(3,1) | ...
   横条 1: a(4,0) a(5,0) ...
   不足 4 行的最后一条补 0

bp（NR = 4）：把 B 块切成宽 4 的竖条，每条按 k 方向为主序
   竖条 0: b(0,0) b(0,1) b(0,2) b(0,3) | b(1,0) b(1,1) ...
```

微内核于是只做两件事：顺序读 `a[p*MR + i]`、顺序读 `b[p*NR + j]`，在 `acc[MR][NR]` 中累加。

打包带来三个好处：

1. **与原布局无关**：打包时用 `a(i, j)` 读取，A、B 可以是行主序、列主序、`trans(...)`、视图，
   甚至是结构化矩阵；之后的内层循环永远是步长 1。
2. **数据复用**：一块 ap 被 nc/NR 次微内核调用复用，一块 bp 被 m/MC 个 A 块复用。
3. **没有边界分支**：边角补 0，微内核永远处理完整的 MR×NR 块，只在写回 C 时截断。

### 3.2 分块参数

```cpp
template <size_type MC, size_type KC, size_type NC, size_type MR = 4, size_type NR = 4>
struct gemm_blocking;
using default_gemm_blocking = gemm_blocking<64, 256, 512>;   // double: ap 128KB, bp 1MB
```

它们是模板参数，所以测试可以用 `gemm_blocking<8, 5, 12>` 这样的小块强制跨越每一种边界
（见 `gemm_blocked_edges`）。`block_prod<M, BS>(A, B)` 则用 `MC = NC = round_up(BS, 4)`、`KC = BS`。

真实的库会按 CPU 的缓存大小和 SIMD 寄存器数选择这些参数，并用汇编写微内核（例如 AVX2 上 MR×NR = 6×16）。

### 3.3 两个内核的分派

```cpp
template <class C, class S, class E1, class E2>
void gemm(C& c, const S& alpha, const matrix_expression<E1>& a, const matrix_expression<E2>& b) {
    if constexpr (is_dense_v<E1::storage_category> && is_dense_v<E2::storage_category>)
        gemm_blocked(c, alpha, a, b);   // 稠密：分块打包
    else
        gemm_visit(c, alpha, a, b);     // 结构化/稀疏：行 axpy + 访问者
}
```

编译期分派，零运行时开销。三角矩阵（`packed_tag`）走访问者内核，自动只算一半。

## 4. blas_3

所有例程都是同一个模式：

```cpp
t = alpha · A · B              // detail::gemm_temp：稠密临时量 + detail::gemm
C = beta · C + t               // detail::scale_and_add：beta == 0 时不读 C（NaN 不传播）
```

经过临时量意味着 C 可以与 A、B 重叠：`gmm(A, 0, 1, A, A)` 正确地计算 A²。
目标是 `symmetric_matrix / hermitian_matrix` 时，第 9 步的投影语义保证只更新存储的三角。

| Fortran | mini-ublas | 运算 |
|---|---|---|
| `?gemm` | `gmm(C, beta, alpha, A, B)` | C = βC + αAB；TRANSA/TRANSB 用 `trans()/herm()` |
| `?symm` | `smm(C, beta, alpha, S, B)` | 同 gmm，S 为对称类型；SIDE='R' 写成 `smm(C, β, α, B, S)` |
| `?hemm` | `hmm(C, beta, alpha, H, B)` | 同上，H 为 Hermitian |
| `?syrk` | `srk(C, beta, alpha, A)` | C = βC + αAAᵀ；TRANS='T' 传 `trans(A)` |
| `?herk` | `hrk(C, beta, alpha, A)` | C = βC + αAAᴴ，α、β 为实数（`static_assert`） |
| `?syr2k` | `sr2k(C, beta, alpha, A, B)` | C = βC + α(ABᵀ + BAᵀ) |
| `?her2k` | `hr2k(C, beta, alpha, A, B)` | C = βC + αABᴴ + conj(α)BAᴴ，β 为实数 |
| `?trmm` | `tmm(C, alpha, T, B)` | C = αTB，三角性由 T 的类型表达 |
| `?trsm` | `tsm(B, alpha, A, tag)` | B = αA⁻¹B（SIDE='L'），分块算法 |

`hrk / hr2k` 与第 10 步的 `hr / hr2` 一样，在合并前调用 `detail::force_real_diagonal`。

### 4.1 分块三角求解 blocked_trsm

第 10 步的 `inplace_solve(A, B)` 逐列做 Level 2 求解，每一列都把整个 A 读一遍。
分块版本把 A 切成 NB×NB 的块（下三角为例）：

```
┌────┬────┬────┐
│A00 │    │    │   for k = 0, 1, 2:
├────┼────┼────┤       X_k = A_kk⁻¹ · B_k          ← 小三角求解（Level 2，inplace_solve）
│A10 │A11 │    │       B_{k+1:} -= A_{k+1:,k} · X_k ← 矩阵乘法（Level 3，detail::gemm）
├────┼────┼────┤
│A20 │A21 │A22 │
└────┴────┴────┘
```

n³/3 次运算中只有 O(n·NB·nrhs) 落在小三角求解上，其余全部由 gemm 完成，
于是 trsm 的速度接近 gemm。这就是 LAPACK"用 Level 3 实现一切"的基本思路，第 13 步的分块 LU 会再次用到。
上三角时块的顺序反过来（自下而上），更新上方的行。

实现直接用第 6 步的 `subrange` 切出 A 与 B 的子块，传给 `inplace_solve` 和 `gemm`——
视图、表达式、内核三者在这里自然地组合在一起。

## 5. 测试要点（`tests/test_blas3.cpp`）

* `prod(A, B)`：基本值、惰性单元素、与 `trans` 的关系、`prec_prod`、尺寸错误
* 三角矩阵乘积跳过结构零（`inf` 技巧）
* `gemm_blocked`：小块参数强制跨越所有边界；累加语义；默认参数跨越 MC；k = 0；复数
* 所有结果都与测试中**独立的朴素三重循环**比较
* `axpy_prod` 三种形式、`init = false`、`opb_prod` 写入 `subrange` 视图、`block_prod` 两种布局
* `gmm`：beta = 0 时 NaN 不传播、别名 A = A·A、转置操作数
* `smm / hmm / tmm`；`srk / sr2k` 写入对称矩阵；`hrk / hr2k` 写入厄米矩阵后对角线虚部严格为 0
* `tsm`：n = 150 > NB 跨越多个对角块；lower / upper / unit_lower / `trans(A)` / 结构化操作数 / 列主序目标
  （注意：随机单位三角矩阵的条件数随 n 指数增长，测试中把非对角元缩小到 1/n）

性能对比（`prod` vs `axpy_prod` vs `block_prod` vs `gmm`）见第 14 步的 bench/。
