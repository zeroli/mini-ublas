# 第 10 步：三角求解与 BLAS Level 2 其余例程（v0.10）

第 8 步完成了一般矩阵的 Level 2（`gmv / gr / grc`）。本步补齐三角、对称、Hermitian 三类，
并实现 Level 2 中唯一"不是乘法"的运算 —— 三角求解。

| 文件 | 内容 |
|---|---|
| `include/mublas/triangular.hpp` | `detail::solve_vector`；`inplace_solve`、`solve` |
| `include/mublas/blas.hpp` | `blas_2::tmv / tsv / smv / hmv / sr / hr / sr2 / hr2` |
| `include/mublas/detail/matrix_assign.hpp` | `detail::preferred_layout_t` 从 blas.hpp 移到这里，供求解共用 |
| `tests/test_triangular_solve.cpp` | 单元测试 |

## 1. 三角求解的接口

```cpp
inplace_solve(A, b, lower());     // 解 A x = b，x 覆盖 b
inplace_solve(A, B, upper());     // 解 A X = B（逐列），X 覆盖 B
inplace_solve(b, A, lower());     // 解 x A = b
vector<double> x = solve(A, b, unit_lower());     // 返回新对象
matrix<double> X = solve(A, B, upper());
```

* **tag 决定读取哪个三角**。A 可以是任意矩阵表达式：稠密矩阵、`triangular_matrix`、
  `banded_matrix`、`trans(...)`、视图……另一个三角的内容被忽略。
  这使得 LU 分解（第 13 步）可以把 L 和 U 存在同一个矩阵中：
  `inplace_solve(lu, b, unit_lower()); inplace_solve(lu, b, upper());`
* `unit_*` tag **不读取对角线**，视为 1；`strict_*` tag 会被 `static_assert` 拒绝（严格三角矩阵必然奇异）。
* 对角线上出现 0 时抛出 `singular`。
* 目标 b / B 以转发引用接收，所以可以是视图右值：`inplace_solve(A, subrange(big, 0,3, 0,2), lower())`。

三个 `inplace_solve` 重载的参数形状相同（`(const matrix_expression&, X&&, TRI)` 与
`(X&&, const matrix_expression&, TRI)`），靠 `std::enable_if_t<..., int> = 0` 区分向量/矩阵。
注意这里不能用 `class = std::enable_if_t<...>` 的写法：两个只在**默认模板实参**上不同的函数模板
会被编译器视为同一个模板的重复定义。

## 2. 两种循环顺序

以下三角 `L x = b` 为例，数学上有两种等价的算法：

```
行形式（点积，"dot"）                          列形式（axpy，"saxpy"）
for i = 0..n-1:                                for j = 0..n-1:
    s = b(i)                                       b(j) /= L(j,j)
    for j < i:  s -= L(i,j) * x(j)                 for i > j:  b(i) -= L(i,j) * b(j)
    x(i) = s / L(i,i)
沿 L 的第 i 行访问                              沿 L 的第 j 列访问
```

`detail::solve_vector` 根据 `preferred_layout_t<E>` 选择：行主序用行形式，列主序用列形式，
与第 8 步 `gemv_kernel` 的选择规则一致——**总是让内层循环连续访问内存**。
列形式还有一个免费的优化：`x(j) == 0` 时整列更新可以跳过。

上三角只是把外层循环倒过来（`for k = n; k-- > 0;`），"已求出的一侧"从 `j < i` 变成 `j > i`。

两种形式都通过**访问者** `visit_row / visit_col` 遍历矩阵，所以：

| A 的类型 | 每行/列实际访问的元素 | 对应 Fortran |
|---|---|---|
| `matrix` | 整行，再用 `j < i` 过滤 | `?trsv` |
| `triangular_matrix` | 只有三角部分 | `?tpsv`（packed） |
| `banded_matrix(n, n, k, 0)` | 只有带内 k+1 个 | `?tbsv`（O(n·k)） |

同一份代码自动覆盖了 Fortran 的三个变体。

### 2.1 x A = b

`x A = b` 两边转置得 `Aᵀ xᵀ = bᵀ`，而 `trans(A)` 是零开销的表达式，
下三角的转置是上三角（`TRI::transpose_type`），因此：

```cpp
inplace_solve(b, A, lower())  ==  detail::solve_vector<upper>(trans(A), b)
```

`trans(A)` 的偏好布局是 A 布局的转置，算法选择也随之翻转——仍然是连续访问。

### 2.2 A X = B

逐列调用向量求解：`solve_vector(A, column(B, j))`。这是最朴素的 `?trsm`；
分块、缓存友好的版本留给第 11 步的 `blas_3::tsm`。

## 3. BLAS Level 2 完整对照表

| Fortran | mini-ublas | 说明 |
|---|---|---|
| `?gemv` | `blas_2::gmv(y, beta, alpha, A, x)` | 第 8 步；`TRANS` 用 `trans(A)`/`herm(A)` 表达 |
| `?gbmv` | `gmv(y, beta, alpha, band, x)` | A 为 `banded_matrix` |
| `?symv` / `?spmv` / `?sbmv` | `smv(y, beta, alpha, S, x)` | S 为 `symmetric_matrix/adaptor`（或带状对称） |
| `?hemv` / `?hpmv` / `?hbmv` | `hmv(y, beta, alpha, H, x)` | H 为 `hermitian_matrix/adaptor` |
| `?trmv` / `?tpmv` / `?tbmv` | `tmv(x, T)` | x = T x；T 为三角/带状类型 |
| `?trsv` / `?tpsv` / `?tbsv` | `tsv(x, A, tag)` | = `inplace_solve(A, x, tag)` |
| `?ger` / `?geru` | `gr(A, alpha, x, y)` | 第 8 步 |
| `?gerc` | `grc(A, alpha, x, y)` | 第 8 步 |
| `?syr` / `?spr` | `sr(A, alpha, x)` | A += α x xᵀ |
| `?her` / `?hpr` | `hr(A, alpha, x)` | A += α x xᴴ，α 必须是实数（`static_assert`） |
| `?syr2` / `?spr2` | `sr2(A, alpha, x, y)` | A += α (x yᵀ + y xᵀ) |
| `?her2` / `?hpr2` | `hr2(A, alpha, x, y)` | A += α x yᴴ + conj(α) y xᴴ |

Fortran 中 `full / packed / banded` 三个变体、以及 `UPLO` 参数，在这里都由 **A 的类型**表达，
算法只有一份。这正是表达式模板 + 访问者带来的好处：存储格式与算法正交。

## 4. smv / hmv 为什么就是 gmv

"对称"只是 `symmetric_matrix::get` 的实现细节：`S(i, j)` 对存储三角之外的位置返回 `S(j, i)`。
`gemv_kernel` 通过 `visit_row` 读到的就是完整的对称矩阵，算法不需要知道对称性。
保留 `smv / hmv` 两个名字只为对照 Fortran。

（真正的 `?symv` 会利用对称性让每个存储元素只读一次、同时更新两个 y 分量，
这是一种内存带宽优化；这里追求可读性，不做这一步。）

## 5. 秩更新：稠密临时量 + 投影

```cpp
template <class M, class T, class E>
M&& hr(M&& a, const T& alpha, const vector_expression<E>& x) {
    vector<V> xt(x);
    matrix<V> t(outer_prod(alpha * xt, conj(xt)));
    detail::force_real_diagonal(t);
    a.plus_assign(t);
}
```

* 先复制 x：x 可以是 A 自己的一行/一列（测试 `blas2_sr_sr2` 中的别名情形）。
* 求到稠密临时量 t 中，然后 `plus_assign`：
  若 A 是 `symmetric_matrix / hermitian_matrix`，第 9 步的 `packed_assign` 只更新存储三角；
  若 A 是普通 `matrix`，整个矩阵被更新（和 Fortran 不同，Fortran 只更新 `UPLO` 指定的一半）。
* `force_real_diagonal`：数学上对角线必是实数，但浮点运算未必：`hr` 中 `(α·x_i)·conj(x_i)` 的虚部是
  `-(αa)·b + (αb)·a`，两次舍入不一定抵消；`hr2` 中两项的结合顺序不同，更可能残留 ~1e-17 的虚部。
  而 `hermitian_matrix::set` 会拒绝非实数对角元，所以显式取实部。

代价是 O(n²) 的临时存储，对教学实现可以接受。

## 6. 测试要点（`tests/test_triangular_solve.cpp`）

* 另一个三角填满 99 的"垃圾矩阵"：验证只读取 tag 指定的三角
* 行主序 / 列主序（两种循环形式）、`trans(...)`、`triangular_matrix`、`banded_matrix`（?tbsv）
* `unit_*` 不读对角线；奇异矩阵抛 `singular`；尺寸不符抛 `bad_size`
* `x A = b`、`A X = B`、目标为 `subrange` 视图
* 复数求解
* `tmv / tsv` 作用在 `column(M, j)` 视图右值上
* `smv / hmv` 与稠密 `gmv` 结果一致
* `sr / sr2` 对 `symmetric_matrix` 与稠密矩阵；`sr` 的别名情形
* `hr / hr2` 写入 `hermitian_matrix` 后对角线虚部严格为 0
