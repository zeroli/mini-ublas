# 第 13 步：LU 分解、Cholesky 分解、行列式与求逆（v0.13）

前 12 步搭好了"表达式 + 容器 + BLAS 1/2/3"的全部基础设施，本步在其上实现两个
最重要的稠密矩阵分解。它们也是 BLAS 3 存在的意义：**分解的绝大部分计算量都能
转化为矩阵乘法（GEMM）**，从而获得接近峰值的性能。

| 头文件 | 接口 | 对应 LAPACK |
| --- | --- | --- |
| `lu.hpp` | `permutation_matrix`、`swap_rows` | `?laswp` |
| | `lu_factorize(A)`、`lu_factorize<NB>(A, pm)` | `?getf2` / `?getrf` |
| | `lu_substitute(...)` 三种形式 | `?getrs` |
| | `lu_determinant`、`determinant`、`inverse` | |
| `cholesky.hpp` | `cholesky_factorize<NB>(A)` | `?potrf`（下三角） |
| | `cholesky_solve(L, b)` | `?potrs` |

## 1. 主元向量 permutation_matrix

与 Boost.uBLAS 相同，`permutation_matrix` 并不是真正的置换矩阵，而是 LAPACK 的 `ipiv`：

```
pm(i) = p  表示  "第 i 步把第 i 行与第 p 行交换"（p >= i）
P = P_{n-1} ··· P_1 · P_0
```

它继承自 `vector<size_type>`，构造时初始化为 `pm(i) = i`（不交换）。

* `swap_rows(pm, v)` 按 0, 1, …, n-1 的顺序执行交换，得到 `P v`；
* `detail::swap_rows_reverse(pm, v)` 按相反顺序执行，得到 `Pᵀ v`（因为每个 P_i 都是对合）。

## 2. LU 分解

分解后 A 被原地覆盖（LAPACK 紧凑格式）：

```
        [ u00 u01 u02 ]            L 的对角线为 1，不存储
  A ->  [ l10 u11 u12 ]            严格下三角：L
        [ l20 l21 u22 ]            上三角（含对角线）：U
```

返回值 0 表示成功；`k + 1` 表示 `U(k, k) = 0`（矩阵奇异）。此时分解仍然完成，
调用者可以据此判断不可解，或者继续求行列式（结果为 0）。

### 2.1 无主元版本 `lu_factorize(A)`

最朴素的高斯消元，只在主元恰好为 0 时报告。它对对角占优矩阵、正定矩阵是稳定的，
但一般情况下不可靠（例如 `[[0, 1], [1, 0]]` 第一步就失败）。

### 2.2 部分主元 + 分块：`lu_factorize<NB = 64>(A, pm)`

按列面板进行的**右视分块算法**（right-looking blocked LU）：

```
for k0 = 0, NB, 2NB, ...
    k1 = min(k0 + NB, min(m, n))

    ┌─────────┬──────────────┐
    │ 已完成   │              │
    ├────┬────┼──────────────┤ k0
    │    │ A11│     A12      │
    │    ├────┼──────────────┤ k1
    │    │ A21│     A22      │
    └────┴────┴──────────────┘
           k0  k1

  1. 面板分解   [A11; A21] = P_k · [L11; L21] · U11      detail::lu_panel，O(m·NB²)
  2. 求 U12     A12 <- L11⁻¹ · A12                      inplace_solve(unit_lower)
  3. 更新 A22   A22 <- A22 - L21 · U12                  detail::gemm（第 11 步的分块打包内核）
```

要点：

* **选主元**：在第 j 列 j 行以下找 `|re| + |im|` 最大的元素（与 LAPACK `i?amax` 一致，
  实数即 `|x|`）。因此分解后所有 `|L(i, j)| <= 1`，这是部分主元稳定性的来源。
* **行交换作用于整行**：`lu_panel` 交换时直接交换 A 的整行，包括面板左侧已完成的 L
  和右侧尚未处理的列。LAPACK 是先只交换面板内、再用 `laswp` 补做两侧；
  对行主序矩阵整行交换访存连续，而且代码更短。
* **flop 分布**：总计 2n³/3 次浮点运算中，第 3 步占比约 `1 - O(NB/n)`。
  因此 n 足够大时 LU 的速度主要由 GEMM 决定——这就是"BLAS 3 化"。
* `NB = 1` 时退化为逐列消元（面板只有一列，第 2、3 步即 rank-1 更新）。测试中用
  `lu_factorize<1>` 与 `lu_factorize<8>` 交叉验证：两者选出的主元序列完全相同。

矩形矩阵也适用：对 m×n 的 A 做 min(m, n) 步，`pm` 的长度至少为 min(m, n)。

## 3. 回代 lu_substitute

| 形式 | 解的方程 | 步骤 |
| --- | --- | --- |
| `lu_substitute(LU, b)` | `L U x = b` | `L y = b`（单位下三角），`U x = y`（上三角） |
| `lu_substitute(LU, B)` | `L U X = B` | 同上，但用 `detail::blocked_trsm`（内部 GEMM） |
| `lu_substitute(LU, pm, b)` | `A x = b` | 先 `b <- P b`，再 `L U x = P b` |
| `lu_substitute(b, LU, pm)` | `xᵀ A = bᵀ` | 见下 |

三角求解直接复用第 10 步的 `inplace_solve(A, b, tag)`：它只读取标签指定的那一半，
所以同一个紧凑 LU 矩阵可以分别当作 `unit_lower` 和 `upper` 使用，无需拆开。

行向量形式的推导：`P A = L U`  ⇒  `A = Pᵀ L U`，于是

```
xᵀ Pᵀ L U = bᵀ
  zᵀ U = bᵀ        inplace_solve(b, LU, upper())
  yᵀ L = zᵀ        inplace_solve(b, LU, unit_lower())
  yᵀ = xᵀ Pᵀ  ⇒  x = Pᵀ y   （按相反顺序执行交换）
```

## 4. 行列式与逆

* `det(A) = det(Pᵀ) · Π U(i, i)`，每一次真实的行交换（`pm(i) != i`）使符号取反。
  `lu_determinant(LU, pm)` 作用于已有的分解，`determinant(A)` 则复制后分解。
  奇异矩阵某个 `U(i, i) = 0`，乘积自然为 0。
* `inverse(A)` 解 `A X = I`。奇异时抛出 `singular`。
  数值计算中应尽量**直接解方程**而不是求逆：求逆的代价约为分解的 3 倍，且误差更大。

## 5. Cholesky 分解

对实对称 / 复厄米**正定**矩阵，`A = L Lᴴ`，L 为下三角、对角元为正实数。

```
L(j, j) = sqrt( A(j, j) - Σ_{k<j} |L(j, k)|² )
L(i, j) = ( A(i, j) - Σ_{k<j} L(i, k) · conj(L(j, k)) ) / L(j, j)     (i > j)
```

### 5.1 分块算法

```
for 每个 NB 宽的对角块 [k0, k1)
  1. L11 = chol(A11)                           detail::cholesky_block（Crout 形式）
  2. L21 = A21 · L11⁻ᴴ                         转化为 L21ᴴ = L11⁻¹ · A21ᴴ：
                                               先复制 A21ᴴ 到临时矩阵，再 blocked_trsm<lower>
  3. A22 -= L21 · L21ᴴ                          detail::gemm
```

第 2 步的技巧：右侧乘以 `L11⁻ᴴ` 的求解（LAPACK 的 `trsm(side = right)`）本库没有直接实现，
但取共轭转置后就变成了左侧的下三角求解，可以复用已有的 `blocked_trsm`。

第 3 步 LAPACK 用 `herk` 只更新 A22 的下三角（省一半 flop），这里为了简单直接用 GEMM
更新整个 A22。反正最后会把严格上三角置零，所以上三角被"弄脏"不影响结果。

### 5.2 约定

* 只读取 A 的**下三角**，上三角的内容无关紧要（测试中故意填入 999 验证这一点）；
* 成功后 A 的下三角为 L，严格上三角被置零，因此 `prod(A, herm(A))` 直接还原原矩阵；
* 返回 `k + 1` 表示第 k 个主元 `<= 0`（或 NaN），即矩阵不是正定的；
* 不需要选主元，flop 数为 LU 的一半，且对正定矩阵总是数值稳定。

`cholesky_solve(L, b)` 先解 `L y = b`，再解 `Lᴴ x = y`——后者用 `inplace_solve(herm(L), b, upper())`，
`herm(L)` 是惰性表达式，访问者会沿着 L 的列读取并取共轭，不产生任何拷贝。

## 6. 测试要点（`tests/test_lu.cpp`）

* `swap_rows` 作用于向量和矩阵的顺序语义；
* 手算的小例子：无主元 LU、需要交换的 `[[0,1],[1,0]]`、`|L| <= 1`；
* 随机矩阵验证 `P A = L U`：NB = 1 / 8 / 16 / 64，方阵、高矩阵、宽矩阵、列主序、复数、200×200；
* 分块与非分块的主元序列逐项相等；
* 奇异检测：返回值、`determinant = 0`、`inverse` 抛出 `singular`、全零矩阵；
* `lu_substitute` 的全部形式（含多右端项与行向量形式）；
* 行列式的符号（一次行交换）、复数行列式、`A · A⁻¹ = I`；
* Cholesky：手算 3×3 例子、非正定检测、随机 SPD / 复 HPD 矩阵在多种 NB 与布局下
  `L Lᴴ = A`、上三角置零、只读下三角，以及向量 / 矩阵右端项的 `cholesky_solve`。
