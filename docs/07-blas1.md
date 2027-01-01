# 第 7 步：规约函数与 BLAS Level 1（v0.7）

BLAS Level 1 是 O(n) 的"向量-向量"运算。在 uBLAS 里它们分成两部分：

1. **规约函数**（`sum`、`norm_*`、`inner_prod` ...）：把向量表达式归约为标量，
   是表达式模板体系的一部分，定义在 `vector_expression.hpp` / `matrix_expression.hpp`。
2. **`blas_1` 命名空间**（`blas.hpp`）：用规约函数和表达式写成的"BLAS 风格"例程，
   作为与 Fortran BLAS 的对照表。

新增 / 修改文件：

| 文件 | 内容 |
|---|---|
| `include/mublas/vector_expression.hpp` | 向量规约函数、`detail::for_each_stored`、`detail::scaled_ssq` |
| `include/mublas/matrix_expression.hpp` | 矩阵范数 `norm_1`、`norm_inf`、`norm_frobenius` |
| `include/mublas/blas.hpp` | `blas_1` 全部例程 |
| `include/mublas/matrix_proxy.hpp` | 修复：行/列视图补充 `iterator` / `const_iterator` 类型（见第 6 节） |
| `tests/test_blas1.cpp` | 单元测试 |

## 1. 规约函数

| 函数 | 定义 | 返回类型 |
|---|---|---|
| `sum(v)` | Σ vᵢ | `value_type` |
| `norm_1(v)` | Σ \|vᵢ\| | `real_type` |
| `norm_2(v)` | √(Σ \|vᵢ\|²)，带缩放 | `real_type` |
| `norm_2_square(v)` | Σ \|vᵢ\|² | `real_type` |
| `norm_inf(v)` | max \|vᵢ\| | `real_type` |
| `index_norm_inf(v)` | 第一个取到 max \|vᵢ\| 的下标 | `size_type` |
| `inner_prod(a, b)` | Σ aᵢbᵢ（**不取共轭**） | `promote_t<A, B>` |
| `prec_inner_prod(a, b)` | 同上，用 `precision_type` 累加 | `promote_t<A, B>` |
| `norm_1(M)` | 最大列和 | `real_type` |
| `norm_inf(M)` | 最大行和 | `real_type` |
| `norm_frobenius(M)` | √(Σ \|mᵢⱼ\|²)，带缩放 | `real_type` |

这里 \|z\| 是复数的**模长**，也就是数学上的 1-范数和 ∞-范数。
BLAS 的 `asum` / `iamax` 对复数用 \|Re\|+\|Im\|，这是两者的区别，见第 3 节。

### 1.1 统一的遍历入口：`for_each_stored`

```cpp
template <class E, class F>
void for_each_stored(const vector_expression<E>& e, F&& f) {
    for (auto it = e().begin(); it != e().end(); ++it) f(it.index(), *it);
}
```

所有向量规约都通过迭代器遍历，而不是用 `for (i = 0; i < n; ++i) e(i)`：

- 稠密表达式的迭代器会经过每个下标，两种写法等价；
- `unit_vector`、`zero_vector`，以及第 12 步的稀疏向量，迭代器**只经过存储的元素**。
  因此 `norm_1(sparse_v)` 自动是 O(nnz)，不需要为稀疏向量重写一遍规约。

`inner_prod` 还多做了一步分派：只要有一侧是非稠密的，就只遍历那一侧的存储元素，
另一侧按下标随机访问。所以 `inner_prod(unit_vector(n, k), v)` 是 O(1)。

矩阵范数同理，使用第 5 步引入的访问者 `visit_row` / `visit_col`。

### 1.2 `norm_2` 为什么要"缩放"

朴素实现 `sqrt(Σ x²)` 有两个问题：

- x = 1e200 时 x² = 1e400 上溢为 inf；
- x = 1e-200 时 x² 下溢为 0。

而结果 \|\|x\|\| 本身完全在 double 范围内。参考 BLAS 的 `dnrm2` 用以下方法维护 (scale, ssq)，
使得 Σ x² = scale² · ssq：

```
对每个 a = |x_i|（复数则对实部、虚部各做一次）：
    若 a > scale:  ssq = 1 + ssq · (scale/a)²;  scale = a
    否则:          ssq = ssq + (a/scale)²
结果 = scale · sqrt(ssq)
```

所有平方的量都 ≤ 1，不会上溢；`scale` 保存了数量级，也不会下溢。
实现见 `detail::scaled_ssq`，`norm_frobenius` 也复用它。

### 1.3 `prec_inner_prod`：高精度累加

```cpp
vector<float> x{1e8f, 1, -1e8f}, y{1, 1, 1};
inner_prod(x, y);       // 0：float 中 1e8 + 1 == 1e8
prec_inner_prod(x, y);  // 1：在 long double 中累加，最后再转回 float
```

累加类型来自 `type_traits<T>::precision_type`（第 1 步定义），对应 Fortran 的 `sdsdot` / `dsdot`。

## 2. `blas_1` 例程

参数顺序沿用 Boost：**被修改的对象放在前面**，这与 Fortran 相反。

```cpp
blas_1::copy(y, x);        // y = x              （Fortran: dcopy(n, x, 1, y, 1)）
blas_1::axpy(y, a, x);     // y += a * x         （Fortran: daxpy(n, a, x, 1, y, 1)）
blas_1::scal(x, a);        // x *= a
blas_1::swap(x, y);        // x <-> y
blas_1::rot(c, x, s, y);   // 平面旋转
```

被修改的参数都是转发引用 `V&&`，所以可以直接传临时视图。这正是 LU 分解这类算法需要的：

```cpp
blas_1::axpy(row(A, 1), -3.0, row(A, 0));   // 行消元
blas_1::swap(row(A, 0), row(A, 2));          // 行交换
```

### 2.1 Fortran BLAS Level 1 对照表

Fortran 例程名的前缀表示类型：s = float，d = double，c = complex\<float\>，z = complex\<double\>。
mini-ublas 用模板统一处理所有类型。

| Fortran | mini-ublas | 表达式写法 |
|---|---|---|
| `srotg` `drotg` | `blas_1::rotg(a, b, c, s)` | — |
| `srotmg` `drotmg` | `blas_1::rotmg(d1, d2, x1, y1, param)` | — |
| `srot` `drot` `csrot` `zdrot` | `blas_1::rot(c, x, s, y)` | — |
| `srotm` `drotm` | `blas_1::rotm(x, y, param)` | — |
| `sswap` `dswap` `cswap` `zswap` | `blas_1::swap(x, y)` | `x.swap(y)`（视图） |
| `sscal` `dscal` `cscal` `zscal` `csscal` `zdscal` | `blas_1::scal(x, a)` | `x *= a` |
| `scopy` `dcopy` `ccopy` `zcopy` | `blas_1::copy(y, x)` | `noalias(y) = x` |
| `saxpy` `daxpy` `caxpy` `zaxpy` | `blas_1::axpy(y, a, x)` | `noalias(y) += a * x` |
| `sdot` `ddot` `cdotu` `zdotu` | `blas_1::dot(x, y)` / `dotu` | `inner_prod(x, y)` |
| `cdotc` `zdotc` | `blas_1::dotc(x, y)` | `inner_prod(conj(x), y)` |
| `sdsdot` `dsdot` | `blas_1::prec_dot(x, y)` | `prec_inner_prod(x, y)` |
| `snrm2` `dnrm2` `scnrm2` `dznrm2` | `blas_1::nrm2(x)` | `norm_2(x)` |
| `sasum` `dasum` `scasum` `dzasum` | `blas_1::asum(x)` | `norm_1(x)`（仅实数相同） |
| `isamax` `idamax` `icamax` `izamax` | `blas_1::iamax(x)` | `index_norm_inf(x)`（仅实数相同） |
| — | `blas_1::amax(x)` | `norm_inf(x)`（Boost 扩展，返回值而非下标） |

## 3. 复数：模长 vs \|Re\|+\|Im\|

对复数 z = a + bi：

| | 含义 | 使用者 |
|---|---|---|
| `type_abs(z)` | √(a² + b²) | `norm_1`、`norm_inf`、`index_norm_inf` |
| `norm_1(z)`（元素级，见 traits） | \|a\| + \|b\| | `blas_1::asum`、`blas_1::iamax` |

Fortran BLAS 的 `dzasum` / `izamax` 用 \|a\|+\|b\|，因为它不需要开方，更便宜；
而选主元（`izamax`）只需要一个"大致的大小"，用哪种度量都可以。
所以 mini-ublas 中 `blas_1::asum` 和 `norm_1` 在复数上结果**不同**，测试里专门验证了这一点：

```cpp
vector<cd> v{cd(3, 0), cd(2, -2)};
blas_1::asum(v);        // 3 + 4 = 7
norm_1(v);              // 3 + 2√2
blas_1::iamax(v);       // 1（|2|+|-2| = 4 > 3）
index_norm_inf(v);      // 0（3 > 2√2）
```

## 4. Givens 旋转

### 4.1 `rotg`：构造旋转

给定 (a, b)，求 c、s（c² + s² = 1）使得

```
[ c  s] [a]   [r]
[-s  c] [b] = [0]
```

实现沿用参考 BLAS 的 `drotg`：

- 先除以 `scale = |a| + |b|` 再平方，避免 a² + b² 上溢；
- r 的符号取 \|a\|、\|b\| 中较大者的符号（`roe`）；
- 返回时 a ← r，b ← z。z 是一个"压缩表示"：由 z 可以恢复 c、s
  （\|z\| < 1 时 s = z；\|z\| > 1 时 c = 1/z；z = 1 时 c = 0, s = 1），
  LAPACK 用它把旋转存到被消去的位置上。

### 4.2 `rotmg` / `rotm`：修正 Givens 变换

普通旋转每个元素对需要 4 次乘法。修正 Givens 把向量写成 x = D^{1/2} x̃ 的形式，
只对 x̃ 做变换，矩阵 H 中有两个元素固定为 ±1（或 1），于是每个元素对只需 2 次乘法，也不需要开方。

`param[0]` 是 flag，`param[1..4]` 是 h11, h21, h12, h22（列主序，与 Fortran 相同）：

| flag | H |
|---|---|
| -1 | `[h11 h12; h21 h22]` |
| 0 | `[1 h12; h21 1]` |
| 1 | `[h11 1; -1 h22]` |
| -2 | 单位阵 |

`rotmg` 还会把 d1、d2 保持在 [1/4096², 4096²] 区间内，因为 d 在多次变换后可能持续增大或缩小；
一旦需要重新缩放，H 会切换为完整形式（flag = -1）。

测试验证它的定义性质，而不是具体数值：

```
H · [x1; y1] = [x1'; 0]
d1·x1² + d2·y1² = d1'·x1'²
```

测试覆盖 flag = 0、flag = 1 两个分支，d1 / d2 的重新缩放，以及 y1 = 0（flag = -2）和 d1 < 0（非法输入）。

## 5. 与 Boost 的差异

- Boost 的 `blas_1` 只有 `asum`、`amax`、`nrm2`、`dot`、`copy`、`swap`、`scal`、`axpy`、`rot`。
  这里补充了 `iamax`、`dotu`、`dotc`、`prec_dot`、`rotg`、`rotm`、`rotmg`，以覆盖完整的 Fortran BLAS Level 1。
- Boost 的 `blas_1::asum` 实际就是 `norm_1`（复数上是模长之和）。这里按 Fortran 语义使用 \|Re\|+\|Im\|。
- `blas_1::swap` 是逐元素交换，允许两侧类型不同（例如矩阵的一列和一个向量）。

## 6. 顺带修复（第 6 步遗漏）

`vector_unary`、`vector_binary_scalar1/2` 会使用操作数的 `E::const_iterator` 类型，
而第 6 步的 `matrix_row`、`matrix_column`、`matrix_vector_proxy` 只通过混入类提供了
`begin()/end()`，没有声明迭代器类型，导致 `2.0 * row(A, 0)` 编译失败。
本步为这三个类补上了 `iterator` / `const_iterator`，并在 `test_matrix_proxy.cpp` 中加了回归测试。
（迭代器类型不能写在 CRTP 混入类中：混入类实例化时派生类还是不完整类型。）

## 7. 测试

`tests/test_blas1.cpp` 覆盖：

- 实数/复数的各种规约、空向量、表达式上的规约；
- `norm_2` 在 1e±200 量级下不上溢/下溢；
- `inner_prod` 不取共轭、类型提升、尺寸检查、与 `unit_vector` / `zero_vector` 的稀疏路径；
- `prec_inner_prod` 消除 float 累加的抵消误差；
- 矩阵范数（含转置、单位阵、零矩阵、复数矩阵）；
- `blas_1` 每个例程，包括作用于矩阵行/列视图、复数上 `asum`/`iamax` 与 `norm_1`/`index_norm_inf` 的区别；
- `rotg` 的消零性质与 z 值，`rotm` 的四种 flag，`rotmg` 的定义性质与边界情况。
