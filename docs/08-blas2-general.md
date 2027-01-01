# 第 8 步：矩阵-向量乘积与 BLAS Level 2（一般矩阵）（v0.8）

本步把"矩阵 × 向量"纳入表达式模板，并实现一般矩阵的 Level 2 例程。

| 文件 | 内容 |
|---|---|
| `include/mublas/matrix_expression.hpp` | `matrix_vector_binary1/2`、`vector_matrix_binary`；`prod`、`prec_prod`、`outer_prod` |
| `include/mublas/blas.hpp` | `detail::preferred_layout`、`detail::gemv_kernel`；`blas_2::gmv`、`gr`、`grc` |
| `tests/test_blas2_general.cpp` | 单元测试 |

## 1. 三个新的表达式节点

```
prod(A, x)       matrix_vector_binary1<M, V, Acc>   r(i)    = Σ_j A(i,j)·x(j)    （向量表达式）
prod(x, A)       matrix_vector_binary2<V, M, Acc>   r(j)    = Σ_i x(i)·A(i,j)    （向量表达式，即 xᵀA）
outer_prod(x, y) vector_matrix_binary<V1, V2, F>    r(i,j)  = x(i)·y(j)          （矩阵表达式）
```

它们和前面的逐元素节点一样是**惰性的**，只保存操作数的闭包：

```cpp
auto e = prod(A, x);   // 什么也没算
A(1, 1) = 10;
e(1);                  // 此时才计算，看到的是新的 A
```

因此它们可以自由组合：`2.0 * prod(A, x) - x`、`inner_prod(x, prod(A, x))`、
`prod(subrange(A, ...), row(B, 0))` ……

### 1.1 一个元素不再是 O(1)

逐元素节点中 `r(i)` 是 O(1) 的；而 `prod(A, x)(i)` 是一次长度为 n 的内积。
这带来两个后果：

1. **嵌套乘积可能很慢**。`prod(A, prod(B, x))` 的每个元素都会把内层 `prod(B, x)` 整个重算一遍，
   总代价 O(n³) 而不是 O(n²)。正确写法是先求值到临时向量：
   ```cpp
   vector<double> t = prod(B, x);
   vector<double> y = prod(A, t);
   ```
   （Boost 的文档里也有同样的警告。）
2. **别名更危险**。`noalias(x) = prod(A, x)` 会在写 x(0) 之后再读 x(0) 计算 x(1)。
   容器的 `x = prod(A, x)` 先求值到临时量，是安全的；只有确认无别名时才用 `noalias`。

### 1.2 结构感知的内积

`matrix_vector_binary1::operator()(i)` 不是写成 `for j: s += A(i,j) * x(j)`，而是：

```cpp
e1_.visit_row(i, [&](size_type j, const auto& a) { s += Acc(a) * Acc(e2_(j)); });
```

`visit_row` 是第 5 步引入的访问者：稠密矩阵遍历整行，`identity_matrix` 只访问对角元，
第 9 步的带状/三角矩阵只访问带内元素，第 12 步的稀疏矩阵只访问非零元。
于是 `prod(identity_matrix<double>(n), x)` 自动是 O(n)，不需要任何特化。

### 1.3 `prec_prod`

与 `prec_inner_prod` 类似，第三个模板参数 `Acc` 决定累加类型：
`prod` 用结果的 `value_type`，`prec_prod` 用 `type_traits<T>::precision_type`。

### 1.4 外积的结构

`outer_prod(x, y)` 的第 i 行是 `x(i) · y`，其结构非零元恰好是 y 的存储元素；第 j 列同理是 x 的存储元素。
所以：

```cpp
visit_row(i, f):  a = x(i);  对 y 的每个存储元素 (j, b)：f(j, a*b)
visit_col(j, f):  b = y(j);  对 x 的每个存储元素 (i, a)：f(i, a*b)
```

`storage_category` 在两侧都稠密时为 `dense_tag`，否则为 `sparse_tag`。
例如 `outer_prod(unit_vector(n, k), v)` 只有第 k 行非零，赋值给矩阵时只写入这一行。

注意 `outer_prod` 和 `inner_prod` 一样**不取共轭**；x yᴴ 请写 `outer_prod(x, conj(y))`。

## 2. `blas_2`：一般矩阵例程

```cpp
blas_2::gmv(y, beta, alpha, A, x);   // y = beta·y + alpha·A·x
blas_2::gr (A, alpha, x, y);         // A += alpha·x·yᵀ
blas_2::grc(A, alpha, x, y);         // A += alpha·x·yᴴ
```

Fortran 的 `TRANS = 'T' / 'C'` 参数在这里用表达式表达：`gmv(y, 0, 1, trans(A), x)`、`gmv(y, 0, 1, herm(A), x)`。

### 2.1 `gmv` 的两种循环顺序

y = A x 有两种等价的写法：

```
点积形式（按行）：   for i: y(i) = <A(i, :), x>        内层沿一行访问
axpy 形式（按列）：  for j: y += x(j) · A(:, j)        内层沿一列访问
```

对行主序矩阵，一行是连续内存，应该用点积形式；对列主序矩阵，一列是连续内存，应该用 axpy 形式，
而且 x(j) = 0 时可以整列跳过。这正是 Fortran BLAS（列主序）参考实现 `dgemv` 选择 axpy 形式的原因。

`detail::gemv_kernel` 用 `detail::preferred_layout_t<E>` 在编译期选择：

| E | 推断的布局 |
|---|---|
| `matrix<T, L>` / `matrix_proxy<...>` | L（`layout_type`） |
| `matrix_reference<M>` | M 的布局 |
| `matrix_unary2<E, F>`（`trans` / `herm`） | E 布局的**转置** |
| 其他表达式 | `row_major` |

"转置"这一条很关键：列主序矩阵 C 的转置 `trans(C)` 按行访问时是连续的，所以应该用点积形式。

### 2.2 与 Fortran 一致的细节

- **beta = 0 时不读 y**：Fortran 规定此时 y 的输入可以是未初始化的（包括 NaN）。
  若写成 `y = 0·y + alpha·Ax`，NaN·0 = NaN 会传播到结果里。实现中专门判断 `beta == 0` 并直接 `assign`。
- **beta = 1 时跳过缩放**。

### 2.3 别名

- `gmv` 先把 `A x` 求到临时向量 t，再更新 y，所以 `gmv(x, 0, 1, A, x)` 是正确的。
- `gr` 先把 x、y 复制到临时向量（O(n) 的代价，相对 O(n²) 的更新可以忽略），
  所以 `gr(A, 1, column(A, 0), row(A, 0))` 也是正确的。Fortran BLAS 不允许这种别名，
  Boost 也不做保护；这里选择用很小的代价换取安全。

### 2.4 Fortran BLAS Level 2（一般矩阵部分）对照表

| Fortran | mini-ublas | 表达式写法 |
|---|---|---|
| `sgemv` `dgemv` `cgemv` `zgemv` | `blas_2::gmv(y, beta, alpha, A, x)` | `y = beta * y + alpha * prod(A, x)` |
| 同上，TRANS='T' | `blas_2::gmv(y, beta, alpha, trans(A), x)` | `prod(trans(A), x)` 或 `prod(x, A)` |
| 同上，TRANS='C' | `blas_2::gmv(y, beta, alpha, herm(A), x)` | `prod(herm(A), x)` |
| `sger` `dger` `cgeru` `zgeru` | `blas_2::gr(A, alpha, x, y)` | `A += alpha * outer_prod(x, y)` |
| `cgerc` `zgerc` | `blas_2::grc(A, alpha, x, y)` | `A += alpha * outer_prod(x, conj(y))` |
| `sgbmv` `dgbmv` `cgbmv` `zgbmv` | `blas_2::gmv` + 第 9 步的 `banded_matrix` | 同 gemv，访问者只遍历带内元素 |

其余 Level 2 例程（三角、对称、Hermitian、packed、banded 的专用版本）在第 10 步完成。

## 3. 与 Boost 的差异

- Boost 的 `blas_2` 没有 `grc`。这里补上，以对应 `?gerc`。
- Boost 的 `gmv` 直接写成 `v1 = t1 * v1 + t2 * prod(m, v2)`，不区分布局，也不处理 beta = 0。
  这里给出布局感知的 kernel，用来演示"同一个数学运算、不同循环顺序"对性能的影响。
- Boost 的 `prod(M, v)` 在赋值时会根据存储类别选择行/列迭代器；这里统一由访问者完成。

## 4. 测试

`tests/test_blas2_general.cpp` 覆盖：

- `prod(A, x)`、`prod(x, A)`、`prod(trans(A), x)` 的数值与尺寸检查；
- 惰性求值（修改 A 后表达式看到新值）、与其它表达式组合、容器赋值的别名安全；
- 复数与混合类型提升、`herm`；
- `identity_matrix` / `zero_matrix` / 列主序矩阵 / 视图参与乘积、把乘积写入视图；
- `prec_prod` 消除 float 抵消误差；
- `outer_prod` 的数值、不取共轭、Frobenius 范数性质，以及稀疏外积的结构（visit_col 只访问一个元素）；
- `preferred_layout_t` 对矩阵、转置、视图的推断；
- `gmv` 在行/列主序、转置、beta = 0 + NaN、y 与 x 别名、结果写入视图等情况；
- `gr` / `grc` 的复数语义、x/y 为 A 自身的行列视图、作用于子矩阵视图。
