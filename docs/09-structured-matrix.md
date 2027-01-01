# 第 9 步：结构化矩阵（v0.9）

本步加入 BLAS 中"特殊结构"矩阵的容器与适配器：三角、对称、厄米、带状、对角。
它们是第 10、11 步中 `tmv / tsv / smv / hmv / tmm / tsm / smm / hmm` 等例程的操作对象。

| 文件 | 内容 |
|---|---|
| `include/mublas/detail/structured.hpp` | 公共部件：`element_reference`、`check_structural_write`、`packed_matrix_ops` |
| `include/mublas/triangular.hpp` | `triangular_matrix<T, TRI, L, A>`、`triangular_adaptor<M, TRI>` |
| `include/mublas/symmetric.hpp` | `symmetric_matrix<T, TRI, L, A>`、`symmetric_adaptor<M, TRI>` |
| `include/mublas/hermitian.hpp` | `hermitian_matrix<T, TRI, L, A>`、`hermitian_adaptor<M, TRI>`（只读） |
| `include/mublas/banded.hpp` | `banded_matrix<T, L, A>`、`diagonal_matrix<T, L, A>`、`banded_adaptor<M>` |
| `tests/test_structured.cpp` | 单元测试 |

## 1. 什么是"结构"

一个 n×n 矩阵如果有结构，就只有一部分元素是**自由的**（占存储、可任意写入），
其余元素由结构决定：

| 类型 | 自由元素 | 结构元素 | 存储量 |
|---|---|---|---|
| `triangular_matrix<T, lower>` | i ≥ j | 上三角 = 0 | n(n+1)/2 |
| `triangular_matrix<T, unit_lower>` | i > j | 上三角 = 0，对角 = 1 | n(n+1)/2（对角槽位不用，与 Boost 一致） |
| `triangular_matrix<T, strict_lower>` | i > j | 上三角与对角 = 0 | n(n+1)/2 |
| `symmetric_matrix<T, lower>` | i ≥ j | S(i,j) = S(j,i) | n(n+1)/2 |
| `hermitian_matrix<T, lower>` | i ≥ j（对角必须为实数） | H(i,j) = conj(H(j,i)) | n(n+1)/2 |
| `banded_matrix<T>(m, n, l, u)` | i-l ≤ j ≤ i+u | 带外 = 0 | (行主序 m / 列主序 n)·(l+u+1) |
| `diagonal_matrix<T>` | i = j | 非对角 = 0 | n |

`TRI` 参数就是第 3 步 `functional.hpp` 中的 `basic_triangle<Lower, Diag>`，它已经提供了
`is_free / is_one / is_zero / in_storage / packed_size / element<L>(i, j, n)` 以及
每行/列的结构非零区间 `row_begin / row_end / col_begin / col_end`。本步只是把它们"装进容器"。

## 2. 统一设计：4 个原语 + 一个混入

所有结构化类型都只实现：

```cpp
value_type get(i, j) const;         // 读，包括结构元素
void       set(i, j, v);            // 写
void       for_each_free(fn) const; // 按布局顺序对每个自由元素调用 fn(i, j)
visit_row / visit_col               // 第 5 步的访问者：只遍历结构非零元
```

其余的 `assign / plus_assign / minus_assign / += / -= / *= / /=` 以及第 5 步
`detail::matrix_assign` 需要的两个钩子，都由 `detail::packed_matrix_ops<D>`（CRTP 混入）统一提供：

```
detail::matrix_assign<F>(m, e)       -- m 的 storage_category 是 packed_tag -->  m.packed_assign<F>(e)
                                                                               for_each_free: x = get; F::apply(x, e(i,j)); set(x)
detail::matrix_assign_scalar<F>(m,t) -- 非 dense -->                          m.apply_to_stored<F>(t)
                                                                               check_scalar<F>(t); 再同上
```

这两个钩子第 5 步就在 `matrix_assign.hpp` 中预留好了，这里第一次被真正实现。

### 2.1 赋值 = 投影

`triangular_matrix<double, lower> L(A);` 只读取 `A` 的下三角，上三角被**忽略**而不是报错。
这与 Boost 一致，也是最有用的语义：`triangular_adaptor<matrix<double>, unit_lower>(lu)`
正是从 LU 分解的结果中"取出" L。

### 2.2 写入结构元素

```cpp
triangular_matrix<double, lower> L(3);
L(1, 2) = 0.0;   // 写入的值等于结构值：无操作
L(1, 2) = 1.0;   // 抛出 external_logic
```

因此 `L(i, j)` 不能返回 `double&` —— 它返回代理 `detail::element_reference<M>`，
读时调用 `get`，写时调用 `set`（和 `std::vector<bool>::reference` 是同一个技巧）。
`const_reference` 则直接是 `value_type`（按值返回，因为结构元素 0/1 没有存储位置可以引用）。

代理也让对称/厄米矩阵的写入变得自然：`S(0, 2) = 5` 实际写入存储位置 (2, 0)；
`H(0, 1) = z` 实际存入 `conj(z)`。

由于 `row(L, i)`、`subrange(L, ...)` 等视图的元素引用就是 `M::reference`，
所以**视图自动继承了结构检查**：`row(L, 0) = vector{1, 1, 0}` 同样抛出 `external_logic`。

### 2.3 标量运算的合法性：check_scalar

| 运算 | 结果 |
|---|---|
| `unit_lower *= 2` | 对角线变成 2，无法表示 → `external_logic`（`*= 1` 允许） |
| `hermitian *= complex(0, 1)` | iH 不再是厄米矩阵 → `external_logic` |
| 其他 | 只作用于自由元素 |

混入中的默认 `check_scalar` 什么都不做；需要限制的类型用同名成员函数"隐藏"它。

### 2.4 为什么每个类自己定义 operator()

`matrix_expression<E>` 已有 `operator()()`（返回 `const E&`）。如果在混入里再定义
`operator()(i, j)`，两个基类中的同名函数会导致**二义性**。所以 `operator()(i, j)` 由每个类
自己声明，而派生类中的声明会隐藏所有基类中的同名函数。

## 3. 存储下标公式

### 3.1 三角（及对称、厄米）packed 存储

由 `basic_triangle::element<L>(i, j, n)` 给出，以 n = 4 为例：

```
lower + row_major           upper + column_major         upper + row_major
 0                           0  1  3  6                   0  1  2  3
 1  2                           2  4  7                      4  5  6
 3  4  5                           5  8                         7  8
 6  7  8  9                           9                            9
 i(i+1)/2 + j               j(j+1)/2 + i                 i·n - i(i-1)/2 + (j - i)
```

注意 `lower + row_major` 与 `upper + column_major` 是**同一种**内存排布（互为转置）——
这正是 Fortran BLAS 的 `UPLO` + packed 格式（`xTPMV / xSPMV / xHPMV`）的来源。

### 3.2 带状存储

每一行（row_major）或每一列（column_major）占 `l + u + 1` 个槽位：

```
row_major    : data[i·(l+u+1) + (l + j - i)]
column_major : data[j·(l+u+1) + (u + i - j)]
```

column_major 形式就是 LAPACK/BLAS `xGBMV` 的 band storage（`AB(KU+1+I-J, J) = A(I, J)`）。
矩阵角落处有少量槽位不用，换来 O(1) 的无分支下标计算。

带判断写成 `j + l >= i && i + u >= j` 而不是 `i - l <= j`，因为 `size_type` 是无符号数，减法会下溢。

## 4. 访问者：结构感知的乘积

第 8 步的 `prod(A, x)` 的每个元素是 `A.visit_row(i, ...)` 的累加。第 5 步说过：
基类默认的 `visit_row` 遍历所有元素，而结构化类型用自己的版本**隐藏**它：

```
triangular_matrix::visit_row(i)  遍历 [TRI::row_begin(i), TRI::row_end(i))
banded_matrix::visit_row(i)      遍历 [max(0, i-l), min(n, i+u+1))
symmetric / hermitian            使用默认（它们是"满"的）
```

于是 `prod(L, x)` 自动变成 O(n²/2)，`prod(band, x)` 变成 O(n·(l+u+1))，
不需要为每种结构写一个 `prod` 重载。测试 `triangular_visitor_skips_zeros` 验证了这一点：
`x` 在 L 的结构零位置上放 `inf`，如果遍历了全部元素就会出现 `0·inf = NaN`。

`trans(L)` 也没有问题：`matrix_unary2` 在第 5 步就把 `visit_row` 转发为被转置矩阵的 `visit_col`。

## 5. 适配器

适配器不拥有数据，只是把已有矩阵"看作"某种结构：

```cpp
matrix<double> lu = ...;                       // LU 分解结果
triangular_adaptor<matrix<double>, unit_lower> L(lu);   // 下三角 + 单位对角
triangular_adaptor<matrix<double>, upper>      U(lu);   // 上三角
symmetric_adaptor<matrix<double>, upper>       S(A);    // 用 A 的上三角表示对称矩阵
banded_adaptor<matrix<double>>                 B(A, 1, 1);  // A 的三对角部分
```

* 写操作写入底层矩阵，同样只允许写自由元素；`U = X` 只改写 `lu` 的上三角。
* `M` 为 `const matrix<...>` 时是只读视图（`reference` 退化为 `const_reference`）。
* 它们的 `storage_category` 也是 `packed_tag`，因此走同一套 `packed_assign` 路径。
* `hermitian_adaptor` 只读：对角元取实部，保证读到的确实是厄米矩阵。

## 6. 与 Boost.uBLAS 的差异

| 方面 | Boost | mini-ublas |
|---|---|---|
| 实现方式 | 每个类各自实现全套迭代器（~2000 行/类） | 4 个原语 + `packed_matrix_ops` 混入 |
| 元素引用 | 三角矩阵非自由元素返回静态零的引用，写入时断言 | 代理对象，写入结构值无操作，否则抛异常 |
| 对称/厄米 `+=` | 可能经临时量 | 一律经稠密临时量再投影（安全且简单） |
| 迭代器 | 结构化迭代器（跳过零区） | 访问者（`visit_row/col`）承担同样的角色 |

## 7. 测试要点（`tests/test_structured.cpp`）

* packed 存储大小、两种布局的存储顺序（直接检查 `data()[k]`）
* 投影赋值、结构元素写入异常、`unit` 矩阵 `*= 2` 异常
* `+=` / `noalias -=`、`resize` 保留数据
* 访问者跳过结构零（`inf` 技巧）、访问计数
* `row(L, i)` 视图继承结构检查
* 对称镜像、厄米共轭存储与实对角检查、厄米矩阵禁止复数缩放
* 带状矩阵的两种布局下标公式、矩形带状矩阵与 `prod`、`diagonal_matrix`
* 三种适配器写穿底层矩阵；const 适配器只读
