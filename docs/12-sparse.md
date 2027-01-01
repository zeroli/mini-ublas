# 第 12 步：稀疏向量与稀疏矩阵（v0.12）

本步加入 `sparse_tag` 的真正"主角"——稀疏容器：

| 头文件 | 类型 | 存储 | 随机插入 | 顺序遍历 |
| --- | --- | --- | --- | --- |
| `vector_sparse.hpp` | `mapped_vector<T>` | `std::map<i, x>` | O(log nnz) | 较快 |
| | `compressed_vector<T>` | `index[]`、`value[]` 两个有序数组 | O(nnz) | 最快 |
| `matrix_sparse.hpp` | `mapped_matrix<T, L>` | `std::map<key, x>` | O(log nnz) | 较快 |
| | `compressed_matrix<T, L>` | CSR（行主序）/ CSC（列主序） | O(nnz + 行数) | 最快 |
| | `coordinate_matrix<T, L>` | COO 三元组，惰性排序 | 追加 O(1) | 排序后最快 |

同时 `vector_binary` 获得了**归并迭代器**，使 `稀疏 ± 稀疏` 的表达式只遍历非零元的并集。

在前面各步中，所有算法都已经按 `storage_category` 分派、矩阵都通过访问者
（`visit_row` / `visit_col`）遍历。因此本步**几乎不需要修改已有算法**：
只要新容器实现了约定的接口，`prod`、`axpy_prod`、`gmv`、`gmm`、范数、代理……
全部自动"只走非零元"。这正是第 0 步架构设计想达到的效果。

## 1. 元素访问：代理引用

稀疏容器的 `v(i)` 不能简单地返回 `T&`：

* 如果元素不存在，返回 `T&` 就必须先插入一个零——**读一下就会把零元填进去**，
  例如 `inner_prod(row(A, i), x)` 会把 A 的第 i 行"填满"；
* 插入还会使 `compressed_*` 中其他元素的引用失效。

因此 `reference` 是代理类型（和 `std::vector<bool>::reference` 同一种技巧）：

```cpp
compressed_vector<double> v(10);
double a = v(3);   // get(3)：找不到返回 0，不插入
v(3) = 0.0;        // set(3, 0)：不存在且写入零 -> 什么都不做
v(3) = 2.0;        // set(3, 2)：插入
v(3) += 1.0;       // get + set
```

矩阵直接复用第 9 步的 `detail::element_reference<M>`（它只要求 `M::get/set`），
向量则新增了一元版本 `detail::vector_element_reference<V>`。

> 与架构文档最初的设想不同，这里没有让 `operator()` 直接插入（像 `std::map::operator[]`）。
> 实现后发现这会让"只读"的代理（`row(A, i)`、`subrange(...)`）悄悄修改矩阵，
> 所以改为代理引用，并同步更新了 00-architecture.md。

已存在的元素被写成 0 时**保留为显式零**（不移动其他元素，迭代器不失效）。
想去掉显式零可以用表达式重新赋值，例如 `v = 1.0 * v;`——`v = expr` 会重建存储并跳过零
（同类型之间的拷贝赋值 `v = w` 除外，它原样复制存储）。

## 2. CRTP 共享部分：只需实现几个原语

```
vector_container<D>                       matrix_container<D>
        ▲                                          ▲
sparse_vector_ops<D, T>                   sparse_matrix_ops<D, T, L>
  get/set、operator()、insert_element        get/set、operator()、insert/erase_element
  =、assign、+=、-=、*=、/=                    visit_row / visit_col、resize
  sparse_assign<F>                          =、assign、+=、-=、*=、/=
        ▲                                   sparse_assign<F>、apply_to_stored<F>
mapped_vector / compressed_vector                  ▲
                                  mapped_matrix / compressed_matrix / coordinate_matrix
```

注意是**单链继承**：`sparse_vector_ops` 自己继承 `vector_container<D>`。
若让 `D` 同时继承两个基类，两个基类各有一个 `operator()`，名字查找会产生歧义
（第 9 步结构化矩阵遇到过同样的问题，当时的解决办法是在每个类里各写一遍 `operator()`）。

具体容器只需提供的原语（矩阵以 `(major, minor)` 坐标表示，见第 3 节）：

| 向量 | 矩阵 | 含义 |
| --- | --- | --- |
| `find(i)` | `find(M, mi)` | 返回指向已存储元素的指针，或 `nullptr` |
| `insert(i)` | `insert(M, mi)` | 插入零元并返回引用 |
| — | `erase(M, mi)` | 删除 |
| `begin()/end()` | `visit_major(M, f)` | 遍历已存储元素（下标递增） |
| `assign_sorted(nz)` | `assign_sorted(nz)` | 用有序非零元列表重建存储 |
| — | `for_each_value(f)` | 对每个存储值调用 `f(T&)`（标量缩放用） |
| — | `reshape(m, n)` | 清空并改尺寸（`resize` 用） |

### 2.1 赋值算法 `sparse_assign<F>`

第 3、5 步的 `detail::vector_assign` / `matrix_assign` 在目标为 `sparse_tag` 时回调
`target.sparse_assign<F>(e)`。它按赋值函子的 `kind` 分三种情况：

| `F::kind` | 做法 | 代价 |
| --- | --- | --- |
| `assign` (`=`) | 收集 `e` 的非零元（有序），`assign_sorted` 一次性重建 | O(nnz(e))（compressed 为顺序追加） |
| `additive` (`+=`、`-=`) | 收集 `e` 的非零元，逐个"读-改-写" | 每个元素一次查找/插入 |
| `multiplicative` | 向量：只作用于已存储元素；矩阵：不支持（`static_assert`） | |

"先收集再写入"带来两个好处：

1. **别名安全**：`a += a`、`s -= s` 即使不经过临时量也正确，因此稀疏容器的 `+=`
   直接调用 `plus_assign`，省掉了稠密容器那样的整体临时拷贝；
2. 对 `compressed_*` 来说，`=` 变成纯粹的顺序 `push_back`，避免 nnz 次中间插入（O(nnz²)）。

收集时：

* 稠密源逐个求值并跳过零；
* 稀疏向量源只走迭代器；
* 矩阵源统一用访问者沿**目标的主方向**收集（row_major 用 `visit_row`，否则 `visit_col`），
  所以结果天然按 `(M, mi)` 有序；三角/带状/稀疏源只贡献结构非零元。

标量缩放 `A *= s` 走 `matrix_assign_scalar`，它对非稠密目标回调 `apply_to_stored<F>`，
只作用于已存储元素。

## 3. 矩阵存储：(major, minor) 坐标

三种稀疏矩阵都以布局 `L` 区分"主方向"：

| | row_major | column_major |
| --- | --- | --- |
| major `M` | 行号 i | 列号 j |
| minor `mi` | 列号 j | 行号 i |

`sparse_matrix_ops` 用 `major_of(i, j)` / `minor_of(i, j)` 做转换，然后：

```cpp
visit_row(i, f):  row_major ? visit_major(i, f) : visit_minor(i, f)
visit_col(j, f):  row_major ? visit_minor(j, f) : visit_major(j, f)
```

* `visit_major`：一条主向量在存储中是**连续区间**，直接遍历；
* `visit_minor`：对每条主向量做一次 `find`，O(size_major · log)。

这就是 **CSR 适合 `y = A x`（按行点积）、CSC 适合 `y = xᵀ A`** 的原因。
`blas_2::gmv` 的 `gemv_kernel` 已经根据 `detail::preferred_layout_t`（读取 `layout_type`）
选择点积形式或 axpy 形式，所以对 CSR 和 CSC 都会自动走快的方向。

### 3.1 mapped_matrix

`std::map<key, T>`，`key = M · size_minor + mi`。
键的字典序就是 `(M, mi)` 的字典序，于是第 M 条主向量是 `[key(M, 0), key(M+1, 0))`
这一段连续区间，`visit_major` 用两次 `lower_bound` 即可定位。

### 3.2 compressed_matrix（CSR / CSC）

```
row_major:                ptr_   = {0, 2, 3, 4}      第 M 行在 [ptr_[M], ptr_[M+1])
  [1 0 2]                 index_ = {0, 2, 2, 0}      列号
  [0 0 3]                 value_ = {1, 2, 3, 4}
  [4 0 0]
```

* `find(M, mi)`：在 `index_[ptr_[M] .. ptr_[M+1])` 中二分查找；
* `insert(M, mi)`：数组中间插入，并把 `ptr_[M+1..]` 全部加一，O(nnz + size_major)；
* `assign_sorted`：先数出每段长度 `++ptr_[M+1]`，再做前缀和 `std::partial_sum`，
  然后顺序写入 `index_/value_`——这就是"计数排序"式的 CSR 构建，O(nnz + size_major)。

`index1_data()` / `index2_data()` / `value_data()` 暴露原始数组（与 Boost 同名），
便于和其他库交换数据。

### 3.3 coordinate_matrix（COO）

有限元组装等场景会以**任意顺序、带重复**地产生大量 `(i, j, x)`。逐个插入 CSR 太慢，
标准做法是：

```cpp
coordinate_matrix<double> K(n, n);
for (...) K.append_element(i, j, kij);     // O(1) 追加，允许乱序与重复
compressed_matrix<double> A(K);            // 一次性转换为 CSR
```

实现要点：

* 存储为 `key_[]`、`value_[]`，`append_element` 只做 `push_back`，
  若追加的键不大于末尾键就把 `sorted_` 置为 false；
* 任何读取（`find`、`visit_major`、`nnz`……）都先调用 `sort()`：
  对下标做 `std::stable_sort`，再把相同键的值相加。稳定排序保证重复项按追加顺序相加，
  浮点结果可复现；
* 为了让 `const` 对象也能惰性排序，这几个成员是 `mutable` 的。代价是：
  **并发读取同一个未排序的 coordinate_matrix 是数据竞争**，需先显式调用 `sort()`。

### 3.4 resize

`resize(m, n, preserve)` 在公共基类中实现：沿主方向收集落在新尺寸内的元素，
`reshape` 清空，再 `assign_sorted`。三种容器共用同一段代码。

## 4. 稀疏向量表达式：归并迭代器

`vector_binary<E1, E2, F>` 的存储类别由 `binary_storage_t` 决定，两侧都稀疏时为 `sparse_tag`。
此时它的 `const_iterator` 换成 `detail::merge_iterator`：

```
a = {1: 2, 4: 5}
b = {4: 1, 7: 3}
a + b 的迭代顺序：  (1, 2+0)  (4, 5+1)  (7, 0+3)
```

* `index()` = 两个子迭代器当前下标的较小者；
* `*it` = `F::apply(a 在该下标的值或 0, b 在该下标的值或 0)`；
* `++it` 推进所有"停在当前下标"的子迭代器。

这样 `稀疏 = 稀疏 + 稀疏`、`稠密 += 稀疏 - 稀疏` 都只触碰 nnz(a) + nnz(b) 个元素。

> 前提是 `F(0, 0) = 0`。对 `element_div` 这类运算，稀疏遍历会跳过 0/0 —— Boost.uBLAS 也是如此。

矩阵表达式在第 5 步就已经用 `detail::merge_sparse` 归并两侧的访问者结果，无需修改。

## 5. 对已有算法的影响

| 操作 | 对稀疏输入的行为 |
| --- | --- |
| `prod(A, x)` / `prod(x, A)` / `prod(A, B)` | 通过访问者，只乘非零元 |
| `axpy_prod`、`opb_prod`、`blas_3::gmm` | `gemm` 检测到非稠密操作数，走 `gemm_visit` |
| `blas_2::gmv` | `gemv_kernel` 按布局选择方向 |
| `norm_1/2/inf`、`sum`、`inner_prod` | `for_each_stored` 只走迭代器 |
| `row(A, i)`、`subrange(...)` 等代理 | 读写穿透到代理引用，读不插入 |
| `matrix<T> d = sparse` | 清零后只写入非零元 |

## 6. 测试要点（`tests/test_sparse.cpp`）

* 两种稀疏向量、三种稀疏矩阵 × 两种布局共用同一组"基本行为"模板测试：
  读不插入、写零不插入、`insert_element` 查重、`erase_element`、缩放只作用于存储元素、`resize`；
* CSR / CSC 原始数组与文档中的示例逐项对照，中间插入后 `ptr_` 的更新；
* COO 重复项合并、惰性排序状态、转换为 CSR 时丢掉显式零；
* 归并迭代器的下标与取值顺序、稀疏/稠密混合表达式的存储类别（`static_assert`）；
* 别名：`a += a`、`s -= s`；
* 对 6 种稀疏矩阵类型，用随机稀疏矩阵验证 `prod`、`axpy_prod`、`gmv`、`gmm`
  的结果与稠密计算一致；
* 行代理读写稀疏矩阵时 nnz 的变化。
