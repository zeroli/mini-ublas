# 第 6 步：矩阵代理（v0.6）

本步实现矩阵上的各种"视图"。视图不拥有数据，只记录"底层矩阵 + 下标映射"，
读写时把下标翻译到底层矩阵上。它们是后续 BLAS 算法（尤其是 LU 分解中的行交换、
子矩阵更新）最常用的工具。

新增文件：

| 文件 | 内容 |
|---|---|
| `include/mublas/matrix_proxy.hpp` | 行/列视图、矩阵上的向量视图、子矩阵视图、`matrix_view_ops` 混入、工厂函数 |
| `include/mublas/vector_proxy.hpp` | 抽出 `vector_view_ops` 混入（原 `vector_proxy` 的赋值运算） |
| `tests/test_matrix_proxy.cpp` | 单元测试 |

## 1. 两类视图

```
                    ┌─ matrix_row<M>            row(A, i)
  向量视图           ├─ matrix_column<M>         column(A, j)
 (vector_expression) └─ matrix_vector_proxy<M,S1,S2>
                          ├ matrix_vector_range    (range, range)   —— 对角线、次对角线
                          ├ matrix_vector_slice    (slice, slice)   —— 反对角线等
                          └ matrix_vector_indirect (indirect, indirect)

  矩阵视图           matrix_proxy<M,S1,S2>
 (matrix_expression)      ├ matrix_range    subrange(A, a,b, c,d) / project(A, range, range)
                          ├ matrix_slice    subslice(A, s1,st1,n1, s2,st2,n2) / project(A, slice, slice)
                          └ matrix_indirect project(A, indirect_array, indirect_array)
```

- `matrix_row` 的第 j 个元素是 `A(i, j)`；`matrix_column` 的第 i 个元素是 `A(i, j)`。
- `matrix_vector_proxy` 的第 k 个元素是 `A(s1(k), s2(k))`，要求 `s1.size() == s2.size()`。
  例如 `matrix_vector_range<M>(A, range(0,n), range(0,n))` 就是主对角线。
  Boost 没有为它们提供工厂函数，需要直接构造，这里保持一致。
- `matrix_proxy` 的元素 `(i, j)` 是 `A(s1(i), s2(j))`，即行、列下标分别映射。

与第 4 步的 `vector_proxy` 一样，Boost 中 range/slice/indirect 各是一个独立的类，
代码几乎完全重复；这里用"一个模板 + 下标集合参数 + 别名"实现，下标集合只需提供
`size()`、`operator()(i)`、`max_bound()`，以及可选的 `compose()`。

## 2. 共享的赋值运算：CRTP 混入

向量视图有 4 种（`vector_proxy`、`matrix_row`、`matrix_column`、`matrix_vector_proxy`），
它们的赋值接口完全相同。本步把原来写在 `vector_proxy` 里的代码抽成混入类：

```cpp
template <class D>
class vector_view_ops {          // D 只需提供 size()、operator()(i)、value_type、reference
public:
    template <class E> D& operator=(const vector_expression<E>&);   // 安全赋值（经临时量）
    template <class E> D& assign(const vector_expression<E>&);      // 直接写入（noalias 调用）
    template <class E> D& plus_assign / minus_assign(...);
    template <class E> D& operator+= / operator-=(...);
    template <class T> D& operator*= / operator/=(const T&);
    template <class D2> void swap(D2&&);                            // 元素交换
    begin() / end();                                                 // indexed_iterator
};

template <class M>
class matrix_row : public vector_expression<matrix_row<M>>,
                   public vector_view_ops<matrix_row<M>> {
    ...
    using vector_view_ops<matrix_row>::operator=;
    matrix_row& operator=(const matrix_row& r) { return this->assign_from(r); }
};
```

要点：

1. **拷贝赋值必须手写**。编译器为 `matrix_row` 隐式生成的拷贝赋值会"重新绑定"
   （把 `data_`、`i_` 复制过来），而我们希望 `row(A,0) = row(A,1)` 是"复制元素"。
   所以每个视图都显式声明 `operator=(const Self&)` 并转发到 `assign_from`。
2. 基类的 `operator=` 模板会被派生类的同名函数隐藏，因此需要 `using ...::operator=;`。
3. `matrix_view_ops<D>` 是矩阵版本，结构完全对称（用 `matrix_assign`、`matrix<T>` 临时量）。

## 3. 闭包与 const 传播

视图内部保存的是 `detail::select_closure_t<M>`：

| M | 保存的闭包 | 元素引用 |
|---|---|---|
| `matrix<T>` | `matrix_reference<matrix<T>>`（指针） | `T&` |
| `const matrix<T>` | `matrix_reference<const matrix<T>>` | `const T&` |
| 另一个视图 / 表达式节点（右值） | 按值复制 | 由节点决定 |

因此：

```cpp
const matrix<double> A = ...;
auto r = row(A, 1);            // matrix_row<const matrix<double>>，r(0) 是 const double&
auto r2 = row(trans(A), 0);    // 表达式的行：按值持有 trans 节点，只读
auto r3 = row(subrange(A,1,3,1,3), 1);   // 视图的视图：按值持有内层视图
```

与向量视图一样，工厂函数用 `static_assert` 禁止对**临时容器**取视图
（`row(matrix<double>(3,3), 0)` 编译失败），因为容器在语句结束时销毁，视图会悬空。

## 4. 嵌套视图的扁平化

```cpp
auto inner = subrange(subrange(A, 1, 4, 1, 4), 1, 3, 0, 2);
// decltype(inner) == matrix_range<matrix<double>>，而不是 matrix_range<matrix_range<...>>
```

`detail::make_matrix_proxy` 检查：若参数本身是非 const 的 `matrix_proxy`，且两个方向的下标集合
都能 `compose`，就把下标复合后直接指向最底层矩阵。复合规则沿用第 2 步：

- range ∘ range → range
- slice ∘ slice / slice ∘ range → slice
- indirect ∘ 任意 → indirect

好处：嵌套多少层，访问元素时都只有一次下标翻译；类型也不会无限嵌套。

## 5. 赋值的遍历顺序

`detail::matrix_assign` 按目标的 `layout_type` 决定遍历顺序。`matrix_proxy` 把
`layout_type` 定义为底层矩阵的布局，所以对列主序矩阵的子矩阵赋值也是按列遍历，保持访存连续。

## 6. 别名安全

```cpp
subrange(A, 1, 3, 1, 3) = subrange(A, 0, 2, 0, 2);   // 左右重叠
row(A, 0) = column(A, 0);                            // A(0,0) 同时出现在两边
subrange(A, 0, 3, 0, 3) = trans(A);                  // 原地转置
```

视图的 `operator=` 总是先求值到临时量再写入，因此以上都正确。
确认无别名时，用 `noalias(view) = e` 或 `view.assign(e)` 跳过临时量。

## 7. 与 Boost 的差异

- 所有视图的 `storage_category` 都是 `dense_tag`，访问者使用基类的默认实现（逐元素）。
  对稀疏矩阵取视图仍然正确，只是不会跳过零元。
- `row(subrange(A,...), i)` 不会扁平化为对 `A` 的 `matrix_vector_proxy`，而是嵌套持有；
  这只多一次下标翻译，换来更简单的实现。
- `swap` 是成员模板，可以和任意同尺寸视图交换（Boost 要求同类型）。

## 8. 测试

`tests/test_matrix_proxy.cpp` 覆盖：

- 行/列的读写、参与表达式、`+=`、`noalias`、范围 for；
- 别名赋值、视图之间 `=` 复制元素而不重新绑定、行列交换；
- const 矩阵得到只读视图（`static_assert` 检查引用类型）、越界下标抛出 `bad_index`；
- 对角线、次对角线、反对角线、indirect 向量视图；
- `subrange` / `subslice` / `project` 的读写与越界检查；
- 嵌套视图扁平化后的类型与下标；视图的视图、表达式的视图；
- 列主序子矩阵赋值、子矩阵交换。
