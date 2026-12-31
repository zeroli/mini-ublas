# 03 · 向量表达式模板核心

本步是整个库的"心脏"。读懂这一篇，后面的矩阵、代理、稀疏都只是同一套机制的推广。

## 1. 涉及文件

| 文件 | 内容 |
| --- | --- |
| `expression.hpp` | `vector_expression<E>`、`vector_container<C>`、`vector_reference<E>`、`indexed_iterator`、`noalias` |
| `vector_expression.hpp` | 表达式节点 `vector_unary / vector_binary / vector_binary_scalar1/2` 与运算符 |
| `detail/vector_assign.hpp` | 赋值算法 `vector_assign<F>(v, e)` |
| `vector.hpp` | 容器 `vector<T, A>`、`bounded_vector<T, N>` |

## 2. CRTP：编译期多态

```cpp
template <class E> class vector_expression {
public:
    const E& operator()() const { return static_cast<const E&>(*this); }
};
template <class E1, class E2>
auto operator+(const vector_expression<E1>& a, const vector_expression<E2>& b);
```

运算符接受"任何向量表达式"，再用 `a()` 拿回真实类型。
没有虚函数、没有堆分配，编译器可以把整棵表达式树内联成一个循环。

注意派生类的 `operator()(size_type)` 会**隐藏**基类的 `operator()()`，
所以只能通过基类引用调用 `e()`——这正是所有运算符参数都写成
`const vector_expression<E>&` 的原因。

## 3. 表达式节点

```
-e, conj(e), real(e), imag(e)   -> vector_unary<E, F>
e1 + e2, e1 - e2                -> vector_binary<E1, E2, F>
element_prod / element_div      -> vector_binary<E1, E2, F>
s * e                           -> vector_binary_scalar1<T, E, F>
e * s, e / s                    -> vector_binary_scalar2<E, T, F>
```

每个节点只做三件事：保存操作数闭包、构造时检查尺寸、`operator()(i)` 时计算一个元素。
`value_type` 由函子的 `result_type` 决定，于是 `vector<int> + vector<double>`
的元素类型自动是 `double`，复数向量乘实数得到复数。

## 4. 闭包 —— 操作数怎么保存？

```cpp
vector<double> a, b;
auto e = (a + b) * 2.0;
```

* `a`、`b` 是容器：`vector::const_closure_type = vector_reference<const vector>`，只存一个指针；
* `(a + b)` 是临时节点：`vector_binary::const_closure_type = vector_binary`，**按值拷贝**进外层节点。

所以语句结束后临时节点虽已销毁，`e` 中有它的副本，依然有效；而 `e` 对 `a`、`b`
持有引用，修改 `a` 后再读 `e(0)` 会看到新值（测试 `expression_type_is_lazy`）。
`sizeof(a + b) == 2 * sizeof(void*)` —— 表达式对象就是两个指针。

## 5. 赋值：求值发生的地方

```cpp
template <class F, class V, class E>
void vector_assign(V& v, const vector_expression<E>& e) {
    if constexpr (目标稀疏)                       v.sparse_assign<F>(e);       // 第 12 步
    else if constexpr (源稀疏 && F 是 assign)      清零; 遍历源非零元写入;
    else if constexpr (源稀疏 && F 是 additive)    只遍历源非零元累加;
    else                                          for i: F::apply(v(i), e(i));
}
```

这里同时体现了两个 uBLAS 关键思想：

1. **表达式模板**：`e(i)` 内联展开整棵树，没有中间向量；
2. **存储类别分派**：根据源/目标的 `storage_category` 与函子的 `assign_kind`
   在编译期选择算法（`if constexpr` 替代了 Boost 中的标签分派重载）。

## 6. 别名与 noalias

| 写法 | 行为 | 何时使用 |
| --- | --- | --- |
| `v = e` | `vector temp(e); swap(temp)` | 默认，安全，可改变大小 |
| `noalias(v) = e` | `vector_assign<scalar_assign>(v, e)` | 确定 `v` 不在 `e` 中，省掉临时量 |
| `v += e` | `v = v + e` | 安全 |
| `noalias(v) += e` | `vector_assign<scalar_plus_assign>(v, e)` | 直接累加 |

对向量的逐元素运算来说，即使 `v` 出现在右侧也不会出错；
真正危险的是第 4 步的重叠代理和第 8 步的 `prod`：`noalias(x) = prod(A, x)`
会在计算过程中改写尚未读取的 `x(j)`。

`noalias(C&& c)` 用转发引用实现：传入左值容器时保存引用，传入临时代理
（如 `noalias(row(m, 0))`）时按值保存代理——代理本身就是轻量的"引用"。

`vector = vector_container` 是单独的重载：容器之间不会部分重叠，直接 resize + 拷贝。

## 7. 迭代器

所有向量表达式都提供 `begin()/end()`，迭代器除 `operator*` 外还有 **`index()`**：

* 稠密：`indexed_iterator`，内部就是 "对象指针 + 下标"；
* 一元/标量节点：`transform_iterator` 包装操作数的迭代器——对稀疏操作数，
  迭代时依然只经过非零元；
* `vector_binary` 在两侧都稀疏时的**归并迭代器**在第 12 步加入。

## 8. 与 Boost 的差异

* 用 `auto` 返回类型代替 Boost 的 `vector_unary_traits<E, F>::result_type` 等萃取类；
* `vector` 提供 `initializer_list` 构造（注意 `v(3)` 与 `v{3}` 的区别）；
* Boost 有 `c_vector`，这里只保留 `bounded_vector`。

## 9. 测试

`tests/test_vector.cpp`：构造与访问、表达式惰性与节点大小、临时节点按值保存、
各运算符、复数、类型提升、尺寸检查、安全赋值 vs noalias、复合赋值、迭代器、bounded_vector。
