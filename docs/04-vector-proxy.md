# 04 · 向量代理与特殊向量

## 1. 代理（proxy）是什么

代理是"指向另一个向量一部分元素的视图"，本身不拥有数据，但可读可写：

```cpp
vector<double> v(10);
subrange(v, 2, 5) = w;              // 写 v[2..5)
auto even = subslice(v, 0, 2, 5);   // v[0], v[2], ..., v[8]
auto perm = project(v, indirect_array<>{2, 0, 1});
```

| 别名 | 下标集合 | 工厂函数 |
| --- | --- | --- |
| `vector_range<V>` | `range` | `subrange(v, a, b)`、`project(v, range)` |
| `vector_slice<V>` | `slice` | `subslice(v, start, stride, n)`、`project(v, slice)` |
| `vector_indirect<V, A>` | `indirect_array<A>` | `project(v, indirect_array)` |

Boost 用三个几乎一样的类实现它们；本库用 **一个** 模板
`vector_proxy<V, S>`，差异全部交给下标集合 `S`（第 2 步的 range/slice/indirect_array）。

## 2. 实现要点

### 2.1 持有底层数据：再次用到闭包

```cpp
using data_closure = conditional_t<is_const_v<V>,
                                   typename V::const_closure_type,   // 只读
                                   typename V::closure_type>;        // 可写
```

* 底层是容器 → `vector_reference`（引用）；
* 底层是代理/表达式 → 按值拷贝。

因此 `subrange(subrange(v, 2, 8), 1, 3)` 中内层临时代理被拷贝进外层，不会悬空。

### 2.2 转发引用工厂 + 静态检查

```cpp
template <class V> auto subrange(V&& v, size_type a, size_type b);
```

* 传入 `const vector&` → `vector_proxy<const vector, range>`，`reference` 为 `const T&`，只读；
* 传入临时代理/表达式 → 按值持有，合法；
* 传入**临时容器**（如 `subrange(vector<double>(3), 0, 2)`）→ `static_assert` 报错，
  因为视图必然悬空。Boost (C++03) 无法在编译期发现这一错误。

### 2.3 扁平化（compose）

若外层参数是同底层的代理，且下标集合可复合（`has_compose<S1, S2>` 检测），
工厂直接生成一层代理：

```cpp
auto rr = subrange(subrange(v, 2, 8), 1, 3);   // 类型就是 vector_range<vector<double>>
                                               // indices() == range(3, 5)
```

不能复合时（如 `range` 后接 `slice`）退化为"代理套代理"，结果仍然正确。

### 2.4 赋值语义

* `proxy = expr`：**安全赋值**，先求值到 `vector<value_type>` 临时量；
* `noalias(proxy) = expr`：直接写；
* `proxy1 = proxy2`：**复制元素**，不是重新绑定（拷贝构造才是复制视图）。

重叠视图是别名问题的典型案例（测试 `overlapping_proxies_and_aliasing`）：

```
v = {1,2,3,4}
subrange(v,1,4) = subrange(v,0,3)            -> {1,1,2,3}  正确
noalias(subrange(v,1,4)) = subrange(v,0,3)   -> {1,1,1,1}  边读边写，"拖尾"
```

### 2.5 存储类别

代理统一声明为 `dense_tag`：它通过下标逐个访问底层元素，即使底层稀疏也能正确工作，
只是不跳过零元。（Boost 中稀疏容器的 `vector_range` 会保持稀疏迭代，代价是大量迭代器代码。）

## 3. 特殊向量

| 类型 | 值 | 存储类别 | 迭代器 |
| --- | --- | --- | --- |
| `zero_vector<T>(n)` | 全 0 | `sparse_tag` | 空 |
| `unit_vector<T>(n, k)` | e_k | `sparse_tag` | 只有 (k, 1) |
| `scalar_vector<T>(n, s)` | 全 s | `dense_tag` | 全部 |

它们是只读的 `vector_container`，`const_closure_type` 为自身（按值，只有几个字）。
有了第 3 步的分派，`noalias(v) += 3.0 * unit_vector<double>(n, k)` 只修改 `v(k)`，
`v = zero_vector<double>(n)` 只做一次清零。

## 4. 测试

`tests/test_vector_proxy.cpp`：读写穿透、表达式中的代理、负步长、间接置换、
扁平化后的类型、const 只读、对表达式取视图、重叠赋值与别名、代理交换/复制、特殊向量。
