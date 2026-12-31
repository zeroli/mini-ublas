# 02 · 存储与下标集合

## 1. 存储数组

uBLAS 的容器把"如何存储元素"与"如何解释元素"分离：
`vector<T, A = unbounded_array<T>>`、`matrix<T, L, A>` 的最后一个模板参数就是存储数组。

| 类型 | 内存 | 容量 | `swap` | 用途 |
| --- | --- | --- | --- | --- |
| `unbounded_array<T>` | 堆 | 动态 | O(1) 交换指针 | 默认存储 |
| `bounded_array<T, N>` | 对象内部 | ≤ N | O(N) 逐元素 | `bounded_vector`、`bounded_matrix`：小对象零堆分配 |

接口要点：

* `resize(n, preserve)`：`preserve=false` 时不保留旧数据（Boost 中可以省去拷贝）。
* `data()` 返回连续内存首地址——后续高性能 GEMM 会直接用它做指针运算。
* `swap` 的复杂度很关键：容器的"安全赋值" `v = expr` 是"先算到临时量再 swap"，
  所以 `unbounded_array` 的 O(1) swap 让安全赋值几乎没有额外代价。

Boost 的 `unbounded_array` 自己用分配器管理内存（为了支持"不初始化"的构造），
这里为简洁直接包装 `std::vector`。

## 2. 下标集合

代理（视图）需要描述"我看到的是底层容器的哪些下标"，uBLAS 用三种下标集合：

```
range(2, 6)          -> 2 3 4 5
slice(1, 3, 4)       -> 1 4 7 10        (start, stride, size)，stride 可为负
indirect_array{5,0,3}-> 5 0 3           任意列表
```

统一接口：`size()`、`operator()(i)`（第 i 个下标）、`max_bound()`（最大下标 + 1，
用于检查是否越过底层容器）、`compose()`。

### compose —— 代理的代理

`subrange(subrange(v, 2, 8), 1, 3)` 不必生成"代理套代理"，
外层下标集合可以直接与内层复合成一个新的绝对下标集合：

```
range(2,8).compose(range(1,3))      == range(3,5)
slice(1,3,4).compose(slice(1,2,2))  == slice(4,6,2)   // 1,4,7,10 中取第 1、3 个
```

`slice::compose(range)`、`indirect_array::compose(range/slice/indirect)` 同理。
第 4 步实现代理时会用到这一能力（与 Boost 的 `project(vector_range, range)` 相同）。

## 3. 测试

`tests/test_storage.cpp`：数组的 resize/swap 语义、bounded 容量检查、
range/slice/indirect 的取值、负步长、越界检查与复合。
