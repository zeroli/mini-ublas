# 01 · 基础层：config / traits / functional

本步建立整个库最底层的"词汇表"。后面所有的容器、表达式、算法都只是在组合这里定义的小策略。

## 1. config.hpp —— 异常与检查

| 异常 | 基类 | 场景 |
| --- | --- | --- |
| `bad_size` | `std::length_error` | 尺寸不匹配，如 `v(3) + w(4)` |
| `bad_index` | `std::out_of_range` | 下标越界 |
| `bad_argument` | `std::invalid_argument` | slice 等参数非法 |
| `external_logic` | `std::logic_error` | 写入结构零位置（如下三角矩阵的上半部分） |
| `singular` | `std::runtime_error` | 分解/求解遇到零主元 |

`MUBLAS_CHECK(cond, Ex, msg)` 默认总是启用；定义 `MUBLAS_NO_CHECKS` 后变成空操作，
用于性能测试。（Boost 则相反：只在调试构建下检查。）

## 2. traits.hpp —— 标量萃取

线性代数算法要同时支持实数和复数，差异集中在 `type_traits<T>`：

| 函数 | 实数 | 复数 `a+bi` |
| --- | --- | --- |
| `conj` | `x` | `a-bi` |
| `real / imag` | `x / 0` | `a / b` |
| `norm_1` | `|x|` | `|a|+|b|`（BLAS `asum`/`iamax` 的约定） |
| `norm_2` | `|x|` | `sqrt(a²+b²)` |
| `norm_inf` | `|x|` | `max(|a|,|b|)` |
| `precision_type` | `long double` | `complex<long double>`（高精度累加用） |

### promote_traits —— 结果类型

表达式 `v1 + v2` 的元素类型由 `promote_t<T1, T2>` 决定。
直接用 `decltype(T1() + T2())` 会在 `complex<double> + int` 时失败
（标准库复数运算符要求两侧精确同型），因此对复数做了偏特化：
`complex<X> ⊕ Y → complex<common_type<X, Y>>`。

## 3. functional.hpp —— 策略集合

### 3.1 存储类别标签
`dense_tag / packed_tag / sparse_tag`，详见架构文档 3.4 节。
二元表达式的类别由 `binary_storage_t<A, B>` 计算：只有两侧都稀疏时结果才稀疏。

### 3.2 标量函子

```cpp
template <class T1, class T2> struct scalar_plus {
    using result_type = promote_t<T1, T2>;
    static result_type apply(const T1& a, const T2& b);
};
```

函子没有状态、只有静态 `apply`，作为表达式节点的模板参数传入：
`vector_binary<E1, E2, scalar_plus<T1, T2>>`。编译器能完全内联，
最终生成的循环与手写 `c[i] = a[i] + b[i]` 相同。

### 3.3 赋值函子与 `assign_kind`

| 函子 | 语义 | kind |
| --- | --- | --- |
| `scalar_assign` | `r = t` | `assign` |
| `scalar_plus_assign / minus_assign` | `r += t / r -= t` | `additive` |
| `scalar_multiplies_assign / divides_assign` | `r *= t / r /= t` | `multiplicative` |

`kind` 让赋值算法知道源表达式里的零元能否跳过：
`additive` 时零元是无操作，于是"稠密 += 稀疏"只需遍历稀疏的非零元。

### 3.4 存储布局

```
row_major    : (i,j) -> i*n + j     major=行, minor=列
column_major : (i,j) -> j*m + i     major=列, minor=行
```

`size_M / size_m / index1 / index2` 让算法以 "major 外层、minor 内层" 的通用方式遍历，
无论哪种布局都顺序访问内存。

### 3.5 三角类型

`basic_triangle<Lower, Diag>` 派生出
`lower / upper / unit_lower / unit_upper / strict_lower / strict_upper`。

* 谓词：`in_storage`（含对角线的存储三角）、`is_free`（可写的用户数据）、`is_one`、`is_zero`
* 行列区间：`row_begin/row_end/col_begin/col_end`，供结构感知遍历使用
* packed 地址 `element<L>(i, j, n)`，共有两个公式：

```
下三角+行主序 / 上三角+列主序 ：第 M 条 major 线长度 M+1
    addr = M(M+1)/2 + m
下三角+列主序 / 上三角+行主序 ：第 M 条 major 线长度 n-M，从对角线开始
    addr = M(2n-M+1)/2 + (m-M)
```

单元测试验证了：按布局顺序遍历存储三角时，地址恰好从 0 递增到 `n(n+1)/2-1`。

三角类型同时充当三角求解的标签（`lower_tag` 等是别名），与 Boost 一致。

## 4. 测试

`tests/test_traits_functional.cpp`：异常宏、实数/复数萃取、类型提升、函子、布局往返、
packed 地址双射、三角谓词与行列区间。
