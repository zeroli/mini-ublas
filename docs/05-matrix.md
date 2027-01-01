# 05 · 稠密矩阵与矩阵表达式

## 1. 涉及文件

| 文件 | 内容 |
| --- | --- |
| `expression.hpp` | 新增 `matrix_expression<E>`（含默认 visitor）、`matrix_container<C>`、`matrix_reference<E>` |
| `detail/matrix_assign.hpp` | `matrix_assign<F>(m, e)`：按存储类别与布局分派 |
| `matrix_expression.hpp` | `matrix_unary1/2`、`matrix_binary`、`matrix_binary_scalar1/2` 与运算符 |
| `matrix.hpp` | `matrix<T, L, A>`、`bounded_matrix`、`identity/zero/scalar_matrix` |
| `io.hpp` | `operator<<`（Boost 格式 `[2,2]((1,2),(3,4))`） |

## 2. matrix<T, L, A>

```cpp
matrix<double>               a{{1, 2}, {3, 4}};   // 行主序（默认）
matrix<double, column_major> b = trans(a);         // 列主序
```

* 元素地址 = `L::element(i, size1, j, size2)`（第 1 步的布局策略）。
* 初始化列表总是"按行书写"，与布局无关。
* `resize(m, n, preserve)`：保留左上角重叠区域。
* 赋值语义与 `vector` 相同：`=` 安全、`noalias` 直接、`assign/plus_assign/minus_assign` 为底层实现。

## 3. 表达式节点

| 节点 | 表达式 | `(i, j)` | 结构（visit） |
| --- | --- | --- | --- |
| `matrix_unary1<E, F>` | `-m, conj, real, imag` | `F(e(i,j))` | 与 e 相同 |
| `matrix_unary2<E, F>` | `trans, herm` | `F(e(j,i))` | `visit_row(i)` → `e.visit_col(i)` |
| `matrix_binary<E1, E2, F>` | `+ - element_prod element_div` | `F(e1, e2)` | 两侧非零元归并 |
| `matrix_binary_scalar1/2` | `s*m, m*s, m/s` | `F(s, e)` | 与 e 相同 |

## 4. 结构感知遍历：visitor

Boost.uBLAS 用 `iterator1`（沿行方向）与 `iterator2`（沿列方向）两级迭代器遍历矩阵，
每种矩阵、每种表达式都要实现 4 个迭代器类（const/非 const × 1/2），代码量极大。

本库改用访问者：

```cpp
e.visit_row(i, [](size_type j, const auto& v) { ... });  // 第 i 行的结构非零元，j 递增
e.visit_col(j, [](size_type i, const auto& v) { ... });
```

* `matrix_expression` 基类提供"访问整行"的默认实现（稠密情形正确且最优）。
* 特殊/结构化/稀疏类型重写它，例如 `identity_matrix::visit_row(i)` 只回调 `(i, 1)`。
* 表达式节点把访问沿树向下传递；`matrix_binary` 在非稠密时分别收集两侧的行，
  再用 `merge_sparse` 归并（并集）——等价于 Boost 中两个稀疏迭代器的归并。
* 派生类的同名成员函数会隐藏基类版本：这就是 CRTP 中的"静态重写"。
* `matrix_reference` 必须显式转发 visitor，否则会退化为基类的全遍历。

### 存储类别的扩展

第 1 步的 `binary_storage_t` 在本步扩展为三档：

```
sparse ⊕ sparse -> sparse
packed ⊕ packed / packed ⊕ sparse -> packed   （第 9 步带状矩阵之和仍是带状）
其余 -> dense
```

## 5. 赋值算法

```cpp
if constexpr (目标稀疏)   m.sparse_assign<F>(e);       // 第 12 步
else if (目标 packed)     m.packed_assign<F>(e);       // 第 9 步
else if (源非稠密 && assign)    按布局清零; 对每行 e.visit_row 写入;
else if (源非稠密 && additive)  对每行 e.visit_row 累加;
else                       按目标布局的 major/minor 顺序: F(m(i,j), e(i,j));
```

`layout_of_t<M>` 检测目标是否声明 `layout_type`：列主序矩阵按列遍历，保证顺序访问内存。
例如 `noalias(m) += 5.0 * identity_matrix<double>(n)` 只访问 n 个对角元。

## 6. 别名：原地转置

```
m = trans(m)           正确：临时量 + swap
noalias(m) = trans(m)  错误：{{1,2},{3,4}} -> {{1,3},{3,4}}，写 m(0,1) 后 m(1,0) 读到的是新值
```

## 7. 特殊矩阵

| 类型 | 存储类别 | visit_row(i) |
| --- | --- | --- |
| `identity_matrix<T>(m, n)` | sparse | `(i, 1)`（若 i < n） |
| `zero_matrix<T>(m, n)` | sparse | 无 |
| `scalar_matrix<T>(m, n, s)` | dense | 整行 |

## 8. 测试

`tests/test_matrix.cpp`：构造与布局、resize、算术、转置/共轭、原地转置别名、
混合布局与类型、特殊矩阵、visitor 只访问结构非零元、bounded_matrix、输出格式。
