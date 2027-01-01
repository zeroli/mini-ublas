# 00 · 总体架构与实施计划

mini-ublas 是一个用 C++17 实现的、**模仿 Boost.uBLAS** 的教学型线性代数库。
目标不是追求极致性能，而是把一个"现代 uBLAS 风格框架"是如何一层一层搭建起来的
过程完整地展示出来：从标量类型萃取、存储、表达式模板、代理（视图）、
到 BLAS 1/2/3 级例程、结构化矩阵、稀疏矩阵以及 LU/Cholesky 分解。

每一步对应 **一个 git commit + 一个 git tag + 一篇 docs/ 文档 + 一组单元测试**，
可以 `git checkout v0.N` 回到任意一步，逐步阅读。

---

## 1. 设计目标

| 目标 | 说明 |
| --- | --- |
| 忠实于 uBLAS 的核心思想 | CRTP 表达式基类、表达式模板惰性求值、closure（闭包）类型、存储类别（storage category）驱动的算法分派、`noalias` 别名控制、代理（proxy）视图 |
| 纯头文件、零依赖 | 只依赖标准库；测试框架也是自带的 |
| C++17 | 用 `if constexpr`、`std::conditional_t`、`auto` 返回类型、折叠表达式等简化 Boost 中大量的 MPL/SFINAE 技巧 |
| 覆盖全部 BLAS 级别 | Level 1（向量-向量）、Level 2（矩阵-向量）、Level 3（矩阵-矩阵），并给出与 Fortran BLAS 名称的对照表 |
| 可读性优先 | 每个头文件有详细中文注释；复杂算法（分块 GEMM、LU）在文档中配图讲解 |

## 2. 分层结构

```
 ┌──────────────────────────────────────────────────────────────────────┐
 │  算法层   lu.hpp  cholesky.hpp  (分解 / 求逆 / 行列式)                  │
 ├──────────────────────────────────────────────────────────────────────┤
 │  BLAS 层  blas.hpp: blas_1 / blas_2 / blas_3 命名空间                    │
 │           operation.hpp: axpy_prod / opb_prod / block_prod(分块 GEMM)    │
 │           triangular.hpp: inplace_solve / solve (TRSV / TRSM)            │
 ├──────────────────────────────────────────────────────────────────────┤
 │  容器层   vector / matrix (稠密)                                          │
 │           triangular / symmetric / hermitian / banded (packed 结构化)    │
 │           mapped_* / compressed_* / coordinate_* (稀疏)                   │
 ├──────────────────────────────────────────────────────────────────────┤
 │  视图层   vector_range/slice/indirect, matrix_row/column/range/slice... │
 ├──────────────────────────────────────────────────────────────────────┤
 │  表达式层 vector_expression / matrix_expression (CRTP)                   │
 │           vector_unary / vector_binary / matrix_binary / prod ...        │
 │           detail::vector_assign / matrix_assign (赋值分派)               │
 ├──────────────────────────────────────────────────────────────────────┤
 │  基础层   config(异常/检查)  traits(标量萃取/类型提升)                     │
 │           functional(标量函子)  storage(数组/range/slice)                │
 └──────────────────────────────────────────────────────────────────────┘
```

上层只依赖下层；每一步实现一层（或一层中的一块）。

## 3. 核心概念

### 3.1 CRTP 表达式基类

```cpp
template <class E> struct vector_expression {
    const E& operator()() const { return static_cast<const E&>(*this); }
    E&       operator()()       { return static_cast<E&>(*this); }
};
class vector : public vector_container<vector> { ... };          // 容器
class vector_binary : public vector_expression<vector_binary> { ... }; // 表达式节点
```

所有运算符都以 `const vector_expression<E>&` 为参数：编译期多态，零虚函数开销。

### 3.2 表达式模板与惰性求值

`a + b * 2.0` **不计算任何东西**，只构造一个轻量的表达式树类型：

```
vector_binary< vector, vector_binary_scalar2<vector, double, mul>, plus >
```

直到赋值 `c = a + b * 2.0` 时，赋值算法遍历下标 `i` 调用 `expr(i)`，
一次循环完成全部计算——没有临时向量。

### 3.3 closure（闭包）类型——表达式里如何持有操作数

* **容器**体积大，表达式节点只能保存其引用：`vector::const_closure_type = vector_reference<const vector>`
* **表达式节点 / 代理**体积小，按值保存：`vector_binary::const_closure_type = vector_binary`

这保证了 `auto e = row(subrange(m, ...), 0)` 中的临时代理不会悬空。
C++17 版本额外用 `static_assert` 禁止对**右值容器**创建代理（那必然悬空）。

### 3.4 存储类别（storage category）驱动的算法分派

每个表达式都声明 `storage_category`：

| 标签 | 含义 | 例子 |
| --- | --- | --- |
| `dense_tag` | 每个元素都实际存储/可计算 | `vector`, `matrix`, 一般表达式 |
| `packed_tag` | 只存储某个结构区域（三角、带状） | `triangular_matrix`, `banded_matrix` |
| `sparse_tag` | 只存储非零元 | `compressed_matrix`, `mapped_vector` |

赋值、乘法等算法根据 **目标** 和 **源表达式** 的类别选择不同实现，例如：
稠密目标 `+=` 稀疏表达式时只遍历稀疏表达式的非零元。

### 3.5 结构感知遍历

* **向量**：所有向量表达式提供 `const_iterator`（带 `index()`），
  稀疏向量的迭代器只走非零元；`vector_binary` 在两个稀疏操作数上做**归并迭代**
  ——这正是 uBLAS 稀疏表达式的精髓。
* **矩阵**：Boost 使用 `iterator1/iterator2` 两级迭代器，代码量巨大。
  本项目改用 **行/列访问者（visitor）**：`e.visit_row(i, f)` / `e.visit_col(j, f)`
  只对结构上可能非零的元素回调 `f(j, value)`。基类提供"遍历全部"的默认实现，
  带状/三角/稀疏矩阵与相关表达式节点覆盖它。这是与 Boost 最主要的差异，
  换来了更容易理解的实现，同时保留了"按结构跳过零元"的效果。

### 3.6 赋值语义与别名（aliasing）

```cpp
v = expr;            // 安全：先求值到临时量，再 swap（防止 v 出现在 expr 中）
noalias(v) = expr;   // 快速：直接写入 v，用户保证无别名
v += expr;           // 安全：v = v + expr
noalias(v) += expr;  // 直接累加
```

这与 Boost.uBLAS 完全一致；`prod(A, B)` 写入 `A` 时尤其需要注意。

## 4. 模块清单（最终形态）

```
include/mublas/
  config.hpp           异常类型、检查宏、size_type
  traits.hpp           type_traits<T>（conj/real/imag/abs/norm）、promote_traits
  functional.hpp       标量一元/二元/赋值函子、存储类别标签、三角标签
  storage.hpp          unbounded_array / bounded_array / range / slice / indirect_array
  expression.hpp       vector_expression / matrix_expression / *_reference / noalias
  detail/vector_assign.hpp  向量赋值分派
  detail/matrix_assign.hpp  矩阵赋值分派
  vector.hpp           vector / bounded_vector / c_vector / zero/unit/scalar_vector
  vector_expression.hpp 向量表达式节点与运算符、规约 (inner_prod, norm_*)
  vector_proxy.hpp     vector_range / vector_slice / vector_indirect
  matrix.hpp           matrix / bounded_matrix / identity/zero/scalar_matrix
  matrix_expression.hpp 矩阵表达式节点、trans/herm、prod、outer_prod
  matrix_proxy.hpp     matrix_row / column / range / slice / indirect / 对角线
  triangular.hpp       triangular_matrix/adaptor、inplace_solve/solve
  symmetric.hpp        symmetric_matrix / symmetric_adaptor
  hermitian.hpp        hermitian_matrix / hermitian_adaptor
  banded.hpp           banded_matrix / banded_adaptor
  vector_sparse.hpp    mapped_vector / compressed_vector
  matrix_sparse.hpp    mapped_matrix / compressed_matrix / coordinate_matrix
  operation.hpp        axpy_prod / opb_prod / block_prod (高性能 GEMM)
  detail/gemm_kernel.hpp 打包 + 微内核的分块 GEMM
  blas.hpp             blas_1 / blas_2 / blas_3 例程
  lu.hpp               permutation_matrix / lu_factorize / lu_substitute
  cholesky.hpp         cholesky_factorize / cholesky_solve
  io.hpp               operator<< / operator>>
  mublas.hpp           总头文件
```

## 5. 实施路线（每步一个 commit + tag）

| 步骤 | Tag | 内容 | 文档 |
| --- | --- | --- | --- |
| 0 | v0.0 | 架构设计、CMake、测试框架 | 00-architecture.md |
| 1 | v0.1 | config、type_traits、promote_traits、标量函子、标签 | 01-traits-functional.md |
| 2 | v0.2 | 存储：unbounded/bounded_array、range、slice、indirect_array | 02-storage.md |
| 3 | v0.3 | 向量表达式模板核心：vector、一元/二元表达式、赋值分派、noalias | 03-vector-expression.md |
| 4 | v0.4 | 向量代理与特殊向量 | 04-vector-proxy.md |
| 5 | v0.5 | 稠密矩阵、行/列主序、矩阵表达式、trans/herm、特殊矩阵、输出 | 05-matrix.md |
| 6 | v0.6 | 矩阵代理：行、列、子矩阵、切片、对角线 | 06-matrix-proxy.md |
| 7 | v0.7 | BLAS Level 1：规约函数 + blas_1 全部例程 | 07-blas1.md |
| 8 | v0.8 | BLAS Level 2（一般矩阵）：prod(M,v)、outer_prod、gmv、gr | 08-blas2-general.md |
| 9 | v0.9 | 结构化矩阵：三角、对称、厄米、带状矩阵与适配器 | 09-structured-matrix.md |
| 10 | v0.10 | 三角求解 + BLAS Level 2 其余例程 (tmv/tsv/smv/hmv/sr/hr…) | 10-triangular-solve-blas2.md |
| 11 | v0.11 | BLAS Level 3：prod(A,B)、分块打包 GEMM、blas_3 全部例程 | 11-blas3.md |
| 12 | v0.12 | 稀疏向量/矩阵：mapped、compressed(CSR/CSC)、coordinate(COO) | 12-sparse.md |
| 13 | v0.13 | LU（部分主元）、Cholesky、求逆、行列式 | 13-lu-cholesky.md |
| 14 | v1.0 | 输入输出、示例、性能测试、最终 README | 14-io-examples-bench.md |

## 6. 与 Boost.uBLAS 的主要差异

1. **矩阵遍历**用 visitor 代替 `iterator1/iterator2`（见 3.5）。
2. **packed 矩阵只支持方阵**（三角/对称/厄米）；Boost 允许矩形三角矩阵。
3. **不使用 Boost.MPL / enable_if 体操**，统一用 C++17 `if constexpr` 与 `std::conditional_t`。
4. **检查**：Boost 只在调试模式检查越界与尺寸；本项目默认始终检查，
   定义 `MUBLAS_NO_CHECKS` 可关闭（便于性能测试）。
5. 稀疏容器的非 const `operator()` 返回代理引用（与 Boost 的 `sparse_vector_element`
   思路相同，但复用了第 9 步的 `element_reference`）：读取不会插入零元，
   写入零且元素不存在时也不插入（见 12-sparse.md）。

## 7. 构建与测试

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
```

测试框架见 `tests/test_framework.hpp`：每个 `tests/test_*.cpp` 生成一个独立的可执行文件。

## 8. 约定

* 命名空间 `mublas`，内部实现放在 `mublas::detail`。
* 所有注释与文档使用中文；运行时错误信息使用英文（避免控制台编码问题）。
* 下标类型统一为 `std::size_t`（`mublas::size_type`）。
