# 第 14 步：输入输出、示例、性能测试（v1.0）

最后一步不再增加新的数学功能，而是补齐"可用性"：

| 内容 | 位置 |
| --- | --- |
| `operator>>`：解析 `operator<<` 的输出格式 | `include/mublas/io.hpp` |
| 示例程序 4 个 | `examples/` |
| 矩阵乘法与分解的性能测试 | `bench/bench_gemm.cpp` |
| 根据性能测试发现的一处优化：GEMM 打包缓冲区按实际规模分配 | `include/mublas/detail/gemm_kernel.hpp` |
| 单元测试 | `tests/test_io.cpp` |

## 1. 输入：operator>>

### 1.1 格式

与 Boost.uBLAS 一致，输入与输出使用同一种格式，因此 `is >> x` 可以读回 `os << x` 的结果：

```
向量  [3](1,2,3)
矩阵  [2,3]((1,2,3),(4,5,6))
空    [0]()          [2,0]((),())          [0,2]()
```

各记号之间可以有任意空白（`operator>>` 默认跳过空白）。元素用 `is >> x` 读取，
所以 `std::complex` 的 `(re,im)` 格式自然也能解析——这是把"元素格式"委托给元素类型
带来的好处，`io.hpp` 不需要知道复数的存在。

### 1.2 接口设计

```cpp
template <class C> std::istream& operator>>(std::istream&, vector_container<C>&);
template <class C> std::istream& operator>>(std::istream&, matrix_container<C>&);
```

* **只接受容器**：视图（`row(A, 0)`、`subrange(...)`）尺寸固定，表达式不可写，
  而读入的数据自带尺寸，所以目标必须能 `resize`。参数类型选 `vector_container<C>&`
  而不是某个具体类，于是 `vector`、`mapped_vector`、`compressed_vector`、`matrix`（任意布局）、
  `mapped_matrix`、`compressed_matrix` 都自动得到支持。
* **对稀疏容器**：逐元素执行 `v(i) = x`，借助第 12 步的代理引用语义，写 0 不会插入元素，
  所以读入后 `nnz()` 就是真正的非零元个数。
* Boost 对 `symmetric_matrix` 另有一个重载；这里 packed 矩阵的 `resize` 只有一个尺寸参数，
  不匹配通用模板，需要时可以先读进 `matrix` 再赋值。

### 1.3 失败时的语义

```
1) 全部元素先读入 std::vector<T> 缓冲区
2) 任意一步不符合格式 → 设置 failbit 并立即返回，目标对象不变
3) 全部成功 → resize 目标，逐个写入
```

这相当于流版本的"强异常安全保证"。如果边解析边写入，解析到一半失败时目标会处于
"尺寸已改、内容一半新一半旧"的状态，既不是旧值也不是新值，调用方很难处理。

代价是多一份 O(n) 的缓冲区——对于文本 I/O 来说，这与格式化本身的开销相比可以忽略。

## 2. 示例程序

`examples/` 下每个 `.cpp` 编译成独立的可执行文件 `example_<名字>`：

| 示例 | 演示内容 |
| --- | --- |
| `basics.cpp` | 表达式模板、`inner_prod` / `norm_2`、`trans`、`prod`、`noalias`、行/列/子矩阵视图、输入 |
| `blas_levels.cpp` | `blas_1::asum/nrm2/dot/axpy`、`blas_2::gmv/tsv/gr`、`blas_3::gmm/srk` |
| `linear_solve.cpp` | `lu_factorize` + `lu_substitute`、`determinant`、`inverse`、`cholesky_factorize` + `cholesky_solve` |
| `sparse.cpp` | 用 `coordinate_matrix` 装配泊松矩阵（含重复元素累加），转为 CSR，再用共轭梯度法求解 |

`sparse.cpp` 值得一看：共轭梯度法只需要矩阵-向量乘，`axpy_prod(a, p, ap)` 通过访问者只
遍历非零元，一维泊松矩阵 n=8 时 CG 在 4 步内收敛（右端项 b 关于中点对称，
只激发了 4 个对称的特征向量，Krylov 子空间维数至多为 4），
解为 `(4,7,9,10,10,9,7,4)`。

## 3. 性能测试

### 3.1 构建与运行

```powershell
cmake -S . -B build-rel -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-rel --target bench_gemm
.\build-rel\bench\bench_gemm.exe 1024
```

Debug 构建会打印警告：不开优化时表达式模板的层层内联函数全部保留为真实调用，
数据没有参考意义。

### 3.2 一次典型结果

以下是在一台共享 Windows 机器上、g++ -O3（未加 `-march=native`）得到的数据，
单位 GFLOPS（= 2n³ / 秒），受负载影响有 ±30% 的抖动，只看量级和趋势：

```
GEMM  C = A B
     n       prod  axpy_prod   opb_prod block_prod        gmm
    64       4.06       9.59       1.90       7.27      10.99
   128       1.99       7.83       2.31      13.32      14.57
   256       2.76      10.52       2.37       8.97       8.66
   512       1.07       5.70       1.48       9.17      10.41
  1024       0.48       7.28       1.86       8.58      10.98

Factorizations
     n LU unblocked   LU blocked     Cholesky
    64         2.11         2.09         5.22
   128         2.31         1.16         0.96
   256         2.40         1.90         1.06
   512         2.23         3.11         1.86
  1024         2.32         4.71         2.54
```

### 3.3 解读

**prod：随规模迅速下降。** `C = prod(A, B)` 逐元素计算内积，
行主序的 B 被按列访问，步长为 n。n=1024 时 B 的一列跨越 8MB，每读一个元素都是一次缓存缺失。
这就是 Boost 文档反复提醒"不要用 `prod` 做大矩阵乘法"的原因。

**axpy_prod：所有访问都连续。** `C(i,:) += A(i,k)·B(k,:)` 的最内层循环沿行扫描 B 和 C，
步长为 1，编译器可以向量化。但每次 `B(k,:)` 都从内存重新读，当 B 超出缓存时带宽成为瓶颈。

**opb_prod：外积形式对行主序 A 不友好。** 它按列访问 A（适合 A 列主序、B 行主序的组合），
这里 A 是行主序，所以比 axpy_prod 慢。同一个算法对不同布局的表现可以相差数倍。

**block_prod / gmm：随规模保持稳定。** 分块 + 打包保证 A 的 MC×KC 块留在 L2、
B 的 KC×NC 块留在 L3，微内核只读连续内存。它们与 axpy_prod 的差距在 n 变大时拉开。
与 OpenBLAS（单核通常 30–60 GFLOPS）的差距在于微内核：真正的 BLAS 用手写 SIMD/FMA
汇编，并精心安排寄存器复用；这里的 4×4 微内核是普通 C++ 循环。

**分块 LU：小规模吃亏，大规模获胜。** 分块算法的收益来自把 O(n³) 的尾部更新变成 GEMM，
但它也引入了固定开销：面板分解、`inplace_solve` 计算 U12、每次 GEMM 的打包。
n ≤ 256 时这些开销占比很大；n ≥ 512 后 GEMM 部分占主导，分块版本开始领先并持续拉大差距。
这正是 LAPACK 的 `ilaenv` 根据规模选择块大小、小矩阵直接走不分块路径的原因。
`cholesky_factorize` 在 n=64 时整个矩阵就是一个块（NB=64），走的是纯 Crout 循环，因此最快；
n 更大时多出 `herm` 的复制与三角求解，与 LU 的情况类似。

### 3.4 性能测试发现的问题：打包缓冲区

第一次运行时 `gmm` 在 n=64 只有 **1.65 GFLOPS**，比 `block_prod` 慢 5 倍。原因是
`gemm_blocked` 每次调用都分配两个固定大小的缓冲区：

```cpp
std::vector<T> ap(MC * KC), bp(KC * NC);   // 64×256 + 256×512 个 double ≈ 1.1MB，并全部清零
```

对 64×64 的乘法，真正需要的只有 64×64×2 个元素，却要分配并清零 1MB。分块 LU
每个面板都调用一次 GEMM，同样受害。修正方法是按实际规模裁剪：

```cpp
std::vector<T> ap(round_up(std::min(MC, m), MR) * std::min(KC, k));
std::vector<T> bp(std::min(KC, k) * round_up(std::min(NC, n), NR));
```

修正后 n=64 的 `gmm` 提升到约 **11 GFLOPS**。这说明性能测试的价值不只是"报个数"：
它常常能暴露在正确性测试里完全看不见的问题。

## 4. 单元测试（tests/test_io.cpp）

| 测试 | 验证内容 |
| --- | --- |
| `io_vector_roundtrip` | `vector<double>` 输出后读回，值与尺寸一致 |
| `io_vector_whitespace_and_empty` | 任意空白、连续读入多个对象、空向量 `[0]()` |
| `io_matrix_roundtrip_layouts` | 行主序输出、读入列主序矩阵 |
| `io_matrix_of_expression_output` | 任意表达式（`trans(a) * 2.0`）输出后读回容器 |
| `io_complex_roundtrip` | 复数元素 `(re,im)` 的往返 |
| `io_sparse_targets` | 读入 `compressed_matrix` / `mapped_vector`，0 不被存储 |
| `io_parse_error_keeps_target` | 格式错误时设置 failbit，目标保持原值 |

## 5. 回顾：整个项目的脉络

| 层次 | 步骤 | 核心思想 |
| --- | --- | --- |
| 基础 | 0–2 | 标量特征、函子、存储与索引集 |
| 表达式模板 | 3–6 | CRTP、闭包类型、惰性求值、`noalias`、代理 |
| BLAS 1/2 | 7–10 | 规约、矩阵-向量积、结构化矩阵、三角求解 |
| BLAS 3 | 11 | 分块 + 打包 + 微内核 |
| 稀疏 | 12 | 存储类别分派、访问者、代理引用 |
| 分解 | 13 | 把 O(n³) 计算变成 BLAS 3 |
| 可用性 | 14 | I/O、示例、性能测试 |

建议的阅读顺序就是步骤顺序，每一步可以用 `git checkout v0.N` 回到当时的代码状态，
配合 `docs/NN-*.md` 和 `tests/test_*.cpp` 一起读。
