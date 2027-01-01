# mini-ublas

一个用于**学习 Boost.uBLAS 架构**的精简 C++17 线性代数库：纯头文件、零依赖，
接口与 Boost.uBLAS 基本一致，代码注释与文档全部为中文。

```cpp
#include <mublas/mublas.hpp>
using namespace mublas;

matrix<double> A{{2, 1, 1}, {4, -6, 0}, {-2, 7, 2}};
vector<double> b{5, -2, 9}, x = b;

matrix<double> lu = A;
permutation_matrix<> pm(3);
lu_factorize(lu, pm);
lu_substitute(lu, pm, x);                 // x = A⁻¹ b = (1, 1, 2)

vector<double> r = prod(A, x) - b;        // 表达式模板：无中间临时量
std::cout << r << ' ' << norm_2(r) << '\n';
```

## 功能

| 类别 | 内容 |
| --- | --- |
| 表达式模板 | CRTP 基类、闭包类型、惰性求值、`noalias`、别名安全的赋值、存储类别分派 |
| 稠密容器 | `vector` / `bounded_vector` / `matrix`（行主序、列主序）/ `bounded_matrix` |
| 特殊容器 | `zero_*`、`unit_vector`、`scalar_*`、`identity_matrix` |
| 代理（视图） | `row` / `column` / `subrange` / `subslice` / `project`（range、slice、indirect）、`matrix_vector_range` / `matrix_vector_slice`（如对角线） |
| 结构化矩阵 | 三角、对称、厄米（packed 存储）、带状、对角矩阵及对应的 adaptor |
| 稀疏 | `mapped_vector` / `compressed_vector`、`mapped_matrix` / `compressed_matrix`（CSR/CSC）/ `coordinate_matrix`（COO） |
| BLAS Level 1 | `blas_1::asum / amax / nrm2 / dot / dotc / scal / axpy / copy / swap / rot / rotg / rotm / rotmg` 等 |
| BLAS Level 2 | `blas_2::gmv / tmv / tsv / smv / hmv / gr / sr / hr / sr2 / hr2` |
| BLAS Level 3 | `blas_3::gmm / smm / hmm / srk / hrk / sr2k / hr2k / tmm / tsm`，GotoBLAS 式分块 + 打包 GEMM |
| 乘积 | `prod`、`prec_prod`、`axpy_prod`、`opb_prod`、`block_prod` |
| 分解 | 分块 LU（部分主元）、分块 Cholesky、`determinant`、`inverse` |
| 输入输出 | `operator<<` / `operator>>`，格式 `[3](1,2,3)`、`[2,2]((1,2),(3,4))` |

## 构建

需要 CMake ≥ 3.16 和支持 C++17 的编译器（g++ / clang++ / MSVC）。

```powershell
# 单元测试与示例（Debug）
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
.\build\examples\example_linear_solve.exe

# 性能测试（务必 Release）
cmake -S . -B build-rel -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-rel --target bench_gemm
.\build-rel\bench\bench_gemm.exe 1024
```

CMake 选项：`MUBLAS_BUILD_TESTS`、`MUBLAS_BUILD_EXAMPLES`、`MUBLAS_BUILD_BENCH`（默认均为 ON）。
定义宏 `MUBLAS_NO_CHECKS` 可关闭所有尺寸/下标检查。

作为依赖使用时只需把 `include/` 加入头文件搜索路径，或在 CMake 中
`add_subdirectory(mini-ublas)` 后链接 `mublas::mublas`。

## 目录结构

```
include/mublas/   库本体（纯头文件），mublas.hpp 为总头文件
tests/            单元测试，每个 test_*.cpp 是一个独立的 ctest 用例
examples/         示例程序
bench/            性能测试
docs/             每一步的设计文档
```

## 学习路线

项目按 15 个步骤逐步搭建，每一步对应一个 git commit 与 tag，可以用
`git checkout v0.N` 回到当时的状态，配合文档与测试一起阅读。
建议先读 [00-architecture.md](docs/00-architecture.md) 了解整体设计。

| 步骤 | Tag | 内容 | 文档 | 测试 |
| --- | --- | --- | --- | --- |
| 0 | v0.0 | 架构设计、CMake、测试框架 | [00](docs/00-architecture.md) | test_framework_selftest |
| 1 | v0.1 | 配置、类型特征、类型提升、标量函子、标签 | [01](docs/01-traits-functional.md) | test_traits_functional |
| 2 | v0.2 | 存储数组、range / slice / indirect_array | [02](docs/02-storage.md) | test_storage |
| 3 | v0.3 | 向量表达式模板核心、赋值分派、noalias | [03](docs/03-vector-expression.md) | test_vector |
| 4 | v0.4 | 向量代理与特殊向量 | [04](docs/04-vector-proxy.md) | test_vector_proxy |
| 5 | v0.5 | 稠密矩阵、布局、矩阵表达式、输出 | [05](docs/05-matrix.md) | test_matrix |
| 6 | v0.6 | 矩阵代理：行、列、子矩阵、切片、对角线 | [06](docs/06-matrix-proxy.md) | test_matrix_proxy |
| 7 | v0.7 | BLAS Level 1 | [07](docs/07-blas1.md) | test_blas1 |
| 8 | v0.8 | BLAS Level 2（一般矩阵） | [08](docs/08-blas2-general.md) | test_blas2_general |
| 9 | v0.9 | 三角 / 对称 / 厄米 / 带状矩阵 | [09](docs/09-structured-matrix.md) | test_structured |
| 10 | v0.10 | 三角求解与 BLAS Level 2 其余例程 | [10](docs/10-triangular-solve-blas2.md) | test_triangular_solve |
| 11 | v0.11 | BLAS Level 3、分块打包 GEMM | [11](docs/11-blas3.md) | test_blas3 |
| 12 | v0.12 | 稀疏向量与矩阵 | [12](docs/12-sparse.md) | test_sparse |
| 13 | v0.13 | LU、Cholesky、行列式、求逆 | [13](docs/13-lu-cholesky.md) | test_lu |
| 14 | v1.0 | 输入、示例、性能测试 | [14](docs/14-io-examples-bench.md) | test_io |

## 与 Boost.uBLAS 的主要差异

* 矩阵遍历使用访问者（`visit_row` / `visit_col`）代替 `iterator1` / `iterator2`；
* packed 结构化矩阵只支持方阵；
* 用 C++17 `if constexpr` / `std::conditional_t` 代替 Boost.MPL；
* 稀疏容器的 `operator()` 总是返回代理引用，读取不会插入元素。

详见 [00-architecture.md 第 6 节](docs/00-architecture.md)。