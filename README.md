# mini-ublas

一个用于**学习 Boost.uBLAS 架构**的精简 C++17 线性代数库（纯头文件、零依赖）。

* CRTP 表达式模板、闭包类型、存储类别分派、`noalias` 别名控制
* 稠密 / 结构化（三角、对称、厄米、带状）/ 稀疏 向量与矩阵
* BLAS Level 1 / 2 / 3 全部例程，以及分块打包的高性能 GEMM
* LU / Cholesky 分解、求逆、行列式

每一步实现都对应一个 git commit 与 tag，设计文档见 [docs/](docs/)，
从 [00-architecture.md](docs/00-architecture.md) 开始阅读。

## 构建

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
```
