# 性能测试：请使用 Release 构建，否则数据没有参考意义
#   cmake -S . -B build-rel -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-rel --target bench_gemm
add_executable(bench_gemm bench_gemm.cpp)
target_link_libraries(bench_gemm PRIVATE mublas::mublas mublas_warnings)
