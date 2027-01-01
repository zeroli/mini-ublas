// 性能测试：比较几种矩阵乘法实现，以及分块 LU / Cholesky
//
//   prod        惰性表达式，逐元素做内积（A 按行、B 按列访问，B 的访问跨步大）
//   axpy_prod   行 axpy 形式：C(i,:) += A(i,k) * B(k,:)，全部连续访问
//   opb_prod    外积形式：C += A(:,k) B(k,:)
//   block_prod  分块 + 打包 + 4x4 微内核
//   blas_3::gmm 同 block_prod，外加 beta/alpha 缩放
//
// 用法：bench_gemm [最大规模，默认 512]
// 输出 GFLOPS = 2n³ / 时间。
#include <mublas/mublas.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>

using namespace mublas;
using clk = std::chrono::steady_clock;

namespace {

void fill(matrix<double>& m, unsigned seed) {
    unsigned s = seed;
    for (size_type i = 0; i < m.size1(); ++i)
        for (size_type j = 0; j < m.size2(); ++j) {
            s = s * 1664525u + 1013904223u;
            m(i, j) = double(s >> 8) / double(1u << 24) - 0.5;
        }
}

// 至少运行 0.2 秒，返回单次平均秒数
double time_it(const std::function<void()>& f) {
    int reps = 0;
    const auto t0 = clk::now();
    double sec = 0;
    do {
        f();
        ++reps;
        sec = std::chrono::duration<double>(clk::now() - t0).count();
    } while (sec < 0.2);
    return sec / reps;
}

double gflops(double flops, double sec) { return flops / sec * 1e-9; }

}  // namespace

int main(int argc, char** argv) {
#ifndef NDEBUG
    std::printf("warning: this is a Debug build, numbers are not meaningful\n");
#endif
    const size_type max_n = argc > 1 ? size_type(std::atol(argv[1])) : 512;

    std::printf("GEMM  C = A B  (GFLOPS)\n");
    std::printf("%6s %10s %10s %10s %10s %10s\n", "n", "prod", "axpy_prod", "opb_prod", "block_prod", "gmm");
    for (size_type n = 64; n <= max_n; n *= 2) {
        matrix<double> a(n, n), b(n, n), c(n, n);
        fill(a, 1);
        fill(b, 2);
        const double fl = 2.0 * double(n) * double(n) * double(n);
        const double t_prod = time_it([&] { noalias(c) = prod(a, b); });
        const double t_axpy = time_it([&] { axpy_prod(a, b, c); });
        const double t_opb = time_it([&] { opb_prod(a, b, c); });
        const double t_block = time_it([&] { c = block_prod<matrix<double>>(a, b); });
        const double t_gmm = time_it([&] { blas_3::gmm(c, 0.0, 1.0, a, b); });
        std::printf("%6zu %10.2f %10.2f %10.2f %10.2f %10.2f\n", size_t(n), gflops(fl, t_prod), gflops(fl, t_axpy),
                    gflops(fl, t_opb), gflops(fl, t_block), gflops(fl, t_gmm));
    }

    std::printf("\nFactorizations (GFLOPS)\n");
    std::printf("%6s %12s %12s %12s\n", "n", "LU unblocked", "LU blocked", "Cholesky");
    for (size_type n = 64; n <= max_n; n *= 2) {
        matrix<double> a(n, n);
        fill(a, 3);
        // 对称正定：S = A Aᵀ + n I
        matrix<double> s(n, n);
        blas_3::srk(s, 0.0, 1.0, a);
        s += double(n) * identity_matrix<double>(n);

        const double fl_lu = 2.0 / 3.0 * double(n) * double(n) * double(n);
        const double fl_ch = 1.0 / 3.0 * double(n) * double(n) * double(n);
        matrix<double> w(n, n);
        permutation_matrix<> pm(n);
        // NB >= n 时退化为不分块的右视算法，便于对照
        const double t_lu1 = time_it([&] {
            w = a;
            pm = permutation_matrix<>(n);
            lu_factorize<1 << 20>(w, pm);
        });
        const double t_lu = time_it([&] {
            w = a;
            pm = permutation_matrix<>(n);
            lu_factorize(w, pm);
        });
        const double t_ch = time_it([&] {
            w = s;
            cholesky_factorize(w);
        });
        std::printf("%6zu %12.2f %12.2f %12.2f\n", size_t(n), gflops(fl_lu, t_lu1), gflops(fl_lu, t_lu),
                    gflops(fl_ch, t_ch));
    }
    return 0;
}
