// 示例 3：稀疏矩阵
//
// 演示：用 coordinate_matrix（COO）装配一维泊松方程的三对角矩阵，
//       转换成 compressed_matrix（CSR），做稀疏矩阵-向量乘，然后用共轭梯度法求解。
#include <mublas/mublas.hpp>

#include <cmath>
#include <iostream>

using namespace mublas;

int main() {
    const size_type n = 8;

    // COO 适合装配：可以乱序追加，重复位置会在排序时累加
    coordinate_matrix<double> coo(n, n);
    for (size_type i = 0; i < n; ++i) {
        coo.append_element(i, i, 1.0);
        coo.append_element(i, i, 1.0);  // 重复追加：最终 (i,i) = 2
        if (i > 0) coo.append_element(i, i - 1, -1.0);
        if (i + 1 < n) coo.append_element(i, i + 1, -1.0);
    }

    // CSR 适合计算：按行连续存储
    compressed_matrix<double> a(n, n);
    a = coo;
    std::cout << "nnz(A) = " << a.nnz() << " of " << n * n << '\n';
    std::cout << "A = " << a << '\n';

    // 共轭梯度法：只需要矩阵-向量乘
    vector<double> b = scalar_vector<double>(n, 1.0);
    vector<double> x = zero_vector<double>(n);
    vector<double> r = b;
    vector<double> p = r;
    double rr = inner_prod(r, r);
    int it = 0;
    for (; it < 100 && std::sqrt(rr) > 1e-12; ++it) {
        vector<double> ap(n);
        axpy_prod(a, p, ap);  // 只访问非零元
        const double alpha = rr / inner_prod(p, ap);
        x += alpha * p;
        r -= alpha * ap;
        const double rr_new = inner_prod(r, r);
        p = r + (rr_new / rr) * p;
        rr = rr_new;
    }
    std::cout << "CG converged in " << it << " iterations\n";
    std::cout << "x = " << x << '\n';
    std::cout << "residual = " << norm_2(vector<double>(prod(a, x) - b)) << '\n';
    return 0;
}
