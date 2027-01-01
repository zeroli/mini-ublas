// 示例 2：求解线性方程组
//
// 演示：LU 分解（部分主元）求解 Ax = b、行列式、求逆；Cholesky 求解对称正定系统。
#include <mublas/mublas.hpp>

#include <iostream>

using namespace mublas;

int main() {
    const matrix<double> a{{2, 1, 1}, {4, -6, 0}, {-2, 7, 2}};
    const vector<double> b{5, -2, 9};

    // LU：分解是原地进行的，所以先复制一份
    matrix<double> lu = a;
    permutation_matrix<> pm(lu.size1());
    if (lu_factorize(lu, pm) != 0) {
        std::cout << "matrix is singular\n";
        return 1;
    }
    vector<double> x = b;
    lu_substitute(lu, pm, x);
    std::cout << "LU  solve  x = " << x << '\n';
    std::cout << "residual     = " << norm_2(vector<double>(prod(a, x) - b)) << '\n';
    std::cout << "det(A)       = " << determinant(a) << '\n';
    std::cout << "inv(A)       = " << inverse(a) << '\n';

    // Cholesky：S = Aᵀ A + I 是对称正定矩阵
    matrix<double> s = prod(trans(a), a);
    s += identity_matrix<double>(3);
    matrix<double> l = s;
    if (cholesky_factorize(l) != 0) {
        std::cout << "matrix is not positive definite\n";
        return 1;
    }
    vector<double> y = b;
    cholesky_solve(l, y);
    std::cout << "Cholesky L   = " << l << '\n';
    std::cout << "Chol solve y = " << y << '\n';
    std::cout << "residual     = " << norm_2(vector<double>(prod(s, y) - b)) << '\n';
    return 0;
}
