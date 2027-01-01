// 示例 4：BLAS 三个层级的例程
//
// Level 1：向量-向量（O(n)）   Level 2：矩阵-向量（O(n²)）   Level 3：矩阵-矩阵（O(n³)）
#include <mublas/mublas.hpp>

#include <iostream>

using namespace mublas;

int main() {
    vector<double> x{1, -2, 3};
    vector<double> y{1, 1, 1};

    // ---- Level 1 ----
    std::cout << "asum(x)        = " << blas_1::asum(x) << '\n';
    std::cout << "nrm2(x)        = " << blas_1::nrm2(x) << '\n';
    std::cout << "dot(x, y)      = " << blas_1::dot(x, y) << '\n';
    blas_1::axpy(y, 2.0, x);  // y += 2x
    std::cout << "y += 2x        : " << y << '\n';

    // ---- Level 2 ----
    matrix<double> a{{2, 0, 0}, {1, 3, 0}, {4, 5, 6}};
    vector<double> v{1, 1, 1};
    blas_2::gmv(v, 0.5, 1.0, a, x);  // v = 0.5 v + A x
    std::cout << "v = .5v + Ax   : " << v << '\n';
    vector<double> t{2, 4, 15};
    blas_2::tsv(t, a, lower());  // 解下三角方程组 L t = t
    std::cout << "solve L t = b  : " << t << '\n';
    blas_2::gr(a, 1.0, x, y);  // A += x yᵀ
    std::cout << "A += x y^T     : " << a << '\n';

    // ---- Level 3 ----
    matrix<double> b{{1, 2}, {3, 4}, {5, 6}};
    matrix<double> c(3, 2);
    blas_3::gmm(c, 0.0, 1.0, a, b);  // C = A B（分块打包内核）
    std::cout << "C = A B        : " << c << '\n';
    matrix<double> s(2, 2);
    blas_3::srk(s, 0.0, 1.0, trans(b));  // S = Bᵀ B
    std::cout << "S = B^T B      : " << s << '\n';
    return 0;
}
