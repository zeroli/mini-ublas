// 第 10 步：三角求解与 BLAS Level 2（三角、对称、Hermitian）
#include "test_framework.hpp"
#include "test_util.hpp"

#include <mublas/mublas.hpp>

#include <complex>

using namespace mublas;
using mtest::mat_near;
using mtest::vec_near;
using cd = std::complex<double>;

namespace {
// 下三角部分良态、上三角填满"垃圾"的矩阵：用来验证求解只读取指定的三角
template <class L>
matrix<double, L> garbage_matrix() {
    return matrix<double, L>{{2, 99, 99, 99}, {1, 3, 99, 99}, {-1, 2, 4, 99}, {3, 1, -2, 5}};
}
}  // namespace

// ---- inplace_solve / solve：向量右端 ---------------------------------------

template <class L>
void check_lower_solve() {
    auto A = garbage_matrix<L>();
    vector<double> x0{1, -2, 3, 0.5};
    triangular_adaptor<const matrix<double, L>, lower> TL(A);
    vector<double> b = prod(TL, x0);
    vector<double> x(b);
    inplace_solve(A, x, lower());
    CHECK(vec_near(x, x0));

    // unit_lower：对角线视为 1（不读取 A 的对角线）
    triangular_adaptor<const matrix<double, L>, unit_lower> UL(A);
    b = prod(UL, x0);
    CHECK(vec_near(solve(A, b, unit_lower()), x0));
}

TEST(solve_lower_row_and_column_major) {
    check_lower_solve<row_major>();
    check_lower_solve<column_major>();
}

TEST(solve_upper_via_transpose_layouts) {
    auto A = garbage_matrix<row_major>();
    matrix<double> U = trans(triangular_adaptor<matrix<double>, lower>(A));  // 上三角
    vector<double> x0{1, 2, 3, 4};
    vector<double> b = prod(U, x0);
    CHECK(vec_near(solve(U, b, upper()), x0));
    matrix<double, column_major> Uc(U);
    CHECK(vec_near(solve(Uc, b, upper()), x0));
    // trans(L) 的偏好布局与 L 相反，同样能正确求解
    CHECK(vec_near(solve(trans(triangular_adaptor<matrix<double>, lower>(A)), b, upper()), x0));
    vector<double> b2 = prod(triangular_adaptor<matrix<double>, unit_upper>(U), x0);
    CHECK(vec_near(solve(U, b2, unit_upper()), x0));
}

TEST(solve_left_vector) {
    // x A = b
    matrix<double> A{{2, 0, 0}, {1, 3, 0}, {4, 5, 6}};
    vector<double> x0{1, -1, 2};
    vector<double> b = prod(x0, A);
    vector<double> x(b);
    inplace_solve(x, A, lower());
    CHECK(vec_near(x, x0));
    CHECK(vec_near(solve(b, triangular_matrix<double, lower>(A), lower()), x0));
}

TEST(solve_singular_and_size) {
    matrix<double> A{{1, 0}, {1, 0}};
    vector<double> b{1, 1};
    CHECK_THROWS(inplace_solve(A, b, lower()), singular);
    // 单位三角不读对角线，不会报奇异
    vector<double> c{1, 1};
    inplace_solve(A, c, unit_lower());
    CHECK(vec_near(c, vector<double>{1, 0}));
    vector<double> bad(3);
    CHECK_THROWS(inplace_solve(A, bad, lower()), bad_size);
    matrix<double> R(2, 3);
    CHECK_THROWS(inplace_solve(R, b, lower()), bad_size);
}

TEST(solve_structured_containers) {
    triangular_matrix<double, upper, column_major> U(matrix<double>{{1, 2, 3}, {0, 4, 5}, {0, 0, 6}});
    vector<double> x0{3, 2, 1};
    CHECK(vec_near(solve(U, prod(U, x0), upper()), x0));

    // 下双对角带状矩阵：带状三角求解（?tbsv）
    banded_matrix<double> B(4, 4, 1, 0);
    for (size_type i = 0; i < 4; ++i) {
        B(i, i) = double(i + 1);
        if (i > 0) B(i, i - 1) = -1.0;
    }
    vector<double> y0{1, 2, 3, 4};
    CHECK(vec_near(solve(B, prod(B, y0), lower()), y0));
}

TEST(solve_complex) {
    matrix<cd> A{{cd(1, 1), cd(0, 0)}, {cd(2, -1), cd(0, 3)}};
    vector<cd> x0{cd(1, 2), cd(-1, 0.5)};
    vector<cd> b = prod(A, x0);
    vector<cd> x = solve(A, b, lower());
    CHECK(norm_inf(x - x0) < 1e-12);
}

// ---- 矩阵右端：A X = B -----------------------------------------------------

TEST(solve_matrix_rhs) {
    matrix<double> A{{2, 0, 0}, {1, 3, 0}, {4, 5, 6}};
    matrix<double, column_major> X0{{1, 2}, {3, 4}, {5, 6}};
    // 矩阵乘积要到第 11 步才有，这里逐列计算 B = A X0
    matrix<double, column_major> B(3, 2);
    for (size_type j = 0; j < 2; ++j) column(B, j) = prod(A, column(X0, j));

    CHECK(mat_near(solve(A, B, lower()), X0));
    matrix<double, column_major> X(B);
    inplace_solve(A, X, lower());
    CHECK(mat_near(X, X0));

    // 目标也可以是视图：只解大矩阵左上角的块
    matrix<double> big(4, 3, 7.0);
    subrange(big, 0, 3, 0, 2) = B;
    inplace_solve(A, subrange(big, 0, 3, 0, 2), lower());
    CHECK(mat_near(subrange(big, 0, 3, 0, 2), X0));
    CHECK_EQ(big(3, 2), 7.0);
}

// ---- blas_2：三角 -----------------------------------------------------------

TEST(blas2_tmv_tsv) {
    triangular_matrix<double, lower> L(matrix<double>{{1, 0, 0}, {2, 3, 0}, {4, 5, 6}});
    vector<double> x{1, 1, 1};
    blas_2::tmv(x, L);
    CHECK(vec_near(x, vector<double>{1, 5, 15}));
    blas_2::tsv(x, L, lower());
    CHECK(vec_near(x, vector<double>{1, 1, 1}));

    // 作用在矩阵的一列上（视图右值）
    matrix<double> M(3, 2, 1.0);
    blas_2::tmv(column(M, 1), L);
    CHECK(vec_near(column(M, 1), vector<double>{1, 5, 15}));
    blas_2::tsv(column(M, 1), L, lower());
    CHECK(vec_near(column(M, 1), vector<double>{1, 1, 1}));
}

// ---- blas_2：对称 / Hermitian ------------------------------------------------

TEST(blas2_smv_hmv) {
    matrix<double> D{{1, 2, 3}, {2, 4, 5}, {3, 5, 6}};
    symmetric_matrix<double, upper> S(D);
    vector<double> x{1, -1, 2}, y{1, 1, 1}, y2(y);
    blas_2::smv(y, 2.0, 0.5, S, x);
    blas_2::gmv(y2, 2.0, 0.5, D, x);
    CHECK(vec_near(y, y2));

    matrix<cd> HD{{cd(2, 0), cd(1, -1)}, {cd(1, 1), cd(3, 0)}};
    hermitian_matrix<cd, lower> H(HD);
    vector<cd> z{cd(1, 1), cd(0, 2)}, w(2), w2(2);
    blas_2::hmv(w, cd(0), cd(1), H, z);
    blas_2::gmv(w2, cd(0), cd(1), HD, z);
    CHECK(norm_inf(w - w2) < 1e-12);
}

TEST(blas2_sr_sr2) {
    vector<double> x{1, 2, 3}, y{-1, 0, 1};
    symmetric_matrix<double, lower> S(3);
    blas_2::sr(S, 2.0, x);
    CHECK(mat_near(S, 2.0 * outer_prod(x, x)));
    matrix<double> D(3, 3, 0.0);
    blas_2::sr2(D, 1.0, x, y);
    CHECK(mat_near(D, outer_prod(x, y) + outer_prod(y, x)));
    blas_2::sr2(S, 1.0, x, y);
    CHECK(mat_near(S, 2.0 * outer_prod(x, x) + D));

    // 别名：x 是 A 自己的一列
    matrix<double> A{{1, 2}, {3, 4}};
    matrix<double> expect = A + outer_prod(column(A, 0), column(A, 0));
    blas_2::sr(A, 1.0, column(A, 0));
    CHECK(mat_near(A, expect));
}

TEST(blas2_hr_hr2) {
    vector<cd> x{cd(1, 2), cd(3, -1), cd(0.1, 0.7)}, y{cd(-1, 0.3), cd(2, 2), cd(0, 1)};
    hermitian_matrix<cd, upper> H(3);
    blas_2::hr(H, 0.7, x);  // 对角线必须是实数，否则 set 会抛异常
    matrix<cd> E = 0.7 * outer_prod(x, conj(x));
    CHECK(mat_near(H, E));

    const cd alpha(0.3, -1.1);
    blas_2::hr2(H, alpha, x, y);
    E += alpha * outer_prod(x, conj(y)) + std::conj(alpha) * outer_prod(y, conj(x));
    CHECK(mat_near(H, E));
    for (size_type i = 0; i < 3; ++i) CHECK_EQ(cd(H(i, i)).imag(), 0.0);
}
