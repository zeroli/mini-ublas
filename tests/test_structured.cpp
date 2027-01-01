// 第 9 步：结构化矩阵 —— 三角、对称、厄米、带状、对角及其适配器
#include "test_framework.hpp"
#include "test_util.hpp"

#include <mublas/mublas.hpp>

#include <complex>
#include <limits>

using namespace mublas;
using mtest::mat_near;
using mtest::vec_near;
using cd = std::complex<double>;

// ---- triangular_matrix ------------------------------------------------------

TEST(triangular_packed_size_and_access) {
    triangular_matrix<double, lower> L(4);
    CHECK_EQ(L.data().size(), size_type(10));  // 4*5/2
    L(2, 1) = 5.0;
    CHECK_EQ(double(L(2, 1)), 5.0);
    CHECK_EQ(double(L(1, 2)), 0.0);            // 上三角结构零
    L(1, 2) = 0.0;                             // 写入结构值：无操作
    CHECK_THROWS(L(1, 2) = 1.0, external_logic);

    triangular_matrix<double, unit_upper> U(3);
    CHECK_EQ(U.data().size(), size_type(6));   // 存储三角包含对角线（Boost 同样如此）
    CHECK_EQ(double(U(1, 1)), 1.0);
    CHECK_THROWS(U(1, 1) = 2.0, external_logic);
    CHECK_THROWS((triangular_matrix<double>(2, 3)), bad_size);
}

TEST(triangular_projection_assign) {
    matrix<double> A{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}};
    triangular_matrix<double, lower> L(A);
    CHECK(mat_near(L, matrix<double>{{1, 0, 0}, {4, 5, 0}, {7, 8, 9}}));
    triangular_matrix<double, strict_upper, column_major> SU(A);
    CHECK(mat_near(SU, matrix<double>{{0, 2, 3}, {0, 0, 6}, {0, 0, 0}}));
    triangular_matrix<double, unit_lower> UL = A;
    CHECK(mat_near(UL, matrix<double>{{1, 0, 0}, {4, 1, 0}, {7, 8, 1}}));

    // 结构化矩阵 -> 稠密矩阵
    matrix<double> D = L;
    CHECK(mat_near(D, matrix<double>{{1, 0, 0}, {4, 5, 0}, {7, 8, 9}}));
}

TEST(triangular_both_layouts_agree) {
    matrix<double> A{{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}, {13, 14, 15, 16}};
    triangular_matrix<double, upper, row_major> R(A);
    triangular_matrix<double, upper, column_major> C(A);
    CHECK(mat_near(R, C));
    // 行主序 upper 的存储顺序：第 0 行 4 个，第 1 行 3 个……
    CHECK_EQ(R.data()[4], 6.0);
    // 列主序 upper：第 0 列 1 个，第 1 列 2 个……
    CHECK_EQ(C.data()[1], 2.0);
    CHECK_EQ(C.data()[2], 6.0);
}

TEST(triangular_arith_and_scale) {
    matrix<double> A{{1, 2}, {3, 4}};
    triangular_matrix<double, lower> L(A);
    L *= 2.0;
    CHECK(mat_near(L, matrix<double>{{2, 0}, {6, 8}}));
    L += A;  // 结果只保留下三角
    CHECK(mat_near(L, matrix<double>{{3, 0}, {9, 12}}));
    noalias(L) -= L;
    CHECK(mat_near(L, matrix<double>(2, 2, 0.0)));

    triangular_matrix<double, unit_lower> UL(A);
    UL *= 1.0;  // 乘以 1 可以
    CHECK_THROWS(UL *= 2.0, external_logic);
    UL += A;    // 非自由元素被忽略：对角线仍是 1
    CHECK(mat_near(UL, matrix<double>{{1, 0}, {6, 1}}));
}

TEST(triangular_resize_clear) {
    triangular_matrix<double> L(matrix<double>{{1, 0}, {2, 3}});
    L.resize(3);
    CHECK(mat_near(L, matrix<double>{{1, 0, 0}, {2, 3, 0}, {0, 0, 0}}));
    L.clear();
    CHECK(mat_near(L, matrix<double>(3, 3, 0.0)));
}

TEST(triangular_visitor_skips_zeros) {
    // x 在 L 的结构零对应的位置上是 inf：若遍历全部元素，0*inf = NaN
    const double inf = std::numeric_limits<double>::infinity();
    triangular_matrix<double, lower> L(matrix<double>{{1, 0, 0}, {2, 3, 0}, {4, 5, 6}});
    vector<double> x{1, 1, inf};
    vector<double> y = prod(trans(L), vector<double>{1, 1, 1});
    CHECK(vec_near(y, vector<double>{7, 8, 6}));
    vector<double> z = prod(L, vector<double>{1, 1, 1});
    CHECK(vec_near(z, vector<double>{1, 5, 15}));
    vector<double> w = prod(L, x);
    CHECK_EQ(w(0), 1.0);
    CHECK_EQ(w(1), 5.0);
    CHECK(w(2) == inf);

    size_type count = 0;
    for (size_type i = 0; i < 3; ++i) L.visit_row(i, [&](size_type, double) { ++count; });
    CHECK_EQ(count, size_type(6));
}

TEST(triangular_row_view) {
    triangular_matrix<double, lower> L(3);
    row(L, 2) = vector<double>{1, 2, 3};
    CHECK(mat_near(L, matrix<double>{{0, 0, 0}, {0, 0, 0}, {1, 2, 3}}));
    CHECK_THROWS((row(L, 0) = vector<double>{1, 1, 0}), external_logic);
}

TEST(triangular_adaptor_writes_through) {
    matrix<double> A{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}};
    triangular_adaptor<matrix<double>, unit_lower> UL(A);
    CHECK(mat_near(UL, matrix<double>{{1, 0, 0}, {4, 1, 0}, {7, 8, 1}}));
    UL(2, 0) = 70.0;
    CHECK_EQ(A(2, 0), 70.0);
    CHECK_THROWS(UL(0, 0) = 5.0, external_logic);

    triangular_adaptor<matrix<double>, upper> U(A);
    U = matrix<double>(3, 3, 1.0);  // 只写上三角
    CHECK(mat_near(A, matrix<double>{{1, 1, 1}, {4, 1, 1}, {70, 8, 1}}));

    const matrix<double>& cA = A;
    triangular_adaptor<const matrix<double>, lower> CL(cA);
    CHECK_EQ(CL(0, 2), 0.0);
    CHECK_EQ(CL(2, 0), 70.0);
}

// ---- symmetric --------------------------------------------------------------

TEST(symmetric_matrix_mirror) {
    symmetric_matrix<double, lower> S(3);
    CHECK_EQ(S.data().size(), size_type(6));
    S(0, 2) = 5.0;  // 写上三角 -> 存入 (2, 0)
    CHECK_EQ(double(S(2, 0)), 5.0);
    CHECK(mat_near(S, trans(S)));

    matrix<double> A{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}};
    symmetric_matrix<double, upper, column_major> SU(A);  // 只读上三角
    CHECK(mat_near(SU, matrix<double>{{1, 2, 3}, {2, 5, 6}, {3, 6, 9}}));
    symmetric_matrix<double, lower> SL(A);
    CHECK(mat_near(SL, matrix<double>{{1, 4, 7}, {4, 5, 8}, {7, 8, 9}}));

    SL *= 2.0;
    CHECK_EQ(double(SL(0, 2)), 14.0);
    vector<double> y = prod(SL, vector<double>{1, 0, 0});
    CHECK(vec_near(y, vector<double>{2, 8, 14}));
}

TEST(symmetric_adaptor_view) {
    matrix<double> A{{1, 2}, {3, 4}};
    symmetric_adaptor<matrix<double>, upper> S(A);
    CHECK(mat_near(S, matrix<double>{{1, 2}, {2, 4}}));
    S(1, 0) = 9.0;  // 写入底层 A(0, 1)
    CHECK_EQ(A(0, 1), 9.0);
    CHECK_EQ(A(1, 0), 3.0);
}

// ---- hermitian --------------------------------------------------------------

TEST(hermitian_matrix_conj) {
    hermitian_matrix<cd, lower> H(2);
    H(1, 0) = cd(1, 2);
    CHECK(cd(H(0, 1)) == cd(1, -2));
    H(0, 1) = cd(3, 4);  // 存储为 conj
    CHECK(cd(H(1, 0)) == cd(3, -4));
    H(0, 0) = cd(5, 0);
    CHECK_THROWS(H(1, 1) = cd(1, 1), external_logic);
    CHECK(mat_near(H, herm(H)));

    H *= 2.0;
    CHECK(cd(H(0, 0)) == cd(10, 0));
    CHECK_THROWS(H *= cd(0, 1), external_logic);

    matrix<cd> A{{cd(1, 0), cd(9, 9)}, {cd(2, 3), cd(4, 0)}};
    hermitian_matrix<cd, lower, column_major> HL(A);
    CHECK(cd(HL(0, 1)) == cd(2, -3));
    matrix<cd> bad{{cd(1, 1), cd(0, 0)}, {cd(0, 0), cd(1, 0)}};
    CHECK_THROWS((hermitian_matrix<cd>(bad)), external_logic);
}

TEST(hermitian_adaptor_view) {
    matrix<cd> A{{cd(1, 7), cd(9, 9)}, {cd(2, 3), cd(4, 0)}};
    hermitian_adaptor<matrix<cd>, lower> H(A);
    CHECK(cd(H(0, 0)) == cd(1, 0));  // 对角取实部
    CHECK(cd(H(0, 1)) == cd(2, -3));
    CHECK(mat_near(H, herm(H)));
}

// ---- banded / diagonal -----------------------------------------------------

TEST(banded_storage_layouts) {
    matrix<double> A{{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}, {13, 14, 15, 16}};
    banded_matrix<double, row_major> R(A, 1, 1);  // 三对角
    banded_matrix<double, column_major> C(A, 1, 1);
    matrix<double> T{{1, 2, 0, 0}, {5, 6, 7, 0}, {0, 10, 11, 12}, {0, 0, 15, 16}};
    CHECK(mat_near(R, T));
    CHECK(mat_near(C, T));
    CHECK_EQ(R.data().size(), size_type(12));
    // row_major: data[i*3 + (1 + j - i)]
    CHECK_EQ(R.data()[1 * 3 + 0], 5.0);
    CHECK_EQ(R.data()[2 * 3 + 2], 12.0);
    // column_major: data[j*3 + (1 + i - j)]
    CHECK_EQ(C.data()[1 * 3 + 0], 2.0);
    CHECK_EQ(C.data()[2 * 3 + 2], 15.0);
    CHECK_THROWS(R(0, 3) = 1.0, external_logic);
    CHECK_EQ(R.lower(), size_type(1));
}

TEST(banded_rectangular_and_prod) {
    matrix<double> A{{1, 2, 3, 4, 5}, {6, 7, 8, 9, 10}, {11, 12, 13, 14, 15}};
    banded_matrix<double> B(A, 0, 2);
    matrix<double> E{{1, 2, 3, 0, 0}, {0, 7, 8, 9, 0}, {0, 0, 13, 14, 15}};
    CHECK(mat_near(B, E));
    vector<double> x{1, 1, 1, 1, 1};
    CHECK(vec_near(prod(B, x), prod(E, x)));
    CHECK(vec_near(prod(vector<double>{1, 1, 1}, B), prod(vector<double>{1, 1, 1}, E)));
    CHECK(mat_near(trans(B), trans(E)));

    B = matrix<double>(3, 5, 1.0);  // 保持带宽
    CHECK_EQ(double(B(0, 2)), 1.0);
    CHECK_EQ(double(B(0, 3)), 0.0);
}

TEST(diagonal_matrix_basic) {
    diagonal_matrix<double> D(3);
    for (size_type i = 0; i < 3; ++i) D(i, i) = double(i + 1);
    CHECK_EQ(D.data().size(), size_type(3));
    CHECK(mat_near(D, matrix<double>{{1, 0, 0}, {0, 2, 0}, {0, 0, 3}}));
    CHECK(vec_near(prod(D, vector<double>{1, 1, 1}), vector<double>{1, 2, 3}));
    CHECK_THROWS(D(0, 1) = 1.0, external_logic);
    diagonal_matrix<double> D2 = matrix<double>{{4, 9}, {9, 5}};
    CHECK(mat_near(D2, matrix<double>{{4, 0}, {0, 5}}));
}

TEST(banded_adaptor_view) {
    matrix<double> A(3, 3, 1.0);
    banded_adaptor<matrix<double>> B(A, 0, 0);
    CHECK(mat_near(B, matrix<double>{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}));
    B *= 3.0;  // 只缩放对角线
    CHECK(mat_near(A, matrix<double>{{3, 1, 1}, {1, 3, 1}, {1, 1, 3}}));
    size_type count = 0;
    B.visit_col(1, [&](size_type, double) { ++count; });
    CHECK_EQ(count, size_type(1));
}
