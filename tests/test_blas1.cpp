// 第 7 步：规约函数与 BLAS Level 1
#include "test_framework.hpp"
#include "test_util.hpp"

#include <mublas/blas.hpp>
#include <mublas/io.hpp>
#include <mublas/matrix_proxy.hpp>

#include <complex>

using namespace mublas;
using mtest::mat_near;
using mtest::vec_near;
using cd = std::complex<double>;

// ---- 规约 ------------------------------------------------------------------

TEST(real_reductions) {
    vector<double> v{3, -4, 1, -4};
    CHECK_EQ(sum(v), -4.0);
    CHECK_EQ(norm_1(v), 12.0);
    CHECK_NEAR(norm_2(v), std::sqrt(42.0), 1e-14);
    CHECK_EQ(norm_2_square(v), 42.0);
    CHECK_EQ(norm_inf(v), 4.0);
    CHECK_EQ(index_norm_inf(v), size_type(1));  // 并列取第一个
    // 规约作用于表达式
    CHECK_EQ(norm_1(v - v), 0.0);
    CHECK_EQ(sum(2.0 * v), -8.0);
}

TEST(empty_reductions) {
    vector<double> v;
    CHECK_EQ(sum(v), 0.0);
    CHECK_EQ(norm_2(v), 0.0);
    CHECK_EQ(norm_inf(v), 0.0);
    CHECK_EQ(index_norm_inf(v), size_type(0));
}

TEST(complex_reductions_use_modulus) {
    vector<cd> v{cd(3, -4), cd(0, 1)};
    CHECK_EQ(sum(v), cd(3, -3));
    CHECK_NEAR(norm_1(v), 6.0, 1e-14);
    CHECK_NEAR(norm_2(v), std::sqrt(26.0), 1e-14);
    CHECK_NEAR(norm_inf(v), 5.0, 1e-14);
}

TEST(norm_2_no_overflow_or_underflow) {
    vector<double> big{3e200, 4e200};
    CHECK_NEAR(norm_2(big) / 5e200, 1.0, 1e-14);
    vector<double> tiny{3e-200, 4e-200};
    CHECK_NEAR(norm_2(tiny) / 5e-200, 1.0, 1e-14);
    vector<cd> cbig{cd(3e200, 4e200)};
    CHECK_NEAR(norm_2(cbig) / 5e200, 1.0, 1e-14);
}

TEST(inner_prod_real_and_complex) {
    vector<double> a{1, 2, 3}, b{4, 5, 6};
    CHECK_EQ(inner_prod(a, b), 32.0);
    vector<cd> x{cd(1, 1), cd(0, 2)}, y{cd(1, -1), cd(3, 0)};
    // 不取共轭：(1+i)(1-i) + 2i*3 = 2 + 6i
    CHECK_EQ(inner_prod(x, y), cd(2, 6));
    // 混合类型提升为复数
    auto m = inner_prod(a, vector<cd>{cd(0, 1), cd(0, 1), cd(0, 1)});
    static_assert(std::is_same_v<decltype(m), cd>);
    CHECK_EQ(m, cd(0, 6));
    CHECK_THROWS(inner_prod(a, vector<double>(2)), bad_size);
}

TEST(inner_prod_with_structured_vectors) {
    vector<double> v{7, 8, 9};
    CHECK_EQ(inner_prod(unit_vector<double>(3, 1), v), 8.0);
    CHECK_EQ(inner_prod(v, unit_vector<double>(3, 2)), 9.0);
    CHECK_EQ(inner_prod(zero_vector<double>(3), v), 0.0);
    CHECK_EQ(norm_1(unit_vector<double>(5, 4)), 1.0);
}

TEST(prec_inner_prod_avoids_cancellation) {
    vector<float> x{1e8f, 1.0f, -1e8f}, y{1.0f, 1.0f, 1.0f};
    // float 累加：1e8 + 1 被舍入为 1e8，结果为 0
    CHECK_EQ(inner_prod(x, y), 0.0f);
    // long double 累加得到精确结果
    auto p = prec_inner_prod(x, y);
    static_assert(std::is_same_v<decltype(p), float>);
    CHECK_EQ(p, 1.0f);
}

TEST(matrix_norms) {
    matrix<double> A{{1, -2}, {3, 4}};
    CHECK_EQ(norm_1(A), 6.0);
    CHECK_EQ(norm_inf(A), 7.0);
    CHECK_NEAR(norm_frobenius(A), std::sqrt(30.0), 1e-14);
    CHECK_EQ(norm_1(trans(A)), 7.0);
    CHECK_NEAR(norm_frobenius(identity_matrix<double>(3)), std::sqrt(3.0), 1e-14);
    CHECK_EQ(norm_inf(zero_matrix<double>(2, 3)), 0.0);
    matrix<cd> C{{cd(3, 4), cd(0, 0)}};
    CHECK_NEAR(norm_inf(C), 5.0, 1e-14);
}

// ---- blas_1 ---------------------------------------------------------------

TEST(blas1_asum_amax_iamax) {
    vector<cd> v{cd(3, 0), cd(2, -2)};
    // asum / iamax 用 |Re|+|Im|；norm_1 / index_norm_inf 用模长
    CHECK_EQ(blas_1::asum(v), 7.0);
    CHECK_NEAR(norm_1(v), 3.0 + std::sqrt(8.0), 1e-14);
    CHECK_EQ(blas_1::iamax(v), size_type(1));
    CHECK_EQ(index_norm_inf(v), size_type(0));
    CHECK_EQ(blas_1::amax(vector<double>{1, -5, 2}), 5.0);
    CHECK_EQ(blas_1::iamax(vector<double>{1, -5, 5}), size_type(1));
    CHECK_NEAR(blas_1::nrm2(vector<double>{3, 4}), 5.0, 1e-15);
}

TEST(blas1_dot_family) {
    vector<cd> x{cd(1, 1), cd(0, 2)}, y{cd(1, -1), cd(3, 0)};
    CHECK_EQ(blas_1::dot(x, y), cd(2, 6));
    CHECK_EQ(blas_1::dotu(x, y), cd(2, 6));
    // conj(x)·y = (1-i)(1-i) + (-2i)*3 = -2i - 6i
    CHECK_EQ(blas_1::dotc(x, y), cd(0, -8));
    CHECK_EQ(blas_1::dotc(x, x), cd(6, 0));  // = ||x||²
    CHECK_EQ(blas_1::prec_dot(vector<float>{1e8f, 1, -1e8f}, vector<float>{1, 1, 1}), 1.0f);
}

TEST(blas1_copy_scal_axpy) {
    vector<double> x{1, 2, 3}, y(3);
    blas_1::copy(y, x);
    CHECK(vec_near(y, x));
    blas_1::scal(y, 2.0);
    CHECK(vec_near(y, vector<double>{2, 4, 6}));
    blas_1::axpy(y, -1.0, x);
    CHECK(vec_near(y, x));
    // 作用于矩阵的行（临时视图）
    matrix<double> A{{1, 2}, {3, 4}};
    blas_1::axpy(row(A, 1), -3.0, row(A, 0));
    CHECK(mat_near(A, matrix<double>{{1, 2}, {0, -2}}));
    blas_1::scal(column(A, 1), 0.5);
    CHECK(mat_near(A, matrix<double>{{1, 1}, {0, -1}}));
    CHECK_THROWS(blas_1::axpy(x, 1.0, vector<double>(2)), bad_size);
}

TEST(blas1_swap) {
    vector<double> x{1, 2}, y{3, 4};
    blas_1::swap(x, y);
    CHECK(vec_near(x, vector<double>{3, 4}));
    CHECK(vec_near(y, vector<double>{1, 2}));
    matrix<double> A{{1, 2}, {3, 4}};
    blas_1::swap(row(A, 0), row(A, 1));
    CHECK(mat_near(A, matrix<double>{{3, 4}, {1, 2}}));
    blas_1::swap(column(A, 0), x);  // 不同类型也可以交换
    CHECK(mat_near(A, matrix<double>{{3, 4}, {4, 2}}));
    CHECK(vec_near(x, vector<double>{3, 1}));
}

TEST(blas1_rot) {
    vector<double> x{1, 2}, y{3, 4};
    blas_1::rot(0.6, x, 0.8, y);
    CHECK(vec_near(x, vector<double>{3.0, 4.4}));
    CHECK(vec_near(y, vector<double>{1.0, 0.8}));
}

TEST(blas1_rotg) {
    auto check = [](double a0, double b0) {
        double a = a0, b = b0, c, s;
        blas_1::rotg(a, b, c, s);
        // [c s; -s c] [a0; b0] = [r; 0]
        CHECK_NEAR(c * a0 + s * b0, a, 1e-14);
        CHECK_NEAR(-s * a0 + c * b0, 0.0, 1e-14);
        CHECK_NEAR(c * c + s * s, 1.0, 1e-14);
    };
    check(3, 4);
    check(-3, 4);
    check(4, -3);
    check(0, 2);
    check(0, 0);

    double a = 3, b = 4, c, s;
    blas_1::rotg(a, b, c, s);
    CHECK_NEAR(a, 5.0, 1e-15);
    CHECK_NEAR(c, 0.6, 1e-15);
    CHECK_NEAR(s, 0.8, 1e-15);
    CHECK_NEAR(b, 1.0 / 0.6, 1e-14);  // |b| >= |a| 时 z = 1/c
}

TEST(blas1_rotm_flags) {
    vector<double> x{1, 2}, y{3, 4};
    const double ident[5] = {-2, 9, 9, 9, 9};
    blas_1::rotm(x, y, ident);
    CHECK(vec_near(x, vector<double>{1, 2}));
    const double full[5] = {-1, 1, 2, 3, 4};  // H = [1 3; 2 4]
    blas_1::rotm(x, y, full);
    CHECK(vec_near(x, vector<double>{10, 14}));
    CHECK(vec_near(y, vector<double>{14, 20}));
    vector<double> u{1}, w{2};
    const double f0[5] = {0, 0, 5, 7, 0};  // H = [1 7; 5 1]
    blas_1::rotm(u, w, f0);
    CHECK_EQ(u(0), 15.0);
    CHECK_EQ(w(0), 7.0);
    const double f1[5] = {1, 2, 0, 0, 3};  // H = [2 1; -1 3]
    blas_1::rotm(u, w, f1);
    CHECK_EQ(u(0), 37.0);
    CHECK_EQ(w(0), 6.0);
}

TEST(blas1_rotmg_zeroes_second_component) {
    auto check = [](double d1, double d2, double x1, double y1) {
        const double before = d1 * x1 * x1 + d2 * y1 * y1;
        double param[5] = {0, 0, 0, 0, 0};
        double nd1 = d1, nd2 = d2, nx1 = x1;
        blas_1::rotmg(nd1, nd2, nx1, y1, param);
        vector<double> x{x1}, y{y1};
        blas_1::rotm(x, y, param);
        CHECK_NEAR(y(0), 0.0, 1e-12 * std::abs(x(0)));
        CHECK_NEAR(x(0), nx1, 1e-12 * std::abs(nx1));
        // 加权平方和保持不变
        CHECK_NEAR(nd1 * nx1 * nx1, before, 1e-12 * before);
    };
    check(1, 1, 3, 4);      // |q1| <= |q2|：flag = 1
    check(1, 1, 4, 3);      // |q1| >  |q2|：flag = 0
    check(2, 3, 1, 1);
    check(1e-9, 1, 1, 1);   // 触发 d1 的重新缩放
    check(1, 1e9, 1, 1);    // 触发 d2 的重新缩放

    double d1 = 1, d2 = 1, x1 = 1, p[5];
    blas_1::rotmg(d1, d2, x1, 0.0, p);  // y1 = 0：无需变换
    CHECK_EQ(p[0], -2.0);
    d1 = -1;
    blas_1::rotmg(d1, d2, x1, 1.0, p);  // d1 < 0：非法输入，全部置零
    CHECK_EQ(p[0], -1.0);
    CHECK_EQ(d1, 0.0);
}
