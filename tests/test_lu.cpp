// 第 13 步：LU（部分主元）、Cholesky、行列式、求逆
#include "test_framework.hpp"
#include "test_util.hpp"

#include <mublas/mublas.hpp>

#include <complex>

using namespace mublas;
using mtest::mat_near;
using mtest::vec_near;
using cd = std::complex<double>;

namespace {

struct lcg {
    unsigned long long s = 2024;
    double next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return double((s >> 33) % 2000) / 1000.0 - 1.0;
    }
};

template <class T>
T random_value(lcg& g) {
    if constexpr (is_complex_v<T>) {
        const double re = g.next();
        return T(re, g.next());
    } else {
        return T(g.next());
    }
}

template <class M>
M random_matrix(size_type m, size_type n, lcg& g) {
    M a(m, n);
    for (size_type i = 0; i < m; ++i)
        for (size_type j = 0; j < n; ++j) a(i, j) = random_value<typename M::value_type>(g);
    return a;
}

// 从紧凑 LU 中拆出 L（m×k，单位下三角）与 U（k×n）
template <class M>
matrix<typename M::value_type> lower_part(const M& lu) {
    using T = typename M::value_type;
    const size_type m = lu.size1(), k = std::min(lu.size1(), lu.size2());
    matrix<T> l(m, k, T());
    for (size_type i = 0; i < m; ++i)
        for (size_type j = 0; j < k && j <= i; ++j) l(i, j) = i == j ? T(1) : T(lu(i, j));
    return l;
}
template <class M>
matrix<typename M::value_type> upper_part(const M& lu) {
    using T = typename M::value_type;
    const size_type n = lu.size2(), k = std::min(lu.size1(), lu.size2());
    matrix<T> u(k, n, T());
    for (size_type i = 0; i < k; ++i)
        for (size_type j = i; j < n; ++j) u(i, j) = lu(i, j);
    return u;
}

// 验证 P A = L U
template <size_type NB, class M>
void check_plu(const M& a, double eps) {
    M lu = a;
    permutation_matrix<> pm(std::min(a.size1(), a.size2()));
    CHECK_EQ(lu_factorize<NB>(lu, pm), size_type(0));
    M pa = a;
    swap_rows(pm, pa);
    CHECK(mat_near(matrix<typename M::value_type>(prod(lower_part(lu), upper_part(lu))), pa, eps));
}

template <class M>
M spd_matrix(size_type n, lcg& g) {
    using T = typename M::value_type;
    M b = random_matrix<M>(n, n, g);
    M a = prod(b, herm(b));
    for (size_type i = 0; i < n; ++i) a(i, i) += T(double(n));
    return a;
}

}  // namespace

// ---- permutation_matrix / swap_rows -----------------------------------------

TEST(permutation_matrix_and_swap_rows) {
    permutation_matrix<> pm(4);
    CHECK(vec_near(pm, vector<double>{0, 1, 2, 3}));
    pm(0) = 2;  // 第 0 步交换 0 和 2
    pm(1) = 3;  // 第 1 步交换 1 和 3
    vector<double> v{10, 11, 12, 13};
    swap_rows(pm, v);
    CHECK(vec_near(v, vector<double>{12, 13, 10, 11}));
    matrix<double> m{{0, 0}, {1, 1}, {2, 2}, {3, 3}};
    swap_rows(pm, m);
    CHECK(mat_near(m, matrix<double>{{2, 2}, {3, 3}, {0, 0}, {1, 1}}));
}

// ---- LU ---------------------------------------------------------------------

TEST(lu_no_pivot_known) {
    matrix<double> a{{4, 3}, {6, 3}};
    CHECK_EQ(lu_factorize(a), size_type(0));
    CHECK(mat_near(a, matrix<double>{{4, 3}, {1.5, -1.5}}));

    matrix<double> z{{0, 1}, {1, 0}};
    CHECK_EQ(lu_factorize(z), size_type(1));  // 首个主元为 0
}

TEST(lu_partial_pivot_known) {
    matrix<double> a{{0, 1}, {1, 0}};
    permutation_matrix<> pm(2);
    CHECK_EQ(lu_factorize(a, pm), size_type(0));
    CHECK_EQ(pm(0), size_type(1));
    CHECK(mat_near(a, matrix<double>{{1, 0}, {0, 1}}));

    matrix<double> b{{1, 2, 3}, {4, 5, 6}, {7, 8, 10}};
    permutation_matrix<> pb(3);
    lu_factorize(b, pb);
    CHECK_EQ(pb(0), size_type(2));  // |7| 最大
    // 所有 |L(i, j)| <= 1：部分主元的保证
    for (size_type i = 1; i < 3; ++i)
        for (size_type j = 0; j < i; ++j) CHECK(std::abs(b(i, j)) <= 1.0);
}

TEST(lu_blocked_random_shapes) {
    lcg g;
    check_plu<64>(random_matrix<matrix<double>>(50, 50, g), 1e-12);
    check_plu<8>(random_matrix<matrix<double>>(50, 50, g), 1e-12);      // 多个面板 + 余数
    check_plu<1>(random_matrix<matrix<double>>(17, 17, g), 1e-12);      // 逐列消元
    check_plu<8>(random_matrix<matrix<double>>(40, 23, g), 1e-12);      // 高矩阵
    check_plu<8>(random_matrix<matrix<double>>(23, 40, g), 1e-12);      // 宽矩阵
    check_plu<16>(random_matrix<matrix<double, column_major>>(70, 70, g), 1e-12);
    check_plu<8>(random_matrix<matrix<cd>>(30, 30, g), 1e-12);
    check_plu<64>(random_matrix<matrix<double>>(200, 200, g), 1e-10);
}

TEST(lu_blocked_matches_unblocked) {
    lcg g;
    matrix<double> a = random_matrix<matrix<double>>(45, 45, g);
    matrix<double> l1 = a, l2 = a;
    permutation_matrix<> p1(45), p2(45);
    lu_factorize<1>(l1, p1);
    lu_factorize<8>(l2, p2);
    for (size_type i = 0; i < 45; ++i) CHECK_EQ(p1(i), p2(i));  // 主元选择完全一致
    CHECK(mat_near(l1, l2, 1e-12));
}

TEST(lu_singular_detection) {
    matrix<double> a{{1, 2, 3}, {2, 4, 6}, {1, 0, 1}};
    permutation_matrix<> pm(3);
    CHECK(lu_factorize(a, pm) != size_type(0));
    CHECK_EQ(determinant(matrix<double>{{1, 2}, {2, 4}}), 0.0);
    CHECK_THROWS(inverse(matrix<double>{{1, 2}, {2, 4}}), singular);
    matrix<double> zero(3, 3, 0.0);
    permutation_matrix<> pz(3);
    CHECK_EQ(lu_factorize<2>(zero, pz), size_type(1));
}

TEST(lu_substitute_forms) {
    lcg g;
    const size_type n = 60;
    matrix<double> a = random_matrix<matrix<double>>(n, n, g);
    vector<double> x(n);
    for (size_type i = 0; i < n; ++i) x(i) = g.next();
    matrix<double> lu = a;
    permutation_matrix<> pm(n);
    lu_factorize<16>(lu, pm);

    // A x = b
    vector<double> b = prod(a, x);
    lu_substitute(lu, pm, b);
    CHECK(vec_near(b, x, 1e-10));

    // xᵀ A = bᵀ
    vector<double> bt = prod(x, a);
    lu_substitute(bt, lu, pm);
    CHECK(vec_near(bt, x, 1e-10));

    // A X = B（多右端项，走 blocked_trsm）
    matrix<double> xs = random_matrix<matrix<double>>(n, 5, g);
    matrix<double> bs = prod(a, xs);
    lu_substitute(lu, pm, bs);
    CHECK(mat_near(bs, xs, 1e-10));

    // 无主元版本 + 对角占优矩阵（不需要选主元）
    matrix<double> d = a;
    for (size_type i = 0; i < n; ++i) d(i, i) += double(n);
    vector<double> c = prod(d, x);
    CHECK_EQ(lu_factorize(d), size_type(0));
    lu_substitute(d, c);
    CHECK(vec_near(c, x, 1e-10));
}

TEST(lu_complex_solve) {
    lcg g;
    matrix<cd> a = random_matrix<matrix<cd>>(20, 20, g);
    vector<cd> x(20);
    for (size_type i = 0; i < 20; ++i) x(i) = random_value<cd>(g);
    vector<cd> b = prod(a, x);
    matrix<cd> lu = a;
    permutation_matrix<> pm(20);
    lu_factorize<4>(lu, pm);
    lu_substitute(lu, pm, b);
    CHECK(vec_near(b, x, 1e-10));
}

TEST(determinant_and_inverse) {
    matrix<double> a{{2, -1, 0}, {-1, 2, -1}, {0, -1, 2}};
    CHECK_NEAR(determinant(a), 4.0, 1e-13);
    matrix<double> p{{0, 1}, {1, 0}};
    CHECK_NEAR(determinant(p), -1.0, 1e-15);  // 一次行交换：符号取反
    matrix<double> ai = inverse(a);
    CHECK(mat_near(ai, matrix<double>{{0.75, 0.5, 0.25}, {0.5, 1.0, 0.5}, {0.25, 0.5, 0.75}}, 1e-13));

    lcg g;
    matrix<double> r = random_matrix<matrix<double>>(80, 80, g);
    matrix<double> ri = inverse(r);
    CHECK(mat_near(matrix<double>(prod(r, ri)), identity_matrix<double>(80), 1e-9));
    CHECK_THROWS(determinant(matrix<double>(2, 3)), bad_size);

    matrix<cd> c{{cd(1, 1), cd(2, 0)}, {cd(0, 1), cd(1, -1)}};
    // det = (1+i)(1-i) - 2i = 2 - 2i
    CHECK(std::abs(determinant(c) - cd(2, -2)) < 1e-14);
}

// ---- Cholesky ---------------------------------------------------------------

TEST(cholesky_known) {
    matrix<double> a{{4, 12, -16}, {12, 37, -43}, {-16, -43, 98}};
    CHECK_EQ(cholesky_factorize(a), size_type(0));
    CHECK(mat_near(a, matrix<double>{{2, 0, 0}, {6, 1, 0}, {-8, 5, 3}}));

    matrix<double> np{{1, 2}, {2, 1}};  // 特征值 3 与 -1：非正定
    CHECK_EQ(cholesky_factorize(np), size_type(2));
    matrix<double> neg{{-1}};
    CHECK_EQ(cholesky_factorize(neg), size_type(1));
    CHECK_THROWS(cholesky_factorize(matrix<double>(2, 3)), bad_size);
}

template <size_type NB, class M>
void check_cholesky(size_type n, lcg& g) {
    using T = typename M::value_type;
    M a = spd_matrix<M>(n, g);
    M l = a;
    // 上三角内容无关紧要：破坏它以确认只读下三角
    for (size_type i = 0; i < n; ++i)
        for (size_type j = i + 1; j < n; ++j) l(i, j) = T(999);
    CHECK_EQ(cholesky_factorize<NB>(l), size_type(0));
    for (size_type i = 0; i < n; ++i)
        for (size_type j = i + 1; j < n; ++j) CHECK(l(i, j) == T());
    CHECK(mat_near(matrix<T>(prod(l, herm(l))), a, 1e-10));

    vector<T> x(n);
    for (size_type i = 0; i < n; ++i) x(i) = random_value<T>(g);
    vector<T> b = prod(a, x);
    cholesky_solve(l, b);
    CHECK(vec_near(b, x, 1e-10));

    matrix<T> xs = random_matrix<matrix<T>>(n, 3, g);
    matrix<T> bs = prod(a, xs);
    cholesky_solve(l, bs);
    CHECK(mat_near(bs, xs, 1e-10));
}

TEST(cholesky_blocked_random) {
    lcg g;
    check_cholesky<64, matrix<double>>(40, g);
    check_cholesky<8, matrix<double>>(45, g);
    check_cholesky<1, matrix<double>>(12, g);
    check_cholesky<16, matrix<double, column_major>>(70, g);
    check_cholesky<8, matrix<cd>>(30, g);  // 复厄米正定
    check_cholesky<64, matrix<double>>(150, g);
}
