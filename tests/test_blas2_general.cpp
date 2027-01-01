// 第 8 步：矩阵-向量乘积、外积与 BLAS Level 2（一般矩阵）
#include "test_framework.hpp"
#include "test_util.hpp"

#include <mublas/blas.hpp>
#include <mublas/io.hpp>
#include <mublas/matrix_proxy.hpp>

#include <complex>
#include <limits>

using namespace mublas;
using mtest::mat_near;
using mtest::vec_near;
using cd = std::complex<double>;

// ---- prod(M, v) / prod(v, M) ----------------------------------------------

TEST(prod_matrix_vector) {
    matrix<double> A{{1, 2, 3}, {4, 5, 6}};
    vector<double> x{1, 0, -1};
    vector<double> y = prod(A, x);
    CHECK(vec_near(y, vector<double>{-2, -2}));
    // xᵀA：长度为 size2
    vector<double> z = prod(vector<double>{1, 1}, A);
    CHECK(vec_near(z, vector<double>{5, 7, 9}));
    // 转置由表达式表达
    CHECK(vec_near(prod(trans(A), vector<double>{1, 1}), z));
    CHECK_THROWS(prod(A, vector<double>(2)), bad_size);
    CHECK_THROWS(prod(vector<double>(3), A), bad_size);
}

TEST(prod_is_lazy_expression) {
    matrix<double> A{{1, 2}, {3, 4}};
    vector<double> x{1, 1};
    auto e = prod(A, x);
    static_assert(std::is_base_of_v<vector_expression<decltype(e)>, decltype(e)>);
    CHECK_EQ(e(1), 7.0);
    A(1, 1) = 10;  // 表达式持有 A 的引用，求值时看到新值
    CHECK_EQ(e(1), 13.0);
    // 与其它表达式组合
    vector<double> r = 2.0 * prod(A, x) - x;
    CHECK(vec_near(r, vector<double>{5, 25}));
    CHECK_EQ(inner_prod(x, prod(A, x)), 16.0);
}

TEST(prod_alias_safe_with_container_assign) {
    matrix<double> A{{0, 1}, {1, 0}};
    vector<double> x{1, 2};
    x = prod(A, x);  // 容器 operator= 先求值到临时量
    CHECK(vec_near(x, vector<double>{2, 1}));
}

TEST(prod_complex_and_mixed) {
    matrix<cd> A{{cd(0, 1), cd(1, 0)}};
    vector<double> x{2, 3};
    auto r = prod(A, x);
    static_assert(std::is_same_v<decltype(r)::value_type, cd>);
    CHECK_EQ(r(0), cd(3, 2));
    vector<cd> h = prod(herm(A), vector<cd>{cd(1, 0)});
    CHECK(vec_near(h, vector<cd>{cd(0, -1), cd(1, 0)}));
}

TEST(prod_structured_and_layouts) {
    vector<double> x{1, 2, 3};
    CHECK(vec_near(prod(identity_matrix<double>(3), x), x));
    CHECK(vec_near(prod(x, identity_matrix<double>(3)), x));
    CHECK(vec_near(prod(zero_matrix<double>(2, 3), x), zero_vector<double>(2)));
    matrix<double, column_major> C(2, 3);
    C(0, 0) = 1, C(0, 1) = 2, C(0, 2) = 3, C(1, 0) = 4, C(1, 1) = 5, C(1, 2) = 6;
    CHECK(vec_near(prod(C, x), vector<double>{14, 32}));
}

TEST(prod_with_views) {
    matrix<double> A{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}};
    // [[2,3],[5,6]] * (7,8)
    vector<double> r = prod(subrange(A, 0, 2, 1, 3), subrange(row(A, 2), 0, 2));
    CHECK(vec_near(r, vector<double>{38, 83}));
    // 写入视图：A 的第 0 列 = A * e_1（安全赋值，右侧读取 A）
    column(A, 0) = prod(A, unit_vector<double>(3, 1));
    CHECK(vec_near(column(A, 0), vector<double>{2, 5, 8}));
}

TEST(prec_prod_accumulates_in_long_double) {
    matrix<float> A{{1e8f, 1.0f, -1e8f}};
    vector<float> x{1, 1, 1};
    CHECK_EQ(prod(A, x)(0), 0.0f);
    CHECK_EQ(prec_prod(A, x)(0), 1.0f);
    CHECK_EQ(prec_prod(vector<float>{1e8f, 1.0f, -1e8f}, trans(matrix<float>{{1, 1, 1}}))(0), 1.0f);
}

// ---- outer_prod --------------------------------------------------------------

TEST(outer_prod_values) {
    vector<double> x{1, 2}, y{3, 4, 5};
    matrix<double> M = outer_prod(x, y);
    CHECK(mat_near(M, matrix<double>{{3, 4, 5}, {6, 8, 10}}));
    matrix<double> S = M + 2.0 * outer_prod(x, y);
    CHECK(mat_near(S, 3.0 * M));
    CHECK_NEAR(norm_frobenius(outer_prod(x, y)), norm_2(x) * norm_2(y), 1e-12);
    // 不取共轭
    vector<cd> c{cd(0, 1)};
    CHECK_EQ((outer_prod(c, c)(0, 0)), cd(-1, 0));
    CHECK_EQ((outer_prod(c, conj(c))(0, 0)), cd(1, 0));
}

TEST(outer_prod_of_structured_vectors_is_sparse) {
    vector<double> v{1, 2, 3};
    auto e = outer_prod(unit_vector<double>(3, 1), v);
    static_assert(std::is_same_v<decltype(e)::storage_category, sparse_tag>);
    int visited = 0;
    e.visit_col(2, [&](size_type i, double val) {
        ++visited;
        CHECK_EQ(i, size_type(1));
        CHECK_EQ(val, 3.0);
    });
    CHECK_EQ(visited, 1);  // 第 2 列只有 (1, 2) 一个结构非零元
    matrix<double> M = e;
    CHECK(mat_near(M, matrix<double>{{0, 0, 0}, {1, 2, 3}, {0, 0, 0}}));
    auto d = outer_prod(v, v);
    static_assert(std::is_same_v<decltype(d)::storage_category, dense_tag>);
}

// ---- blas_2 ------------------------------------------------------------------

TEST(blas2_layout_detection) {
    using RM = matrix<double>;
    using CM = matrix<double, column_major>;
    CM c(2, 2);
    RM r(2, 2);
    static_assert(is_row_major_v<detail::preferred_layout_t<RM>>);
    static_assert(!is_row_major_v<detail::preferred_layout_t<CM>>);
    static_assert(is_row_major_v<detail::preferred_layout_t<decltype(trans(c))>>);
    static_assert(!is_row_major_v<detail::preferred_layout_t<decltype(trans(r))>>);
    static_assert(!is_row_major_v<detail::preferred_layout_t<decltype(subrange(c, 0, 1, 0, 1))>>);
    (void)c, (void)r;
}

TEST(blas2_gmv_row_and_column_major) {
    matrix<double> A{{1, 2, 3}, {4, 5, 6}};
    matrix<double, column_major> C(2, 3);
    C = A;
    vector<double> x{1, 0, -1};
    for (int pass = 0; pass < 2; ++pass) {
        vector<double> y{10, 20};
        if (pass == 0)
            blas_2::gmv(y, 2.0, 3.0, A, x);  // y = 2y + 3Ax = (20,40) + (-6,-6)
        else
            blas_2::gmv(y, 2.0, 3.0, C, x);
        CHECK(vec_near(y, vector<double>{14, 34}));
    }
    // 转置：y = Aᵀ u
    vector<double> u{1, 1}, y(3);
    blas_2::gmv(y, 0.0, 1.0, trans(C), u);
    CHECK(vec_near(y, vector<double>{5, 7, 9}));
    CHECK_THROWS(blas_2::gmv(y, 0.0, 1.0, A, x), bad_size);
}

TEST(blas2_gmv_beta_zero_ignores_nan) {
    matrix<double> A{{1, 0}, {0, 1}};
    vector<double> y{std::numeric_limits<double>::quiet_NaN(), 1};
    blas_2::gmv(y, 0.0, 1.0, A, vector<double>{5, 6});
    CHECK(vec_near(y, vector<double>{5, 6}));
}

TEST(blas2_gmv_aliasing_and_views) {
    matrix<double> A{{0, 1}, {1, 0}};
    vector<double> x{1, 2};
    blas_2::gmv(x, 0.0, 1.0, A, x);  // y 与 x 是同一个向量
    CHECK(vec_near(x, vector<double>{2, 1}));
    matrix<double> B{{1, 2}, {3, 4}};
    blas_2::gmv(row(B, 0), 1.0, 1.0, identity_matrix<double>(2), row(B, 1));
    CHECK(vec_near(row(B, 0), vector<double>{4, 6}));
}

TEST(blas2_gr_and_grc) {
    matrix<double> A(2, 2, 0.0);
    blas_2::gr(A, 2.0, vector<double>{1, 2}, vector<double>{3, 4});
    CHECK(mat_near(A, matrix<double>{{6, 8}, {12, 16}}));
    matrix<cd> C(1, 1, cd(0, 0));
    vector<cd> x{cd(1, 1)}, y{cd(0, 1)};
    blas_2::gr(C, 1.0, x, y);  // (1+i)(i) = -1 + i
    CHECK_EQ(C(0, 0), cd(-1, 1));
    blas_2::grc(C, 1.0, x, y);  // + (1+i)(-i) = 1 - i
    CHECK_EQ(C(0, 0), cd(0, 0));
}

TEST(blas2_gr_with_aliased_views) {
    // x、y 是 A 自身的列和行：实现先复制它们，结果等于用旧值计算
    matrix<double> A{{1, 2}, {3, 4}};
    matrix<double> expect = A + outer_prod(vector<double>{1, 3}, vector<double>{1, 2});
    blas_2::gr(A, 1.0, column(A, 0), row(A, 0));
    CHECK(mat_near(A, expect));
    // 也可以作用于子矩阵视图
    matrix<double> B(3, 3, 0.0);
    blas_2::gr(subrange(B, 1, 3, 1, 3), 1.0, vector<double>{1, 1}, vector<double>{1, 1});
    CHECK_EQ(sum(prod(B, vector<double>{1, 1, 1})), 4.0);
    CHECK_EQ(B(0, 0), 0.0);
}
