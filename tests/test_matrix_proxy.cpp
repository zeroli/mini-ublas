// 第 6 步：矩阵代理（行、列、矩阵上的向量视图、子矩阵视图）
#include "test_framework.hpp"
#include "test_util.hpp"

#include <mublas/io.hpp>
#include <mublas/matrix_proxy.hpp>

using namespace mublas;
using mtest::mat_near;
using mtest::vec_near;

namespace {
matrix<double> make3x3() { return matrix<double>{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}; }
}  // namespace

TEST(row_and_column_read_write) {
    matrix<double> A = make3x3();
    auto r = row(A, 1);
    static_assert(std::is_same_v<decltype(r), matrix_row<matrix<double>>>);
    CHECK_EQ(r.size(), size_type(3));
    CHECK_EQ(r.index(), size_type(1));
    CHECK(vec_near(r, vector<double>{4, 5, 6}));
    r(0) = 40;
    CHECK_EQ(A(1, 0), 40.0);

    auto c = column(A, 2);
    CHECK(vec_near(c, vector<double>{3, 6, 9}));
    c = vector<double>{30, 60, 90};
    CHECK_EQ(A(2, 2), 90.0);
    c *= 0.5;
    CHECK_EQ(A(0, 2), 15.0);
}

TEST(row_column_in_expressions) {
    matrix<double> A = make3x3();
    vector<double> s = row(A, 0) + column(A, 0);  // (1,2,3) + (1,4,7)
    CHECK(vec_near(s, vector<double>{2, 6, 10}));
    // 一元/标量节点会使用 E::const_iterator，视图必须提供
    vector<double> t = 2.0 * row(A, 0) - (-column(A, 0));
    CHECK(vec_near(t, vector<double>{3, 8, 13}));
    row(A, 2) += row(A, 0);
    CHECK(vec_near(row(A, 2), vector<double>{8, 10, 12}));
    noalias(column(A, 1)) -= column(A, 0);
    CHECK(vec_near(column(A, 1), vector<double>{1, 1, 2}));
    double sum = 0;
    for (double x : row(A, 0)) sum += x;
    CHECK_EQ(sum, 1.0 + 1.0 + 3.0);
}

TEST(row_aliasing_assignment_is_safe) {
    matrix<double> A = make3x3();
    // 行视图写入自身所在矩阵的列：重叠元素 A(0,0) 必须用旧值
    row(A, 0) = column(A, 0);
    CHECK(vec_near(row(A, 0), vector<double>{1, 4, 7}));
    // 视图之间 = 是复制元素，不是重新绑定
    auto r0 = row(A, 0);
    auto r1 = row(A, 1);
    r0 = r1;
    CHECK(vec_near(row(A, 0), vector<double>{4, 5, 6}));
    CHECK_EQ(r0.index(), size_type(0));
}

TEST(swap_rows) {
    matrix<double> A = make3x3();
    row(A, 0).swap(row(A, 2));
    CHECK(mat_near(A, matrix<double>{{7, 8, 9}, {4, 5, 6}, {1, 2, 3}}));
    auto c0 = column(A, 0);
    c0.swap(column(A, 1));
    CHECK(mat_near(A, matrix<double>{{8, 7, 9}, {5, 4, 6}, {2, 1, 3}}));
}

TEST(const_matrix_gives_readonly_views) {
    const matrix<double> A = make3x3();
    auto r = row(A, 1);
    static_assert(std::is_same_v<decltype(r), matrix_row<const matrix<double>>>);
    static_assert(std::is_same_v<decltype(r(0)), const double&>);
    CHECK_EQ(r(2), 6.0);
    auto s = subrange(A, 0, 2, 1, 3);
    static_assert(std::is_same_v<decltype(s(0, 0)), const double&>);
    CHECK_EQ(s(1, 1), 6.0);
}

TEST(row_index_checked) {
    matrix<double> A = make3x3();
    CHECK_THROWS(row(A, 3), bad_index);
    CHECK_THROWS(column(A, 5), bad_index);
}

TEST(matrix_vector_range_diagonal) {
    matrix<double> A = make3x3();
    matrix_vector_range<matrix<double>> d(A, range(0, 3), range(0, 3));
    CHECK(vec_near(d, vector<double>{1, 5, 9}));
    d = vector<double>{0, 0, 0};
    CHECK_EQ(A(1, 1), 0.0);
    CHECK_EQ(A(0, 1), 2.0);
    // 次对角线
    matrix_vector_range<matrix<double>> sup(A, range(0, 2), range(1, 3));
    CHECK(vec_near(sup, vector<double>{2, 6}));
    CHECK_THROWS((matrix_vector_range<matrix<double>>(A, range(0, 2), range(0, 3))), bad_size);
}

TEST(matrix_vector_slice_anti_diagonal) {
    matrix<double> A = make3x3();
    matrix_vector_slice<matrix<double>> ad(A, slice(0, 1, 3), slice(2, -1, 3));
    CHECK(vec_near(ad, vector<double>{3, 5, 7}));
    ad *= 10;
    CHECK_EQ(A(2, 0), 70.0);
}

TEST(matrix_vector_indirect_view) {
    matrix<double> A = make3x3();
    indirect_array<> i1{2, 0};
    indirect_array<> i2{1, 2};
    matrix_vector_indirect<matrix<double>> v(A, i1, i2);
    CHECK(vec_near(v, vector<double>{8, 3}));
}

TEST(subrange_rw) {
    matrix<double> A = make3x3();
    auto S = subrange(A, 1, 3, 0, 2);
    static_assert(std::is_same_v<decltype(S), matrix_range<matrix<double>>>);
    CHECK_EQ(S.size1(), size_type(2));
    CHECK_EQ(S.size2(), size_type(2));
    CHECK(mat_near(S, matrix<double>{{4, 5}, {7, 8}}));
    S = matrix<double>{{0, 0}, {0, 1}};
    CHECK(mat_near(A, matrix<double>{{1, 2, 3}, {0, 0, 6}, {0, 1, 9}}));
    S *= 3;
    CHECK_EQ(A(2, 1), 3.0);
    CHECK_THROWS(subrange(A, 0, 4, 0, 1), bad_index);
}

TEST(subrange_in_expressions_and_noalias) {
    matrix<double> A = make3x3();
    matrix<double> B = subrange(A, 0, 2, 0, 2) + subrange(A, 1, 3, 1, 3);
    CHECK(mat_near(B, matrix<double>{{6, 8}, {12, 14}}));
    noalias(subrange(A, 0, 2, 0, 2)) += identity_matrix<double>(2);
    CHECK(mat_near(A, matrix<double>{{2, 2, 3}, {4, 6, 6}, {7, 8, 9}}));
    subrange(A, 0, 3, 0, 3) -= A;
    CHECK(mat_near(A, zero_matrix<double>(3, 3)));
}

TEST(subrange_aliasing_is_safe) {
    matrix<double> A = make3x3();
    // 左右重叠：把左上 2x2 写到右下 2x2
    subrange(A, 1, 3, 1, 3) = subrange(A, 0, 2, 0, 2);
    CHECK(mat_near(A, matrix<double>{{1, 2, 3}, {4, 1, 2}, {7, 4, 5}}));
    // 转置赋给自身视图
    matrix<double> C = make3x3();
    auto all = subrange(C, 0, 3, 0, 3);
    all = trans(C);
    CHECK(mat_near(C, matrix<double>{{1, 4, 7}, {2, 5, 8}, {3, 6, 9}}));
}

TEST(subslice_and_project) {
    matrix<double> A{{0, 1, 2, 3}, {4, 5, 6, 7}, {8, 9, 10, 11}, {12, 13, 14, 15}};
    auto S = subslice(A, 0, 2, 2, 3, -1, 2);  // 行 {0,2}，列 {3,2}
    static_assert(std::is_same_v<decltype(S), matrix_slice<matrix<double>>>);
    CHECK(mat_near(S, matrix<double>{{3, 2}, {11, 10}}));
    auto P = project(A, range(1, 3), range(2, 4));
    CHECK(mat_near(P, matrix<double>{{6, 7}, {10, 11}}));
    indirect_array<> rows{3, 0};
    indirect_array<> cols{0, 0, 1};
    auto I = project(A, rows, cols);
    CHECK(mat_near(I, matrix<double>{{12, 12, 13}, {0, 0, 1}}));
}

TEST(nested_proxies_are_flattened) {
    matrix<double> A{{0, 1, 2, 3}, {4, 5, 6, 7}, {8, 9, 10, 11}, {12, 13, 14, 15}};
    auto inner = subrange(subrange(A, 1, 4, 1, 4), 1, 3, 0, 2);
    // range∘range 复合为一层 range 视图
    static_assert(std::is_same_v<decltype(inner), matrix_range<matrix<double>>>);
    CHECK_EQ(inner.indices1().start(), size_type(2));
    CHECK(mat_near(inner, matrix<double>{{9, 10}, {13, 14}}));
    auto sl = project(subslice(A, 0, 1, 4, 0, 1, 4), slice(3, -1, 4), slice(0, 2, 2));
    static_assert(std::is_same_v<decltype(sl), matrix_slice<matrix<double>>>);
    CHECK(mat_near(sl, matrix<double>{{12, 14}, {8, 10}, {4, 6}, {0, 2}}));
}

TEST(views_of_views) {
    matrix<double> A = make3x3();
    // 子矩阵的行、行的子区间
    auto r = row(subrange(A, 1, 3, 1, 3), 1);
    CHECK(vec_near(r, vector<double>{8, 9}));
    r(0) = 80;
    CHECK_EQ(A(2, 1), 80.0);
    auto rr = subrange(row(A, 0), 1, 3);
    CHECK(vec_near(rr, vector<double>{2, 3}));
    rr(1) = 30;
    CHECK_EQ(A(0, 2), 30.0);
}

TEST(views_of_expressions_are_readonly) {
    matrix<double> A = make3x3();
    // 表达式（trans）的行：只读视图，按值持有表达式节点
    auto r = row(trans(A), 0);
    CHECK(vec_near(r, vector<double>{1, 4, 7}));
    auto S = subrange(A + A, 0, 1, 0, 3);
    CHECK(mat_near(S, matrix<double>{{2, 4, 6}}));
}

TEST(column_major_subrange) {
    matrix<double, column_major> A(3, 3);
    for (size_type i = 0; i < 3; ++i)
        for (size_type j = 0; j < 3; ++j) A(i, j) = double(3 * i + j + 1);
    auto S = subrange(A, 0, 2, 1, 3);
    static_assert(std::is_same_v<decltype(S)::layout_type, column_major>);
    S = matrix<double>{{0, 0}, {0, 0}};
    CHECK_EQ(A(1, 2), 0.0);
    CHECK_EQ(A(2, 2), 9.0);
}

TEST(matrix_view_swap) {
    matrix<double> A = make3x3();
    subrange(A, 0, 1, 0, 3).swap(subrange(A, 2, 3, 0, 3));
    CHECK(mat_near(A, matrix<double>{{7, 8, 9}, {4, 5, 6}, {1, 2, 3}}));
}
