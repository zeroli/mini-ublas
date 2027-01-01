// 第 5 步：稠密矩阵、布局、矩阵表达式、特殊矩阵、输出
#include "test_framework.hpp"
#include "test_util.hpp"

#include <mublas/io.hpp>
#include <mublas/matrix.hpp>
#include <mublas/vector.hpp>

#include <sstream>

using namespace mublas;
using mtest::mat_near;
using cd = std::complex<double>;

template <class E>
std::string str(const E& e) {
    std::ostringstream os;
    os << e;
    return os.str();
}

TEST(matrix_construction_and_layout) {
    matrix<double> r{{1, 2, 3}, {4, 5, 6}};
    matrix<double, column_major> c{{1, 2, 3}, {4, 5, 6}};
    CHECK_EQ(r.size1(), size_type(2));
    CHECK_EQ(r.size2(), size_type(3));
    CHECK(mat_near(r, c));  // 逻辑上相等
    // 物理存储顺序不同
    CHECK_EQ(r.data()[1], 2.0);
    CHECK_EQ(c.data()[1], 4.0);
    CHECK_THROWS(r(2, 0), bad_index);
    CHECK_THROWS(r(0, 3), bad_index);
    CHECK_THROWS((matrix<double>{{1, 2}, {3}}), bad_size);
    matrix<double> z(2, 2, 7.0);
    CHECK_EQ(z(1, 1), 7.0);
}

TEST(matrix_resize_preserve) {
    matrix<double, column_major> m{{1, 2}, {3, 4}};
    m.resize(3, 3);
    CHECK(mat_near(m, matrix<double>{{1, 2, 0}, {3, 4, 0}, {0, 0, 0}}));
    m.resize(1, 2);
    CHECK(mat_near(m, matrix<double>{{1, 2}}));
}

TEST(matrix_arithmetic) {
    matrix<double> a{{1, 2}, {3, 4}}, b{{10, 20}, {30, 40}};
    matrix<double> r = a + b * 2.0 - -a / 2;
    CHECK(mat_near(r, matrix<double>{{21.5, 43}, {64.5, 86}}));
    r = element_prod(a, b);
    CHECK(mat_near(r, matrix<double>{{10, 40}, {90, 160}}));
    r = element_div(b, a);
    CHECK(mat_near(r, matrix<double>{{10, 10}, {10, 10}}));
    r = 3 * a;
    r *= 2;
    r /= 6.0;
    CHECK(mat_near(r, a));
    r += b;
    r -= a;
    CHECK(mat_near(r, b));
    CHECK_THROWS(a + matrix<double>(2, 3), bad_size);
}

TEST(transpose_and_hermitian) {
    matrix<double> a{{1, 2, 3}, {4, 5, 6}};
    matrix<double> t = trans(a);
    CHECK_EQ(t.size1(), size_type(3));
    CHECK(mat_near(t, matrix<double>{{1, 4}, {2, 5}, {3, 6}}));
    CHECK(mat_near(trans(trans(a)), a));
    matrix<cd> z{{cd(1, 1), cd(2, -1)}};
    matrix<cd> h = herm(z);
    CHECK_EQ(h(1, 0), cd(2, 1));
    matrix<double> re = real(z), im = imag(z);
    CHECK_EQ(re(0, 1), 2.0);
    CHECK_EQ(im(0, 1), -1.0);
    matrix<cd> cz = conj(z);
    CHECK_EQ(cz(0, 0), cd(1, -1));
}

TEST(transpose_aliasing) {
    // 安全赋值：m = trans(m) 先求值到临时量
    matrix<double> m{{1, 2}, {3, 4}};
    m = trans(m);
    CHECK(mat_near(m, matrix<double>{{1, 3}, {2, 4}}));
    // noalias 原地转置是错误的：写 m(0,1) 后再读 m(1,0) 得到的是新值
    matrix<double> w{{1, 2}, {3, 4}};
    noalias(w) = trans(w);
    CHECK(mat_near(w, matrix<double>{{1, 3}, {3, 4}}));
}

TEST(mixed_layouts_and_types) {
    matrix<double> a{{1, 2}, {3, 4}};
    matrix<double, column_major> c = a + trans(a);
    CHECK(mat_near(c, matrix<double>{{2, 5}, {5, 8}}));
    matrix<int> i{{1, 1}, {1, 1}};
    auto e = i + a;
    static_assert(std::is_same_v<decltype(e)::value_type, double>);
    CHECK_EQ(e(1, 1), 5.0);
}

TEST(special_matrices) {
    identity_matrix<double> I(3);
    zero_matrix<double> Z(3, 3);
    scalar_matrix<double> S(3, 3, 2.0);
    CHECK_EQ(I(1, 1), 1.0);
    CHECK_EQ(I(1, 2), 0.0);
    matrix<double> m = S;
    noalias(m) += 5.0 * I;  // 稀疏源 + additive：只遍历对角线
    CHECK_EQ(m(1, 1), 7.0);
    CHECK_EQ(m(0, 1), 2.0);
    m = Z;
    CHECK(mat_near(m, zero_matrix<double>(3, 3)));
    m = I + I;  // 稀疏 + 稀疏 仍是稀疏：visit 时归并两侧的非零元
    CHECK(mat_near(m, matrix<double>{{2, 0, 0}, {0, 2, 0}, {0, 0, 2}}));
    identity_matrix<double> R(2, 3);  // 矩形单位阵
    CHECK_EQ(R(1, 1), 1.0);
}

TEST(visitor_follows_structure) {
    identity_matrix<double> I(4);
    auto e = trans(2.0 * I + I);
    static_assert(std::is_same_v<decltype(e)::storage_category, sparse_tag>);
    int calls = 0;
    e.visit_row(2, [&](size_type j, double v) {
        ++calls;
        CHECK_EQ(j, size_type(2));
        CHECK_EQ(v, 3.0);
    });
    CHECK_EQ(calls, 1);  // 只访问了对角元
    matrix<double> d(4, 4);
    calls = 0;
    d.visit_row(0, [&](size_type, double) { ++calls; });
    CHECK_EQ(calls, 4);  // 稠密：默认实现访问整行
}

TEST(bounded_matrix_basic) {
    bounded_matrix<double, 2, 3> b;
    CHECK_EQ(b.size1(), size_type(2));
    CHECK_EQ(b.size2(), size_type(3));
    b = scalar_matrix<double>(2, 3, 1.0) * 4.0;
    CHECK_EQ(b(1, 2), 4.0);
    CHECK_THROWS(b.resize(3, 3), bad_size);
}

TEST(output_format) {
    vector<double> v{1, 2, 3};
    CHECK_EQ(str(v), std::string("[3](1,2,3)"));
    matrix<int> m{{1, 2}, {3, 4}};
    CHECK_EQ(str(m), std::string("[2,2]((1,2),(3,4))"));
    CHECK_EQ(str(trans(m)), std::string("[2,2]((1,3),(2,4))"));
    CHECK_EQ(str(v * 2.0), std::string("[3](2,4,6)"));
}
