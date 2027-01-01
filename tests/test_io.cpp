// 第 14 步：输入输出往返（operator<< / operator>>）
#include "test_framework.hpp"
#include "test_util.hpp"

#include <mublas/mublas.hpp>

#include <sstream>

using namespace mublas;
using mtest::mat_near;
using mtest::vec_near;
using cd = std::complex<double>;

template <class E>
std::string str(const E& e) {
    std::ostringstream os;
    os << e;
    return os.str();
}

TEST(io_vector_roundtrip) {
    vector<double> v{1.5, -2, 3};
    vector<double> w;
    std::istringstream is(str(v));
    is >> w;
    CHECK(bool(is));
    CHECK_EQ(w.size(), size_type(3));
    CHECK(vec_near(v, w));
}

TEST(io_vector_whitespace_and_empty) {
    vector<int> v;
    std::istringstream is(" [ 3 ] ( 1 , 2 ,3 )  [0]()");
    is >> v;
    CHECK(bool(is));
    CHECK_EQ(str(v), std::string("[3](1,2,3)"));
    is >> v;
    CHECK(bool(is));
    CHECK_EQ(v.size(), size_type(0));
}

TEST(io_matrix_roundtrip_layouts) {
    matrix<double> a{{1, 2, 3}, {4, 5, 6}};
    matrix<double, column_major> b;
    std::istringstream is(str(a));
    is >> b;
    CHECK(bool(is));
    CHECK_EQ(b.size1(), size_type(2));
    CHECK_EQ(b.size2(), size_type(3));
    CHECK(mat_near(a, b));
}

TEST(io_matrix_of_expression_output) {
    matrix<double> a{{1, 2}, {3, 4}};
    matrix<double> b;
    std::istringstream is(str(trans(a) * 2.0));  // 任意表达式都能输出，读回容器
    is >> b;
    CHECK(bool(is));
    CHECK(mat_near(b, matrix<double>{{2, 6}, {4, 8}}));
}

TEST(io_complex_roundtrip) {
    vector<cd> v{cd(1, 2), cd(-3, 0.5)};
    vector<cd> w;
    std::istringstream is(str(v));
    is >> w;
    CHECK(bool(is));
    CHECK(vec_near(v, w));
}

TEST(io_sparse_targets) {
    compressed_matrix<double> c;
    std::istringstream is("[3,3]((1,0,0),(0,0,2),(0,3,0))");
    is >> c;
    CHECK(bool(is));
    CHECK_EQ(c.nnz(), size_type(3));  // 0 不会被存储
    CHECK_EQ(double(c(1, 2)), 2.0);

    mapped_vector<double> s;
    std::istringstream is2("[4](0,5,0,7)");
    is2 >> s;
    CHECK(bool(is2));
    CHECK_EQ(s.nnz(), size_type(2));
    CHECK_EQ(double(s(3)), 7.0);
}

TEST(io_parse_error_keeps_target) {
    vector<double> v{9, 9};
    std::istringstream is("[3](1,2;3)");
    is >> v;
    CHECK(is.fail());
    CHECK(vec_near(v, vector<double>{9, 9}));  // 失败时目标不变

    matrix<double> m{{7}};
    std::istringstream is2("[2,2]((1,2),(3))");
    is2 >> m;
    CHECK(is2.fail());
    CHECK_EQ(m.size1(), size_type(1));
    CHECK_EQ(m(0, 0), 7.0);
}
