// 第 3 步：向量容器与表达式模板核心
#include "test_framework.hpp"
#include "test_util.hpp"

#include <mublas/vector.hpp>

using namespace mublas;
using mtest::vec_near;
using cd = std::complex<double>;

TEST(vector_construction_and_access) {
    vector<double> a(3);  // 长度 3，全零
    CHECK_EQ(a.size(), size_type(3));
    CHECK_EQ(a(2), 0.0);
    vector<double> b{3};  // 一个元素 3
    CHECK_EQ(b.size(), size_type(1));
    CHECK_EQ(b[0], 3.0);
    vector<double> c(2, 1.5);
    c(1) = 4;
    CHECK_EQ(c(1), 4.0);
    CHECK_THROWS(c(2), bad_index);
    c.resize(4);
    CHECK_EQ(c(1), 4.0);
    c.clear();
    CHECK_EQ(c(1), 0.0);
    CHECK_EQ(c.size(), size_type(4));
}

TEST(expression_type_is_lazy) {
    vector<double> a{1, 2, 3}, b{10, 20, 30};
    auto e = a + b;
    // e 只是一个轻量节点，持有 a、b 的引用
    static_assert(std::is_same_v<decltype(e), vector_binary<vector<double>, vector<double>,
                                                            scalar_plus<double, double>>>);
    static_assert(sizeof(e) == 2 * sizeof(void*));
    a(0) = 100;  // 修改 a 后再读取 e，体现"惰性求值"
    CHECK_EQ(e(0), 110.0);
    CHECK_EQ(e.size(), size_type(3));
}

TEST(nested_expression_nodes_are_copied) {
    vector<double> a{1, 2}, b{3, 4};
    // (a + b) 是临时节点，按值保存在外层节点中，所以 e 在本语句之后仍然有效
    auto e = (a + b) * 2.0 - a / 2.0;
    vector<double> r = e;
    CHECK(vec_near(r, vector<double>{7.5, 11.0}));
}

TEST(arithmetic_operators) {
    vector<double> a{1, 2, 3}, b{4, 5, 6};
    vector<double> r = -a + 2 * b - a * 3.0 + b / 2;
    CHECK(vec_near(r, vector<double>{6, 4.5, 3}));  // -4a + 2.5b
    r = element_prod(a, b);
    CHECK(vec_near(r, vector<double>{4, 10, 18}));
    r = element_div(b, a);
    CHECK(vec_near(r, vector<double>{4, 2.5, 2}));
    r = trans(a);
    CHECK(vec_near(r, a));
}

TEST(complex_unary_operations) {
    vector<cd> z{cd(1, 2), cd(3, -4)};
    vector<cd> zc = conj(z);
    CHECK_EQ(zc(0), cd(1, -2));
    vector<double> re = real(z), im = imag(z);
    CHECK(vec_near(re, vector<double>{1, 3}));
    CHECK(vec_near(im, vector<double>{2, -4}));
    vector<cd> h = herm(z);
    CHECK_EQ(h(1), cd(3, 4));
    // 复数向量 * 实数标量，结果类型经过 promote
    auto e = z * 2.0;
    static_assert(std::is_same_v<decltype(e)::value_type, cd>);
    CHECK_EQ(e(1), cd(6, -8));
}

TEST(mixed_value_types_promote) {
    vector<int> i{1, 2};
    vector<double> d{0.5, 0.25};
    auto e = i + d;
    static_assert(std::is_same_v<decltype(e)::value_type, double>);
    CHECK_EQ(e(1), 2.25);
}

TEST(size_mismatch_throws) {
    vector<double> a(2), b(3);
    CHECK_THROWS(a + b, bad_size);
    CHECK_THROWS(noalias(a) = b * 2.0, bad_size);
}

TEST(safe_assignment_resizes_noalias_does_not) {
    vector<double> a{1, 2, 3}, v(1);
    v = a * 2.0;  // 安全赋值：经由临时量，自动改变大小
    CHECK(vec_near(v, vector<double>{2, 4, 6}));
    noalias(v) = a + a;
    CHECK(vec_near(v, vector<double>{2, 4, 6}));
    noalias(v) += a;
    CHECK(vec_near(v, vector<double>{3, 6, 9}));
    noalias(v) -= a * 3.0;
    CHECK(vec_near(v, vector<double>{0, 0, 0}));
}

TEST(compound_assignment) {
    vector<double> a{1, 2, 3};
    vector<double> v{1, 1, 1};
    v += a;
    v -= a * 0.5;
    CHECK(vec_near(v, vector<double>{1.5, 2, 2.5}));
    v *= 2;
    v /= 4.0;
    CHECK(vec_near(v, vector<double>{0.75, 1, 1.25}));
    // v 同时出现在两边：安全赋值保证正确
    v = v + v;
    CHECK(vec_near(v, vector<double>{1.5, 2, 2.5}));
}

TEST(container_assignment_and_swap) {
    vector<double> a{1, 2, 3}, b;
    b = a;
    CHECK(vec_near(a, b));
    vector<double> c(5);
    c = vector<double>{4, 5};  // 容器之间：resize + 拷贝
    CHECK_EQ(c.size(), size_type(2));
    swap(a, c);
    CHECK_EQ(a.size(), size_type(2));
    CHECK_EQ(c(2), 3.0);
}

TEST(iterators_over_containers_and_expressions) {
    vector<double> a{1, 2, 3};
    double sum = 0;
    for (auto it = a.begin(); it != a.end(); ++it) sum += *it * double(it.index());
    CHECK_EQ(sum, 0 * 1 + 1 * 2 + 2 * 3.0);
    for (auto& x : a) x *= 10;
    CHECK_EQ(a(2), 30.0);
    auto e = -a * 2.0;
    size_type n = 0;
    for (auto it = e.begin(); it != e.end(); ++it, ++n) CHECK_EQ(*it, -2 * a(it.index()));
    CHECK_EQ(n, size_type(3));
}

TEST(bounded_vector_basic) {
    bounded_vector<double, 3> v;  // 默认长度 N
    CHECK_EQ(v.size(), size_type(3));
    vector<double> a{1, 2, 3};
    v = a * 2.0;
    CHECK(vec_near(v, vector<double>{2, 4, 6}));
    CHECK_THROWS(v.resize(4), bad_size);
    bounded_vector<double, 3> w(a + a);
    CHECK_EQ(w(2), 6.0);
}
