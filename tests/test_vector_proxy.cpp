// 第 4 步：向量代理与特殊向量
#include "test_framework.hpp"
#include "test_util.hpp"

#include <mublas/vector_proxy.hpp>

using namespace mublas;
using mtest::vec_near;

TEST(subrange_read_write) {
    vector<double> v{0, 1, 2, 3, 4, 5};
    auto r = subrange(v, 1, 4);
    static_assert(std::is_same_v<decltype(r), vector_range<vector<double>>>);
    CHECK_EQ(r.size(), size_type(3));
    CHECK_EQ(r(0), 1.0);
    r(2) = 30;  // 写穿到底层
    CHECK_EQ(v(3), 30.0);
    r = vector<double>{7, 8, 9};
    CHECK(vec_near(v, vector<double>{0, 7, 8, 9, 4, 5}));
    r *= 2;
    CHECK_EQ(v(1), 14.0);
    CHECK_THROWS(subrange(v, 2, 10), bad_index);
}

TEST(proxy_in_expressions) {
    vector<double> v{1, 2, 3, 4};
    vector<double> w = subrange(v, 0, 2) + subrange(v, 2, 4) * 10.0;
    CHECK(vec_near(w, vector<double>{31, 42}));
    // 对临时代理使用 noalias
    noalias(subrange(v, 0, 2)) += vector<double>{100, 200};
    CHECK(vec_near(v, vector<double>{101, 202, 3, 4}));
}

TEST(slice_and_negative_stride) {
    vector<double> v{0, 1, 2, 3, 4, 5};
    auto even = subslice(v, 0, 2, 3);
    CHECK(vec_near(even, vector<double>{0, 2, 4}));
    auto rev = project(v, slice(5, -1, 6));  // 逆序视图
    vector<double> r = rev;
    CHECK(vec_near(r, vector<double>{5, 4, 3, 2, 1, 0}));
    even = scalar_vector<double>(3, 9.0);
    CHECK(vec_near(v, vector<double>{9, 1, 9, 3, 9, 5}));
}

TEST(indirect_permutation) {
    vector<double> v{10, 20, 30};
    auto p = project(v, indirect_array<>{2, 0, 1});
    vector<double> r = p;
    CHECK(vec_near(r, vector<double>{30, 10, 20}));
    p(0) = -1;
    CHECK_EQ(v(2), -1.0);
}

TEST(proxy_of_proxy_is_flattened) {
    vector<double> v{0, 1, 2, 3, 4, 5, 6, 7};
    // 内层代理是临时对象：按值保存于外层；且 range∘range 被复合为一层
    auto rr = subrange(subrange(v, 2, 8), 1, 3);
    static_assert(std::is_same_v<decltype(rr), vector_range<vector<double>>>);
    CHECK(rr.indices() == range(3, 5));
    CHECK_EQ(rr(0), 3.0);
    auto ss = project(subslice(v, 1, 2, 4), slice(1, 2, 2));  // 1,3,5,7 取第 1、3 个
    static_assert(std::is_same_v<decltype(ss), vector_slice<vector<double>>>);
    CHECK(vec_near(ss, vector<double>{3, 7}));
    // range∘slice 无法复合：退化为嵌套代理，依然正确
    auto nested = project(subrange(v, 1, 7), slice(0, 3, 2));
    CHECK(vec_near(nested, vector<double>{1, 4}));
}

TEST(const_proxy_is_read_only) {
    const vector<double> cv{1, 2, 3};
    auto r = subrange(cv, 1, 3);
    static_assert(std::is_same_v<decltype(r)::reference, const double&>);
    CHECK_EQ(r(1), 3.0);
}

TEST(proxy_of_expression) {
    vector<double> a{1, 2, 3}, b{10, 20, 30};
    vector<double> r = subrange(a + b, 1, 3);
    CHECK(vec_near(r, vector<double>{22, 33}));
}

TEST(overlapping_proxies_and_aliasing) {
    // 安全赋值：右侧先求值到临时量，结果正确
    vector<double> v{1, 2, 3, 4};
    subrange(v, 1, 4) = subrange(v, 0, 3);
    CHECK(vec_near(v, vector<double>{1, 1, 2, 3}));
    // noalias 跳过临时量：边读边写，产生"拖尾"——这就是别名问题
    vector<double> w{1, 2, 3, 4};
    noalias(subrange(w, 1, 4)) = subrange(w, 0, 3);
    CHECK(vec_near(w, vector<double>{1, 1, 1, 1}));
}

TEST(proxy_swap_and_copy_assign) {
    vector<double> v{1, 2, 3, 4};
    auto a = subrange(v, 0, 2);
    auto b = subrange(v, 2, 4);
    a.swap(b);
    CHECK(vec_near(v, vector<double>{3, 4, 1, 2}));
    a = b;  // 代理之间赋值 = 复制元素
    CHECK(vec_near(v, vector<double>{1, 2, 1, 2}));
}

TEST(special_vectors) {
    zero_vector<double> z(3);
    unit_vector<double> u(3, 1);
    scalar_vector<double> s(3, 2.5);
    CHECK_EQ(z(2), 0.0);
    CHECK_EQ(u(1), 1.0);
    CHECK_EQ(u(0), 0.0);
    CHECK_EQ(s(0), 2.5);
    CHECK(z.begin() == z.end());  // 稀疏：没有非零元
    size_type n = 0;
    for (auto it = u.begin(); it != u.end(); ++it, ++n) CHECK_EQ(it.index(), size_type(1));
    CHECK_EQ(n, size_type(1));

    vector<double> v{5, 5, 5};
    noalias(v) += u * 3.0;  // 稀疏源 + additive：只触碰一个元素
    CHECK(vec_near(v, vector<double>{5, 8, 5}));
    v = z;  // 稀疏源赋值：先清零
    CHECK(vec_near(v, vector<double>{0, 0, 0}));
    v = s + u;
    CHECK(vec_near(v, vector<double>{2.5, 3.5, 2.5}));
    CHECK_THROWS(unit_vector<double>(3, 3), bad_index);
}
