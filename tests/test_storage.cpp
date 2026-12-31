// 第 2 步：存储与下标集合的单元测试
#include "test_framework.hpp"

#include <mublas/storage.hpp>

using namespace mublas;

TEST(unbounded_array_basic) {
    unbounded_array<double> a(3, 1.5);
    CHECK_EQ(a.size(), size_type(3));
    CHECK_EQ(a[2], 1.5);
    a.resize(5);  // 保留原数据
    CHECK_EQ(a[0], 1.5);
    CHECK_EQ(a[4], 0.0);
    a.resize(2, false);
    CHECK_EQ(a.size(), size_type(2));
    CHECK_EQ(a[0], 0.0);

    unbounded_array<int> b{1, 2, 3}, c{4};
    const int* pb = b.data();
    b.swap(c);  // O(1)，只交换指针
    CHECK_EQ(c.data(), pb);
    CHECK_EQ(b.size(), size_type(1));
    CHECK(c == (unbounded_array<int>{1, 2, 3}));
}

TEST(bounded_array_basic) {
    bounded_array<int, 4> a{1, 2};
    CHECK_EQ(a.size(), size_type(2));
    a.resize(4);
    CHECK_EQ(a[3], 0);
    CHECK_THROWS(a.resize(5), bad_size);
    CHECK_THROWS((bounded_array<int, 2>{1, 2, 3}), bad_size);
    bounded_array<int, 4> b(3, 7);
    a.swap(b);
    CHECK_EQ(a.size(), size_type(3));
    CHECK_EQ(a[2], 7);
    CHECK_EQ(b[1], 2);
    CHECK(sizeof(bounded_array<double, 8>) >= 8 * sizeof(double));  // 数据在对象内部
}

TEST(range_basic_and_compose) {
    range r(2, 6);
    CHECK_EQ(r.size(), size_type(4));
    CHECK_EQ(r(0), size_type(2));
    CHECK_EQ(r(3), size_type(5));
    CHECK_EQ(r.max_bound(), size_type(6));
    CHECK_THROWS(r(4), bad_index);
    CHECK_THROWS(range(3, 2), bad_argument);
    CHECK(r.compose(range(1, 3)) == range(3, 5));
    CHECK_THROWS(r.compose(range(1, 5)), bad_index);
}

TEST(slice_basic_and_compose) {
    slice s(1, 3, 4);  // 1, 4, 7, 10
    CHECK_EQ(s(3), size_type(10));
    CHECK_EQ(s.max_bound(), size_type(11));
    slice neg(9, -2, 5);  // 9, 7, 5, 3, 1
    CHECK_EQ(neg(4), size_type(1));
    CHECK_EQ(neg.max_bound(), size_type(10));
    CHECK_THROWS(slice(1, -1, 3), bad_argument);

    // s 中取第 1、3 个 -> 4, 10
    slice c = s.compose(slice(1, 2, 2));
    CHECK_EQ(c(0), size_type(4));
    CHECK_EQ(c(1), size_type(10));
    CHECK(s.compose(range(1, 3)) == slice(4, 3, 2));
}

TEST(indirect_array_basic_and_compose) {
    indirect_array<> ia{5, 0, 3, 3};
    CHECK_EQ(ia.size(), size_type(4));
    CHECK_EQ(ia(0), size_type(5));
    CHECK_EQ(ia.max_bound(), size_type(6));
    indirect_array<> sub = ia.compose(indirect_array<>{3, 0});
    CHECK_EQ(sub(0), size_type(3));
    CHECK_EQ(sub(1), size_type(5));
    indirect_array<> from_slice(slice(0, 2, 3));
    CHECK_EQ(from_slice(2), size_type(4));
    CHECK(ia.compose(range(1, 3)) == (indirect_array<>{0, 3}));
}
