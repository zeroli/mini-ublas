// 第 1 步：config / traits / functional 的单元测试
#include "test_framework.hpp"

#include <mublas/functional.hpp>

#include <set>

using namespace mublas;
using cd = std::complex<double>;

TEST(check_macro_throws_specific_exceptions) {
    CHECK_THROWS(MUBLAS_CHECK_SIZE(1, 2), bad_size);
    CHECK_THROWS(MUBLAS_CHECK_INDEX(3, 3), bad_index);
    MUBLAS_CHECK_INDEX(2, 3);  // 不抛出
}

TEST(type_traits_real) {
    using tt = type_traits<double>;
    CHECK(!tt::is_complex);
    CHECK_EQ(tt::conj(-2.0), -2.0);
    CHECK_EQ(tt::imag(5.0), 0.0);
    CHECK_EQ(tt::norm_1(-3.0), 3.0);
    CHECK_EQ(tt::norm_inf(-3.0), 3.0);
    CHECK(tt::equals(1.0, 1.0 + 1e-15));
    CHECK(!tt::equals(1.0, 1.0 + 1e-6));
}

TEST(type_traits_complex) {
    using tt = type_traits<cd>;
    static_assert(std::is_same_v<tt::real_type, double>);
    CHECK(tt::is_complex);
    const cd z(3, -4);
    CHECK_EQ(tt::conj(z), cd(3, 4));
    CHECK_EQ(tt::real(z), 3.0);
    CHECK_EQ(tt::imag(z), -4.0);
    CHECK_NEAR(tt::norm_2(z), 5.0, 1e-15);
    CHECK_EQ(tt::norm_1(z), 7.0);    // |Re| + |Im|
    CHECK_EQ(tt::norm_inf(z), 4.0);  // max(|Re|, |Im|)
}

TEST(promote_traits_rules) {
    static_assert(std::is_same_v<promote_t<int, double>, double>);
    static_assert(std::is_same_v<promote_t<float, double>, double>);
    static_assert(std::is_same_v<promote_t<cd, int>, cd>);
    static_assert(std::is_same_v<promote_t<float, std::complex<float>>, std::complex<float>>);
    static_assert(std::is_same_v<promote_t<std::complex<float>, double>, cd>);
    static_assert(is_complex_v<cd> && !is_complex_v<double>);
}

TEST(scalar_functors) {
    CHECK_EQ(scalar_negate<int>::apply(3), -3);
    CHECK_EQ(scalar_conj<cd>::apply(cd(1, 2)), cd(1, -2));
    CHECK_EQ(scalar_real<cd>::apply(cd(1, 2)), 1.0);
    CHECK_EQ(scalar_imag<cd>::apply(cd(1, 2)), 2.0);
    CHECK_EQ((scalar_plus<int, double>::apply(1, 0.5)), 1.5);
    // 混合复数与整数：std::complex 本身不支持，promote 后可以
    CHECK_EQ((scalar_multiplies<cd, int>::apply(cd(1, 1), 2)), cd(2, 2));
    CHECK_EQ((scalar_divides<double, int>::apply(1.0, 4)), 0.25);
    CHECK_EQ((scalar_minus<int, int>::apply(1, 4)), -3);
}

TEST(assign_functors) {
    double x = 1;
    scalar_assign::apply(x, 5);
    CHECK_EQ(x, 5.0);
    scalar_plus_assign::apply(x, 2);
    CHECK_EQ(x, 7.0);
    scalar_minus_assign::apply(x, 1);
    CHECK_EQ(x, 6.0);
    scalar_multiplies_assign::apply(x, 2);
    CHECK_EQ(x, 12.0);
    scalar_divides_assign::apply(x, 4);
    CHECK_EQ(x, 3.0);
    static_assert(scalar_plus_assign::kind == assign_kind::additive);
    static_assert(scalar_divides_assign::kind == assign_kind::multiplicative);
}

TEST(storage_category_combination) {
    static_assert(std::is_same_v<binary_storage_t<sparse_tag, sparse_tag>, sparse_tag>);
    static_assert(std::is_same_v<binary_storage_t<sparse_tag, dense_tag>, dense_tag>);
    static_assert(std::is_same_v<binary_storage_t<packed_tag, packed_tag>, packed_tag>);
    static_assert(std::is_same_v<binary_storage_t<packed_tag, sparse_tag>, packed_tag>);
    static_assert(std::is_same_v<binary_storage_t<packed_tag, dense_tag>, dense_tag>);
}

TEST(layouts) {
    // 3x4 矩阵
    CHECK_EQ(row_major::element(1, 3, 2, 4), size_type(6));
    CHECK_EQ(column_major::element(1, 3, 2, 4), size_type(7));
    // major/minor 往返
    for (size_type M = 0; M < 4; ++M)
        for (size_type m = 0; m < 3; ++m) {
            const size_type i = column_major::index1(M, m), j = column_major::index2(M, m);
            CHECK_EQ(i, m);
            CHECK_EQ(j, M);
        }
    CHECK_EQ(row_major::size_M(3, 4), size_type(3));
    CHECK_EQ(column_major::size_M(3, 4), size_type(4));
}

// packed 地址必须是 [0, n(n+1)/2) 上的双射，并且沿 major 方向连续
template <class TRI, class L>
void check_packed_bijection(size_type n) {
    std::set<size_type> seen;
    size_type expected = 0;
    for (size_type M = 0; M < n; ++M)
        for (size_type m = 0; m < n; ++m) {
            const size_type i = L::index1(M, m), j = L::index2(M, m);
            if (!TRI::in_storage(i, j)) continue;
            const size_type k = TRI::template element<L>(i, j, n);
            CHECK_EQ(k, expected);  // 按布局顺序遍历时地址恰好递增
            ++expected;
            seen.insert(k);
        }
    CHECK_EQ(seen.size(), TRI::packed_size(n));
}

TEST(triangle_packed_index) {
    for (size_type n : {1u, 2u, 5u}) {
        check_packed_bijection<lower, row_major>(n);
        check_packed_bijection<lower, column_major>(n);
        check_packed_bijection<upper, row_major>(n);
        check_packed_bijection<upper, column_major>(n);
    }
}

TEST(triangle_predicates_and_bounds) {
    CHECK(lower::is_free(2, 1) && !lower::is_free(1, 2) && lower::is_free(1, 1));
    CHECK(unit_lower::is_one(1, 1) && !unit_lower::is_free(1, 1));
    CHECK(strict_upper::is_zero(1, 1) && strict_upper::is_free(1, 2));
    CHECK(upper::is_zero(2, 1));
    // 行区间
    CHECK_EQ(lower::row_end(2, 5), size_type(3));
    CHECK_EQ(strict_lower::row_end(2, 5), size_type(2));
    CHECK_EQ(upper::row_begin(2, 5), size_type(2));
    CHECK_EQ(strict_upper::col_end(2, 5), size_type(2));
    static_assert(std::is_same_v<lower::transpose_type, upper>);
    static_assert(std::is_same_v<unit_upper::storage_triangle, upper>);
}
