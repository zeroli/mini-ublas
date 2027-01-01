// matrix_proxy.hpp —— 矩阵代理（视图）
//
// 一、矩阵上的"向量视图"（是 vector_expression，可参与一切向量运算）
//   matrix_row<M>              row(m, i)               第 i 行
//   matrix_column<M>           column(m, j)            第 j 列
//   matrix_vector_range<M>     matrix_vector_range<M>(m, r1, r2)   元素 (r1(k), r2(k))，例如对角线
//   matrix_vector_slice<M>     matrix_vector_slice<M>(m, s1, s2)
//   matrix_vector_indirect<M>  matrix_vector_indirect<M, A>(m, ia1, ia2)
//
// 二、矩阵上的"子矩阵视图"（是 matrix_expression）
//   matrix_range<M>     subrange(m, a, b, c, d) / project(m, range, range)
//   matrix_slice<M>     subslice(m, s1, st1, n1, s2, st2, n2) / project(m, slice, slice)
//   matrix_indirect<M>  project(m, indirect_array, indirect_array)
//
// 与 vector_proxy 一样，Boost 中每种视图都是独立的类；这里用
//   matrix_vector_proxy<M, S1, S2>  与  matrix_proxy<M, S1, S2>
// 两个模板 + 别名实现，区别只在"下标集合"的类型。
//
// 所有视图都是"可写视图"，赋值语义与 vector_proxy 相同：
//   row(A, 0) = v;                     // 安全赋值（经临时量）
//   noalias(subrange(A, 0,2, 0,2)) += B;
//   row(A, 0).swap(row(A, 2));         // 交换两行（元素交换，而不是重新绑定）
#pragma once

#include "matrix.hpp"
#include "vector_proxy.hpp"

namespace mublas {

template <class M>
class matrix_row;
template <class M>
class matrix_column;
template <class M, class S1, class S2>
class matrix_vector_proxy;
template <class M, class S1, class S2>
class matrix_proxy;

template <class M>
using matrix_vector_range = matrix_vector_proxy<M, range, range>;
template <class M>
using matrix_vector_slice = matrix_vector_proxy<M, slice, slice>;
template <class M, class A = unbounded_array<size_type>>
using matrix_vector_indirect = matrix_vector_proxy<M, indirect_array<A>, indirect_array<A>>;

template <class M>
using matrix_range = matrix_proxy<M, range, range>;
template <class M>
using matrix_slice = matrix_proxy<M, slice, slice>;
template <class M, class A = unbounded_array<size_type>>
using matrix_indirect = matrix_proxy<M, indirect_array<A>, indirect_array<A>>;

namespace detail {

template <class T>
struct is_matrix_proxy : std::false_type {};
template <class M, class S1, class S2>
struct is_matrix_proxy<matrix_proxy<M, S1, S2>> : std::true_type {};

template <class T>
inline constexpr bool is_matrix_expression_v =
    std::is_base_of_v<matrix_expression<std::remove_cv_t<std::remove_reference_t<T>>>,
                      std::remove_cv_t<std::remove_reference_t<T>>>;

// 视图内部保存的元素引用类型：const M 只读
template <class M>
using proxy_reference_t = std::conditional_t<std::is_const_v<M>, typename std::remove_const_t<M>::const_reference,
                                             typename std::remove_const_t<M>::reference>;

// 对右值容器创建视图必然悬空
template <class M>
inline constexpr bool is_temporary_matrix_container_v =
    !std::is_lvalue_reference_v<M> &&
    std::is_base_of_v<matrix_container<std::remove_cv_t<std::remove_reference_t<M>>>,
                      std::remove_cv_t<std::remove_reference_t<M>>>;

}  // namespace detail

// ===========================================================================
// matrix_row<M> / matrix_column<M>：矩阵的一行 / 一列
// ===========================================================================
template <class M>
class matrix_row : public vector_expression<matrix_row<M>>, public vector_view_ops<matrix_row<M>> {
    using plain_type = std::remove_const_t<M>;
    using data_closure = detail::select_closure_t<M>;

public:
    using matrix_type = M;
    using value_type = typename plain_type::value_type;
    using const_reference = typename plain_type::const_reference;
    using reference = detail::proxy_reference_t<M>;
    using storage_category = dense_tag;
    using const_closure_type = matrix_row;
    using closure_type = matrix_row;
    using iterator = indexed_iterator<matrix_row, reference>;
    using const_iterator = indexed_iterator<const matrix_row, const_reference>;

    matrix_row(M& data, size_type i) : data_(data), i_(i) { check(); }
    matrix_row(const data_closure& c, size_type i, closure_tag) : data_(c), i_(i) { check(); }
    matrix_row(const matrix_row&) = default;

    size_type size() const { return data_.size2(); }
    size_type index() const { return i_; }

    const_reference operator()(size_type j) const { return data_(i_, j); }
    reference operator()(size_type j) { return data_(i_, j); }
    const_reference operator[](size_type j) const { return (*this)(j); }
    reference operator[](size_type j) { return (*this)(j); }

    using vector_view_ops<matrix_row>::operator=;
    matrix_row& operator=(const matrix_row& r) { return this->assign_from(r); }

private:
    void check() const { MUBLAS_CHECK(i_ < data_.size1(), bad_index, "matrix_row: row index out of range"); }

    data_closure data_;
    size_type i_;
};

template <class M>
class matrix_column : public vector_expression<matrix_column<M>>, public vector_view_ops<matrix_column<M>> {
    using plain_type = std::remove_const_t<M>;
    using data_closure = detail::select_closure_t<M>;

public:
    using matrix_type = M;
    using value_type = typename plain_type::value_type;
    using const_reference = typename plain_type::const_reference;
    using reference = detail::proxy_reference_t<M>;
    using storage_category = dense_tag;
    using const_closure_type = matrix_column;
    using closure_type = matrix_column;
    using iterator = indexed_iterator<matrix_column, reference>;
    using const_iterator = indexed_iterator<const matrix_column, const_reference>;

    matrix_column(M& data, size_type j) : data_(data), j_(j) { check(); }
    matrix_column(const data_closure& c, size_type j, closure_tag) : data_(c), j_(j) { check(); }
    matrix_column(const matrix_column&) = default;

    size_type size() const { return data_.size1(); }
    size_type index() const { return j_; }

    const_reference operator()(size_type i) const { return data_(i, j_); }
    reference operator()(size_type i) { return data_(i, j_); }
    const_reference operator[](size_type i) const { return (*this)(i); }
    reference operator[](size_type i) { return (*this)(i); }

    using vector_view_ops<matrix_column>::operator=;
    matrix_column& operator=(const matrix_column& c) { return this->assign_from(c); }

private:
    void check() const { MUBLAS_CHECK(j_ < data_.size2(), bad_index, "matrix_column: column index out of range"); }

    data_closure data_;
    size_type j_;
};

// ===========================================================================
// matrix_vector_proxy<M, S1, S2>：第 k 个元素是 m(s1(k), s2(k))
// 例：matrix_vector_range<M>(A, range(0,n), range(0,n)) 就是 A 的主对角线，
//     matrix_vector_slice<M>(A, slice(0,1,n), slice(n-1,-1,n)) 是反对角线。
// ===========================================================================
template <class M, class S1, class S2>
class matrix_vector_proxy : public vector_expression<matrix_vector_proxy<M, S1, S2>>,
                            public vector_view_ops<matrix_vector_proxy<M, S1, S2>> {
    using plain_type = std::remove_const_t<M>;
    using data_closure = detail::select_closure_t<M>;

public:
    using matrix_type = M;
    using value_type = typename plain_type::value_type;
    using const_reference = typename plain_type::const_reference;
    using reference = detail::proxy_reference_t<M>;
    using storage_category = dense_tag;
    using const_closure_type = matrix_vector_proxy;
    using closure_type = matrix_vector_proxy;
    using iterator = indexed_iterator<matrix_vector_proxy, reference>;
    using const_iterator = indexed_iterator<const matrix_vector_proxy, const_reference>;

    matrix_vector_proxy(M& data, const S1& s1, const S2& s2) : data_(data), s1_(s1), s2_(s2) { check(); }
    matrix_vector_proxy(const matrix_vector_proxy&) = default;

    size_type size() const { return s1_.size(); }
    const S1& indices1() const { return s1_; }
    const S2& indices2() const { return s2_; }

    const_reference operator()(size_type k) const { return data_(s1_(k), s2_(k)); }
    reference operator()(size_type k) { return data_(s1_(k), s2_(k)); }
    const_reference operator[](size_type k) const { return (*this)(k); }
    reference operator[](size_type k) { return (*this)(k); }

    using vector_view_ops<matrix_vector_proxy>::operator=;
    matrix_vector_proxy& operator=(const matrix_vector_proxy& p) { return this->assign_from(p); }

private:
    void check() const {
        MUBLAS_CHECK_SIZE(s1_.size(), s2_.size());
        MUBLAS_CHECK(s1_.max_bound() <= data_.size1(), bad_index, "matrix_vector_proxy: row indices out of range");
        MUBLAS_CHECK(s2_.max_bound() <= data_.size2(), bad_index, "matrix_vector_proxy: column indices out of range");
    }

    data_closure data_;
    S1 s1_;
    S2 s2_;
};

// ===========================================================================
// matrix_view_ops<D>：所有"可写矩阵视图"共享的赋值运算（CRTP 混入）
// ===========================================================================
template <class D>
class matrix_view_ops {
    D& self() { return static_cast<D&>(*this); }

public:
    template <class E>
    D& operator=(const matrix_expression<E>& e) {
        return assign_from(e);
    }
    // 安全赋值：先求值到临时矩阵，再写入（右侧可能与本视图重叠）
    template <class E>
    D& assign_from(const matrix_expression<E>& e) {
        matrix<typename D::value_type> temp(e);
        return assign(temp);
    }
    template <class E>
    D& assign(const matrix_expression<E>& e) {
        detail::matrix_assign<scalar_assign>(self(), e);
        return self();
    }
    template <class E>
    D& plus_assign(const matrix_expression<E>& e) {
        detail::matrix_assign<scalar_plus_assign>(self(), e);
        return self();
    }
    template <class E>
    D& minus_assign(const matrix_expression<E>& e) {
        detail::matrix_assign<scalar_minus_assign>(self(), e);
        return self();
    }
    template <class E>
    D& operator+=(const matrix_expression<E>& e) {
        matrix<typename D::value_type> temp(self() + e);
        return assign(temp);
    }
    template <class E>
    D& operator-=(const matrix_expression<E>& e) {
        matrix<typename D::value_type> temp(self() - e);
        return assign(temp);
    }
    template <class T, class = std::enable_if_t<is_scalar_type_v<T>>>
    D& operator*=(const T& t) {
        detail::matrix_assign_scalar<scalar_multiplies_assign>(self(), t);
        return self();
    }
    template <class T, class = std::enable_if_t<is_scalar_type_v<T>>>
    D& operator/=(const T& t) {
        detail::matrix_assign_scalar<scalar_divides_assign>(self(), t);
        return self();
    }

    template <class D2>
    void swap(D2&& other) {
        MUBLAS_CHECK_SIZE(self().size1(), other.size1());
        MUBLAS_CHECK_SIZE(self().size2(), other.size2());
        for (size_type i = 0; i < self().size1(); ++i)
            for (size_type j = 0; j < self().size2(); ++j) {
                typename D::value_type t = self()(i, j);
                self()(i, j) = other(i, j);
                other(i, j) = t;
            }
    }
};

// ===========================================================================
// matrix_proxy<M, S1, S2>：子矩阵视图，元素 (i, j) 对应 m(s1(i), s2(j))
// ===========================================================================
template <class M, class S1, class S2>
class matrix_proxy : public matrix_expression<matrix_proxy<M, S1, S2>>,
                     public matrix_view_ops<matrix_proxy<M, S1, S2>> {
    using plain_type = std::remove_const_t<M>;
    using data_closure = detail::select_closure_t<M>;

public:
    using matrix_type = M;
    using index_set1_type = S1;
    using index_set2_type = S2;
    using value_type = typename plain_type::value_type;
    using const_reference = typename plain_type::const_reference;
    using reference = detail::proxy_reference_t<M>;
    using storage_category = dense_tag;
    // 赋值时按底层矩阵的布局顺序遍历，保持访存连续
    using layout_type = detail::layout_of_t<plain_type>;
    using const_closure_type = matrix_proxy;
    using closure_type = matrix_proxy;

    matrix_proxy(M& data, const S1& s1, const S2& s2) : data_(data), s1_(s1), s2_(s2) { check(); }
    matrix_proxy(const data_closure& c, const S1& s1, const S2& s2, closure_tag) : data_(c), s1_(s1), s2_(s2) {
        check();
    }
    matrix_proxy(const matrix_proxy&) = default;

    size_type size1() const { return s1_.size(); }
    size_type size2() const { return s2_.size(); }
    const S1& indices1() const { return s1_; }
    const S2& indices2() const { return s2_; }
    const data_closure& data_closure_ref() const { return data_; }

    const_reference operator()(size_type i, size_type j) const { return data_(s1_(i), s2_(j)); }
    reference operator()(size_type i, size_type j) { return data_(s1_(i), s2_(j)); }

    using matrix_view_ops<matrix_proxy>::operator=;
    matrix_proxy& operator=(const matrix_proxy& p) { return this->assign_from(p); }

private:
    void check() const {
        MUBLAS_CHECK(s1_.max_bound() <= data_.size1(), bad_index, "matrix_proxy: row indices out of range");
        MUBLAS_CHECK(s2_.max_bound() <= data_.size2(), bad_index, "matrix_proxy: column indices out of range");
    }

    data_closure data_;
    S1 s1_;
    S2 s2_;
};

namespace detail {

// 创建子矩阵视图；若 m 是非 const 的 matrix_proxy 且两个下标集合都可复合，则扁平化
template <class M, class S1, class S2>
auto make_matrix_proxy(M&& m, const S1& s1, const S2& s2) {
    using P = std::remove_reference_t<M>;
    using plain = std::remove_const_t<P>;
    static_assert(is_matrix_expression_v<M>, "argument must be a matrix expression");
    static_assert(!is_temporary_matrix_container_v<M&&>, "cannot create a proxy of a temporary container");

    if constexpr (is_matrix_proxy<plain>::value && !std::is_const_v<P>) {
        using T1 = typename plain::index_set1_type;
        using T2 = typename plain::index_set2_type;
        if constexpr (has_compose<T1, S1>::value && has_compose<T2, S2>::value) {
            auto c1 = m.indices1().compose(s1);
            auto c2 = m.indices2().compose(s2);
            return matrix_proxy<typename plain::matrix_type, decltype(c1), decltype(c2)>(m.data_closure_ref(), c1, c2,
                                                                                       closure_tag{});
        } else {
            return matrix_proxy<P, S1, S2>(m, s1, s2);
        }
    } else {
        return matrix_proxy<P, S1, S2>(m, s1, s2);
    }
}

}  // namespace detail

// ---- 工厂函数：行 / 列 ------------------------------------------------------
template <class M, class = std::enable_if_t<detail::is_matrix_expression_v<M>>>
auto row(M&& m, size_type i) {
    static_assert(!detail::is_temporary_matrix_container_v<M&&>, "cannot create a proxy of a temporary container");
    return matrix_row<std::remove_reference_t<M>>(m, i);
}
template <class M, class = std::enable_if_t<detail::is_matrix_expression_v<M>>>
auto column(M&& m, size_type j) {
    static_assert(!detail::is_temporary_matrix_container_v<M&&>, "cannot create a proxy of a temporary container");
    return matrix_column<std::remove_reference_t<M>>(m, j);
}

// ---- 工厂函数：子矩阵 -------------------------------------------------------
// subrange(m, a, b, c, d)：行 [a, b)、列 [c, d)
template <class M, class = std::enable_if_t<detail::is_matrix_expression_v<M>>>
auto subrange(M&& m, size_type start1, size_type stop1, size_type start2, size_type stop2) {
    return detail::make_matrix_proxy(std::forward<M>(m), range(start1, stop1), range(start2, stop2));
}
template <class M, class = std::enable_if_t<detail::is_matrix_expression_v<M>>>
auto subslice(M&& m, size_type start1, difference_type stride1, size_type size1, size_type start2,
              difference_type stride2, size_type size2) {
    return detail::make_matrix_proxy(std::forward<M>(m), slice(start1, stride1, size1),
                                     slice(start2, stride2, size2));
}
template <class M, class = std::enable_if_t<detail::is_matrix_expression_v<M>>>
auto project(M&& m, const range& r1, const range& r2) {
    return detail::make_matrix_proxy(std::forward<M>(m), r1, r2);
}
template <class M, class = std::enable_if_t<detail::is_matrix_expression_v<M>>>
auto project(M&& m, const slice& s1, const slice& s2) {
    return detail::make_matrix_proxy(std::forward<M>(m), s1, s2);
}
template <class M, class A, class = std::enable_if_t<detail::is_matrix_expression_v<M>>>
auto project(M&& m, const indirect_array<A>& ia1, const indirect_array<A>& ia2) {
    return detail::make_matrix_proxy(std::forward<M>(m), ia1, ia2);
}

}  // namespace mublas
