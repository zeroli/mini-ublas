// matrix.hpp —— 稠密矩阵容器与特殊矩阵
//
//   matrix<T, L = row_major, A = unbounded_array<T>>   稠密矩阵，L 为存储布局
//   bounded_matrix<T, M, N, L>                         对象内存储
//   identity_matrix<T> / zero_matrix<T> / scalar_matrix<T>   只读特殊矩阵
//
// 赋值语义与 vector 完全一致：m = e 安全（临时量 + swap），noalias(m) = e 直接写。
#pragma once

#include "detail/matrix_assign.hpp"
#include "matrix_expression.hpp"
#include "storage.hpp"

#include <algorithm>
#include <initializer_list>

namespace mublas {

template <class T, class L = row_major, class A = unbounded_array<T>>
class matrix : public matrix_container<matrix<T, L, A>> {
    using self_type = matrix<T, L, A>;

public:
    using value_type = T;
    using reference = T&;
    using const_reference = const T&;
    using pointer = T*;
    using const_pointer = const T*;
    using layout_type = L;
    using array_type = A;
    using storage_category = dense_tag;
    using const_closure_type = matrix_reference<const self_type>;
    using closure_type = matrix_reference<self_type>;

    // ---- 构造 ----------------------------------------------------------
    matrix() = default;
    matrix(size_type m, size_type n) : size1_(m), size2_(n), data_(L::storage_size(m, n)) {}
    matrix(size_type m, size_type n, const T& init) : size1_(m), size2_(n), data_(L::storage_size(m, n), init) {}
    matrix(size_type m, size_type n, const A& data) : size1_(m), size2_(n), data_(data) {
        MUBLAS_CHECK_SIZE(data.size(), L::storage_size(m, n));
    }
    // 按"行"书写，与布局无关：matrix<double> m{{1, 2}, {3, 4}};
    matrix(std::initializer_list<std::initializer_list<T>> rows) {
        const size_type m = rows.size();
        const size_type n = m ? rows.begin()->size() : 0;
        size1_ = m;
        size2_ = n;
        data_.resize(L::storage_size(m, n), false);
        size_type i = 0;
        for (const auto& r : rows) {
            MUBLAS_CHECK(r.size() == n, bad_size, "matrix: ragged initializer list");
            size_type j = 0;
            for (const auto& x : r) (*this)(i, j++) = x;
            ++i;
        }
    }
    template <class E>
    matrix(const matrix_expression<E>& e)
        : size1_(e().size1()), size2_(e().size2()), data_(L::storage_size(size1_, size2_)) {
        detail::matrix_assign<scalar_assign>(*this, e);
    }

    matrix(const matrix&) = default;
    matrix(matrix&&) noexcept = default;
    matrix& operator=(const matrix&) = default;
    matrix& operator=(matrix&&) noexcept = default;

    // ---- 大小与存储 -----------------------------------------------------
    size_type size1() const { return size1_; }
    size_type size2() const { return size2_; }

    // preserve=true 时保留左上角重叠区域
    void resize(size_type m, size_type n, bool preserve = true) {
        if (preserve) {
            self_type temp(m, n);
            const size_type mm = std::min(m, size1_), nn = std::min(n, size2_);
            for (size_type i = 0; i < mm; ++i)
                for (size_type j = 0; j < nn; ++j) temp(i, j) = (*this)(i, j);
            swap(temp);
        } else {
            data_.resize(L::storage_size(m, n), false);
            size1_ = m;
            size2_ = n;
        }
    }
    void clear() { std::fill(data_.begin(), data_.end(), T()); }

    array_type& data() { return data_; }
    const array_type& data() const { return data_; }

    // ---- 元素访问 -------------------------------------------------------
    const_reference operator()(size_type i, size_type j) const {
        MUBLAS_CHECK_INDEX(i, size1_);
        MUBLAS_CHECK_INDEX(j, size2_);
        return data_[L::element(i, size1_, j, size2_)];
    }
    reference operator()(size_type i, size_type j) {
        MUBLAS_CHECK_INDEX(i, size1_);
        MUBLAS_CHECK_INDEX(j, size2_);
        return data_[L::element(i, size1_, j, size2_)];
    }

    // ---- 赋值 -----------------------------------------------------------
    template <class C>
    matrix& operator=(const matrix_container<C>& c) {
        resize(c().size1(), c().size2(), false);
        return assign(c);
    }
    template <class E>
    matrix& operator=(const matrix_expression<E>& e) {
        self_type temp(e);
        return assign_temporary(temp);
    }
    matrix& assign_temporary(matrix& m) {
        swap(m);
        return *this;
    }
    template <class E>
    matrix& assign(const matrix_expression<E>& e) {
        detail::matrix_assign<scalar_assign>(*this, e);
        return *this;
    }
    template <class E>
    matrix& plus_assign(const matrix_expression<E>& e) {
        detail::matrix_assign<scalar_plus_assign>(*this, e);
        return *this;
    }
    template <class E>
    matrix& minus_assign(const matrix_expression<E>& e) {
        detail::matrix_assign<scalar_minus_assign>(*this, e);
        return *this;
    }
    template <class E>
    matrix& operator+=(const matrix_expression<E>& e) {
        self_type temp(*this + e);
        return assign_temporary(temp);
    }
    template <class E>
    matrix& operator-=(const matrix_expression<E>& e) {
        self_type temp(*this - e);
        return assign_temporary(temp);
    }
    template <class S, class = std::enable_if_t<is_scalar_type_v<S>>>
    matrix& operator*=(const S& s) {
        detail::matrix_assign_scalar<scalar_multiplies_assign>(*this, s);
        return *this;
    }
    template <class S, class = std::enable_if_t<is_scalar_type_v<S>>>
    matrix& operator/=(const S& s) {
        detail::matrix_assign_scalar<scalar_divides_assign>(*this, s);
        return *this;
    }

    void swap(matrix& m) noexcept {
        std::swap(size1_, m.size1_);
        std::swap(size2_, m.size2_);
        data_.swap(m.data_);
    }
    friend void swap(matrix& a, matrix& b) noexcept { a.swap(b); }

private:
    size_type size1_ = 0;
    size_type size2_ = 0;
    array_type data_;
};

// bounded_matrix：默认大小 M x N，存储在对象内部
template <class T, size_type M, size_type N, class L = row_major>
class bounded_matrix : public matrix<T, L, bounded_array<T, M * N>> {
    using base_type = matrix<T, L, bounded_array<T, M * N>>;

public:
    bounded_matrix() : base_type(M, N) {}
    using base_type::base_type;
    using base_type::operator=;
};

// ===========================================================================
// 特殊矩阵（只读）
// ===========================================================================

// 单位矩阵：只有对角线非零 —— sparse_tag，visit_row(i) 只访问 (i, i)
template <class T>
class identity_matrix : public matrix_container<identity_matrix<T>> {
public:
    using value_type = T;
    using const_reference = T;
    using reference = T;
    using storage_category = sparse_tag;
    using const_closure_type = identity_matrix;
    using closure_type = identity_matrix;

    identity_matrix() = default;
    explicit identity_matrix(size_type n) : size1_(n), size2_(n) {}
    identity_matrix(size_type m, size_type n) : size1_(m), size2_(n) {}

    size_type size1() const { return size1_; }
    size_type size2() const { return size2_; }
    const_reference operator()(size_type i, size_type j) const {
        MUBLAS_CHECK_INDEX(i, size1_);
        MUBLAS_CHECK_INDEX(j, size2_);
        return i == j ? T(1) : T();
    }

    template <class F>
    void visit_row(size_type i, F&& f) const {
        if (i < size2_) f(i, T(1));
    }
    template <class F>
    void visit_col(size_type j, F&& f) const {
        if (j < size1_) f(j, T(1));
    }

private:
    size_type size1_ = 0;
    size_type size2_ = 0;
};

// 零矩阵：没有任何结构非零元
template <class T>
class zero_matrix : public matrix_container<zero_matrix<T>> {
public:
    using value_type = T;
    using const_reference = T;
    using reference = T;
    using storage_category = sparse_tag;
    using const_closure_type = zero_matrix;
    using closure_type = zero_matrix;

    zero_matrix() = default;
    explicit zero_matrix(size_type n) : size1_(n), size2_(n) {}
    zero_matrix(size_type m, size_type n) : size1_(m), size2_(n) {}

    size_type size1() const { return size1_; }
    size_type size2() const { return size2_; }
    const_reference operator()(size_type i, size_type j) const {
        MUBLAS_CHECK_INDEX(i, size1_);
        MUBLAS_CHECK_INDEX(j, size2_);
        return T();
    }

    template <class F>
    void visit_row(size_type, F&&) const {}
    template <class F>
    void visit_col(size_type, F&&) const {}

private:
    size_type size1_ = 0;
    size_type size2_ = 0;
};

// 标量矩阵：所有元素都等于 s —— 稠密
template <class T>
class scalar_matrix : public matrix_container<scalar_matrix<T>> {
public:
    using value_type = T;
    using const_reference = T;
    using reference = T;
    using storage_category = dense_tag;
    using const_closure_type = scalar_matrix;
    using closure_type = scalar_matrix;

    scalar_matrix() = default;
    scalar_matrix(size_type m, size_type n, const T& value = T(1)) : size1_(m), size2_(n), value_(value) {}

    size_type size1() const { return size1_; }
    size_type size2() const { return size2_; }
    const_reference operator()(size_type i, size_type j) const {
        MUBLAS_CHECK_INDEX(i, size1_);
        MUBLAS_CHECK_INDEX(j, size2_);
        return value_;
    }

private:
    size_type size1_ = 0;
    size_type size2_ = 0;
    T value_{};
};

}  // namespace mublas
