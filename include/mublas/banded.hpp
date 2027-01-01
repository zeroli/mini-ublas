// banded.hpp —— 带状矩阵、对角矩阵与带状适配器
//
//   banded_matrix<T, L, A>(m, n, l, u)   只保存主对角线以下 l 条、以上 u 条对角线
//   diagonal_matrix<T, L, A>(n)          l = u = 0 的带状矩阵
//   banded_adaptor<M>(m, l, u)           把已有矩阵看作带状矩阵
//
// (i, j) 在带内  <=>  i - l <= j <= i + u  <=>  j + l >= i && i + u >= j（无符号写法，避免下溢）
//
// 存储（与 LAPACK 的 band storage 思路相同，每条"行/列"占 l+u+1 个槽位）：
//   row_major    : data[i * (l+u+1) + (l + j - i)]      共 m * (l+u+1) 个槽位
//   column_major : data[j * (l+u+1) + (u + i - j)]      共 n * (l+u+1) 个槽位
// 靠近矩阵角落的行/列会有少量未使用槽位，换来 O(1) 的简单下标公式。
#pragma once

#include "detail/structured.hpp"

#include <algorithm>

namespace mublas {

template <class T, class L = row_major, class A = unbounded_array<T>>
class banded_matrix : public matrix_container<banded_matrix<T, L, A>>,
                      public detail::packed_matrix_ops<banded_matrix<T, L, A>> {
    using self_type = banded_matrix<T, L, A>;

public:
    using value_type = T;
    using const_reference = T;
    using reference = detail::element_reference<self_type>;
    using layout_type = L;
    using array_type = A;
    using storage_category = packed_tag;
    using const_closure_type = matrix_reference<const self_type>;
    using closure_type = matrix_reference<self_type>;

    banded_matrix() = default;
    banded_matrix(size_type m, size_type n, size_type lower = 0, size_type upper = 0)
        : m_(m), n_(n), l_(lower), u_(upper), data_(storage_size(m, n, lower, upper), T()) {}
    // 从表达式构造：只取带内元素
    template <class E>
    banded_matrix(const matrix_expression<E>& e, size_type lower = 0, size_type upper = 0)
        : banded_matrix(e().size1(), e().size2(), lower, upper) {
        this->assign(e);
    }
    banded_matrix(const banded_matrix&) = default;
    banded_matrix(banded_matrix&&) noexcept = default;
    banded_matrix& operator=(const banded_matrix&) = default;
    banded_matrix& operator=(banded_matrix&&) noexcept = default;

    // 安全赋值：保持当前带宽
    template <class E>
    banded_matrix& operator=(const matrix_expression<E>& e) {
        self_type temp(e, l_, u_);
        swap(temp);
        return *this;
    }

    size_type size1() const { return m_; }
    size_type size2() const { return n_; }
    size_type lower() const { return l_; }
    size_type upper() const { return u_; }
    const A& data() const { return data_; }
    A& data() { return data_; }

    bool in_band(size_type i, size_type j) const { return j + l_ >= i && i + u_ >= j; }
    size_type address(size_type i, size_type j) const {
        const size_type w = l_ + u_ + 1;
        if constexpr (is_row_major_v<L>)
            return i * w + (l_ + j - i);
        else
            return j * w + (u_ + i - j);
    }

    T get(size_type i, size_type j) const {
        MUBLAS_CHECK_INDEX(i, m_);
        MUBLAS_CHECK_INDEX(j, n_);
        return in_band(i, j) ? data_[address(i, j)] : T();
    }
    void set(size_type i, size_type j, const T& v) {
        MUBLAS_CHECK_INDEX(i, m_);
        MUBLAS_CHECK_INDEX(j, n_);
        if (in_band(i, j))
            data_[address(i, j)] = v;
        else
            detail::check_structural_write(v, T());
    }
    template <class Fn>
    void for_each_free(Fn&& fn) const {
        // 按布局顺序，只遍历带内部分
        if constexpr (is_row_major_v<L>) {
            for (size_type i = 0; i < m_; ++i)
                for (size_type j = row_begin(i); j < row_end(i); ++j) fn(i, j);
        } else {
            for (size_type j = 0; j < n_; ++j)
                for (size_type i = col_begin(j); i < col_end(j); ++i) fn(i, j);
        }
    }

    T operator()(size_type i, size_type j) const { return get(i, j); }
    reference operator()(size_type i, size_type j) { return reference(*this, i, j); }

    // 第 i 行的带内列区间 [row_begin, row_end)，第 j 列的带内行区间 [col_begin, col_end)
    size_type row_begin(size_type i) const { return i > l_ ? i - l_ : 0; }
    size_type row_end(size_type i) const { return std::min(n_, i + u_ + 1); }
    size_type col_begin(size_type j) const { return j > u_ ? j - u_ : 0; }
    size_type col_end(size_type j) const { return std::min(m_, j + l_ + 1); }

    template <class Fn>
    void visit_row(size_type i, Fn&& f) const {
        for (size_type j = row_begin(i); j < row_end(i); ++j) f(j, get(i, j));
    }
    template <class Fn>
    void visit_col(size_type j, Fn&& f) const {
        for (size_type i = col_begin(j); i < col_end(j); ++i) f(i, get(i, j));
    }

    void resize(size_type m, size_type n, size_type lower, size_type upper, bool preserve = true) {
        self_type temp(m, n, lower, upper);
        if (preserve)
            for_each_free([&](size_type i, size_type j) {
                if (i < m && j < n && temp.in_band(i, j)) temp.set(i, j, get(i, j));
            });
        swap(temp);
    }
    void clear() {
        for (size_type k = 0; k < data_.size(); ++k) data_[k] = T();
    }
    void swap(banded_matrix& o) {
        std::swap(m_, o.m_);
        std::swap(n_, o.n_);
        std::swap(l_, o.l_);
        std::swap(u_, o.u_);
        data_.swap(o.data_);
    }

private:
    static size_type storage_size(size_type m, size_type n, size_type l, size_type u) {
        return (is_row_major_v<L> ? m : n) * (l + u + 1);
    }

    size_type m_ = 0, n_ = 0, l_ = 0, u_ = 0;
    A data_;
};

// ===========================================================================
// diagonal_matrix：l = u = 0 的带状矩阵（与 Boost 一样通过继承实现）
// ===========================================================================
template <class T, class L = row_major, class A = unbounded_array<T>>
class diagonal_matrix : public banded_matrix<T, L, A> {
    using base = banded_matrix<T, L, A>;

public:
    diagonal_matrix() = default;
    explicit diagonal_matrix(size_type n) : base(n, n, 0, 0) {}
    diagonal_matrix(size_type m, size_type n) : base(m, n, 0, 0) {}
    template <class E>
    diagonal_matrix(const matrix_expression<E>& e) : base(e, 0, 0) {}

    template <class E>
    diagonal_matrix& operator=(const matrix_expression<E>& e) {
        base::operator=(e);
        return *this;
    }
};

// ===========================================================================
// banded_adaptor<M>：把 M 看作带宽 (l, u) 的带状矩阵；带外读为 0，带内读写底层矩阵
// ===========================================================================
template <class M>
class banded_adaptor : public matrix_expression<banded_adaptor<M>>,
                       public detail::packed_matrix_ops<banded_adaptor<M>> {
    using self_type = banded_adaptor<M>;
    using plain_type = std::remove_const_t<M>;
    using data_closure = detail::select_closure_t<M>;

public:
    using matrix_type = M;
    using value_type = typename plain_type::value_type;
    using const_reference = value_type;
    using reference = std::conditional_t<std::is_const_v<M>, const_reference, detail::element_reference<self_type>>;
    using layout_type = detail::layout_of_t<plain_type>;
    using storage_category = packed_tag;
    using const_closure_type = banded_adaptor;
    using closure_type = banded_adaptor;

    banded_adaptor(M& m, size_type lower = 0, size_type upper = 0) : data_(m), l_(lower), u_(upper) {}
    banded_adaptor(const banded_adaptor&) = default;

    banded_adaptor& operator=(const banded_adaptor& a) {
        matrix<value_type> temp(a);
        return this->assign(temp);
    }
    template <class E>
    banded_adaptor& operator=(const matrix_expression<E>& e) {
        matrix<value_type> temp(e);
        return this->assign(temp);
    }

    size_type size1() const { return data_.size1(); }
    size_type size2() const { return data_.size2(); }
    size_type lower() const { return l_; }
    size_type upper() const { return u_; }
    const data_closure& data() const { return data_; }

    bool in_band(size_type i, size_type j) const { return j + l_ >= i && i + u_ >= j; }

    value_type get(size_type i, size_type j) const {
        MUBLAS_CHECK_INDEX(i, size1());
        MUBLAS_CHECK_INDEX(j, size2());
        return in_band(i, j) ? value_type(data_(i, j)) : value_type();
    }
    void set(size_type i, size_type j, const value_type& v) {
        MUBLAS_CHECK_INDEX(i, size1());
        MUBLAS_CHECK_INDEX(j, size2());
        if (in_band(i, j))
            data_(i, j) = v;
        else
            detail::check_structural_write(v, value_type());
    }
    template <class Fn>
    void for_each_free(Fn&& fn) const {
        detail::for_each_index<layout_type>(size1(), size2(), [&](size_type i, size_type j) {
            if (in_band(i, j)) fn(i, j);
        });
    }

    value_type operator()(size_type i, size_type j) const { return get(i, j); }
    reference operator()(size_type i, size_type j) {
        if constexpr (std::is_const_v<M>)
            return get(i, j);
        else
            return reference(*this, i, j);
    }

    template <class Fn>
    void visit_row(size_type i, Fn&& f) const {
        const size_type e = std::min(size2(), i + u_ + 1);
        for (size_type j = i > l_ ? i - l_ : 0; j < e; ++j) f(j, get(i, j));
    }
    template <class Fn>
    void visit_col(size_type j, Fn&& f) const {
        const size_type e = std::min(size1(), j + l_ + 1);
        for (size_type i = j > u_ ? j - u_ : 0; i < e; ++i) f(i, get(i, j));
    }

private:
    data_closure data_;
    size_type l_, u_;
};

}  // namespace mublas
