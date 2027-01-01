// symmetric.hpp —— 对称矩阵与对称适配器
//
//   symmetric_matrix<T, TRI, L, A>   packed 存储，只保存 TRI（lower / upper）三角，n(n+1)/2 个元素
//   symmetric_adaptor<M, TRI>         把 M 的 TRI 三角"镜像"为对称矩阵（不复制数据）
//
// 对称矩阵的所有元素都是"自由的"：写 S(i, j) 等价于写 S(j, i)，它们共用同一存储位置。
// 从一般矩阵赋值时只读取 TRI 三角部分（投影），另一半被忽略。
#pragma once

#include "detail/structured.hpp"

namespace mublas {

template <class T, class TRI = lower, class L = row_major, class A = unbounded_array<T>>
class symmetric_matrix : public matrix_container<symmetric_matrix<T, TRI, L, A>>,
                         public detail::packed_matrix_ops<symmetric_matrix<T, TRI, L, A>> {
    static_assert(!TRI::is_unit && !TRI::is_strict, "symmetric_matrix: TRI must be lower or upper");
    using self_type = symmetric_matrix<T, TRI, L, A>;

public:
    using value_type = T;
    using const_reference = T;
    using reference = detail::element_reference<self_type>;
    using layout_type = L;
    using triangular_type = TRI;
    using array_type = A;
    using storage_category = packed_tag;
    using const_closure_type = matrix_reference<const self_type>;
    using closure_type = matrix_reference<self_type>;

    symmetric_matrix() = default;
    explicit symmetric_matrix(size_type n) : n_(n), data_(TRI::packed_size(n), T()) {}
    symmetric_matrix(size_type m, size_type n) : symmetric_matrix(n) {
        MUBLAS_CHECK(m == n, bad_size, "symmetric_matrix must be square");
    }
    template <class E>
    symmetric_matrix(const matrix_expression<E>& e) : symmetric_matrix(e().size1(), e().size2()) {
        this->assign(e);
    }
    symmetric_matrix(const symmetric_matrix&) = default;
    symmetric_matrix(symmetric_matrix&&) noexcept = default;
    symmetric_matrix& operator=(const symmetric_matrix&) = default;
    symmetric_matrix& operator=(symmetric_matrix&&) noexcept = default;

    template <class E>
    symmetric_matrix& operator=(const matrix_expression<E>& e) {
        self_type temp(e);
        swap(temp);
        return *this;
    }

    size_type size1() const { return n_; }
    size_type size2() const { return n_; }
    const A& data() const { return data_; }
    A& data() { return data_; }

    // (i, j) 在存储三角中的线性地址；不在则取 (j, i)
    size_type address(size_type i, size_type j) const {
        return TRI::in_storage(i, j) ? TRI::template element<L>(i, j, n_) : TRI::template element<L>(j, i, n_);
    }

    T get(size_type i, size_type j) const {
        MUBLAS_CHECK_INDEX(i, n_);
        MUBLAS_CHECK_INDEX(j, n_);
        return data_[address(i, j)];
    }
    void set(size_type i, size_type j, const T& v) {
        MUBLAS_CHECK_INDEX(i, n_);
        MUBLAS_CHECK_INDEX(j, n_);
        data_[address(i, j)] = v;
    }
    template <class Fn>
    void for_each_free(Fn&& fn) const {
        detail::for_each_index<L>(n_, n_, [&](size_type i, size_type j) {
            if (TRI::in_storage(i, j)) fn(i, j);
        });
    }

    T operator()(size_type i, size_type j) const { return get(i, j); }
    reference operator()(size_type i, size_type j) { return reference(*this, i, j); }

    // 对称矩阵是"满"的：访问者遍历整行/整列（使用基类默认实现即可）

    void resize(size_type n, bool preserve = true) {
        self_type temp(n);
        if (preserve) {
            const size_type k = std::min(n, n_);
            for_each_free([&](size_type i, size_type j) {
                if (i < k && j < k) temp.set(i, j, get(i, j));
            });
        }
        swap(temp);
    }
    void clear() {
        for (size_type k = 0; k < data_.size(); ++k) data_[k] = T();
    }
    void swap(symmetric_matrix& m) {
        std::swap(n_, m.n_);
        data_.swap(m.data_);
    }

private:
    size_type n_ = 0;
    A data_;
};

// ===========================================================================
// symmetric_adaptor<M, TRI>：用 M 的 TRI 三角表示对称矩阵
//   写 (i, j) 时写入底层矩阵中位于 TRI 三角的那个位置
// ===========================================================================
template <class M, class TRI = lower>
class symmetric_adaptor : public matrix_expression<symmetric_adaptor<M, TRI>>,
                          public detail::packed_matrix_ops<symmetric_adaptor<M, TRI>> {
    static_assert(!TRI::is_unit && !TRI::is_strict, "symmetric_adaptor: TRI must be lower or upper");
    using self_type = symmetric_adaptor<M, TRI>;
    using plain_type = std::remove_const_t<M>;
    using data_closure = detail::select_closure_t<M>;

public:
    using matrix_type = M;
    using value_type = typename plain_type::value_type;
    using const_reference = value_type;
    using reference = std::conditional_t<std::is_const_v<M>, const_reference, detail::element_reference<self_type>>;
    using layout_type = detail::layout_of_t<plain_type>;
    using triangular_type = TRI;
    using storage_category = packed_tag;
    using const_closure_type = symmetric_adaptor;
    using closure_type = symmetric_adaptor;

    explicit symmetric_adaptor(M& m) : data_(m) {
        MUBLAS_CHECK(m.size1() == m.size2(), bad_size, "symmetric_adaptor requires a square matrix");
    }
    symmetric_adaptor(const symmetric_adaptor&) = default;

    symmetric_adaptor& operator=(const symmetric_adaptor& a) {
        matrix<value_type> temp(a);
        return this->assign(temp);
    }
    template <class E>
    symmetric_adaptor& operator=(const matrix_expression<E>& e) {
        matrix<value_type> temp(e);
        return this->assign(temp);
    }

    size_type size1() const { return data_.size1(); }
    size_type size2() const { return data_.size2(); }
    const data_closure& data() const { return data_; }

    value_type get(size_type i, size_type j) const { return TRI::in_storage(i, j) ? data_(i, j) : data_(j, i); }
    void set(size_type i, size_type j, const value_type& v) {
        if (TRI::in_storage(i, j))
            data_(i, j) = v;
        else
            data_(j, i) = v;
    }
    template <class Fn>
    void for_each_free(Fn&& fn) const {
        detail::for_each_index<layout_type>(size1(), size2(), [&](size_type i, size_type j) {
            if (TRI::in_storage(i, j)) fn(i, j);
        });
    }

    value_type operator()(size_type i, size_type j) const { return get(i, j); }
    reference operator()(size_type i, size_type j) {
        if constexpr (std::is_const_v<M>)
            return get(i, j);
        else
            return reference(*this, i, j);
    }

private:
    data_closure data_;
};

}  // namespace mublas
