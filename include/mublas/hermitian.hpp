// hermitian.hpp —— 厄米（Hermitian）矩阵与厄米适配器
//
//   hermitian_matrix<T, TRI, L, A>   packed 存储 TRI 三角；另一半由 H(i, j) = conj(H(j, i)) 得到
//   hermitian_adaptor<M, TRI>         把 M 的 TRI 三角看作厄米矩阵（只读）
//
// 与对称矩阵的区别：
//   * 写 H(i, j)（i, j 不在存储三角）时，实际存入 conj(v)；
//   * 对角元必须是实数：写入虚部非零的对角元抛出 external_logic；
//   * 乘以非实数标量会破坏厄米性，因此 H *= complex(0, 1) 抛出 external_logic。
// 对实数类型 T，厄米矩阵就是对称矩阵。
#pragma once

#include "detail/structured.hpp"

namespace mublas {

template <class T, class TRI = lower, class L = row_major, class A = unbounded_array<T>>
class hermitian_matrix : public matrix_container<hermitian_matrix<T, TRI, L, A>>,
                         public detail::packed_matrix_ops<hermitian_matrix<T, TRI, L, A>> {
    static_assert(!TRI::is_unit && !TRI::is_strict, "hermitian_matrix: TRI must be lower or upper");
    using self_type = hermitian_matrix<T, TRI, L, A>;
    using traits = type_traits<T>;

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

    hermitian_matrix() = default;
    explicit hermitian_matrix(size_type n) : n_(n), data_(TRI::packed_size(n), T()) {}
    hermitian_matrix(size_type m, size_type n) : hermitian_matrix(n) {
        MUBLAS_CHECK(m == n, bad_size, "hermitian_matrix must be square");
    }
    template <class E>
    hermitian_matrix(const matrix_expression<E>& e) : hermitian_matrix(e().size1(), e().size2()) {
        this->assign(e);
    }
    hermitian_matrix(const hermitian_matrix&) = default;
    hermitian_matrix(hermitian_matrix&&) noexcept = default;
    hermitian_matrix& operator=(const hermitian_matrix&) = default;
    hermitian_matrix& operator=(hermitian_matrix&&) noexcept = default;

    template <class E>
    hermitian_matrix& operator=(const matrix_expression<E>& e) {
        self_type temp(e);
        swap(temp);
        return *this;
    }

    size_type size1() const { return n_; }
    size_type size2() const { return n_; }
    const A& data() const { return data_; }
    A& data() { return data_; }

    T get(size_type i, size_type j) const {
        MUBLAS_CHECK_INDEX(i, n_);
        MUBLAS_CHECK_INDEX(j, n_);
        if (TRI::in_storage(i, j)) return data_[TRI::template element<L>(i, j, n_)];
        return traits::conj(data_[TRI::template element<L>(j, i, n_)]);
    }
    void set(size_type i, size_type j, const T& v) {
        MUBLAS_CHECK_INDEX(i, n_);
        MUBLAS_CHECK_INDEX(j, n_);
        if (i == j) MUBLAS_CHECK(traits::imag(v) == 0, external_logic, "hermitian diagonal must be real");
        if (TRI::in_storage(i, j))
            data_[TRI::template element<L>(i, j, n_)] = v;
        else
            data_[TRI::template element<L>(j, i, n_)] = traits::conj(v);
    }
    template <class Fn>
    void for_each_free(Fn&& fn) const {
        detail::for_each_index<L>(n_, n_, [&](size_type i, size_type j) {
            if (TRI::in_storage(i, j)) fn(i, j);
        });
    }
    template <class F, class S>
    void check_scalar(const S& t) const {
        if constexpr (F::kind == assign_kind::multiplicative)
            MUBLAS_CHECK(type_traits<S>::imag(t) == 0, external_logic,
                         "scaling a hermitian matrix by a non-real scalar");
    }

    T operator()(size_type i, size_type j) const { return get(i, j); }
    reference operator()(size_type i, size_type j) { return reference(*this, i, j); }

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
    void swap(hermitian_matrix& m) {
        std::swap(n_, m.n_);
        data_.swap(m.data_);
    }

private:
    size_type n_ = 0;
    A data_;
};

// ===========================================================================
// hermitian_adaptor<M, TRI>：只读视图。
//   (i, j) 在 TRI 三角：M(i, j)；否则 conj(M(j, i))；对角元取实部（保证结果确实是厄米的）
// ===========================================================================
template <class M, class TRI = lower>
class hermitian_adaptor : public matrix_expression<hermitian_adaptor<M, TRI>> {
    static_assert(!TRI::is_unit && !TRI::is_strict, "hermitian_adaptor: TRI must be lower or upper");
    using plain_type = std::remove_const_t<M>;
    using data_closure = typename plain_type::const_closure_type;
    using traits = type_traits<typename plain_type::value_type>;

public:
    using matrix_type = M;
    using value_type = typename plain_type::value_type;
    using const_reference = value_type;
    using reference = value_type;
    using triangular_type = TRI;
    using storage_category = packed_tag;
    using const_closure_type = hermitian_adaptor;
    using closure_type = hermitian_adaptor;

    explicit hermitian_adaptor(const M& m) : data_(m) {
        MUBLAS_CHECK(m.size1() == m.size2(), bad_size, "hermitian_adaptor requires a square matrix");
    }

    size_type size1() const { return data_.size1(); }
    size_type size2() const { return data_.size2(); }

    value_type operator()(size_type i, size_type j) const {
        if (i == j) return value_type(traits::real(data_(i, i)));
        return TRI::in_storage(i, j) ? value_type(data_(i, j)) : traits::conj(data_(j, i));
    }

private:
    data_closure data_;
};

}  // namespace mublas
