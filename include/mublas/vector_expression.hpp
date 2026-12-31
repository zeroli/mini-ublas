// vector_expression.hpp —— 向量表达式节点与运算符
//
//   vector_unary<E, F>            -e, conj(e), real(e), imag(e), herm(e)
//   vector_binary<E1, E2, F>      e1 + e2, e1 - e2, element_prod, element_div
//   vector_binary_scalar1<T, E, F> s * e
//   vector_binary_scalar2<E, T, F> e * s, e / s
//
// 所有节点都只保存操作数的闭包（容器 -> 引用，节点 -> 值拷贝），
// 构造时只做尺寸检查，不做任何计算；元素在被 operator()(i) 访问时才计算。
#pragma once

#include "expression.hpp"

namespace mublas {

namespace detail {

// 包装一个子迭代器，对 *it 施加函数对象 fn —— 稀疏结构经过一元运算后保持不变
template <class It, class Fn>
class transform_iterator {
public:
    using iterator_category = std::forward_iterator_tag;
    using value_type = decltype(std::declval<const Fn&>()(*std::declval<It>()));
    using difference_type = std::ptrdiff_t;
    using reference = value_type;
    using pointer = void;

    transform_iterator() = default;
    transform_iterator(It it, Fn fn) : it_(it), fn_(fn) {}

    value_type operator*() const { return fn_(*it_); }
    size_type index() const { return it_.index(); }
    transform_iterator& operator++() { ++it_; return *this; }
    transform_iterator operator++(int) { auto t = *this; ++it_; return t; }
    friend bool operator==(const transform_iterator& a, const transform_iterator& b) { return a.it_ == b.it_; }
    friend bool operator!=(const transform_iterator& a, const transform_iterator& b) { return a.it_ != b.it_; }

private:
    It it_{};
    Fn fn_{};
};

}  // namespace detail

// ===========================================================================
// vector_unary<E, F>：r(i) = F(e(i))
// ===========================================================================
template <class E, class F>
class vector_unary : public vector_expression<vector_unary<E, F>> {
    using closure_e = typename E::const_closure_type;

    struct apply_fn {
        typename F::result_type operator()(const typename E::value_type& x) const { return F::apply(x); }
    };

public:
    using value_type = typename F::result_type;
    using const_reference = value_type;
    using reference = value_type;
    using storage_category = typename E::storage_category;
    using const_closure_type = vector_unary;
    using closure_type = vector_unary;
    using const_iterator = detail::transform_iterator<typename closure_e::const_iterator, apply_fn>;
    using iterator = const_iterator;

    explicit vector_unary(const E& e) : e_(e) {}

    size_type size() const { return e_.size(); }
    const_reference operator()(size_type i) const { return F::apply(e_(i)); }
    const_reference operator[](size_type i) const { return (*this)(i); }

    const_iterator begin() const { return const_iterator(e_.begin(), apply_fn{}); }
    const_iterator end() const { return const_iterator(e_.end(), apply_fn{}); }

    const closure_e& expression() const { return e_; }

private:
    closure_e e_;
};

// ===========================================================================
// vector_binary<E1, E2, F>：r(i) = F(e1(i), e2(i))
// 稠密情形使用 indexed_iterator；两侧都稀疏时的归并迭代器在第 12 步加入。
// ===========================================================================
template <class E1, class E2, class F>
class vector_binary : public vector_expression<vector_binary<E1, E2, F>> {
    using closure_e1 = typename E1::const_closure_type;
    using closure_e2 = typename E2::const_closure_type;

public:
    using value_type = typename F::result_type;
    using const_reference = value_type;
    using reference = value_type;
    using storage_category = binary_storage_t<typename E1::storage_category, typename E2::storage_category>;
    using const_closure_type = vector_binary;
    using closure_type = vector_binary;
    using const_iterator = indexed_iterator<const vector_binary, const_reference>;
    using iterator = const_iterator;

    vector_binary(const E1& e1, const E2& e2) : e1_(e1), e2_(e2) { MUBLAS_CHECK_SIZE(e1.size(), e2.size()); }

    size_type size() const { return e1_.size(); }
    const_reference operator()(size_type i) const { return F::apply(e1_(i), e2_(i)); }
    const_reference operator[](size_type i) const { return (*this)(i); }

    const_iterator begin() const { return const_iterator(*this, 0); }
    const_iterator end() const { return const_iterator(*this, size()); }

    const closure_e1& expression1() const { return e1_; }
    const closure_e2& expression2() const { return e2_; }

private:
    closure_e1 e1_;
    closure_e2 e2_;
};

// ===========================================================================
// vector_binary_scalar1<T1, E2, F>：r(i) = F(s, e(i))   —— s * v
// ===========================================================================
template <class T1, class E2, class F>
class vector_binary_scalar1 : public vector_expression<vector_binary_scalar1<T1, E2, F>> {
    using closure_e = typename E2::const_closure_type;

    struct apply_fn {
        T1 s;
        typename F::result_type operator()(const typename E2::value_type& x) const { return F::apply(s, x); }
    };

public:
    using value_type = typename F::result_type;
    using const_reference = value_type;
    using reference = value_type;
    using storage_category = typename E2::storage_category;
    using const_closure_type = vector_binary_scalar1;
    using closure_type = vector_binary_scalar1;
    using const_iterator = detail::transform_iterator<typename closure_e::const_iterator, apply_fn>;
    using iterator = const_iterator;

    vector_binary_scalar1(const T1& s, const E2& e) : s_(s), e_(e) {}

    size_type size() const { return e_.size(); }
    const_reference operator()(size_type i) const { return F::apply(s_, e_(i)); }
    const_reference operator[](size_type i) const { return (*this)(i); }

    const_iterator begin() const { return const_iterator(e_.begin(), apply_fn{s_}); }
    const_iterator end() const { return const_iterator(e_.end(), apply_fn{s_}); }

private:
    T1 s_;
    closure_e e_;
};

// ===========================================================================
// vector_binary_scalar2<E1, T2, F>：r(i) = F(e(i), s)   —— v * s, v / s
// ===========================================================================
template <class E1, class T2, class F>
class vector_binary_scalar2 : public vector_expression<vector_binary_scalar2<E1, T2, F>> {
    using closure_e = typename E1::const_closure_type;

    struct apply_fn {
        T2 s;
        typename F::result_type operator()(const typename E1::value_type& x) const { return F::apply(x, s); }
    };

public:
    using value_type = typename F::result_type;
    using const_reference = value_type;
    using reference = value_type;
    using storage_category = typename E1::storage_category;
    using const_closure_type = vector_binary_scalar2;
    using closure_type = vector_binary_scalar2;
    using const_iterator = detail::transform_iterator<typename closure_e::const_iterator, apply_fn>;
    using iterator = const_iterator;

    vector_binary_scalar2(const E1& e, const T2& s) : e_(e), s_(s) {}

    size_type size() const { return e_.size(); }
    const_reference operator()(size_type i) const { return F::apply(e_(i), s_); }
    const_reference operator[](size_type i) const { return (*this)(i); }

    const_iterator begin() const { return const_iterator(e_.begin(), apply_fn{s_}); }
    const_iterator end() const { return const_iterator(e_.end(), apply_fn{s_}); }

private:
    closure_e e_;
    T2 s_;
};

// ===========================================================================
// 运算符与函数：只负责"拼装"表达式类型
// ===========================================================================
template <class E>
auto operator-(const vector_expression<E>& e) {
    return vector_unary<E, scalar_negate<typename E::value_type>>(e());
}
template <class E>
auto conj(const vector_expression<E>& e) {
    return vector_unary<E, scalar_conj<typename E::value_type>>(e());
}
template <class E>
auto real(const vector_expression<E>& e) {
    return vector_unary<E, scalar_real<typename E::value_type>>(e());
}
template <class E>
auto imag(const vector_expression<E>& e) {
    return vector_unary<E, scalar_imag<typename E::value_type>>(e());
}
// 对向量而言 trans 是恒等变换、herm 是共轭（与 Boost 一致）
template <class E>
auto trans(const vector_expression<E>& e) {
    return vector_unary<E, scalar_identity<typename E::value_type>>(e());
}
template <class E>
auto herm(const vector_expression<E>& e) {
    return conj(e);
}

template <class E1, class E2>
auto operator+(const vector_expression<E1>& e1, const vector_expression<E2>& e2) {
    using F = scalar_plus<typename E1::value_type, typename E2::value_type>;
    return vector_binary<E1, E2, F>(e1(), e2());
}
template <class E1, class E2>
auto operator-(const vector_expression<E1>& e1, const vector_expression<E2>& e2) {
    using F = scalar_minus<typename E1::value_type, typename E2::value_type>;
    return vector_binary<E1, E2, F>(e1(), e2());
}
// 逐元素乘 / 除（Hadamard 积）
template <class E1, class E2>
auto element_prod(const vector_expression<E1>& e1, const vector_expression<E2>& e2) {
    using F = scalar_multiplies<typename E1::value_type, typename E2::value_type>;
    return vector_binary<E1, E2, F>(e1(), e2());
}
template <class E1, class E2>
auto element_div(const vector_expression<E1>& e1, const vector_expression<E2>& e2) {
    using F = scalar_divides<typename E1::value_type, typename E2::value_type>;
    return vector_binary<E1, E2, F>(e1(), e2());
}

template <class T1, class E2, class = std::enable_if_t<is_scalar_type_v<T1>>>
auto operator*(const T1& s, const vector_expression<E2>& e) {
    using F = scalar_multiplies<T1, typename E2::value_type>;
    return vector_binary_scalar1<T1, E2, F>(s, e());
}
template <class E1, class T2, class = std::enable_if_t<is_scalar_type_v<T2>>>
auto operator*(const vector_expression<E1>& e, const T2& s) {
    using F = scalar_multiplies<typename E1::value_type, T2>;
    return vector_binary_scalar2<E1, T2, F>(e(), s);
}
template <class E1, class T2, class = std::enable_if_t<is_scalar_type_v<T2>>>
auto operator/(const vector_expression<E1>& e, const T2& s) {
    using F = scalar_divides<typename E1::value_type, T2>;
    return vector_binary_scalar2<E1, T2, F>(e(), s);
}

}  // namespace mublas
