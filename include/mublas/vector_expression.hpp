// vector_expression.hpp —— 向量表达式节点与运算符
//
//   vector_unary<E, F>            -e, conj(e), real(e), imag(e), herm(e)
//   vector_binary<E1, E2, F>      e1 + e2, e1 - e2, element_prod, element_div
//   vector_binary_scalar1<T, E, F> s * e
//   vector_binary_scalar2<E, T, F> e * s, e / s
//
// 文件末尾是规约函数：sum、norm_1/2/inf、index_norm_inf、inner_prod、prec_inner_prod。
//
// 所有节点都只保存操作数的闭包（容器 -> 引用，节点 -> 值拷贝），
// 构造时只做尺寸检查，不做任何计算；元素在被 operator()(i) 访问时才计算。
#pragma once

#include "expression.hpp"

#include <algorithm>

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

// 归并迭代器：同时推进两个按下标递增的稀疏迭代器，走两者非零下标的"并集"。
// 某一侧在当前下标没有存储元素时，按零元参与运算：
//   a = {1:2, 4:5}, b = {4:1, 7:3}  ->  a + b 依次给出 (1,2) (4,6) (7,3)
// 这就是 uBLAS 稀疏表达式 "只遍历非零元" 的核心机制。
template <class It1, class It2, class F>
class merge_iterator {
    using value1 = std::decay_t<decltype(*std::declval<It1>())>;
    using value2 = std::decay_t<decltype(*std::declval<It2>())>;

public:
    using iterator_category = std::forward_iterator_tag;
    using value_type = typename F::result_type;
    using difference_type = std::ptrdiff_t;
    using reference = value_type;
    using pointer = void;

    merge_iterator() = default;
    merge_iterator(It1 a, It1 a_end, It2 b, It2 b_end) : a_(a), a_end_(a_end), b_(b), b_end_(b_end) {}

    size_type index() const {
        if (a_ == a_end_) return b_.index();
        if (b_ == b_end_) return a_.index();
        return std::min(a_.index(), b_.index());
    }
    value_type operator*() const {
        const size_type i = index();
        const bool has_a = a_ != a_end_ && a_.index() == i;
        const bool has_b = b_ != b_end_ && b_.index() == i;
        return F::apply(has_a ? value1(*a_) : value1(), has_b ? value2(*b_) : value2());
    }
    merge_iterator& operator++() {
        const size_type i = index();
        if (a_ != a_end_ && a_.index() == i) ++a_;
        if (b_ != b_end_ && b_.index() == i) ++b_;
        return *this;
    }
    merge_iterator operator++(int) { auto t = *this; ++*this; return t; }
    friend bool operator==(const merge_iterator& x, const merge_iterator& y) { return x.a_ == y.a_ && x.b_ == y.b_; }
    friend bool operator!=(const merge_iterator& x, const merge_iterator& y) { return !(x == y); }

private:
    It1 a_{}, a_end_{};
    It2 b_{}, b_end_{};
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
// 稠密情形使用 indexed_iterator 逐下标求值；
// 两侧都稀疏时（storage_category 为 sparse_tag）使用 merge_iterator 只走非零元的并集。
// 注意：对 element_div 这样 F(0, 0) != 0 的运算，稀疏遍历会"跳过" 0/0，
// 与 Boost.uBLAS 的行为相同——稀疏表达式默认假设 F(0, 0) = 0。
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
    using const_iterator = std::conditional_t<
        is_sparse_v<storage_category>,
        detail::merge_iterator<typename closure_e1::const_iterator, typename closure_e2::const_iterator, F>,
        indexed_iterator<const vector_binary, const_reference>>;
    using iterator = const_iterator;

    vector_binary(const E1& e1, const E2& e2) : e1_(e1), e2_(e2) { MUBLAS_CHECK_SIZE(e1.size(), e2.size()); }

    size_type size() const { return e1_.size(); }
    const_reference operator()(size_type i) const { return F::apply(e1_(i), e2_(i)); }
    const_reference operator[](size_type i) const { return (*this)(i); }

    const_iterator begin() const {
        if constexpr (is_sparse_v<storage_category>)
            return const_iterator(e1_.begin(), e1_.end(), e2_.begin(), e2_.end());
        else
            return const_iterator(*this, 0);
    }
    const_iterator end() const {
        if constexpr (is_sparse_v<storage_category>)
            return const_iterator(e1_.end(), e1_.end(), e2_.end(), e2_.end());
        else
            return const_iterator(*this, size());
    }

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

// ===========================================================================
// 规约（reduction）：把向量表达式归约为一个标量。
//
// 所有规约都通过 detail::for_each_stored 遍历元素：稠密表达式遍历全部下标，
// 稀疏表达式（第 12 步）的迭代器只经过非零元，于是规约自动变成 O(nnz)。
//
//   sum(v)            Σ v_i
//   norm_1(v)         Σ |v_i|               （|.| 为复数模长）
//   norm_2(v)         sqrt(Σ |v_i|²)        （带缩放，避免上溢/下溢）
//   norm_2_square(v)  Σ |v_i|²
//   norm_inf(v)       max |v_i|
//   index_norm_inf(v) 第一个取到 max |v_i| 的下标（空向量返回 0）
//   inner_prod(a, b)  Σ a_i b_i             （不取共轭！复数共轭内积请用 inner_prod(conj(a), b)）
//   prec_inner_prod   同上，但用 precision_type（long double）累加
// ===========================================================================
namespace detail {

// 对表达式中"存储的"元素调用 f(index, value)
template <class E, class F>
void for_each_stored(const vector_expression<E>& ae, F&& f) {
    const E& e = ae();
    for (auto it = e.begin(); it != e.end(); ++it) f(it.index(), *it);
}

template <class E>
using real_of_t = typename type_traits<typename E::value_type>::real_type;

// 带缩放的平方和：返回 (scale, ssq) 使得 Σ x² = scale² · ssq。
// 这是参考 BLAS dnrm2 的经典算法：始终用当前最大绝对值做分母，
// 所以中间量都 ≤ 1，不会因为 x² 上溢（如 1e200）或下溢（如 1e-200）而失真。
template <class R>
struct scaled_ssq {
    R scale = R(0);
    R ssq = R(1);
    void add(R a) {
        if (a == R(0)) return;
        if (scale < a) {
            const R r = scale / a;
            ssq = R(1) + ssq * r * r;
            scale = a;
        } else {
            const R r = a / scale;
            ssq += r * r;
        }
    }
    template <class T>
    void add_value(const T& t) {
        using std::abs;
        if constexpr (is_complex_v<T>) {
            add(abs(t.real()));
            add(abs(t.imag()));
        } else {
            add(abs(t));
        }
    }
    R result() const { return scale * std::sqrt(ssq); }
};

}  // namespace detail

template <class E>
typename E::value_type sum(const vector_expression<E>& e) {
    typename E::value_type s = typename E::value_type();
    detail::for_each_stored(e, [&](size_type, const auto& v) { s += v; });
    return s;
}

template <class E>
detail::real_of_t<E> norm_1(const vector_expression<E>& e) {
    using T = typename E::value_type;
    detail::real_of_t<E> s(0);
    detail::for_each_stored(e, [&](size_type, const auto& v) { s += type_traits<T>::type_abs(v); });
    return s;
}

template <class E>
detail::real_of_t<E> norm_2_square(const vector_expression<E>& e) {
    using T = typename E::value_type;
    detail::real_of_t<E> s(0);
    detail::for_each_stored(e, [&](size_type, const auto& v) {
        const auto a = type_traits<T>::type_abs(v);
        s += a * a;
    });
    return s;
}

template <class E>
detail::real_of_t<E> norm_2(const vector_expression<E>& e) {
    detail::scaled_ssq<detail::real_of_t<E>> acc;
    detail::for_each_stored(e, [&](size_type, const auto& v) { acc.add_value(v); });
    return acc.result();
}

template <class E>
detail::real_of_t<E> norm_inf(const vector_expression<E>& e) {
    using T = typename E::value_type;
    detail::real_of_t<E> m(0);
    detail::for_each_stored(e, [&](size_type, const auto& v) { m = std::max(m, type_traits<T>::type_abs(v)); });
    return m;
}

template <class E>
size_type index_norm_inf(const vector_expression<E>& e) {
    using T = typename E::value_type;
    detail::real_of_t<E> m(-1);
    size_type idx = 0;
    detail::for_each_stored(e, [&](size_type i, const auto& v) {
        const auto a = type_traits<T>::type_abs(v);
        // 严格大于：并列时保留第一个（与 BLAS i?amax 一致）
        if (a > m) {
            m = a;
            idx = i;
        }
    });
    return idx;
}

namespace detail {

// Σ a_i b_i，累加类型为 Acc。若某一侧是稀疏/结构化表达式，只遍历它的存储元素。
template <class Acc, class E1, class E2>
Acc inner_prod_impl(const vector_expression<E1>& ae1, const vector_expression<E2>& ae2) {
    const E1& e1 = ae1();
    const E2& e2 = ae2();
    MUBLAS_CHECK_SIZE(e1.size(), e2.size());
    Acc s = Acc();
    if constexpr (!is_dense_v<typename E1::storage_category>) {
        for_each_stored(e1, [&](size_type i, const auto& v) { s += Acc(v) * Acc(e2(i)); });
    } else if constexpr (!is_dense_v<typename E2::storage_category>) {
        for_each_stored(e2, [&](size_type i, const auto& v) { s += Acc(e1(i)) * Acc(v); });
    } else {
        for (size_type i = 0; i < e1.size(); ++i) s += Acc(e1(i)) * Acc(e2(i));
    }
    return s;
}

}  // namespace detail

template <class E1, class E2>
auto inner_prod(const vector_expression<E1>& e1, const vector_expression<E2>& e2) {
    using T = promote_t<typename E1::value_type, typename E2::value_type>;
    return detail::inner_prod_impl<T>(e1, e2);
}

template <class E1, class E2>
auto prec_inner_prod(const vector_expression<E1>& e1, const vector_expression<E2>& e2) {
    using T = promote_t<typename E1::value_type, typename E2::value_type>;
    using P = typename type_traits<T>::precision_type;
    return T(detail::inner_prod_impl<P>(e1, e2));
}

}  // namespace mublas
