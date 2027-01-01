// matrix_expression.hpp —— 矩阵表达式节点与运算符
//
//   matrix_unary1<E, F>            逐元素一元：-m, conj(m), real(m), imag(m)
//   matrix_unary2<E, F>            转置类：trans(m) = m^T, herm(m) = conj(m)^T
//   matrix_binary<E1, E2, F>       逐元素二元：m1 + m2, m1 - m2, element_prod, element_div
//   matrix_binary_scalar1/2        s * m, m * s, m / s
//   matrix_vector_binary1/2        prod(m, v), prod(v, m), prec_prod（第 8 步）
//   vector_matrix_binary           outer_prod(u, v)（第 8 步）
//   matrix_matrix_binary           prod(m1, m2), prec_prod（第 11 步）
//
// 文件中部还有矩阵范数 norm_1 / norm_inf / norm_frobenius（第 7 步）。
//
// 每个节点除 operator()(i, j) 外还实现 visit_row / visit_col，把"结构感知遍历"
// 沿表达式树向下传递：例如 trans(m).visit_row(i) 就是 m.visit_col(i)。
#pragma once

#include "expression.hpp"
#include "vector_expression.hpp"

#include <utility>
#include <vector>

namespace mublas {

namespace detail {

// 归并两条"按下标递增"的稀疏序列：并集上的每个下标调用一次 f(k, F(a_k, b_k))，缺失侧取 0
template <class F, class V1, class V2, class Fn>
void merge_sparse(const std::vector<std::pair<size_type, V1>>& a, const std::vector<std::pair<size_type, V2>>& b,
                  Fn&& f) {
    size_type p = 0, q = 0;
    while (p < a.size() || q < b.size()) {
        if (q == b.size() || (p < a.size() && a[p].first < b[q].first)) {
            f(a[p].first, F::apply(a[p].second, V2()));
            ++p;
        } else if (p == a.size() || b[q].first < a[p].first) {
            f(b[q].first, F::apply(V1(), b[q].second));
            ++q;
        } else {
            f(a[p].first, F::apply(a[p].second, b[q].second));
            ++p;
            ++q;
        }
    }
}

}  // namespace detail

// ===========================================================================
// matrix_unary1<E, F>：r(i, j) = F(e(i, j))，结构与 e 相同
// ===========================================================================
template <class E, class F>
class matrix_unary1 : public matrix_expression<matrix_unary1<E, F>> {
    using closure_e = typename E::const_closure_type;

public:
    using value_type = typename F::result_type;
    using const_reference = value_type;
    using reference = value_type;
    using storage_category = typename E::storage_category;
    using const_closure_type = matrix_unary1;
    using closure_type = matrix_unary1;

    explicit matrix_unary1(const E& e) : e_(e) {}

    size_type size1() const { return e_.size1(); }
    size_type size2() const { return e_.size2(); }
    const_reference operator()(size_type i, size_type j) const { return F::apply(e_(i, j)); }

    template <class Fn>
    void visit_row(size_type i, Fn&& f) const {
        e_.visit_row(i, [&](size_type j, const auto& v) { f(j, F::apply(v)); });
    }
    template <class Fn>
    void visit_col(size_type j, Fn&& f) const {
        e_.visit_col(j, [&](size_type i, const auto& v) { f(i, F::apply(v)); });
    }

private:
    closure_e e_;
};

// ===========================================================================
// matrix_unary2<E, F>：r(i, j) = F(e(j, i))  —— 转置；行访问变为列访问
// ===========================================================================
template <class E, class F>
class matrix_unary2 : public matrix_expression<matrix_unary2<E, F>> {
    using closure_e = typename E::const_closure_type;

public:
    using value_type = typename F::result_type;
    using const_reference = value_type;
    using reference = value_type;
    using storage_category = typename E::storage_category;
    using const_closure_type = matrix_unary2;
    using closure_type = matrix_unary2;

    explicit matrix_unary2(const E& e) : e_(e) {}

    size_type size1() const { return e_.size2(); }
    size_type size2() const { return e_.size1(); }
    const_reference operator()(size_type i, size_type j) const { return F::apply(e_(j, i)); }

    template <class Fn>
    void visit_row(size_type i, Fn&& f) const {
        e_.visit_col(i, [&](size_type j, const auto& v) { f(j, F::apply(v)); });
    }
    template <class Fn>
    void visit_col(size_type j, Fn&& f) const {
        e_.visit_row(j, [&](size_type i, const auto& v) { f(i, F::apply(v)); });
    }

    const closure_e& expression() const { return e_; }

private:
    closure_e e_;
};

// ===========================================================================
// matrix_binary<E1, E2, F>：r(i, j) = F(e1(i, j), e2(i, j))
// ===========================================================================
template <class E1, class E2, class F>
class matrix_binary : public matrix_expression<matrix_binary<E1, E2, F>> {
    using closure_e1 = typename E1::const_closure_type;
    using closure_e2 = typename E2::const_closure_type;
    using value1 = typename E1::value_type;
    using value2 = typename E2::value_type;

public:
    using value_type = typename F::result_type;
    using const_reference = value_type;
    using reference = value_type;
    using storage_category = binary_storage_t<typename E1::storage_category, typename E2::storage_category>;
    using const_closure_type = matrix_binary;
    using closure_type = matrix_binary;

    matrix_binary(const E1& e1, const E2& e2) : e1_(e1), e2_(e2) {
        MUBLAS_CHECK_SIZE(e1.size1(), e2.size1());
        MUBLAS_CHECK_SIZE(e1.size2(), e2.size2());
    }

    size_type size1() const { return e1_.size1(); }
    size_type size2() const { return e1_.size2(); }
    const_reference operator()(size_type i, size_type j) const { return F::apply(e1_(i, j), e2_(i, j)); }

    // 稠密：逐个求值；结构化/稀疏：分别收集两侧的结构非零元后归并
    template <class Fn>
    void visit_row(size_type i, Fn&& f) const {
        if constexpr (is_dense_v<storage_category>) {
            for (size_type j = 0; j < size2(); ++j) f(j, (*this)(i, j));
        } else {
            std::vector<std::pair<size_type, value1>> a;
            std::vector<std::pair<size_type, value2>> b;
            e1_.visit_row(i, [&](size_type j, const value1& v) { a.emplace_back(j, v); });
            e2_.visit_row(i, [&](size_type j, const value2& v) { b.emplace_back(j, v); });
            detail::merge_sparse<F>(a, b, f);
        }
    }
    template <class Fn>
    void visit_col(size_type j, Fn&& f) const {
        if constexpr (is_dense_v<storage_category>) {
            for (size_type i = 0; i < size1(); ++i) f(i, (*this)(i, j));
        } else {
            std::vector<std::pair<size_type, value1>> a;
            std::vector<std::pair<size_type, value2>> b;
            e1_.visit_col(j, [&](size_type i, const value1& v) { a.emplace_back(i, v); });
            e2_.visit_col(j, [&](size_type i, const value2& v) { b.emplace_back(i, v); });
            detail::merge_sparse<F>(a, b, f);
        }
    }

private:
    closure_e1 e1_;
    closure_e2 e2_;
};

// ===========================================================================
// matrix_binary_scalar1<T1, E2, F>：r(i, j) = F(s, e(i, j))
// ===========================================================================
template <class T1, class E2, class F>
class matrix_binary_scalar1 : public matrix_expression<matrix_binary_scalar1<T1, E2, F>> {
    using closure_e = typename E2::const_closure_type;

public:
    using value_type = typename F::result_type;
    using const_reference = value_type;
    using reference = value_type;
    using storage_category = typename E2::storage_category;
    using const_closure_type = matrix_binary_scalar1;
    using closure_type = matrix_binary_scalar1;

    matrix_binary_scalar1(const T1& s, const E2& e) : s_(s), e_(e) {}

    size_type size1() const { return e_.size1(); }
    size_type size2() const { return e_.size2(); }
    const_reference operator()(size_type i, size_type j) const { return F::apply(s_, e_(i, j)); }

    template <class Fn>
    void visit_row(size_type i, Fn&& f) const {
        e_.visit_row(i, [&](size_type j, const auto& v) { f(j, F::apply(s_, v)); });
    }
    template <class Fn>
    void visit_col(size_type j, Fn&& f) const {
        e_.visit_col(j, [&](size_type i, const auto& v) { f(i, F::apply(s_, v)); });
    }

private:
    T1 s_;
    closure_e e_;
};

// ===========================================================================
// matrix_binary_scalar2<E1, T2, F>：r(i, j) = F(e(i, j), s)
// ===========================================================================
template <class E1, class T2, class F>
class matrix_binary_scalar2 : public matrix_expression<matrix_binary_scalar2<E1, T2, F>> {
    using closure_e = typename E1::const_closure_type;

public:
    using value_type = typename F::result_type;
    using const_reference = value_type;
    using reference = value_type;
    using storage_category = typename E1::storage_category;
    using const_closure_type = matrix_binary_scalar2;
    using closure_type = matrix_binary_scalar2;

    matrix_binary_scalar2(const E1& e, const T2& s) : e_(e), s_(s) {}

    size_type size1() const { return e_.size1(); }
    size_type size2() const { return e_.size2(); }
    const_reference operator()(size_type i, size_type j) const { return F::apply(e_(i, j), s_); }

    template <class Fn>
    void visit_row(size_type i, Fn&& f) const {
        e_.visit_row(i, [&](size_type j, const auto& v) { f(j, F::apply(v, s_)); });
    }
    template <class Fn>
    void visit_col(size_type j, Fn&& f) const {
        e_.visit_col(j, [&](size_type i, const auto& v) { f(i, F::apply(v, s_)); });
    }

private:
    closure_e e_;
    T2 s_;
};

// ===========================================================================
// 运算符与函数
// ===========================================================================
template <class E>
auto operator-(const matrix_expression<E>& e) {
    return matrix_unary1<E, scalar_negate<typename E::value_type>>(e());
}
template <class E>
auto conj(const matrix_expression<E>& e) {
    return matrix_unary1<E, scalar_conj<typename E::value_type>>(e());
}
template <class E>
auto real(const matrix_expression<E>& e) {
    return matrix_unary1<E, scalar_real<typename E::value_type>>(e());
}
template <class E>
auto imag(const matrix_expression<E>& e) {
    return matrix_unary1<E, scalar_imag<typename E::value_type>>(e());
}
template <class E>
auto trans(const matrix_expression<E>& e) {
    return matrix_unary2<E, scalar_identity<typename E::value_type>>(e());
}
template <class E>
auto herm(const matrix_expression<E>& e) {
    return matrix_unary2<E, scalar_conj<typename E::value_type>>(e());
}

template <class E1, class E2>
auto operator+(const matrix_expression<E1>& e1, const matrix_expression<E2>& e2) {
    using F = scalar_plus<typename E1::value_type, typename E2::value_type>;
    return matrix_binary<E1, E2, F>(e1(), e2());
}
template <class E1, class E2>
auto operator-(const matrix_expression<E1>& e1, const matrix_expression<E2>& e2) {
    using F = scalar_minus<typename E1::value_type, typename E2::value_type>;
    return matrix_binary<E1, E2, F>(e1(), e2());
}
template <class E1, class E2>
auto element_prod(const matrix_expression<E1>& e1, const matrix_expression<E2>& e2) {
    using F = scalar_multiplies<typename E1::value_type, typename E2::value_type>;
    return matrix_binary<E1, E2, F>(e1(), e2());
}
template <class E1, class E2>
auto element_div(const matrix_expression<E1>& e1, const matrix_expression<E2>& e2) {
    using F = scalar_divides<typename E1::value_type, typename E2::value_type>;
    return matrix_binary<E1, E2, F>(e1(), e2());
}

template <class T1, class E2, class = std::enable_if_t<is_scalar_type_v<T1>>>
auto operator*(const T1& s, const matrix_expression<E2>& e) {
    using F = scalar_multiplies<T1, typename E2::value_type>;
    return matrix_binary_scalar1<T1, E2, F>(s, e());
}
template <class E1, class T2, class = std::enable_if_t<is_scalar_type_v<T2>>>
auto operator*(const matrix_expression<E1>& e, const T2& s) {
    using F = scalar_multiplies<typename E1::value_type, T2>;
    return matrix_binary_scalar2<E1, T2, F>(e(), s);
}
template <class E1, class T2, class = std::enable_if_t<is_scalar_type_v<T2>>>
auto operator/(const matrix_expression<E1>& e, const T2& s) {
    using F = scalar_divides<typename E1::value_type, T2>;
    return matrix_binary_scalar2<E1, T2, F>(e(), s);
}

// ===========================================================================
// 矩阵范数（诱导范数 + Frobenius 范数），都通过访问者遍历，结构化/稀疏矩阵只看非零元
//   norm_1(m)          max_j Σ_i |m_ij|     （最大列和）
//   norm_inf(m)        max_i Σ_j |m_ij|     （最大行和）
//   norm_frobenius(m)  sqrt(Σ |m_ij|²)      （带缩放）
// ===========================================================================
template <class E>
typename type_traits<typename E::value_type>::real_type norm_1(const matrix_expression<E>& ae) {
    using T = typename E::value_type;
    using R = typename type_traits<T>::real_type;
    const E& e = ae();
    R m(0);
    for (size_type j = 0; j < e.size2(); ++j) {
        R s(0);
        e.visit_col(j, [&](size_type, const auto& v) { s += type_traits<T>::type_abs(v); });
        m = std::max(m, s);
    }
    return m;
}

template <class E>
typename type_traits<typename E::value_type>::real_type norm_inf(const matrix_expression<E>& ae) {
    using T = typename E::value_type;
    using R = typename type_traits<T>::real_type;
    const E& e = ae();
    R m(0);
    for (size_type i = 0; i < e.size1(); ++i) {
        R s(0);
        e.visit_row(i, [&](size_type, const auto& v) { s += type_traits<T>::type_abs(v); });
        m = std::max(m, s);
    }
    return m;
}

template <class E>
typename type_traits<typename E::value_type>::real_type norm_frobenius(const matrix_expression<E>& ae) {
    using R = typename type_traits<typename E::value_type>::real_type;
    const E& e = ae();
    detail::scaled_ssq<R> acc;
    for (size_type i = 0; i < e.size1(); ++i) e.visit_row(i, [&](size_type, const auto& v) { acc.add_value(v); });
    return acc.result();
}

// ===========================================================================
// 矩阵-向量乘积（BLAS Level 2 的表达式形式）
//
//   matrix_vector_binary1<M, V, Acc>   prod(A, x)      r(i) = Σ_j A(i,j) x(j)
//   matrix_vector_binary2<V, M, Acc>   prod(x, A)      r(j) = Σ_i x(i) A(i,j)   即 xᵀA
//   vector_matrix_binary<V1, V2, F>    outer_prod(x,y) r(i,j) = x(i) y(j)
//
// 与逐元素节点不同，r(i) 不再是 O(1) 的：它是一次长度为 n 的内积。
// 这里用 visit_row / visit_col 做内积，所以 A 是带状/三角/稀疏矩阵时只访问结构非零元。
//
// Acc 是累加类型：prod 用 value_type，prec_prod 用 precision_type（long double）。
// ===========================================================================
template <class E1, class E2, class Acc>
class matrix_vector_binary1 : public vector_expression<matrix_vector_binary1<E1, E2, Acc>> {
    using closure_e1 = typename E1::const_closure_type;
    using closure_e2 = typename E2::const_closure_type;

public:
    using value_type = promote_t<typename E1::value_type, typename E2::value_type>;
    using const_reference = value_type;
    using reference = value_type;
    using storage_category = dense_tag;
    using const_closure_type = matrix_vector_binary1;
    using closure_type = matrix_vector_binary1;
    using const_iterator = indexed_iterator<const matrix_vector_binary1, value_type>;
    using iterator = const_iterator;

    matrix_vector_binary1(const E1& e1, const E2& e2) : e1_(e1), e2_(e2) { MUBLAS_CHECK_SIZE(e1.size2(), e2.size()); }

    size_type size() const { return e1_.size1(); }
    value_type operator()(size_type i) const {
        Acc s = Acc();
        e1_.visit_row(i, [&](size_type j, const auto& a) { s += Acc(a) * Acc(e2_(j)); });
        return value_type(s);
    }

    const_iterator begin() const { return const_iterator(*this, 0); }
    const_iterator end() const { return const_iterator(*this, size()); }

    const closure_e1& expression1() const { return e1_; }
    const closure_e2& expression2() const { return e2_; }

private:
    closure_e1 e1_;
    closure_e2 e2_;
};

template <class E1, class E2, class Acc>
class matrix_vector_binary2 : public vector_expression<matrix_vector_binary2<E1, E2, Acc>> {
    using closure_e1 = typename E1::const_closure_type;
    using closure_e2 = typename E2::const_closure_type;

public:
    using value_type = promote_t<typename E1::value_type, typename E2::value_type>;
    using const_reference = value_type;
    using reference = value_type;
    using storage_category = dense_tag;
    using const_closure_type = matrix_vector_binary2;
    using closure_type = matrix_vector_binary2;
    using const_iterator = indexed_iterator<const matrix_vector_binary2, value_type>;
    using iterator = const_iterator;

    matrix_vector_binary2(const E1& e1, const E2& e2) : e1_(e1), e2_(e2) { MUBLAS_CHECK_SIZE(e1.size(), e2.size1()); }

    size_type size() const { return e2_.size2(); }
    value_type operator()(size_type j) const {
        Acc s = Acc();
        e2_.visit_col(j, [&](size_type i, const auto& a) { s += Acc(e1_(i)) * Acc(a); });
        return value_type(s);
    }

    const_iterator begin() const { return const_iterator(*this, 0); }
    const_iterator end() const { return const_iterator(*this, size()); }

    const closure_e1& expression1() const { return e1_; }
    const closure_e2& expression2() const { return e2_; }

private:
    closure_e1 e1_;
    closure_e2 e2_;
};

// r(i, j) = F(e1(i), e2(j))。第 i 行的结构非零元就是 e2 的存储元素，第 j 列就是 e1 的存储元素。
template <class E1, class E2, class F>
class vector_matrix_binary : public matrix_expression<vector_matrix_binary<E1, E2, F>> {
    using closure_e1 = typename E1::const_closure_type;
    using closure_e2 = typename E2::const_closure_type;

public:
    using value_type = typename F::result_type;
    using const_reference = value_type;
    using reference = value_type;
    // 两侧都稠密才是稠密；否则结构非零元是两侧非零元的"笛卡尔积"，按稀疏处理
    using storage_category = std::conditional_t<is_dense_v<typename E1::storage_category> &&
                                                    is_dense_v<typename E2::storage_category>,
                                                dense_tag, sparse_tag>;
    using const_closure_type = vector_matrix_binary;
    using closure_type = vector_matrix_binary;

    vector_matrix_binary(const E1& e1, const E2& e2) : e1_(e1), e2_(e2) {}

    size_type size1() const { return e1_.size(); }
    size_type size2() const { return e2_.size(); }
    value_type operator()(size_type i, size_type j) const { return F::apply(e1_(i), e2_(j)); }

    template <class Fn>
    void visit_row(size_type i, Fn&& f) const {
        const auto a = e1_(i);
        detail::for_each_stored(e2_, [&](size_type j, const auto& b) { f(j, F::apply(a, b)); });
    }
    template <class Fn>
    void visit_col(size_type j, Fn&& f) const {
        const auto b = e2_(j);
        detail::for_each_stored(e1_, [&](size_type i, const auto& a) { f(i, F::apply(a, b)); });
    }

private:
    closure_e1 e1_;
    closure_e2 e2_;
};

template <class E1, class E2>
auto prod(const matrix_expression<E1>& m, const vector_expression<E2>& v) {
    using T = promote_t<typename E1::value_type, typename E2::value_type>;
    return matrix_vector_binary1<E1, E2, T>(m(), v());
}
template <class E1, class E2>
auto prod(const vector_expression<E1>& v, const matrix_expression<E2>& m) {
    using T = promote_t<typename E1::value_type, typename E2::value_type>;
    return matrix_vector_binary2<E1, E2, T>(v(), m());
}
template <class E1, class E2>
auto prec_prod(const matrix_expression<E1>& m, const vector_expression<E2>& v) {
    using T = promote_t<typename E1::value_type, typename E2::value_type>;
    return matrix_vector_binary1<E1, E2, typename type_traits<T>::precision_type>(m(), v());
}
template <class E1, class E2>
auto prec_prod(const vector_expression<E1>& v, const matrix_expression<E2>& m) {
    using T = promote_t<typename E1::value_type, typename E2::value_type>;
    return matrix_vector_binary2<E1, E2, typename type_traits<T>::precision_type>(v(), m());
}

// outer_prod(x, y) = x yᵀ（不取共轭；x yᴴ 请写 outer_prod(x, conj(y))）
template <class E1, class E2>
auto outer_prod(const vector_expression<E1>& e1, const vector_expression<E2>& e2) {
    using F = scalar_multiplies<typename E1::value_type, typename E2::value_type>;
    return vector_matrix_binary<E1, E2, F>(e1(), e2());
}

// ===========================================================================
// 矩阵-矩阵乘积（第 11 步）
//
//   matrix_matrix_binary<M1, M2, Acc>   prod(A, B)   r(i,j) = Σ_k A(i,k) B(k,j)
//
// 与 Boost 一样，prod(A, B) 是惰性的：每读一个元素就做一次长度为 k 的内积。
//   C = prod(A, B);            // 逐元素求值：n² 次内积，O(n³)，但没有分块、没有打包，缓存不友好
//   C(0, 0) = prod(A, B)(0,0); // 只算一个元素：O(k)
// 需要高性能时请用 axpy_prod / block_prod（operation.hpp）或 blas_3::gmm（blas.hpp）。
// ===========================================================================
template <class E1, class E2, class Acc>
class matrix_matrix_binary : public matrix_expression<matrix_matrix_binary<E1, E2, Acc>> {
    using closure_e1 = typename E1::const_closure_type;
    using closure_e2 = typename E2::const_closure_type;

public:
    using value_type = promote_t<typename E1::value_type, typename E2::value_type>;
    using const_reference = value_type;
    using reference = value_type;
    using storage_category = dense_tag;
    using const_closure_type = matrix_matrix_binary;
    using closure_type = matrix_matrix_binary;

    matrix_matrix_binary(const E1& e1, const E2& e2) : e1_(e1), e2_(e2) { MUBLAS_CHECK_SIZE(e1.size2(), e2.size1()); }

    size_type size1() const { return e1_.size1(); }
    size_type size2() const { return e2_.size2(); }
    value_type operator()(size_type i, size_type j) const {
        Acc s = Acc();
        e1_.visit_row(i, [&](size_type k, const auto& a) { s += Acc(a) * Acc(e2_(k, j)); });
        return value_type(s);
    }

    const closure_e1& expression1() const { return e1_; }
    const closure_e2& expression2() const { return e2_; }

private:
    closure_e1 e1_;
    closure_e2 e2_;
};

template <class E1, class E2>
auto prod(const matrix_expression<E1>& a, const matrix_expression<E2>& b) {
    using T = promote_t<typename E1::value_type, typename E2::value_type>;
    return matrix_matrix_binary<E1, E2, T>(a(), b());
}
template <class E1, class E2>
auto prec_prod(const matrix_expression<E1>& a, const matrix_expression<E2>& b) {
    using T = promote_t<typename E1::value_type, typename E2::value_type>;
    return matrix_matrix_binary<E1, E2, typename type_traits<T>::precision_type>(a(), b());
}

}  // namespace mublas
