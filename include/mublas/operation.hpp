// operation.hpp —— 显式指定算法的乘积（对应 Boost 的 boost/numeric/ublas/operation.hpp）
//
// prod(A, x) / prod(A, B) 是惰性表达式，按"点积形式"逐元素求值。Boost 另外提供了几个
// **立即求值**、并且让用户选择循环顺序的函数：
//
//   axpy_prod(A, x, y, init)   y (=|+=) A x      列 axpy 形式：y += A(:, j) · x(j)
//   axpy_prod(x, A, y, init)   y (=|+=) xᵀ A     行 axpy 形式：y += x(i) · A(i, :)
//   axpy_prod(A, B, C, init)   C (=|+=) A B      行 axpy 形式：C(i, :) += A(i, k) · B(k, :)
//   opb_prod(A, B, C, init)    C (=|+=) A B      外积形式：    C += A(:, k) · B(k, :)
//   block_prod<M, BS>(A, B)    返回 M = A B      分块 + 打包（detail::gemm_blocked）
//
// init = true 时先把目标清零（"="），false 时累加（"+="）。
// 这些函数直接写入目标，**不检查别名**（相当于总是 noalias），y / C 不能与输入重叠。
// 所有"形式"都通过访问者遍历，因此对稀疏/结构化矩阵只触及结构非零元。
#pragma once

#include "detail/gemm_kernel.hpp"
#include "matrix.hpp"
#include "vector.hpp"

namespace mublas {
namespace detail {

template <class V>
void zero_vector(V& v) {
    using T = typename std::remove_reference_t<V>::value_type;
    for (size_type i = 0; i < v.size(); ++i) v(i) = T();
}
template <class M>
void zero_matrix(M& m) {
    using P = std::remove_cv_t<std::remove_reference_t<M>>;
    using T = typename P::value_type;
    matrix_assign_scalar<scalar_assign>(m, T());
}

}  // namespace detail

// y = A x：对每个 j，把第 j 列乘以 x(j) 加到 y 上（x(j) == 0 的列整列跳过）
template <class E1, class E2, class V>
V&& axpy_prod(const matrix_expression<E1>& ae, const vector_expression<E2>& xe, V&& y, bool init = true) {
    const E1& a = ae();
    const E2& x = xe();
    using T = typename std::remove_reference_t<V>::value_type;
    MUBLAS_CHECK_SIZE(a.size2(), x.size());
    MUBLAS_CHECK_SIZE(y.size(), a.size1());
    if (init) detail::zero_vector(y);
    for (size_type j = 0; j < a.size2(); ++j) {
        const T xj = T(x(j));
        if (xj == T()) continue;
        a.visit_col(j, [&](size_type i, const auto& v) { y(i) += T(v) * xj; });
    }
    return std::forward<V>(y);
}

// y = xᵀ A：对每个 i，把第 i 行乘以 x(i) 加到 y 上
template <class E1, class E2, class V>
V&& axpy_prod(const vector_expression<E1>& xe, const matrix_expression<E2>& ae, V&& y, bool init = true) {
    const E1& x = xe();
    const E2& a = ae();
    using T = typename std::remove_reference_t<V>::value_type;
    MUBLAS_CHECK_SIZE(x.size(), a.size1());
    MUBLAS_CHECK_SIZE(y.size(), a.size2());
    if (init) detail::zero_vector(y);
    for (size_type i = 0; i < a.size1(); ++i) {
        const T xi = T(x(i));
        if (xi == T()) continue;
        a.visit_row(i, [&](size_type j, const auto& v) { y(j) += xi * T(v); });
    }
    return std::forward<V>(y);
}

// C = A B：行 axpy 形式（适合行主序 / 按行压缩的稀疏矩阵）
template <class E1, class E2, class M>
M&& axpy_prod(const matrix_expression<E1>& a, const matrix_expression<E2>& b, M&& c, bool init = true) {
    using T = typename std::remove_reference_t<M>::value_type;
    if (init) detail::zero_matrix(c);
    detail::gemm_visit(c, T(1), a, b);
    return std::forward<M>(c);
}

// C = A B：外积形式 C = Σ_k A(:, k) B(k, :)（适合 A 列主序、B 行主序）
template <class E1, class E2, class M>
M&& opb_prod(const matrix_expression<E1>& ae, const matrix_expression<E2>& be, M&& c, bool init = true) {
    const E1& a = ae();
    const E2& b = be();
    using T = typename std::remove_reference_t<M>::value_type;
    MUBLAS_CHECK_SIZE(a.size2(), b.size1());
    MUBLAS_CHECK_SIZE(c.size1(), a.size1());
    MUBLAS_CHECK_SIZE(c.size2(), b.size2());
    if (init) detail::zero_matrix(c);
    for (size_type k = 0; k < a.size2(); ++k)
        a.visit_col(k, [&](size_type i, const auto& av) {
            const T s = T(av);
            if (s == T()) return;
            b.visit_row(k, [&](size_type j, const auto& bv) { c(i, j) += s * T(bv); });
        });
    return std::forward<M>(c);
}

// M = A B：分块 + 打包内核，BS 为块大小（MC = NC = round_up(BS, 4)，KC = BS）
template <class M, size_type BS = 64, class E1, class E2>
M block_prod(const matrix_expression<E1>& a, const matrix_expression<E2>& b) {
    using T = typename M::value_type;
    M r(a().size1(), b().size2());
    detail::zero_matrix(r);
    detail::gemm_blocked<detail::square_gemm_blocking<BS>>(r, T(1), a, b);
    return r;
}

}  // namespace mublas
