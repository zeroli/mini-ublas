// cholesky.hpp —— Cholesky 分解 A = L Lᴴ（A 为实对称 / 复厄米正定矩阵）
//
//   cholesky_factorize<NB>(A)      原地分解：A 的下三角变为 L，严格上三角被置零。
//                                  只读取 A 的下三角（上三角内容无关紧要）。
//                                  返回 0 表示成功；k + 1 表示第 k 个主元 <= 0（非正定）。
//   cholesky_solve(L, b | B)       解 L Lᴴ x = b（原地）
//
// 与 LU 相比：不需要选主元（正定性保证主元 > 0），计算量减半（n³/3 对 2n³/3），
// 而且数值上总是稳定的。
#pragma once

#include "blas.hpp"
#include "matrix.hpp"
#include "matrix_proxy.hpp"
#include "triangular.hpp"

#include <algorithm>
#include <cmath>

namespace mublas {
namespace detail {

// 对角块 A[k0:k1, k0:k1] 的非分块 Cholesky（Cholesky–Crout，按列）：
//   L(j, j) = sqrt(A(j, j) - Σ_{k<j} |L(j, k)|²)
//   L(i, j) = (A(i, j) - Σ_{k<j} L(i, k) · conj(L(j, k))) / L(j, j)      i > j
// 调用时块左侧的贡献已经由分块更新减掉了，所以求和只在块内 [k0, j) 进行。
template <class M>
size_type cholesky_block(M& a, size_type k0, size_type k1) {
    using T = typename std::remove_reference_t<M>::value_type;
    using R = typename type_traits<T>::real_type;
    using tt = type_traits<T>;
    for (size_type j = k0; j < k1; ++j) {
        R d = tt::real(T(a(j, j)));
        for (size_type k = k0; k < j; ++k) {
            const T l = a(j, k);
            d -= tt::real(l * tt::conj(l));
        }
        if (!(d > R(0))) return j + 1;  // 写成 !(d > 0) 以便 NaN 也被判为失败
        const R ljj = std::sqrt(d);
        a(j, j) = T(ljj);
        for (size_type i = j + 1; i < k1; ++i) {
            T s = a(i, j);
            for (size_type k = k0; k < j; ++k) s -= T(a(i, k)) * tt::conj(T(a(j, k)));
            a(i, j) = s / T(ljj);
        }
    }
    return 0;
}

}  // namespace detail

// 分块右视 Cholesky（LAPACK potrf 的下三角版本）：
//
//   对每个 NB 宽的对角块 [k0, k1)：
//     1. L11 = chol(A11)                                  （cholesky_block）
//     2. L21 = A21 · L11⁻ᴴ   <=>   L21ᴴ = L11⁻¹ · A21ᴴ      （对 A21ᴴ 做下三角求解）
//     3. A22 -= L21 · L21ᴴ                                （GEMM）
//
// 第 3 步 LAPACK 用 herk 只更新下三角；这里为了简单用 GEMM 更新整个 A22（多做一倍 flop），
// 反正上三角最后会被置零。
template <size_type NB = 64, class M, std::enable_if_t<detail::is_matrix_expression_v<M>, int> = 0>
size_type cholesky_factorize(M&& a) {
    static_assert(NB > 0, "block size must be positive");
    using T = typename std::remove_reference_t<M>::value_type;
    const size_type n = a.size1();
    MUBLAS_CHECK(a.size1() == a.size2(), bad_size, "Cholesky factorization requires a square matrix");
    for (size_type k0 = 0; k0 < n; k0 += NB) {
        const size_type k1 = std::min(n, k0 + NB);
        if (const size_type s = detail::cholesky_block(a, k0, k1)) return s;
        if (k1 < n) {
            auto a21 = subrange(a, k1, n, k0, k1);
            matrix<T> l21h = herm(a21);
            detail::blocked_trsm<lower>(subrange(a, k0, k1, k0, k1), l21h);
            noalias(a21) = herm(l21h);
            auto a22 = subrange(a, k1, n, k1, n);
            detail::gemm(a22, T(-1), a21, l21h);
        }
    }
    for (size_type i = 0; i < n; ++i)
        for (size_type j = i + 1; j < n; ++j) a(i, j) = T();
    return 0;
}

// L Lᴴ x = b：先解 L y = b，再解 Lᴴ x = y（Lᴴ 是上三角）
template <class M, class V, std::enable_if_t<detail::is_vector_expression_v<V>, int> = 0>
void cholesky_solve(const M& l, V&& b) {
    inplace_solve(l, b, lower());
    inplace_solve(herm(l), b, upper());
}
template <class M, class B, std::enable_if_t<detail::is_matrix_expression_v<B>, int> = 0>
void cholesky_solve(const M& l, B&& b) {
    detail::blocked_trsm<lower>(l, b);
    inplace_solve(herm(l), b, upper());
}

}  // namespace mublas
