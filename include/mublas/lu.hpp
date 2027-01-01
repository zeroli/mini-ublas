// lu.hpp —— LU 分解（部分主元）、回代、行列式、求逆
//
//   permutation_matrix<T = size_type>     主元向量（LAPACK 的 ipiv），初始为 pm(i) = i
//   swap_rows(pm, v | M)                   按主元向量交换向量分量 / 矩阵行：得到 P·v / P·M
//   lu_factorize(A)                        无主元 A = L U（原地）
//   lu_factorize<NB>(A, pm)                部分主元 P A = L U（原地，分块右视算法）
//   lu_substitute(LU, b | B)               解 L U x = b（无主元版本）
//   lu_substitute(LU, pm, b | B)           解 A x = b（P A = L U）
//   lu_substitute(b, LU, pm)               解 xᵀ A = bᵀ
//   lu_determinant(LU, pm) / determinant(A)
//   inverse(A)
//
// 存储约定（与 LAPACK getrf / Boost.uBLAS 一致）：分解后 A 的严格下三角保存 L 的
// 非对角部分（L 的对角线为 1，不存储），上三角（含对角线）保存 U。
// 返回值：0 表示成功；k + 1 表示 U(k, k) == 0（矩阵奇异），分解仍会完成。
#pragma once

#include "blas.hpp"
#include "matrix.hpp"
#include "matrix_proxy.hpp"
#include "triangular.hpp"
#include "vector.hpp"

#include <algorithm>
#include <utility>

namespace mublas {

// ===========================================================================
// permutation_matrix：并不是真正的"置换矩阵"，而是一串行交换记录：
//   第 i 步把第 i 行与第 pm(i) 行交换（pm(i) >= i）。
// 于是 P = P_{n-1} ··· P_1 P_0，其中 P_i 是交换 (i, pm(i)) 的初等置换矩阵。
// 这种表示只需 n 个整数，且应用 P 或 Pᵀ 都是 O(n)。
// ===========================================================================
template <class T = size_type, class A = unbounded_array<T>>
class permutation_matrix : public vector<T, A> {
    using base_type = vector<T, A>;

public:
    using base_type::operator=;

    permutation_matrix() = default;
    explicit permutation_matrix(size_type n) : base_type(n) {
        for (size_type i = 0; i < n; ++i) (*this)(i) = T(i);
    }
};

namespace detail {

template <class M>
void swap_matrix_rows(M& m, size_type r1, size_type r2) {
    using T = typename std::remove_reference_t<M>::value_type;
    for (size_type c = 0; c < m.size2(); ++c) {
        T t = m(r1, c);
        m(r1, c) = T(m(r2, c));
        m(r2, c) = t;
    }
}

template <class V>
void swap_vector_elements(V& v, size_type r1, size_type r2) {
    using T = typename std::remove_reference_t<V>::value_type;
    T t = v(r1);
    v(r1) = T(v(r2));
    v(r2) = t;
}

// 按相反顺序应用交换：得到 Pᵀ v
template <class PM, class V>
void swap_rows_reverse(const PM& pm, V& v) {
    for (size_type i = pm.size(); i-- > 0;)
        if (size_type(pm(i)) != i) swap_vector_elements(v, i, size_type(pm(i)));
}

}  // namespace detail

// P v
template <class PM, class V, std::enable_if_t<detail::is_vector_expression_v<V>, int> = 0>
void swap_rows(const PM& pm, V&& v) {
    for (size_type i = 0; i < pm.size(); ++i)
        if (size_type(pm(i)) != i) detail::swap_vector_elements(v, i, size_type(pm(i)));
}
// P M
template <class PM, class M, std::enable_if_t<detail::is_matrix_expression_v<M>, int> = 0>
void swap_rows(const PM& pm, M&& m) {
    for (size_type i = 0; i < pm.size(); ++i)
        if (size_type(pm(i)) != i) detail::swap_matrix_rows(m, i, size_type(pm(i)));
}

namespace detail {

// 面板分解（非分块，"右视" rank-1 更新）：对 A 的列 [k0, k1) 做部分主元 LU。
// 行交换作用于整行（包括面板左侧已分解部分和右侧尚未处理部分），
// 因此调用方不必再补做交换。消元只更新面板内部 [k0, k1) 列，右侧留给分块更新。
template <class M, class PM>
size_type lu_panel(M& a, PM& pm, size_type k0, size_type k1) {
    using T = typename std::remove_reference_t<M>::value_type;
    const size_type m = a.size1();
    size_type singular_at = 0;
    for (size_type j = k0; j < k1; ++j) {
        // 选主元：第 j 列中 |·| 最大的元素（复数按 |re| + |im|，与 LAPACK i?amax 一致）
        size_type p = j;
        auto best = type_traits<T>::norm_1(T(a(j, j)));
        for (size_type i = j + 1; i < m; ++i) {
            const auto v = type_traits<T>::norm_1(T(a(i, j)));
            if (v > best) {
                best = v;
                p = i;
            }
        }
        pm(j) = typename PM::value_type(p);
        if (p != j) swap_matrix_rows(a, j, p);

        const T d = a(j, j);
        if (d == T()) {
            // 整列为零：跳过消元，记录第一个奇异位置
            if (singular_at == 0) singular_at = j + 1;
            continue;
        }
        for (size_type i = j + 1; i < m; ++i) a(i, j) = T(a(i, j)) / d;
        for (size_type i = j + 1; i < m; ++i) {
            const T l = a(i, j);
            if (l == T()) continue;
            for (size_type c = j + 1; c < k1; ++c) a(i, c) = T(a(i, c)) - l * T(a(j, c));
        }
    }
    return singular_at;
}

}  // namespace detail

// 无主元 LU：A = L U。首个主元为零时返回其位置 + 1（此后的列不再消元）
template <class M, std::enable_if_t<detail::is_matrix_expression_v<M>, int> = 0>
size_type lu_factorize(M&& a) {
    using T = typename std::remove_reference_t<M>::value_type;
    const size_type m = a.size1(), n = a.size2(), kmax = std::min(m, n);
    size_type singular_at = 0;
    for (size_type j = 0; j < kmax; ++j) {
        const T d = a(j, j);
        if (d == T()) {
            if (singular_at == 0) singular_at = j + 1;
            continue;
        }
        for (size_type i = j + 1; i < m; ++i) {
            const T l = T(a(i, j)) / d;
            a(i, j) = l;
            if (l == T()) continue;
            for (size_type c = j + 1; c < n; ++c) a(i, c) = T(a(i, c)) - l * T(a(j, c));
        }
    }
    return singular_at;
}

// 部分主元 LU：P A = L U，分块右视算法（LAPACK getrf）：
//
//   对每个宽度为 NB 的列面板 [k0, k1)：
//     1. 面板分解：A[k0:m, k0:k1] = P_k · L_panel · U11        （lu_panel，O(m·NB²)）
//     2. 计算 U12：  A[k0:k1, k1:n] = L11⁻¹ · A[k0:k1, k1:n]     （单位下三角求解）
//     3. 更新 A22：  A[k1:m, k1:n] -= L21 · U12                 （GEMM，占全部 flop 的绝大部分）
//
// 第 3 步调用第 11 步的分块打包 GEMM，所以大矩阵的 LU 几乎和 GEMM 一样快。
// NB = 1 时退化为经典的逐列消元。
template <size_type NB = 64, class M, class PM, std::enable_if_t<detail::is_matrix_expression_v<M>, int> = 0>
size_type lu_factorize(M&& a, PM& pm) {
    static_assert(NB > 0, "block size must be positive");
    using T = typename std::remove_reference_t<M>::value_type;
    const size_type m = a.size1(), n = a.size2(), kmax = std::min(m, n);
    MUBLAS_CHECK(pm.size() >= kmax, bad_size, "permutation_matrix is too small");
    size_type singular_at = 0;
    for (size_type k0 = 0; k0 < kmax; k0 += NB) {
        const size_type k1 = std::min(kmax, k0 + NB);
        const size_type s = detail::lu_panel(a, pm, k0, k1);
        if (singular_at == 0 && s != 0) singular_at = s;
        if (k1 < n) {
            auto u12 = subrange(a, k0, k1, k1, n);
            inplace_solve(subrange(a, k0, k1, k0, k1), u12, unit_lower());
            if (k1 < m) {
                auto a22 = subrange(a, k1, m, k1, n);
                detail::gemm(a22, T(-1), subrange(a, k1, m, k0, k1), u12);
            }
        }
    }
    return singular_at;
}

// ---- 回代 -------------------------------------------------------------------

// L U x = b
template <class M, class V, std::enable_if_t<detail::is_vector_expression_v<V>, int> = 0>
void lu_substitute(const M& lu, V&& b) {
    inplace_solve(lu, b, unit_lower());
    inplace_solve(lu, b, upper());
}
// L U X = B：多右端项走分块三角求解（第 11 步的 blocked_trsm，内部用 GEMM）
template <class M, class B, std::enable_if_t<detail::is_matrix_expression_v<B>, int> = 0>
void lu_substitute(const M& lu, B&& b) {
    detail::blocked_trsm<unit_lower>(lu, b);
    detail::blocked_trsm<upper>(lu, b);
}
// A x = b，其中 P A = L U：先 b <- P b，再解 L U x = P b
template <class M, class PM, class V, std::enable_if_t<detail::is_matrix_expression_v<M>, int> = 0>
void lu_substitute(const M& lu, const PM& pm, V&& b) {
    swap_rows(pm, b);
    lu_substitute(lu, std::forward<V>(b));
}
// xᵀ A = bᵀ：A = Pᵀ L U  =>  (xᵀ Pᵀ) L U = bᵀ
//   先解 zᵀ U = bᵀ，再解 yᵀ L = zᵀ，最后 x = Pᵀ y（按相反顺序应用交换）
template <class V, class M, class PM, std::enable_if_t<detail::is_vector_expression_v<V>, int> = 0>
void lu_substitute(V&& b, const M& lu, const PM& pm) {
    inplace_solve(b, lu, upper());
    inplace_solve(b, lu, unit_lower());
    detail::swap_rows_reverse(pm, b);
}

// ---- 行列式与逆 --------------------------------------------------------------

// det(A) = det(Pᵀ) · Π U(i, i)，每次真实的行交换使符号取反
template <class M, class PM>
auto lu_determinant(const M& lu, const PM& pm) {
    using T = typename M::value_type;
    MUBLAS_CHECK(lu.size1() == lu.size2(), bad_size, "determinant requires a square matrix");
    T d(1);
    for (size_type i = 0; i < lu.size1(); ++i) {
        d *= T(lu(i, i));
        if (size_type(pm(i)) != i) d = -d;
    }
    return d;
}

template <class E>
typename E::value_type determinant(const matrix_expression<E>& e) {
    matrix<typename E::value_type> lu(e);
    MUBLAS_CHECK(lu.size1() == lu.size2(), bad_size, "determinant requires a square matrix");
    permutation_matrix<> pm(lu.size1());
    lu_factorize(lu, pm);  // 奇异时某个 U(i, i) 为 0，乘积自然为 0
    return lu_determinant(lu, pm);
}

// A⁻¹：解 A X = I。实际计算中应尽量用 lu_substitute 直接解方程而不是求逆
template <class E>
matrix<typename E::value_type> inverse(const matrix_expression<E>& e) {
    using T = typename E::value_type;
    matrix<T> lu(e);
    MUBLAS_CHECK(lu.size1() == lu.size2(), bad_size, "inverse requires a square matrix");
    const size_type n = lu.size1();
    permutation_matrix<> pm(n);
    MUBLAS_CHECK(lu_factorize(lu, pm) == 0, singular, "matrix is singular");
    matrix<T> x = identity_matrix<T>(n);
    lu_substitute(lu, pm, x);
    return x;
}

}  // namespace mublas
