// blas.hpp —— BLAS 风格的例程（与 Boost uBLAS 的 boost/numeric/ublas/blas.hpp 对应）
//
// uBLAS 的核心是表达式模板，BLAS 例程只是它上面的一层"薄包装"：
//   blas_1::axpy(y, a, x)  就是  y.plus_assign(a * x)
// 这一层的价值在于：给熟悉 Fortran BLAS 的人一张"对照表"，
// 说明每个经典例程在表达式模板世界里应该怎样写。
//
// 参数顺序沿用 Boost：**被修改的对象放在前面**（copy(y, x) 表示 y = x），
// 这与 Fortran BLAS（dcopy(n, x, incx, y, incy)）相反。
//
// 本文件按层次分为 blas_1（向量-向量）、blas_2（矩阵-向量，第 8、10 步）、
// blas_3（矩阵-矩阵，第 11 步）三个命名空间。
#pragma once

#include "detail/gemm_kernel.hpp"
#include "matrix.hpp"
#include "triangular.hpp"
#include "vector.hpp"

#include <cmath>
#include <utility>

namespace mublas {

// ===========================================================================
// blas_1：O(n) 的向量-向量运算
// ===========================================================================
namespace blas_1 {

// ---- 规约 ------------------------------------------------------------------

// asum = Σ (|Re x_i| + |Im x_i|)        Fortran: sasum / dasum / scasum / dzasum
// 注意：对复数，BLAS 用 |Re|+|Im| 而不是模长，这比 norm_1（模长之和）便宜（无需开方）
template <class V>
auto asum(const V& v) {
    using T = typename V::value_type;
    typename type_traits<T>::real_type s(0);
    detail::for_each_stored(v, [&](size_type, const auto& x) { s += type_traits<T>::norm_1(x); });
    return s;
}

// amax = max |x_i|                      （与 Boost 一致：返回"值"，即 norm_inf）
template <class V>
auto amax(const V& v) {
    return norm_inf(v);
}

// iamax = argmax (|Re x_i| + |Im x_i|)  Fortran: isamax / idamax / icamax / izamax
// 返回 0 基下标（Fortran 为 1 基）；并列取第一个；空向量返回 0
template <class V>
size_type iamax(const V& v) {
    using T = typename V::value_type;
    typename type_traits<T>::real_type m(-1);
    size_type idx = 0;
    detail::for_each_stored(v, [&](size_type i, const auto& x) {
        const auto a = type_traits<T>::norm_1(x);
        if (a > m) {
            m = a;
            idx = i;
        }
    });
    return idx;
}

// nrm2 = sqrt(Σ |x_i|²)                 Fortran: snrm2 / dnrm2 / scnrm2 / dznrm2
template <class V>
auto nrm2(const V& v) {
    return norm_2(v);
}

// dot = Σ x_i y_i                       Fortran: sdot / ddot / cdotu / zdotu
template <class V1, class V2>
auto dot(const V1& x, const V2& y) {
    return inner_prod(x, y);
}
template <class V1, class V2>
auto dotu(const V1& x, const V2& y) {
    return inner_prod(x, y);
}
// dotc = Σ conj(x_i) y_i               Fortran: cdotc / zdotc
template <class V1, class V2>
auto dotc(const V1& x, const V2& y) {
    return inner_prod(conj(x), y);
}
// sdsdot / dsdot：单精度输入、高精度累加
template <class V1, class V2>
auto prec_dot(const V1& x, const V2& y) {
    return prec_inner_prod(x, y);
}

// ---- 更新 ------------------------------------------------------------------
// 以下函数的第一个参数用转发引用，既可以传容器，也可以传临时视图：
//   blas_1::scal(row(A, 0), 2.0);

// copy: y = x                           Fortran: ?copy（参数顺序相反）
template <class V1, class V2>
V1&& copy(V1&& y, const V2& x) {
    y.assign(x);
    return std::forward<V1>(y);
}

// swap: x <-> y（逐元素交换；两者可以是不同类型，例如矩阵的两行）   Fortran: ?swap
template <class V1, class V2>
void swap(V1&& x, V2&& y) {
    MUBLAS_CHECK_SIZE(x.size(), y.size());
    using T = typename std::remove_reference_t<V1>::value_type;
    for (size_type i = 0; i < x.size(); ++i) {
        T t = x(i);
        x(i) = y(i);
        y(i) = t;
    }
}

// scal: x *= a                          Fortran: ?scal / csscal / zdscal
template <class V, class T>
V&& scal(V&& x, const T& a) {
    x *= a;
    return std::forward<V>(x);
}

// axpy: y += a * x                      Fortran: ?axpy
template <class V1, class T, class V2>
V1&& axpy(V1&& y, const T& a, const V2& x) {
    y.plus_assign(a * x);
    return std::forward<V1>(y);
}

// ---- 平面旋转 -------------------------------------------------------------

// rot: 对 (x, y) 施加平面旋转          Fortran: ?rot / csrot / zdrot
//   [x_i]   [ c  s] [x_i]
//   [y_i] = [-s  c] [y_i]
// 两个新值都依赖两个旧值，所以先把新的 x 求到临时量里（与 Boost 实现相同）
template <class T1, class V1, class T2, class V2>
void rot(const T1& c, V1&& x, const T2& s, V2&& y) {
    using T = promote_t<typename std::remove_reference_t<V1>::value_type,
                        typename std::remove_reference_t<V2>::value_type>;
    vector<T> xt(c * x + s * y);
    y.assign(c * y - s * x);
    x.assign(xt);
}

// rotg: 构造 Givens 旋转（仅实数）      Fortran: srotg / drotg
// 输入 (a, b)，求 c、s 使得
//   [ c  s] [a]   [r]
//   [-s  c] [b] = [0]
// 返回时 a <- r，b <- z（z 用于以后从一个数恢复 c、s，见文档）。
template <class T>
void rotg(T& a, T& b, T& c, T& s) {
    static_assert(!is_complex_v<T>, "rotg: only real types are supported");
    using std::abs;
    const T roe = abs(a) > abs(b) ? a : b;
    const T scale = abs(a) + abs(b);
    T r, z;
    if (scale == T(0)) {
        c = T(1);
        s = T(0);
        r = T(0);
        z = T(0);
    } else {
        // 先除以 scale 再平方，避免 a²+b² 上溢
        const T as = a / scale, bs = b / scale;
        r = scale * std::sqrt(as * as + bs * bs);
        if (roe < T(0)) r = -r;
        c = a / r;
        s = b / r;
        z = T(1);
        if (abs(a) > abs(b)) z = s;
        if (abs(b) >= abs(a) && c != T(0)) z = T(1) / c;
    }
    a = r;
    b = z;
}

// rotm: 施加"修正 Givens 变换" H        Fortran: srotm / drotm
//   [x_i]     [x_i]
//   [y_i] = H [y_i]
// param[0] = flag，param[1..4] = h11, h21, h12, h22（列主序，与 Fortran 相同）
//   flag = -1:  H = [h11 h12; h21 h22]
//   flag =  0:  H = [1   h12; h21   1]
//   flag =  1:  H = [h11   1;  -1 h22]
//   flag = -2:  H = I（什么也不做）
template <class V1, class V2, class T>
void rotm(V1&& x, V2&& y, const T (&param)[5]) {
    static_assert(!is_complex_v<T>, "rotm: only real types are supported");
    MUBLAS_CHECK_SIZE(x.size(), y.size());
    const T flag = param[0];
    if (flag == T(-2)) return;
    T h11, h12, h21, h22;
    if (flag < T(0)) {
        h11 = param[1], h21 = param[2], h12 = param[3], h22 = param[4];
    } else if (flag == T(0)) {
        h11 = T(1), h21 = param[2], h12 = param[3], h22 = T(1);
    } else {
        h11 = param[1], h21 = T(-1), h12 = T(1), h22 = param[4];
    }
    for (size_type i = 0; i < x.size(); ++i) {
        const T w = x(i), z = y(i);
        x(i) = h11 * w + h12 * z;
        y(i) = h21 * w + h22 * z;
    }
}

// rotmg: 构造修正 Givens 变换（仅实数）  Fortran: srotmg / drotmg
// 输入 d1, d2（缩放因子）与向量 (x1, y1)，求 H 使得
//   H [x1; y1] = [x1'; 0]，且 d1·x1² + d2·y1² = d1'·x1'² + d2'·0
// 返回时 d1, d2, x1 被更新，H 编码在 param 中（格式同 rotm）。
// 这样的 H 只需 4 次乘法（普通旋转需要 4 乘 + 开方），且无需开方——这是它存在的意义。
template <class T>
void rotmg(T& d1, T& d2, T& x1, const T& y1, T (&param)[5]) {
    static_assert(!is_complex_v<T>, "rotmg: only real types are supported");
    using std::abs;
    const T gam = T(4096), gamsq = gam * gam, rgamsq = T(1) / gamsq;
    T flag = T(-1), h11 = T(0), h12 = T(0), h21 = T(0), h22 = T(0);

    auto zero_all = [&] {
        flag = T(-1);
        h11 = h12 = h21 = h22 = T(0);
        d1 = d2 = x1 = T(0);
    };

    if (d1 < T(0)) {
        zero_all();
    } else {
        const T p2 = d2 * y1;
        if (p2 == T(0)) {
            param[0] = T(-2);
            return;
        }
        const T p1 = d1 * x1;
        const T q2 = p2 * y1;
        const T q1 = p1 * x1;
        if (abs(q1) > abs(q2)) {
            h21 = -y1 / x1;
            h12 = p2 / p1;
            const T u = T(1) - h12 * h21;
            if (u > T(0)) {
                flag = T(0);
                d1 /= u;
                d2 /= u;
                x1 *= u;
            } else {
                zero_all();  // 只会因舍入误差进入
            }
        } else if (q2 < T(0)) {
            zero_all();
        } else {
            flag = T(1);
            h11 = p1 / p2;
            h22 = x1 / y1;
            const T u = T(1) + h11 * h22;
            const T temp = d2 / u;
            d2 = d1 / u;
            d1 = temp;
            x1 = y1 * u;
        }

        // 把 d1、d2 缩放回 [1/gam², gam²] 区间，防止多次变换后上溢/下溢
        auto make_full = [&] {
            if (flag == T(0)) {
                h11 = T(1);
                h22 = T(1);
            } else {
                h21 = T(-1);
                h12 = T(1);
            }
            flag = T(-1);
        };
        if (d1 != T(0)) {
            while (d1 <= rgamsq || d1 >= gamsq) {
                make_full();
                if (d1 <= rgamsq) {
                    d1 *= gamsq;
                    x1 /= gam;
                    h11 /= gam;
                    h12 /= gam;
                } else {
                    d1 /= gamsq;
                    x1 *= gam;
                    h11 *= gam;
                    h12 *= gam;
                }
            }
        }
        if (d2 != T(0)) {
            while (abs(d2) <= rgamsq || abs(d2) >= gamsq) {
                make_full();
                if (abs(d2) <= rgamsq) {
                    d2 *= gamsq;
                    h21 /= gam;
                    h22 /= gam;
                } else {
                    d2 /= gamsq;
                    h21 *= gam;
                    h22 *= gam;
                }
            }
        }
    }

    if (flag < T(0)) {
        param[1] = h11, param[2] = h21, param[3] = h12, param[4] = h22;
    } else if (flag == T(0)) {
        param[2] = h21, param[3] = h12;
    } else {
        param[1] = h11, param[4] = h22;
    }
    param[0] = flag;
}

}  // namespace blas_1

namespace detail {

// （detail::preferred_layout_t 定义在 detail/matrix_assign.hpp）

// t = A x，按 A 的布局选择"点积形式"或"axpy 形式"
template <class T, class E1, class E2>
vector<T> gemv_kernel(const matrix_expression<E1>& ae, const vector_expression<E2>& ax) {
    const E1& a = ae();
    const E2& x = ax();
    MUBLAS_CHECK_SIZE(a.size2(), x.size());
    vector<T> t(a.size1(), T());
    if constexpr (is_row_major_v<preferred_layout_t<E1>>) {
        // 行主序：t(i) = <A 的第 i 行, x>，内层连续访问一行
        for (size_type i = 0; i < a.size1(); ++i) {
            T s = T();
            a.visit_row(i, [&](size_type j, const auto& v) { s += T(v) * T(x(j)); });
            t(i) = s;
        }
    } else {
        // 列主序：t += x(j) * (A 的第 j 列)，内层连续访问一列；x(j) == 0 时整列跳过
        for (size_type j = 0; j < a.size2(); ++j) {
            const T xj = x(j);
            if (xj == T()) continue;
            a.visit_col(j, [&](size_type i, const auto& v) { t(i) += T(v) * xj; });
        }
    }
    return t;
}

}  // namespace detail

// ===========================================================================
// blas_2：O(n²) 的矩阵-向量运算（第 8 步：一般矩阵；第 10 步：三角、对称、Hermitian）
// ===========================================================================
namespace blas_2 {

// gmv: y = beta * y + alpha * A x          Fortran: ?gemv（以及 ?gbmv，当 A 为带状矩阵时）
// Fortran 的 TRANS 参数在这里用表达式表达：传 trans(A) 或 herm(A) 即可。
// 先把 A x 求到临时量中，所以 y 与 x 可以是同一个向量。
// 与 Fortran 相同：beta == 0 时不读取 y 的旧值（y 中的 NaN 不会传播）。
template <class V, class T1, class T2, class E1, class E2>
V&& gmv(V&& y, const T1& beta, const T2& alpha, const matrix_expression<E1>& a, const vector_expression<E2>& x) {
    using T = promote_t<typename E1::value_type, typename E2::value_type>;
    MUBLAS_CHECK_SIZE(y.size(), a().size1());
    vector<T> t = detail::gemv_kernel<T>(a, x);
    if (beta == T1(0)) {
        y.assign(alpha * t);
    } else {
        if (beta != T1(1)) y *= beta;
        y.plus_assign(alpha * t);
    }
    return std::forward<V>(y);
}

// gr: A += alpha * x yᵀ                     Fortran: sger / dger / cgeru / zgeru
// 先复制 x、y（O(n) 的代价），这样 x、y 可以是 A 的行/列视图，结果仍然正确。
template <class M, class T, class E1, class E2>
M&& gr(M&& a, const T& alpha, const vector_expression<E1>& x, const vector_expression<E2>& y) {
    vector<typename E1::value_type> xt(x);
    vector<typename E2::value_type> yt(y);
    a.plus_assign(outer_prod(alpha * xt, yt));
    return std::forward<M>(a);
}

// grc: A += alpha * x yᴴ                    Fortran: cgerc / zgerc
template <class M, class T, class E1, class E2>
M&& grc(M&& a, const T& alpha, const vector_expression<E1>& x, const vector_expression<E2>& y) {
    return gr(std::forward<M>(a), alpha, x, conj(y));
}

// ---- 三角 ------------------------------------------------------------------
// 三角性质来自 A 的类型（triangular_matrix / triangular_adaptor / banded_matrix ...），
// 访问者只遍历结构非零元，所以同一个函数覆盖了 full / packed / banded 三种 Fortran 变体。

// tmv: x = A x                              Fortran: ?trmv / ?tpmv / ?tbmv
template <class V, class E>
V&& tmv(V&& x, const matrix_expression<E>& a) {
    using T = promote_t<typename E::value_type, typename std::remove_reference_t<V>::value_type>;
    vector<T> t = detail::gemv_kernel<T>(a, x);
    x.assign(t);
    return std::forward<V>(x);
}

// tsv: 解 A x = b，x 覆盖 b                 Fortran: ?trsv / ?tpsv / ?tbsv
// tag 指定使用 A 的哪个三角（lower / upper / unit_lower / unit_upper）
template <class V, class E, class TRI>
V&& tsv(V&& x, const matrix_expression<E>& a, TRI tag) {
    inplace_solve(a, x, tag);
    return std::forward<V>(x);
}

// ---- 对称 / Hermitian 矩阵 × 向量 -------------------------------------------
// smv: y = beta y + alpha A x，A 对称        Fortran: ?symv / ?spmv / ?sbmv
// hmv: 同上，A 为 Hermitian                  Fortran: ?hemv / ?hpmv / ?hbmv
// 对称性由 A 的类型（symmetric_matrix / hermitian_adaptor ...）负责，算法与 gmv 完全相同。
template <class V, class T1, class T2, class E1, class E2>
V&& smv(V&& y, const T1& beta, const T2& alpha, const matrix_expression<E1>& a, const vector_expression<E2>& x) {
    return gmv(std::forward<V>(y), beta, alpha, a, x);
}
template <class V, class T1, class T2, class E1, class E2>
V&& hmv(V&& y, const T1& beta, const T2& alpha, const matrix_expression<E1>& a, const vector_expression<E2>& x) {
    return gmv(std::forward<V>(y), beta, alpha, a, x);
}

// ---- 对称 / Hermitian 秩更新 -------------------------------------------------
// 先把秩 1/2 更新求到稠密临时量中（也就解决了 x 是 A 的行/列时的别名问题），再 plus_assign：
//   * 目标是 symmetric_matrix / hermitian_matrix 时，plus_assign 只更新存储三角（投影）；
//   * 目标是普通 matrix 时，整个矩阵都被更新。
}  // namespace blas_2

namespace detail {
// 数学上 x xᴴ、x yᴴ + y xᴴ 的对角线是实数，但浮点舍入可能留下 ±1e-17 的虚部，
// 而 hermitian_matrix 拒绝非实数对角元。这里显式抹掉。
template <class T>
void force_real_diagonal(matrix<T>& t) {
    if constexpr (is_complex_v<T>)
        for (size_type i = 0; i < std::min(t.size1(), t.size2()); ++i) t(i, i) = T(type_traits<T>::real(t(i, i)));
}
}  // namespace detail

namespace blas_2 {

// sr: A += alpha x xᵀ                        Fortran: ?syr / ?spr
template <class M, class T, class E>
M&& sr(M&& a, const T& alpha, const vector_expression<E>& x) {
    using V = promote_t<T, typename E::value_type>;
    vector<V> xt(x);
    matrix<V> t(outer_prod(alpha * xt, xt));
    a.plus_assign(t);
    return std::forward<M>(a);
}

// hr: A += alpha x xᴴ（alpha 为实数）         Fortran: cher / zher / chpr / zhpr
template <class M, class T, class E>
M&& hr(M&& a, const T& alpha, const vector_expression<E>& x) {
    static_assert(!is_complex_v<T>, "hr: alpha must be real");
    using V = promote_t<T, typename E::value_type>;
    vector<V> xt(x);
    matrix<V> t(outer_prod(alpha * xt, conj(xt)));
    detail::force_real_diagonal(t);
    a.plus_assign(t);
    return std::forward<M>(a);
}

// sr2: A += alpha (x yᵀ + y xᵀ)             Fortran: ?syr2 / ?spr2
template <class M, class T, class E1, class E2>
M&& sr2(M&& a, const T& alpha, const vector_expression<E1>& x, const vector_expression<E2>& y) {
    using V = promote_t<T, promote_t<typename E1::value_type, typename E2::value_type>>;
    vector<V> xt(x), yt(y);
    matrix<V> t(outer_prod(alpha * xt, yt));
    t.plus_assign(outer_prod(alpha * yt, xt));
    a.plus_assign(t);
    return std::forward<M>(a);
}

// hr2: A += alpha x yᴴ + conj(alpha) y xᴴ   Fortran: cher2 / zher2 / chpr2 / zhpr2
template <class M, class T, class E1, class E2>
M&& hr2(M&& a, const T& alpha, const vector_expression<E1>& x, const vector_expression<E2>& y) {
    using V = promote_t<T, promote_t<typename E1::value_type, typename E2::value_type>>;
    vector<V> xt(x), yt(y);
    matrix<V> t(outer_prod(alpha * xt, conj(yt)));
    t.plus_assign(outer_prod(type_traits<T>::conj(alpha) * yt, conj(xt)));
    detail::force_real_diagonal(t);
    a.plus_assign(t);
    return std::forward<M>(a);
}

}  // namespace blas_2

// ===========================================================================
// blas_3：O(n³) 的矩阵-矩阵运算
//
// 所有乘积都先用 detail::gemm 求到稠密临时量 t 中（稠密操作数走分块打包内核，
// 结构化/稀疏操作数走访问者内核），再与目标合并：
//     C = beta·C + t       （beta == 0 时不读取 C 的旧值）
// 目标是 symmetric_matrix / hermitian_matrix / triangular_matrix 时，合并只作用于存储的三角（投影）。
// 经过临时量也意味着 C 可以与 A、B 重叠（例如 gmm(A, 0, 1, A, A) 计算 A²）。
// ===========================================================================
namespace detail {

// t = alpha·A·B
template <class T, class S, class E1, class E2>
matrix<T> gemm_temp(const S& alpha, const matrix_expression<E1>& a, const matrix_expression<E2>& b) {
    matrix<T> t(a().size1(), b().size2(), T());
    gemm(t, T(alpha), a, b);
    return t;
}

// C = beta·C + t
template <class M, class S, class T>
void scale_and_add(M& c, const S& beta, const matrix<T>& t) {
    MUBLAS_CHECK_SIZE(c.size1(), t.size1());
    MUBLAS_CHECK_SIZE(c.size2(), t.size2());
    if (beta == S(0)) {
        c.assign(t);
    } else {
        if (beta != S(1)) c *= beta;
        c.plus_assign(t);
    }
}

// 分块三角求解 A X = B（左侧，B 被 X 覆盖）。以下三角为例，把 A 按 NB 切块：
//   for 每个对角块 k（自上而下）:
//       X_k = A_kk⁻¹ B_k                     小规模的非分块求解（Level 2，O(NB²·nrhs)）
//       B_rest -= A_rest,k · X_k             矩阵乘法（Level 3，走 gemm 分块内核）
// 绝大部分浮点运算落在第二步的 gemm 中，于是求解也享受到了分块内核的缓存效率。
// 上三角时块的顺序反过来（自下而上），更新的是上方的行。
template <class TRI, size_type NB = 64, class E, class M>
void blocked_trsm(const matrix_expression<E>& ae, M& b) {
    using T = typename std::remove_reference_t<M>::value_type;
    const E& a = ae();
    const size_type n = a.size1();
    MUBLAS_CHECK(a.size1() == a.size2(), bad_size, "triangular solve requires a square matrix");
    MUBLAS_CHECK_SIZE(b.size1(), n);
    const size_type nrhs = b.size2();
    const size_type nblocks = (n + NB - 1) / NB;
    for (size_type step = 0; step < nblocks; ++step) {
        const size_type blk = TRI::is_lower ? step : nblocks - 1 - step;
        const size_type k0 = blk * NB, k1 = std::min(n, k0 + NB);
        auto bk = subrange(b, k0, k1, 0, nrhs);
        inplace_solve(subrange(a, k0, k1, k0, k1), bk, TRI());
        if constexpr (TRI::is_lower) {
            if (k1 < n) {
                auto br = subrange(b, k1, n, 0, nrhs);
                gemm(br, T(-1), subrange(a, k1, n, k0, k1), bk);
            }
        } else {
            if (k0 > 0) {
                auto br = subrange(b, 0, k0, 0, nrhs);
                gemm(br, T(-1), subrange(a, 0, k0, k0, k1), bk);
            }
        }
    }
}

}  // namespace detail

namespace blas_3 {

// gmm: C = beta·C + alpha·A·B                Fortran: ?gemm（TRANSA/TRANSB 用 trans()/herm() 表达）
template <class M, class T1, class T2, class E1, class E2>
M&& gmm(M&& c, const T1& beta, const T2& alpha, const matrix_expression<E1>& a, const matrix_expression<E2>& b) {
    using T = promote_t<T2, promote_t<typename E1::value_type, typename E2::value_type>>;
    detail::scale_and_add(c, beta, detail::gemm_temp<T>(alpha, a, b));
    return std::forward<M>(c);
}

// smm / hmm: 同 gmm，A 为对称 / Hermitian     Fortran: ?symm / ?hemm（SIDE 由参数顺序表达）
template <class M, class T1, class T2, class E1, class E2>
M&& smm(M&& c, const T1& beta, const T2& alpha, const matrix_expression<E1>& a, const matrix_expression<E2>& b) {
    return gmm(std::forward<M>(c), beta, alpha, a, b);
}
template <class M, class T1, class T2, class E1, class E2>
M&& hmm(M&& c, const T1& beta, const T2& alpha, const matrix_expression<E1>& a, const matrix_expression<E2>& b) {
    return gmm(std::forward<M>(c), beta, alpha, a, b);
}

// srk: C = beta·C + alpha·A·Aᵀ               Fortran: ?syrk（TRANS='T' 时传 trans(A)）
template <class M, class T1, class T2, class E>
M&& srk(M&& c, const T1& beta, const T2& alpha, const matrix_expression<E>& a) {
    using T = promote_t<T2, typename E::value_type>;
    detail::scale_and_add(c, beta, detail::gemm_temp<T>(alpha, a, trans(a)));
    return std::forward<M>(c);
}

// hrk: C = beta·C + alpha·A·Aᴴ（alpha、beta 为实数）   Fortran: cherk / zherk
template <class M, class T1, class T2, class E>
M&& hrk(M&& c, const T1& beta, const T2& alpha, const matrix_expression<E>& a) {
    static_assert(!is_complex_v<T1> && !is_complex_v<T2>, "hrk: alpha and beta must be real");
    using T = promote_t<T2, typename E::value_type>;
    matrix<T> t = detail::gemm_temp<T>(alpha, a, herm(a));
    detail::force_real_diagonal(t);
    detail::scale_and_add(c, beta, t);
    return std::forward<M>(c);
}

// sr2k: C = beta·C + alpha·(A·Bᵀ + B·Aᵀ)     Fortran: ?syr2k
template <class M, class T1, class T2, class E1, class E2>
M&& sr2k(M&& c, const T1& beta, const T2& alpha, const matrix_expression<E1>& a, const matrix_expression<E2>& b) {
    using T = promote_t<T2, promote_t<typename E1::value_type, typename E2::value_type>>;
    matrix<T> t = detail::gemm_temp<T>(alpha, a, trans(b));
    detail::gemm(t, T(alpha), b, trans(a));
    detail::scale_and_add(c, beta, t);
    return std::forward<M>(c);
}

// hr2k: C = beta·C + alpha·A·Bᴴ + conj(alpha)·B·Aᴴ（beta 为实数）   Fortran: cher2k / zher2k
template <class M, class T1, class T2, class E1, class E2>
M&& hr2k(M&& c, const T1& beta, const T2& alpha, const matrix_expression<E1>& a, const matrix_expression<E2>& b) {
    static_assert(!is_complex_v<T1>, "hr2k: beta must be real");
    using T = promote_t<T2, promote_t<typename E1::value_type, typename E2::value_type>>;
    matrix<T> t = detail::gemm_temp<T>(alpha, a, herm(b));
    detail::gemm(t, T(type_traits<T2>::conj(alpha)), b, herm(a));
    detail::force_real_diagonal(t);
    detail::scale_and_add(c, beta, t);
    return std::forward<M>(c);
}

// tmm: C = alpha·A·B，A 为三角矩阵            Fortran: ?trmm（三角性由 A 的类型表达）
template <class M, class T, class E1, class E2>
M&& tmm(M&& c, const T& alpha, const matrix_expression<E1>& a, const matrix_expression<E2>& b) {
    using V = promote_t<T, promote_t<typename E1::value_type, typename E2::value_type>>;
    c.assign(detail::gemm_temp<V>(alpha, a, b));
    return std::forward<M>(c);
}

// tsm: B = alpha·A⁻¹·B，即解 A X = alpha·B     Fortran: ?trsm（SIDE='L'）
// tag 指定 A 的三角；使用分块算法 detail::blocked_trsm
template <class M, class T, class E, class TRI>
M&& tsm(M&& b, const T& alpha, const matrix_expression<E>& a, TRI) {
    if (alpha != T(1)) b *= alpha;
    detail::blocked_trsm<TRI>(a, b);
    return std::forward<M>(b);
}

}  // namespace blas_3
}  // namespace mublas
