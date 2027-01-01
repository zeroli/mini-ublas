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
namespace detail {
// 数学上 x xᴴ、x yᴴ + y xᴴ 的对角线是实数，但浮点舍入可能留下 ±1e-17 的虚部，
// 而 hermitian_matrix 拒绝非实数对角元。这里显式抹掉。
template <class T>
void force_real_diagonal(matrix<T>& t) {
    if constexpr (is_complex_v<T>)
        for (size_type i = 0; i < std::min(t.size1(), t.size2()); ++i) t(i, i) = T(type_traits<T>::real(t(i, i)));
}
}  // namespace detail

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
}  // namespace mublas
