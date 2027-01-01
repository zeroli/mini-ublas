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
}  // namespace mublas
