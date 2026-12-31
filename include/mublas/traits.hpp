// traits.hpp —— 标量类型萃取 (type_traits) 与类型提升 (promote_traits)
//
// 线性代数算法需要对实数与复数一视同仁地书写，例如：
//   * 范数：|x| 对实数是 abs，对复数是模；
//   * 内积：复数需要共轭；
//   * 厄米矩阵：对角元必须是实数。
// type_traits<T> 把这些差异集中到一个地方，算法只调用
// type_traits<T>::conj(x)、type_traits<T>::norm_2(x) 等静态函数。
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <type_traits>
#include <utility>

namespace mublas {

template <class T>
struct is_complex : std::false_type {};
template <class T>
struct is_complex<std::complex<T>> : std::true_type {};
template <class T>
inline constexpr bool is_complex_v = is_complex<T>::value;

// "标量"：算术类型或复数。用来约束 v * s 这类运算符，避免与 v * w 混淆
template <class T>
inline constexpr bool is_scalar_type_v = std::is_arithmetic_v<T> || is_complex_v<T>;

// ---------------------------------------------------------------------------
// type_traits<T>：实数版本
// ---------------------------------------------------------------------------
template <class T>
struct type_traits {
    using value_type = T;
    using real_type = T;
    // 高精度累加类型（prec_inner_prod 等使用）
    using precision_type = long double;

    static constexpr bool is_complex = false;

    static real_type real(const T& t) { return t; }
    static real_type imag(const T&) { return real_type(0); }
    static value_type conj(const T& t) { return t; }

    static real_type type_abs(const T& t) { return std::abs(t); }
    static value_type type_sqrt(const T& t) { return std::sqrt(t); }

    // BLAS 语义下的各种"元素范数"
    static real_type norm_1(const T& t) { return type_abs(t); }
    static real_type norm_2(const T& t) { return type_abs(t); }
    static real_type norm_inf(const T& t) { return type_abs(t); }

    // 相对误差意义下的相等比较（与 Boost 的 type_traits::equals 同义）
    static bool equals(const T& a, const T& b) {
        const real_type eps = std::numeric_limits<real_type>::epsilon();
        const real_type mn = std::sqrt(std::numeric_limits<real_type>::min());
        const real_type scale = std::max({norm_inf(a), norm_inf(b), mn});
        return norm_inf(a - b) < eps * scale * real_type(64);
    }
};

// ---------------------------------------------------------------------------
// type_traits<std::complex<T>>：复数版本
// ---------------------------------------------------------------------------
template <class T>
struct type_traits<std::complex<T>> {
    using value_type = std::complex<T>;
    using real_type = T;
    using precision_type = std::complex<long double>;

    static constexpr bool is_complex = true;

    static real_type real(const value_type& t) { return t.real(); }
    static real_type imag(const value_type& t) { return t.imag(); }
    static value_type conj(const value_type& t) { return std::conj(t); }

    static real_type type_abs(const value_type& t) { return std::abs(t); }
    static value_type type_sqrt(const value_type& t) { return std::sqrt(t); }

    // 注意：BLAS 的 asum / iamax 对复数使用 |Re|+|Im|，而不是模长
    static real_type norm_1(const value_type& t) { return std::abs(t.real()) + std::abs(t.imag()); }
    static real_type norm_2(const value_type& t) { return std::abs(t); }
    static real_type norm_inf(const value_type& t) {
        return std::max(std::abs(t.real()), std::abs(t.imag()));
    }

    static bool equals(const value_type& a, const value_type& b) {
        const real_type eps = std::numeric_limits<real_type>::epsilon();
        const real_type mn = std::sqrt(std::numeric_limits<real_type>::min());
        const real_type scale = std::max({norm_inf(a), norm_inf(b), mn});
        return norm_inf(a - b) < eps * scale * real_type(64);
    }
};

// ---------------------------------------------------------------------------
// promote_traits<X, Y>：二元运算结果类型
//
// 直接写 decltype(X() + Y()) 在 complex<double> + int 时会编译失败
// （std::complex 的运算符要求两边精确同类型），所以这里分情况处理：
//   实数  ⊕ 实数   -> std::common_type
//   复数  ⊕ 实数   -> complex<common_type<实部, 实数>>
//   复数  ⊕ 复数   -> complex<common_type<实部, 实部>>
// ---------------------------------------------------------------------------
template <class X, class Y>
struct promote_traits {
    using promote_type = std::common_type_t<X, Y>;
};
template <class X, class Y>
struct promote_traits<std::complex<X>, Y> {
    using promote_type = std::complex<std::common_type_t<X, Y>>;
};
template <class X, class Y>
struct promote_traits<X, std::complex<Y>> {
    using promote_type = std::complex<std::common_type_t<X, Y>>;
};
template <class X, class Y>
struct promote_traits<std::complex<X>, std::complex<Y>> {
    using promote_type = std::complex<std::common_type_t<X, Y>>;
};

template <class X, class Y>
using promote_t = typename promote_traits<X, Y>::promote_type;

}  // namespace mublas
