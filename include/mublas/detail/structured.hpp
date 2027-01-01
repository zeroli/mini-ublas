// detail/structured.hpp —— 结构化（packed）矩阵的公共部件
//
// 三角、对称、厄米、带状矩阵以及它们的适配器有大量共同点：
//   * 只有一部分元素是"自由的"（可以写入、占用存储），其余元素由结构决定
//     （三角矩阵的零区/单位对角，对称矩阵的另一半 = 转置，……）；
//   * 赋值时只需遍历自由元素（packed_assign），标量缩放只作用于自由元素（apply_to_stored）；
//   * 可写访问 m(i, j) 不能直接返回 T&：写入非自由元素需要检查，写入厄米矩阵的上半部需要取共轭。
//
// 因此每种结构只需实现 4 个"原语"：
//   value_type get(i, j) const           读取（含结构元素）
//   void       set(i, j, v)              写入（非自由元素：v 等于结构值时无操作，否则抛 external_logic）
//   void       for_each_free(fn) const   按布局顺序对每个自由元素调用 fn(i, j)
//   visit_row / visit_col                结构感知遍历（第 5 步引入的访问者）
// 其余接口（assign、+=、*=、元素引用……）由本文件的 packed_matrix_ops<D> 统一提供。
#pragma once

#include "../matrix.hpp"
#include "../vector_proxy.hpp"

namespace mublas {
namespace detail {

// ===========================================================================
// element_reference<M>：可写元素的"代理引用"
//
//   L(i, j) = 3;      // -> L.set(i, j, 3)
//   double x = L(i, j);  // -> L.get(i, j)
//   L(i, j) += 1;     // -> L.set(i, j, L.get(i, j) + 1)
//
// 这与 std::vector<bool>::reference 是同一种技巧。代价是 auto r = L(i, j) 得到的是代理而非值。
// ===========================================================================
template <class M>
class element_reference {
public:
    using value_type = typename M::value_type;

    element_reference(M& m, size_type i, size_type j) : m_(&m), i_(i), j_(j) {}
    element_reference(const element_reference&) = default;

    value_type value() const { return m_->get(i_, j_); }
    operator value_type() const { return value(); }

    // 注意：拷贝赋值是"写值"而不是"重新绑定"
    element_reference& operator=(const element_reference& r) { return *this = r.value(); }
    element_reference& operator=(const value_type& v) {
        m_->set(i_, j_, v);
        return *this;
    }
    template <class T>
    element_reference& operator+=(const T& t) {
        return *this = value_type(value() + t);
    }
    template <class T>
    element_reference& operator-=(const T& t) {
        return *this = value_type(value() - t);
    }
    template <class T>
    element_reference& operator*=(const T& t) {
        return *this = value_type(value() * t);
    }
    template <class T>
    element_reference& operator/=(const T& t) {
        return *this = value_type(value() / t);
    }

    friend bool operator==(const element_reference& a, const value_type& b) { return a.value() == b; }
    friend bool operator==(const value_type& a, const element_reference& b) { return a == b.value(); }
    friend bool operator!=(const element_reference& a, const value_type& b) { return a.value() != b; }
    friend bool operator!=(const value_type& a, const element_reference& b) { return a != b.value(); }
    template <class OS>
    friend auto operator<<(OS& os, const element_reference& r) -> decltype(os << std::declval<value_type>()) {
        return os << r.value();
    }

private:
    M* m_;
    size_type i_, j_;
};

// 写入非自由元素时的统一检查
template <class T>
void check_structural_write(const T& v, const T& fixed) {
    MUBLAS_CHECK(v == fixed, external_logic, "write to a structurally fixed element");
}

// ===========================================================================
// packed_matrix_ops<D>：packed 矩阵共享的赋值运算（CRTP 混入）
// ===========================================================================
template <class D>
class packed_matrix_ops {
    D& self() { return static_cast<D&>(*this); }
    const D& self() const { return static_cast<const D&>(*this); }

public:
    // 直接写入（noalias 调用）。只读取 e 在"自由元素"位置上的值 —— 即把 e "投影"到本结构上
    template <class E>
    D& assign(const matrix_expression<E>& e) {
        detail::matrix_assign<scalar_assign>(self(), e);
        return self();
    }
    template <class E>
    D& plus_assign(const matrix_expression<E>& e) {
        detail::matrix_assign<scalar_plus_assign>(self(), e);
        return self();
    }
    template <class E>
    D& minus_assign(const matrix_expression<E>& e) {
        detail::matrix_assign<scalar_minus_assign>(self(), e);
        return self();
    }
    template <class E>
    D& operator+=(const matrix_expression<E>& e) {
        matrix<typename D::value_type> temp(self() + e);
        return assign(temp);
    }
    template <class E>
    D& operator-=(const matrix_expression<E>& e) {
        matrix<typename D::value_type> temp(self() - e);
        return assign(temp);
    }
    template <class T, class = std::enable_if_t<is_scalar_type_v<T>>>
    D& operator*=(const T& t) {
        detail::matrix_assign_scalar<scalar_multiplies_assign>(self(), t);
        return self();
    }
    template <class T, class = std::enable_if_t<is_scalar_type_v<T>>>
    D& operator/=(const T& t) {
        detail::matrix_assign_scalar<scalar_divides_assign>(self(), t);
        return self();
    }

    // ---- 供 detail::matrix_assign / matrix_assign_scalar 回调的钩子 ----------
    template <class F, class E>
    void packed_assign(const E& e) {
        using value_type = typename D::value_type;
        D& d = self();
        d.for_each_free([&](size_type i, size_type j) {
            value_type x = d.get(i, j);
            F::apply(x, e(i, j));
            d.set(i, j, x);
        });
    }
    template <class F, class T>
    void apply_to_stored(const T& t) {
        using value_type = typename D::value_type;
        D& d = self();
        d.template check_scalar<F>(t);
        d.for_each_free([&](size_type i, size_type j) {
            value_type x = d.get(i, j);
            F::apply(x, t);
            d.set(i, j, x);
        });
    }

    // 默认：任何标量运算都不会破坏结构。单位三角、厄米矩阵会隐藏（覆盖）它
    template <class F, class T>
    void check_scalar(const T&) const {}
};

}  // namespace detail
}  // namespace mublas
