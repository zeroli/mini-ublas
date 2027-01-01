// vector_proxy.hpp —— 向量代理（视图）
//
//   vector_range<V>      = vector_proxy<V, range>          subrange(v, a, b) / project(v, range)
//   vector_slice<V>      = vector_proxy<V, slice>          subslice(v, s, stride, n) / project(v, slice)
//   vector_indirect<V,A> = vector_proxy<V, indirect_array> project(v, indirect_array)
//
// Boost 中这三个是独立的类，它们的代码几乎完全相同，区别只在"下标集合"。
// 这里用一个模板 vector_proxy<V, S> 加三个别名实现，S 只需提供
// size()、operator()(i)、max_bound()（以及可选的 compose()）。
//
// 代理是"可写视图"：
//   subrange(v, 1, 3) = w;         // 写入 v 的第 1、2 个元素
//   noalias(project(v, s)) += w;   // 对临时代理使用 noalias
// 若 V 是 const 类型（例如对 const vector& 取子区间），代理只读。
#pragma once

#include "vector.hpp"

namespace mublas {

template <class V, class S>
class vector_proxy;

template <class V>
using vector_range = vector_proxy<V, range>;
template <class V>
using vector_slice = vector_proxy<V, slice>;
template <class V, class A = unbounded_array<size_type>>
using vector_indirect = vector_proxy<V, indirect_array<A>>;

namespace detail {

template <class T>
struct is_vector_proxy : std::false_type {};
template <class V, class S>
struct is_vector_proxy<vector_proxy<V, S>> : std::true_type {};

// S1::compose(S2) 是否存在
template <class S1, class S2, class = void>
struct has_compose : std::false_type {};
template <class S1, class S2>
struct has_compose<S1, S2, std::void_t<decltype(std::declval<const S1&>().compose(std::declval<const S2&>()))>>
    : std::true_type {};

// 按 V 的 const 性选择闭包：const V 用只读闭包，否则用可写闭包
template <class V>
using select_closure_t = std::conditional_t<std::is_const_v<V>, typename std::remove_const_t<V>::const_closure_type,
                                            typename std::remove_const_t<V>::closure_type>;

}  // namespace detail

struct closure_tag {};

// ===========================================================================
// vector_view_ops<D>：所有"可写向量视图"共享的赋值运算（CRTP 混入）
// D 需提供 size()、operator()(i)、value_type；
// vector_proxy、matrix_row/column 等都从这里获得 =、+=、assign、swap、迭代器 ...
// ===========================================================================
template <class D>
class vector_view_ops {
    D& self() { return static_cast<D&>(*this); }
    const D& self() const { return static_cast<const D&>(*this); }

public:
    // 安全赋值：右侧可能与本视图重叠（例如 subrange(v,1,4) = subrange(v,0,3)）
    template <class E>
    D& operator=(const vector_expression<E>& e) {
        return assign_from(e);
    }
    template <class E>
    D& assign_from(const vector_expression<E>& e) {
        vector<typename D::value_type> temp(e);
        return assign(temp);
    }
    template <class E>
    D& assign(const vector_expression<E>& e) {
        detail::vector_assign<scalar_assign>(self(), e);
        return self();
    }
    template <class E>
    D& plus_assign(const vector_expression<E>& e) {
        detail::vector_assign<scalar_plus_assign>(self(), e);
        return self();
    }
    template <class E>
    D& minus_assign(const vector_expression<E>& e) {
        detail::vector_assign<scalar_minus_assign>(self(), e);
        return self();
    }
    template <class E>
    D& operator+=(const vector_expression<E>& e) {
        vector<typename D::value_type> temp(self() + e);
        return assign(temp);
    }
    template <class E>
    D& operator-=(const vector_expression<E>& e) {
        vector<typename D::value_type> temp(self() - e);
        return assign(temp);
    }
    template <class T, class = std::enable_if_t<is_scalar_type_v<T>>>
    D& operator*=(const T& t) {
        detail::vector_assign_scalar<scalar_multiplies_assign>(self(), t);
        return self();
    }
    template <class T, class = std::enable_if_t<is_scalar_type_v<T>>>
    D& operator/=(const T& t) {
        detail::vector_assign_scalar<scalar_divides_assign>(self(), t);
        return self();
    }

    // 交换两个视图的元素（例如 LU 分解中的行交换）
    template <class D2>
    void swap(D2&& other) {
        MUBLAS_CHECK_SIZE(self().size(), other.size());
        using std::swap;
        for (size_type i = 0; i < self().size(); ++i) {
            typename D::value_type t = self()(i);
            self()(i) = other(i);
            other(i) = t;
        }
    }

    // 迭代器
    auto begin() { return indexed_iterator<D, typename D::reference>(self(), 0); }
    auto end() { return indexed_iterator<D, typename D::reference>(self(), self().size()); }
    auto begin() const { return indexed_iterator<const D, typename D::const_reference>(self(), 0); }
    auto end() const { return indexed_iterator<const D, typename D::const_reference>(self(), self().size()); }
};

template <class V, class S>
class vector_proxy : public vector_expression<vector_proxy<V, S>>, public vector_view_ops<vector_proxy<V, S>> {
    using plain_type = std::remove_const_t<V>;
    using data_closure = detail::select_closure_t<V>;

public:
    using vector_type = V;
    using index_set_type = S;
    using value_type = typename plain_type::value_type;
    using const_reference = typename plain_type::const_reference;
    using reference = std::conditional_t<std::is_const_v<V>, const_reference, typename plain_type::reference>;
    // 视图按下标逐个访问底层元素，统一视为稠密（稀疏底层也能正确工作，只是不跳过零元）
    using storage_category = dense_tag;
    using const_closure_type = vector_proxy;
    using closure_type = vector_proxy;
    using iterator = indexed_iterator<vector_proxy, reference>;
    using const_iterator = indexed_iterator<const vector_proxy, const_reference>;

    vector_proxy(V& data, const S& s) : data_(data), s_(s) { check(); }
    // 直接由闭包构造：用于"代理的代理"扁平化
    vector_proxy(const data_closure& c, const S& s, closure_tag) : data_(c), s_(s) { check(); }

    // 拷贝构造 = 复制视图（指向同一底层数据）
    vector_proxy(const vector_proxy&) = default;

    // ---- 访问 -----------------------------------------------------------
    size_type size() const { return s_.size(); }
    const S& indices() const { return s_; }
    const data_closure& data_closure_ref() const { return data_; }

    const_reference operator()(size_type i) const { return data_(s_(i)); }
    reference operator()(size_type i) { return data_(s_(i)); }
    const_reference operator[](size_type i) const { return (*this)(i); }
    reference operator[](size_type i) { return (*this)(i); }

    // ---- 赋值：由 vector_view_ops 提供 ----------------------------------
    // 代理之间的 operator= 是"复制元素"，而不是"重新绑定"
    using vector_view_ops<vector_proxy>::operator=;
    vector_proxy& operator=(const vector_proxy& p) { return this->assign_from(p); }

private:
    void check() const {
        MUBLAS_CHECK(s_.max_bound() <= data_.size(), bad_index, "vector_proxy: index set exceeds vector size");
    }

    data_closure data_;
    S s_;
};

namespace detail {

// 创建代理。若 v 本身是同底层的非 const 代理且下标集合可复合，则扁平化为一层代理。
template <class V, class S>
auto make_vector_proxy(V&& v, const S& s) {
    using P = std::remove_reference_t<V>;
    using plain = std::remove_const_t<P>;
    static_assert(std::is_base_of_v<vector_expression<plain>, plain>, "argument must be a vector expression");
    // 对右值容器创建视图必然悬空（容器在语句结束时销毁）
    static_assert(std::is_lvalue_reference_v<V> || !std::is_base_of_v<vector_container<plain>, plain>,
                  "cannot create a proxy of a temporary container");

    if constexpr (is_vector_proxy<plain>::value && !std::is_const_v<P>) {
        using inner_set = typename plain::index_set_type;
        if constexpr (has_compose<inner_set, S>::value) {
            auto composed = v.indices().compose(s);
            return vector_proxy<typename plain::vector_type, decltype(composed)>(v.data_closure_ref(), composed,
                                                                                closure_tag{});
        } else {
            return vector_proxy<P, S>(v, s);
        }
    } else {
        return vector_proxy<P, S>(v, s);
    }
}

}  // namespace detail

// ---- 工厂函数 ---------------------------------------------------------------
template <class V>
auto subrange(V&& v, size_type start, size_type stop) {
    return detail::make_vector_proxy(std::forward<V>(v), range(start, stop));
}
template <class V>
auto subslice(V&& v, size_type start, difference_type stride, size_type size) {
    return detail::make_vector_proxy(std::forward<V>(v), slice(start, stride, size));
}
template <class V, class = std::enable_if_t<std::is_base_of_v<vector_expression<std::remove_cv_t<std::remove_reference_t<V>>>,
                                                               std::remove_cv_t<std::remove_reference_t<V>>>>>
auto project(V&& v, const range& r) {
    return detail::make_vector_proxy(std::forward<V>(v), r);
}
template <class V, class = std::enable_if_t<std::is_base_of_v<vector_expression<std::remove_cv_t<std::remove_reference_t<V>>>,
                                                               std::remove_cv_t<std::remove_reference_t<V>>>>>
auto project(V&& v, const slice& s) {
    return detail::make_vector_proxy(std::forward<V>(v), s);
}
template <class V, class A,
          class = std::enable_if_t<std::is_base_of_v<vector_expression<std::remove_cv_t<std::remove_reference_t<V>>>,
                                                     std::remove_cv_t<std::remove_reference_t<V>>>>>
auto project(V&& v, const indirect_array<A>& ia) {
    return detail::make_vector_proxy(std::forward<V>(v), ia);
}

}  // namespace mublas
