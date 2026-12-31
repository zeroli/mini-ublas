// vector.hpp —— 稠密向量容器
//
//   vector<T, A = unbounded_array<T>>  动态大小
//   bounded_vector<T, N>               容量固定、无堆分配
//
// 赋值语义（与 Boost.uBLAS 一致）：
//   v = e            先把 e 求值到临时向量，再与 v 交换 —— 即使 e 中含有 v 也安全
//   noalias(v) = e   直接写入 v，不建临时量
//   v += e           等价于 v = v + e（安全）
//   v.plus_assign(e) 直接累加（noalias(v) += e 调用它）
#pragma once

#include "detail/vector_assign.hpp"
#include "storage.hpp"
#include "vector_expression.hpp"

#include <algorithm>
#include <initializer_list>

namespace mublas {

template <class T, class A = unbounded_array<T>>
class vector : public vector_container<vector<T, A>> {
    using self_type = vector<T, A>;

public:
    using value_type = T;
    using reference = T&;
    using const_reference = const T&;
    using pointer = T*;
    using const_pointer = const T*;
    using array_type = A;
    using storage_category = dense_tag;
    using const_closure_type = vector_reference<const self_type>;
    using closure_type = vector_reference<self_type>;
    using iterator = indexed_iterator<self_type, reference>;
    using const_iterator = indexed_iterator<const self_type, const_reference>;

    // ---- 构造 ----------------------------------------------------------
    vector() = default;
    explicit vector(size_type n) : data_(n) {}
    vector(size_type n, const T& init) : data_(n, init) {}
    vector(size_type n, const A& data) : data_(data) { MUBLAS_CHECK_SIZE(n, data.size()); }
    // 注意：与 std::vector 一样，vector<double> v{3} 是"含一个元素 3"，
    //       而 vector<double> v(3) 是"长度为 3"
    vector(std::initializer_list<T> l) : data_(l.size()) { std::copy(l.begin(), l.end(), data_.begin()); }

    // 从任意向量表达式构造：直接求值，无需临时量
    template <class E>
    vector(const vector_expression<E>& e) : data_(e().size()) {
        detail::vector_assign<scalar_assign>(*this, e);
    }

    vector(const vector&) = default;
    vector(vector&&) noexcept = default;
    vector& operator=(const vector&) = default;
    vector& operator=(vector&&) noexcept = default;

    // ---- 大小与存储 -----------------------------------------------------
    size_type size() const { return data_.size(); }
    bool empty() const { return data_.size() == 0; }
    void resize(size_type n, bool preserve = true) { data_.resize(n, preserve); }
    // 全部置零（不改变大小）
    void clear() { std::fill(data_.begin(), data_.end(), T()); }

    array_type& data() { return data_; }
    const array_type& data() const { return data_; }

    // ---- 元素访问 -------------------------------------------------------
    const_reference operator()(size_type i) const {
        MUBLAS_CHECK_INDEX(i, data_.size());
        return data_[i];
    }
    reference operator()(size_type i) {
        MUBLAS_CHECK_INDEX(i, data_.size());
        return data_[i];
    }
    const_reference operator[](size_type i) const { return (*this)(i); }
    reference operator[](size_type i) { return (*this)(i); }

    // ---- 赋值 -----------------------------------------------------------
    // 容器之间：不可能有部分别名，直接拷贝
    template <class C>
    vector& operator=(const vector_container<C>& c) {
        resize(c().size(), false);
        return assign(c);
    }
    // 一般表达式：先求值到临时量（防别名），再交换
    template <class E>
    vector& operator=(const vector_expression<E>& e) {
        self_type temp(e);
        return assign_temporary(temp);
    }
    vector& assign_temporary(vector& v) {
        swap(v);
        return *this;
    }

    // 直接赋值（noalias 的实现），要求大小一致
    template <class E>
    vector& assign(const vector_expression<E>& e) {
        detail::vector_assign<scalar_assign>(*this, e);
        return *this;
    }
    template <class E>
    vector& plus_assign(const vector_expression<E>& e) {
        detail::vector_assign<scalar_plus_assign>(*this, e);
        return *this;
    }
    template <class E>
    vector& minus_assign(const vector_expression<E>& e) {
        detail::vector_assign<scalar_minus_assign>(*this, e);
        return *this;
    }

    // 复合赋值：安全版本，经由临时量
    template <class E>
    vector& operator+=(const vector_expression<E>& e) {
        self_type temp(*this + e);
        return assign_temporary(temp);
    }
    template <class E>
    vector& operator-=(const vector_expression<E>& e) {
        self_type temp(*this - e);
        return assign_temporary(temp);
    }

    template <class S, class = std::enable_if_t<is_scalar_type_v<S>>>
    vector& operator*=(const S& s) {
        detail::vector_assign_scalar<scalar_multiplies_assign>(*this, s);
        return *this;
    }
    template <class S, class = std::enable_if_t<is_scalar_type_v<S>>>
    vector& operator/=(const S& s) {
        detail::vector_assign_scalar<scalar_divides_assign>(*this, s);
        return *this;
    }

    void swap(vector& v) noexcept { data_.swap(v.data_); }
    friend void swap(vector& a, vector& b) noexcept { a.swap(b); }

    // ---- 迭代器 ---------------------------------------------------------
    iterator begin() { return iterator(*this, 0); }
    iterator end() { return iterator(*this, size()); }
    const_iterator begin() const { return const_iterator(*this, 0); }
    const_iterator end() const { return const_iterator(*this, size()); }

private:
    array_type data_;
};

// bounded_vector：存储在对象内部，默认长度为 N
template <class T, size_type N>
class bounded_vector : public vector<T, bounded_array<T, N>> {
    using base_type = vector<T, bounded_array<T, N>>;

public:
    bounded_vector() : base_type(N) {}
    using base_type::base_type;
    using base_type::operator=;
};

// ===========================================================================
// 特殊向量：只读、不占 O(n) 存储
//   zero_vector<T>(n)          全零            —— 稀疏，迭代器为空
//   unit_vector<T>(n, k)       第 k 个分量为 1 —— 稀疏，迭代器只有一个元素
//   scalar_vector<T>(n, s)     全为 s          —— 稠密
// 把 zero / unit 声明为 sparse_tag 之后，v += unit_vector 只会触碰一个元素，
// 这是存储类别分派的一个直观例子。
// ===========================================================================
namespace detail {

// 至多含一个元素的稀疏迭代器
template <class T>
class single_element_iterator {
public:
    using iterator_category = std::forward_iterator_tag;
    using value_type = T;
    using difference_type = std::ptrdiff_t;
    using reference = T;
    using pointer = void;

    single_element_iterator() = default;
    single_element_iterator(size_type index, T value, bool at_end) : index_(index), value_(value), end_(at_end) {}

    T operator*() const { return value_; }
    size_type index() const { return index_; }
    single_element_iterator& operator++() { end_ = true; return *this; }
    friend bool operator==(const single_element_iterator& a, const single_element_iterator& b) { return a.end_ == b.end_; }
    friend bool operator!=(const single_element_iterator& a, const single_element_iterator& b) { return a.end_ != b.end_; }

private:
    size_type index_ = 0;
    T value_{};
    bool end_ = true;
};

}  // namespace detail

template <class T>
class zero_vector : public vector_container<zero_vector<T>> {
public:
    using value_type = T;
    using const_reference = T;
    using reference = T;
    using storage_category = sparse_tag;
    using const_closure_type = zero_vector;
    using closure_type = zero_vector;
    using const_iterator = detail::single_element_iterator<T>;
    using iterator = const_iterator;

    zero_vector() = default;
    explicit zero_vector(size_type n) : size_(n) {}

    size_type size() const { return size_; }
    void resize(size_type n, bool = true) { size_ = n; }
    const_reference operator()(size_type i) const {
        MUBLAS_CHECK_INDEX(i, size_);
        return T();
    }
    const_reference operator[](size_type i) const { return (*this)(i); }

    const_iterator begin() const { return const_iterator(); }
    const_iterator end() const { return const_iterator(); }

private:
    size_type size_ = 0;
};

template <class T>
class unit_vector : public vector_container<unit_vector<T>> {
public:
    using value_type = T;
    using const_reference = T;
    using reference = T;
    using storage_category = sparse_tag;
    using const_closure_type = unit_vector;
    using closure_type = unit_vector;
    using const_iterator = detail::single_element_iterator<T>;
    using iterator = const_iterator;

    unit_vector() = default;
    unit_vector(size_type n, size_type index) : size_(n), index_(index) { MUBLAS_CHECK_INDEX(index, n); }

    size_type size() const { return size_; }
    size_type index() const { return index_; }
    const_reference operator()(size_type i) const {
        MUBLAS_CHECK_INDEX(i, size_);
        return i == index_ ? T(1) : T();
    }
    const_reference operator[](size_type i) const { return (*this)(i); }

    const_iterator begin() const { return const_iterator(index_, T(1), size_ == 0); }
    const_iterator end() const { return const_iterator(); }

private:
    size_type size_ = 0;
    size_type index_ = 0;
};

template <class T>
class scalar_vector : public vector_container<scalar_vector<T>> {
public:
    using value_type = T;
    using const_reference = T;
    using reference = T;
    using storage_category = dense_tag;
    using const_closure_type = scalar_vector;
    using closure_type = scalar_vector;
    using const_iterator = indexed_iterator<const scalar_vector, const_reference>;
    using iterator = const_iterator;

    scalar_vector() = default;
    scalar_vector(size_type n, const T& value = T(1)) : size_(n), value_(value) {}

    size_type size() const { return size_; }
    const_reference operator()(size_type i) const {
        MUBLAS_CHECK_INDEX(i, size_);
        return value_;
    }
    const_reference operator[](size_type i) const { return (*this)(i); }

    const_iterator begin() const { return const_iterator(*this, 0); }
    const_iterator end() const { return const_iterator(*this, size_); }

private:
    size_type size_ = 0;
    T value_{};
};

}  // namespace mublas
