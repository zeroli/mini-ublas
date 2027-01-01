// vector_sparse.hpp —— 稀疏向量
//
//   mapped_vector<T, A = std::map<size_type, T>>   关联容器（红黑树）：随机插入 O(log nnz)
//   compressed_vector<T>                           两个有序数组 (index[], value[])：
//                                                  查找 O(log nnz)，中间插入 O(nnz)，遍历最快
//
// 共同点（由 detail::sparse_vector_ops 统一实现）：
//   * storage_category = sparse_tag，迭代器只走"已存储元素"，并且按下标递增；
//   * 可写访问 v(i) 返回代理引用 vector_element_reference：
//       - 读 v(i) 不会插入元素（避免"读一下就把零元填进去"）；
//       - 写 v(i) = x 时若元素不存在且 x == 0，则什么也不做；否则插入 / 覆盖；
//   * 赋值 v = e：先把 e 的非零元按下标递增收集起来，再一次性重建存储
//     （对 compressed_vector 来说这是 O(nnz) 的顺序追加，而不是 nnz 次中间插入）；
//   * v += e：只遍历 e 的非零元；v *= s：只作用于已存储元素。
//
// 每个具体容器只需提供几个"原语"：
//   const T* find(i) const / T* find(i)     查找已存储元素，不存在返回 nullptr
//   T&  insert(i)                           插入一个零元并返回其引用（调用方保证 i 尚不存在）
//   void assign_sorted(nz)                  用按下标递增的 (i, x) 列表重建存储
//   begin() / end() / swap() / size()
#pragma once

#include "detail/vector_assign.hpp"
#include "vector.hpp"
#include "vector_expression.hpp"

#include <algorithm>
#include <map>
#include <utility>
#include <vector>

namespace mublas {
namespace detail {

// ===========================================================================
// vector_element_reference<V>：稀疏向量元素的代理引用（读走 get，写走 set）
// 与第 9 步矩阵的 element_reference 是同一种技巧，只是少了一个下标。
// ===========================================================================
template <class V>
class vector_element_reference {
public:
    using value_type = typename V::value_type;

    vector_element_reference(V& v, size_type i) : v_(&v), i_(i) {}
    vector_element_reference(const vector_element_reference&) = default;

    value_type value() const { return v_->get(i_); }
    operator value_type() const { return value(); }

    vector_element_reference& operator=(const vector_element_reference& r) { return *this = r.value(); }
    vector_element_reference& operator=(const value_type& x) {
        v_->set(i_, x);
        return *this;
    }
    template <class T>
    vector_element_reference& operator+=(const T& t) {
        return *this = value_type(value() + t);
    }
    template <class T>
    vector_element_reference& operator-=(const T& t) {
        return *this = value_type(value() - t);
    }
    template <class T>
    vector_element_reference& operator*=(const T& t) {
        return *this = value_type(value() * t);
    }
    template <class T>
    vector_element_reference& operator/=(const T& t) {
        return *this = value_type(value() / t);
    }

    friend bool operator==(const vector_element_reference& a, const value_type& b) { return a.value() == b; }
    friend bool operator==(const value_type& a, const vector_element_reference& b) { return a == b.value(); }
    friend bool operator!=(const vector_element_reference& a, const value_type& b) { return a.value() != b; }
    friend bool operator!=(const value_type& a, const vector_element_reference& b) { return a != b.value(); }
    template <class OS>
    friend auto operator<<(OS& os, const vector_element_reference& r) -> decltype(os << std::declval<value_type>()) {
        return os << r.value();
    }

private:
    V* v_;
    size_type i_;
};

// 按下标递增收集表达式的非零元。稠密源逐个求值并跳过零；稀疏源只走它的迭代器。
// 先收集、再写入目标，因此即使 e 中含有目标自身（别名）也是安全的。
template <class T, class E>
std::vector<std::pair<size_type, T>> collect_nonzeros(const E& e) {
    std::vector<std::pair<size_type, T>> nz;
    if constexpr (is_dense_v<typename E::storage_category>) {
        for (size_type i = 0; i < e.size(); ++i) {
            const T x(e(i));
            if (x != T()) nz.emplace_back(i, x);
        }
    } else {
        for (auto it = e.begin(); it != e.end(); ++it) {
            const T x(*it);
            if (x != T()) nz.emplace_back(it.index(), x);
        }
    }
    return nz;
}

// ===========================================================================
// sparse_vector_ops<D, T>：稀疏向量共享的访问与赋值（CRTP，单链继承）
//
// 注意这里让 sparse_vector_ops 直接继承 vector_container<D>，而不是让 D 同时继承两者：
// 多重继承时 D 会从两个基类各得到一个 operator()，名字查找产生歧义（第 9 步踩过的坑）。
// ===========================================================================
template <class D, class T>
class sparse_vector_ops : public vector_container<D> {
    D& self() { return static_cast<D&>(*this); }
    const D& self() const { return static_cast<const D&>(*this); }

public:
    using value_type = T;
    using const_reference = T;
    using reference = vector_element_reference<D>;
    using storage_category = sparse_tag;
    using const_closure_type = vector_reference<const D>;
    using closure_type = vector_reference<D>;
    using vector_container<D>::operator();

    // ---- 元素访问 -------------------------------------------------------
    T get(size_type i) const {
        MUBLAS_CHECK_INDEX(i, self().size());
        const T* p = self().find(i);
        return p ? *p : T();
    }
    void set(size_type i, const T& x) {
        MUBLAS_CHECK_INDEX(i, self().size());
        if (T* p = self().find(i))
            *p = x;  // 已存在：覆盖（即使 x == 0 也保留为"显式零"，不移动其他元素）
        else if (x != T())
            self().insert(i) = x;
    }
    const_reference operator()(size_type i) const { return get(i); }
    reference operator()(size_type i) {
        MUBLAS_CHECK_INDEX(i, self().size());
        return reference(self(), i);
    }
    const_reference operator[](size_type i) const { return get(i); }
    reference operator[](size_type i) { return (*this)(i); }

    // Boost 风格的显式接口：insert_element 要求元素尚不存在
    void insert_element(size_type i, const T& x) {
        MUBLAS_CHECK_INDEX(i, self().size());
        MUBLAS_CHECK(self().find(i) == nullptr, external_logic, "sparse element already exists");
        self().insert(i) = x;
    }

    // ---- 赋值 -----------------------------------------------------------
    template <class E>
    D& operator=(const vector_expression<E>& e) {
        D temp(e);
        self().swap(temp);
        return self();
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
    // sparse_assign 本身先收集再写入，已经是别名安全的，所以 += 不需要临时量
    template <class E>
    D& operator+=(const vector_expression<E>& e) {
        return plus_assign(e);
    }
    template <class E>
    D& operator-=(const vector_expression<E>& e) {
        return minus_assign(e);
    }
    template <class S, class = std::enable_if_t<is_scalar_type_v<S>>>
    D& operator*=(const S& s) {
        detail::vector_assign_scalar<scalar_multiplies_assign>(self(), s);
        return self();
    }
    template <class S, class = std::enable_if_t<is_scalar_type_v<S>>>
    D& operator/=(const S& s) {
        detail::vector_assign_scalar<scalar_divides_assign>(self(), s);
        return self();
    }

    // ---- 由 detail::vector_assign 回调 ----------------------------------
    template <class F, class E>
    void sparse_assign(const E& e) {
        if constexpr (F::kind == assign_kind::assign) {
            self().assign_sorted(collect_nonzeros<T>(e));
        } else if constexpr (F::kind == assign_kind::additive) {
            // 只有 e 的非零元会改变结果：逐个 "读-改-写"
            for (const auto& [i, x] : collect_nonzeros<T>(e)) {
                T y = get(i);
                F::apply(y, x);
                set(i, y);
            }
        } else {
            // 乘性：零乘任何数仍为零，只需作用于已存储元素
            for (auto it = self().begin(); it != self().end(); ++it) F::apply(*it, e(it.index()));
        }
    }
};

// mapped_vector 的迭代器：包装 std::map 迭代器，index() = key，*it = value
template <class It, class Ref>
class map_value_iterator {
public:
    using iterator_category = std::bidirectional_iterator_tag;
    using value_type = std::decay_t<Ref>;
    using difference_type = std::ptrdiff_t;
    using reference = Ref;
    using pointer = void;

    map_value_iterator() = default;
    explicit map_value_iterator(It it) : it_(it) {}

    reference operator*() const { return it_->second; }
    size_type index() const { return it_->first; }
    map_value_iterator& operator++() { ++it_; return *this; }
    map_value_iterator operator++(int) { auto t = *this; ++it_; return t; }
    map_value_iterator& operator--() { --it_; return *this; }
    map_value_iterator operator--(int) { auto t = *this; --it_; return t; }
    friend bool operator==(const map_value_iterator& a, const map_value_iterator& b) { return a.it_ == b.it_; }
    friend bool operator!=(const map_value_iterator& a, const map_value_iterator& b) { return a.it_ != b.it_; }

private:
    It it_{};
};

// compressed_vector 的迭代器：并行走 index[] 与 value[] 两个数组
template <class V>
class compressed_value_iterator {
public:
    using iterator_category = std::bidirectional_iterator_tag;
    using value_type = std::remove_const_t<V>;
    using difference_type = std::ptrdiff_t;
    using reference = V&;
    using pointer = V*;

    compressed_value_iterator() = default;
    compressed_value_iterator(const size_type* idx, V* val) : idx_(idx), val_(val) {}

    reference operator*() const { return *val_; }
    size_type index() const { return *idx_; }
    compressed_value_iterator& operator++() { ++idx_; ++val_; return *this; }
    compressed_value_iterator operator++(int) { auto t = *this; ++*this; return t; }
    compressed_value_iterator& operator--() { --idx_; --val_; return *this; }
    compressed_value_iterator operator--(int) { auto t = *this; --*this; return t; }
    friend bool operator==(const compressed_value_iterator& a, const compressed_value_iterator& b) { return a.idx_ == b.idx_; }
    friend bool operator!=(const compressed_value_iterator& a, const compressed_value_iterator& b) { return a.idx_ != b.idx_; }

private:
    const size_type* idx_ = nullptr;
    V* val_ = nullptr;
};

}  // namespace detail

// ===========================================================================
// mapped_vector：std::map<下标, 值>
// ===========================================================================
template <class T, class A = std::map<size_type, T>>
class mapped_vector : public detail::sparse_vector_ops<mapped_vector<T, A>, T> {
    using self_type = mapped_vector<T, A>;
    using base_type = detail::sparse_vector_ops<self_type, T>;

public:
    using base_type::operator=;
    using array_type = A;
    using iterator = detail::map_value_iterator<typename A::iterator, T&>;
    using const_iterator = detail::map_value_iterator<typename A::const_iterator, const T&>;

    mapped_vector() = default;
    // nnz 只是容量提示（与 Boost 接口一致）；std::map 无法预留
    explicit mapped_vector(size_type n, size_type nnz = 0) : size_(n) { (void)nnz; }
    template <class E>
    mapped_vector(const vector_expression<E>& e) : size_(e().size()) {
        this->template sparse_assign<scalar_assign>(e());
    }
    mapped_vector(const mapped_vector&) = default;
    mapped_vector(mapped_vector&&) noexcept = default;
    mapped_vector& operator=(const mapped_vector&) = default;
    mapped_vector& operator=(mapped_vector&&) noexcept = default;

    size_type size() const { return size_; }
    size_type nnz() const { return data_.size(); }
    size_type nnz_capacity() const { return data_.size(); }
    void reserve(size_type) {}
    // preserve = true 时保留下标 < n 的元素
    void resize(size_type n, bool preserve = true) {
        if (!preserve) data_.clear();
        else data_.erase(data_.lower_bound(n), data_.end());
        size_ = n;
    }
    void clear() { data_.clear(); }
    void erase_element(size_type i) { data_.erase(i); }

    array_type& data() { return data_; }
    const array_type& data() const { return data_; }

    iterator begin() { return iterator(data_.begin()); }
    iterator end() { return iterator(data_.end()); }
    const_iterator begin() const { return const_iterator(data_.begin()); }
    const_iterator end() const { return const_iterator(data_.end()); }

    void swap(mapped_vector& v) noexcept {
        std::swap(size_, v.size_);
        data_.swap(v.data_);
    }
    friend void swap(mapped_vector& a, mapped_vector& b) noexcept { a.swap(b); }

    // ---- 原语（供 sparse_vector_ops 使用）-------------------------------
    const T* find(size_type i) const {
        auto it = data_.find(i);
        return it == data_.end() ? nullptr : &it->second;
    }
    T* find(size_type i) {
        auto it = data_.find(i);
        return it == data_.end() ? nullptr : &it->second;
    }
    T& insert(size_type i) { return data_[i]; }
    void assign_sorted(const std::vector<std::pair<size_type, T>>& nz) {
        data_.clear();
        // 下标递增 + end() 提示：每次插入摊还 O(1)
        for (const auto& p : nz) data_.emplace_hint(data_.end(), p.first, p.second);
    }

private:
    size_type size_ = 0;
    array_type data_;
};

// ===========================================================================
// compressed_vector：index_[k] 严格递增，value_[k] 是对应的值
// ===========================================================================
template <class T>
class compressed_vector : public detail::sparse_vector_ops<compressed_vector<T>, T> {
    using self_type = compressed_vector<T>;
    using base_type = detail::sparse_vector_ops<self_type, T>;

public:
    using base_type::operator=;
    using iterator = detail::compressed_value_iterator<T>;
    using const_iterator = detail::compressed_value_iterator<const T>;

    compressed_vector() = default;
    explicit compressed_vector(size_type n, size_type nnz = 0) : size_(n) { reserve(nnz); }
    template <class E>
    compressed_vector(const vector_expression<E>& e) : size_(e().size()) {
        this->template sparse_assign<scalar_assign>(e());
    }
    compressed_vector(const compressed_vector&) = default;
    compressed_vector(compressed_vector&&) noexcept = default;
    compressed_vector& operator=(const compressed_vector&) = default;
    compressed_vector& operator=(compressed_vector&&) noexcept = default;

    size_type size() const { return size_; }
    size_type nnz() const { return index_.size(); }
    size_type nnz_capacity() const { return index_.capacity(); }
    void reserve(size_type nnz) {
        index_.reserve(nnz);
        value_.reserve(nnz);
    }
    void resize(size_type n, bool preserve = true) {
        const size_type keep = preserve ? lower(n) : 0;
        index_.resize(keep);
        value_.resize(keep);
        size_ = n;
    }
    void clear() {
        index_.clear();
        value_.clear();
    }
    void erase_element(size_type i) {
        const size_type k = lower(i);
        if (k < index_.size() && index_[k] == i) {
            index_.erase(index_.begin() + k);
            value_.erase(value_.begin() + k);
        }
    }
    // 顺序追加：要求 i 大于当前最大下标。构造 compressed_vector 最快的方式
    void push_back(size_type i, const T& x) {
        MUBLAS_CHECK_INDEX(i, size_);
        MUBLAS_CHECK(index_.empty() || index_.back() < i, external_logic, "push_back index must be increasing");
        index_.push_back(i);
        value_.push_back(x);
    }

    const std::vector<size_type>& index_data() const { return index_; }
    const std::vector<T>& value_data() const { return value_; }

    iterator begin() { return iterator(index_.data(), value_.data()); }
    iterator end() { return iterator(index_.data() + index_.size(), value_.data() + value_.size()); }
    const_iterator begin() const { return const_iterator(index_.data(), value_.data()); }
    const_iterator end() const { return const_iterator(index_.data() + index_.size(), value_.data() + value_.size()); }

    void swap(compressed_vector& v) noexcept {
        std::swap(size_, v.size_);
        index_.swap(v.index_);
        value_.swap(v.value_);
    }
    friend void swap(compressed_vector& a, compressed_vector& b) noexcept { a.swap(b); }

    // ---- 原语 -----------------------------------------------------------
    const T* find(size_type i) const {
        const size_type k = lower(i);
        return k < index_.size() && index_[k] == i ? &value_[k] : nullptr;
    }
    T* find(size_type i) {
        const size_type k = lower(i);
        return k < index_.size() && index_[k] == i ? &value_[k] : nullptr;
    }
    // 中间插入需要移动后面所有元素：O(nnz)
    T& insert(size_type i) {
        const size_type k = lower(i);
        index_.insert(index_.begin() + k, i);
        value_.insert(value_.begin() + k, T());
        return value_[k];
    }
    void assign_sorted(const std::vector<std::pair<size_type, T>>& nz) {
        clear();
        reserve(nz.size());
        for (const auto& p : nz) {
            index_.push_back(p.first);
            value_.push_back(p.second);
        }
    }

private:
    // 第一个 >= i 的位置
    size_type lower(size_type i) const {
        return size_type(std::lower_bound(index_.begin(), index_.end(), i) - index_.begin());
    }

    size_type size_ = 0;
    std::vector<size_type> index_;
    std::vector<T> value_;
};

}  // namespace mublas
