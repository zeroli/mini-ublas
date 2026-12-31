// storage.hpp —— 存储与下标集合
//
//  * unbounded_array<T>  : 动态大小的连续数组（vector / matrix 的默认存储）
//  * bounded_array<T, N> : 容量固定为 N、存放在对象内部（栈上）的数组，无堆分配
//  * range               : 连续下标集合 [start, stop)
//  * slice               : 等差下标集合 start, start+stride, ...（stride 可为负）
//  * indirect_array<A>   : 任意下标列表
//
// 后三者是"下标集合"，被代理（vector_range / vector_slice / vector_indirect 等）
// 用来描述它们在底层容器中看到的是哪些元素。它们都提供统一接口：
//   size()、operator()(i) 返回第 i 个下标、max_index()、compose()。
#pragma once

#include "config.hpp"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <vector>

namespace mublas {

// ===========================================================================
// unbounded_array：动态数组
//
// Boost 自己用分配器手工管理内存；这里直接包装 std::vector，
// 只暴露 uBLAS 容器需要的接口（resize 是否保留数据、data()、swap 等）。
// ===========================================================================
template <class T>
class unbounded_array {
public:
    using value_type = T;
    using reference = T&;
    using const_reference = const T&;
    using pointer = T*;
    using const_pointer = const T*;
    using iterator = T*;
    using const_iterator = const T*;

    unbounded_array() = default;
    explicit unbounded_array(size_type n) : data_(n) {}
    unbounded_array(size_type n, const T& init) : data_(n, init) {}
    unbounded_array(std::initializer_list<T> l) : data_(l) {}

    size_type size() const { return data_.size(); }
    bool empty() const { return data_.empty(); }

    // preserve=true 时保留前 min(old, n) 个元素；否则内容未指定（这里置为 T()）
    void resize(size_type n, bool preserve = true) {
        if (preserve) {
            data_.resize(n);
        } else {
            data_.assign(n, T());
        }
    }
    void resize(size_type n, const T& init) { data_.resize(n, init); }

    reference operator[](size_type i) { return data_[i]; }
    const_reference operator[](size_type i) const { return data_[i]; }

    pointer data() { return data_.data(); }
    const_pointer data() const { return data_.data(); }

    iterator begin() { return data_.data(); }
    iterator end() { return data_.data() + data_.size(); }
    const_iterator begin() const { return data_.data(); }
    const_iterator end() const { return data_.data() + data_.size(); }

    void swap(unbounded_array& o) noexcept { data_.swap(o.data_); }
    friend void swap(unbounded_array& a, unbounded_array& b) noexcept { a.swap(b); }

    friend bool operator==(const unbounded_array& a, const unbounded_array& b) { return a.data_ == b.data_; }
    friend bool operator!=(const unbounded_array& a, const unbounded_array& b) { return !(a == b); }

private:
    std::vector<T> data_;
};

// ===========================================================================
// bounded_array：容量固定的内嵌数组
// 用于 bounded_vector / bounded_matrix：小尺寸对象没有任何堆分配。
// ===========================================================================
template <class T, size_type N>
class bounded_array {
public:
    using value_type = T;
    using reference = T&;
    using const_reference = const T&;
    using pointer = T*;
    using const_pointer = const T*;
    using iterator = T*;
    using const_iterator = const T*;

    static constexpr size_type max_size = N;

    bounded_array() = default;
    explicit bounded_array(size_type n) { resize(n, false); }
    bounded_array(size_type n, const T& init) { resize(n, init); }
    bounded_array(std::initializer_list<T> l) {
        MUBLAS_CHECK(l.size() <= N, bad_size, "bounded_array: capacity exceeded");
        std::copy(l.begin(), l.end(), data_.begin());
        size_ = l.size();
    }

    size_type size() const { return size_; }
    bool empty() const { return size_ == 0; }

    void resize(size_type n, bool preserve = true) {
        MUBLAS_CHECK(n <= N, bad_size, "bounded_array: capacity exceeded");
        if (!preserve) std::fill(data_.begin(), data_.begin() + n, T());
        else if (n > size_) std::fill(data_.begin() + size_, data_.begin() + n, T());
        size_ = n;
    }
    void resize(size_type n, const T& init) {
        MUBLAS_CHECK(n <= N, bad_size, "bounded_array: capacity exceeded");
        if (n > size_) std::fill(data_.begin() + size_, data_.begin() + n, init);
        size_ = n;
    }

    reference operator[](size_type i) { return data_[i]; }
    const_reference operator[](size_type i) const { return data_[i]; }

    pointer data() { return data_.data(); }
    const_pointer data() const { return data_.data(); }

    iterator begin() { return data_.data(); }
    iterator end() { return data_.data() + size_; }
    const_iterator begin() const { return data_.data(); }
    const_iterator end() const { return data_.data() + size_; }

    // 内嵌存储无法 O(1) 交换指针，只能逐元素交换
    void swap(bounded_array& o) noexcept {
        std::swap(data_, o.data_);
        std::swap(size_, o.size_);
    }
    friend void swap(bounded_array& a, bounded_array& b) noexcept { a.swap(b); }

    friend bool operator==(const bounded_array& a, const bounded_array& b) {
        return a.size_ == b.size_ && std::equal(a.begin(), a.end(), b.begin());
    }
    friend bool operator!=(const bounded_array& a, const bounded_array& b) { return !(a == b); }

private:
    std::array<T, N> data_{};
    size_type size_ = 0;
};

// ===========================================================================
// range：[start, stop)
// ===========================================================================
class range {
public:
    range() = default;
    range(size_type start, size_type stop) : start_(start), size_(stop - start) {
        MUBLAS_CHECK(start <= stop, bad_argument, "range: start > stop");
    }

    size_type start() const { return start_; }
    size_type size() const { return size_; }
    bool empty() const { return size_ == 0; }
    size_type operator()(size_type i) const {
        MUBLAS_CHECK_INDEX(i, size_);
        return start_ + i;
    }
    // 下标集合中最大的下标 + 1；用于检查是否落在底层容器内
    size_type max_bound() const { return start_ + size_; }

    // 复合：把相对于 *this 的子集 r 转换为绝对下标集合。
    // 用于"代理的代理"：subrange(subrange(v, 2, 8), 1, 3) == subrange(v, 3, 5)
    range compose(const range& r) const {
        MUBLAS_CHECK(r.max_bound() <= size_, bad_index, "range::compose: out of range");
        return range(start_ + r.start_, start_ + r.start_ + r.size_);
    }

    friend bool operator==(const range& a, const range& b) {
        return a.start_ == b.start_ && a.size_ == b.size_;
    }
    friend bool operator!=(const range& a, const range& b) { return !(a == b); }

private:
    size_type start_ = 0;
    size_type size_ = 0;
};

// ===========================================================================
// slice：start + i * stride, i = 0 .. size-1
// ===========================================================================
class slice {
public:
    slice() = default;
    slice(size_type start, difference_type stride, size_type size)
        : start_(start), stride_(stride), size_(size) {
        if (size_ > 0) {
            // 最后一个下标不能为负
            const difference_type last = difference_type(start_) + stride_ * difference_type(size_ - 1);
            MUBLAS_CHECK(last >= 0, bad_argument, "slice: negative index");
        }
    }

    size_type start() const { return start_; }
    difference_type stride() const { return stride_; }
    size_type size() const { return size_; }
    bool empty() const { return size_ == 0; }
    size_type operator()(size_type i) const {
        MUBLAS_CHECK_INDEX(i, size_);
        return size_type(difference_type(start_) + stride_ * difference_type(i));
    }
    size_type max_bound() const {
        if (size_ == 0) return 0;
        const size_type first = start_;
        const size_type last = (*this)(size_ - 1);
        return std::max(first, last) + 1;
    }

    // 复合：s 是相对于 *this 的切片
    slice compose(const slice& s) const {
        MUBLAS_CHECK(s.max_bound() <= size_, bad_index, "slice::compose: out of range");
        return slice(s.size_ ? (*this)(s.start_) : start_, stride_ * s.stride_, s.size_);
    }
    slice compose(const range& r) const {
        MUBLAS_CHECK(r.max_bound() <= size_, bad_index, "slice::compose: out of range");
        return slice(r.size() ? (*this)(r.start()) : start_, stride_, r.size());
    }

    friend bool operator==(const slice& a, const slice& b) {
        return a.start_ == b.start_ && a.stride_ == b.stride_ && a.size_ == b.size_;
    }
    friend bool operator!=(const slice& a, const slice& b) { return !(a == b); }

private:
    size_type start_ = 0;
    difference_type stride_ = 1;
    size_type size_ = 0;
};

// ===========================================================================
// indirect_array：任意下标列表（可重复、可乱序）
// ===========================================================================
template <class A = unbounded_array<size_type>>
class indirect_array {
public:
    using array_type = A;

    indirect_array() = default;
    explicit indirect_array(const A& a) : data_(a) {}
    indirect_array(std::initializer_list<size_type> l) : data_(l.size()) {
        std::copy(l.begin(), l.end(), data_.begin());
    }
    // 从 range / slice 构造
    explicit indirect_array(const range& r) : data_(r.size()) {
        for (size_type i = 0; i < r.size(); ++i) data_[i] = r(i);
    }
    explicit indirect_array(const slice& s) : data_(s.size()) {
        for (size_type i = 0; i < s.size(); ++i) data_[i] = s(i);
    }

    size_type size() const { return data_.size(); }
    bool empty() const { return data_.size() == 0; }
    size_type operator()(size_type i) const {
        MUBLAS_CHECK_INDEX(i, data_.size());
        return data_[i];
    }
    size_type max_bound() const {
        size_type m = 0;
        for (size_type i = 0; i < data_.size(); ++i) m = std::max(m, data_[i] + 1);
        return m;
    }

    // 复合：ia 中的每个元素是相对于 *this 的位置
    template <class A2>
    indirect_array compose(const indirect_array<A2>& ia) const {
        A d(ia.size());
        for (size_type i = 0; i < ia.size(); ++i) d[i] = (*this)(ia(i));
        return indirect_array(d);
    }
    indirect_array compose(const range& r) const { return compose(indirect_array(r)); }
    indirect_array compose(const slice& s) const { return compose(indirect_array(s)); }

    const A& data() const { return data_; }

    friend bool operator==(const indirect_array& a, const indirect_array& b) { return a.data_ == b.data_; }
    friend bool operator!=(const indirect_array& a, const indirect_array& b) { return !(a == b); }

private:
    A data_;
};

}  // namespace mublas
