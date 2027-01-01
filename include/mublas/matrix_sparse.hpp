// matrix_sparse.hpp —— 稀疏矩阵
//
//   mapped_matrix<T, L, A>      std::map<线性键, 值>，随机插入 O(log nnz)
//   compressed_matrix<T, L>     CSR（L = row_major）/ CSC（L = column_major）
//                               ptr[M]..ptr[M+1] 是第 M 条"主向量"（行或列）的元素区间
//   coordinate_matrix<T, L>     COO 三元组：append_element 只是追加，读取前"惰性"排序并合并重复项
//
// 统一用 (major, minor) 坐标描述存储：row_major 时 major = 行号 i、minor = 列号 j，
// column_major 时反过来。于是
//   visit_row(i) 在 row_major 下是"沿主方向"遍历一条连续区间（快），
//               在 column_major 下是"沿次方向"逐条主向量查找（慢，O(size_major · log)）。
// 这正是 CSR 适合 y = A x、CSC 适合 y = xᵀ A 的原因。
//
// 每个具体容器只需提供以下原语，其余（元素代理、赋值、访问者、resize……）
// 由 detail::sparse_matrix_ops 统一实现：
//   const T* find(M, mi) const / T* find(M, mi)
//   T&   insert(M, mi)                      插入零元并返回引用（调用方保证尚不存在）
//   void erase(M, mi)
//   void visit_major(M, f) const            f(mi, value)，mi 递增
//   void assign_sorted(nz)                  用按 (M, mi) 递增的列表重建存储
//   void for_each_value(f)                  f(T&) 作用于每个已存储元素
//   void reshape(m, n)                      清空并改变尺寸
//   size1() / size2() / nnz() / swap()
#pragma once

#include "detail/matrix_assign.hpp"
#include "detail/structured.hpp"
#include "matrix.hpp"
#include "matrix_expression.hpp"

#include <algorithm>
#include <map>
#include <numeric>
#include <vector>

namespace mublas {
namespace detail {

// (major, minor, value) 三元组
template <class T>
struct sparse_entry {
    size_type major;
    size_type minor;
    T value;
};

template <class T>
using sparse_entries = std::vector<sparse_entry<T>>;

// ===========================================================================
// sparse_matrix_ops<D, T, L>：稀疏矩阵共享部分（CRTP，单链继承）
// ===========================================================================
template <class D, class T, class L>
class sparse_matrix_ops : public matrix_container<D> {
    D& self() { return static_cast<D&>(*this); }
    const D& self() const { return static_cast<const D&>(*this); }

public:
    using value_type = T;
    using const_reference = T;
    using reference = element_reference<D>;
    using storage_category = sparse_tag;
    using layout_type = L;
    using const_closure_type = matrix_reference<const D>;
    using closure_type = matrix_reference<D>;
    using matrix_container<D>::operator();

    // (i, j) <-> (major, minor)
    static size_type major_of(size_type i, size_type j) { return is_row_major_v<L> ? i : j; }
    static size_type minor_of(size_type i, size_type j) { return is_row_major_v<L> ? j : i; }
    size_type size_major() const { return L::size_M(self().size1(), self().size2()); }
    size_type size_minor() const { return L::size_m(self().size1(), self().size2()); }

    // ---- 元素访问 -------------------------------------------------------
    T get(size_type i, size_type j) const {
        MUBLAS_CHECK_INDEX(i, self().size1());
        MUBLAS_CHECK_INDEX(j, self().size2());
        const T* p = self().find(major_of(i, j), minor_of(i, j));
        return p ? *p : T();
    }
    void set(size_type i, size_type j, const T& x) {
        MUBLAS_CHECK_INDEX(i, self().size1());
        MUBLAS_CHECK_INDEX(j, self().size2());
        const size_type M = major_of(i, j), mi = minor_of(i, j);
        if (T* p = self().find(M, mi))
            *p = x;
        else if (x != T())
            self().insert(M, mi) = x;
    }
    const_reference operator()(size_type i, size_type j) const { return get(i, j); }
    reference operator()(size_type i, size_type j) {
        MUBLAS_CHECK_INDEX(i, self().size1());
        MUBLAS_CHECK_INDEX(j, self().size2());
        return reference(self(), i, j);
    }

    void insert_element(size_type i, size_type j, const T& x) {
        MUBLAS_CHECK_INDEX(i, self().size1());
        MUBLAS_CHECK_INDEX(j, self().size2());
        const size_type M = major_of(i, j), mi = minor_of(i, j);
        MUBLAS_CHECK(self().find(M, mi) == nullptr, external_logic, "sparse element already exists");
        self().insert(M, mi) = x;
    }
    void erase_element(size_type i, size_type j) {
        MUBLAS_CHECK_INDEX(i, self().size1());
        MUBLAS_CHECK_INDEX(j, self().size2());
        self().erase(major_of(i, j), minor_of(i, j));
    }

    // ---- 访问者：只回调已存储元素 ----------------------------------------
    template <class F>
    void visit_row(size_type i, F&& f) const {
        if constexpr (is_row_major_v<L>) self().visit_major(i, f);
        else visit_minor(i, f);
    }
    template <class F>
    void visit_col(size_type j, F&& f) const {
        if constexpr (is_row_major_v<L>) visit_minor(j, f);
        else self().visit_major(j, f);
    }
    // 次方向：逐条主向量查找 (M, mi)
    template <class F>
    void visit_minor(size_type mi, F&& f) const {
        const size_type sM = size_major();
        for (size_type M = 0; M < sM; ++M)
            if (const T* p = self().find(M, mi)) f(M, *p);
    }

    // 保留落在新尺寸内的元素
    void resize(size_type m, size_type n, bool preserve = true) {
        sparse_entries<T> nz;
        if (preserve) {
            const size_type newM = L::size_M(m, n), newm = L::size_m(m, n);
            const size_type sM = std::min(size_major(), newM);
            for (size_type M = 0; M < sM; ++M)
                self().visit_major(M, [&](size_type mi, const T& x) {
                    if (mi < newm) nz.push_back({M, mi, x});
                });
        }
        self().reshape(m, n);
        self().assign_sorted(nz);
    }

    // ---- 赋值 -----------------------------------------------------------
    template <class E>
    D& operator=(const matrix_expression<E>& e) {
        D temp(e);
        self().swap(temp);
        return self();
    }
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
    // sparse_assign 先收集再写入，天然别名安全
    template <class E>
    D& operator+=(const matrix_expression<E>& e) {
        return plus_assign(e);
    }
    template <class E>
    D& operator-=(const matrix_expression<E>& e) {
        return minus_assign(e);
    }
    template <class S, class = std::enable_if_t<is_scalar_type_v<S>>>
    D& operator*=(const S& s) {
        detail::matrix_assign_scalar<scalar_multiplies_assign>(self(), s);
        return self();
    }
    template <class S, class = std::enable_if_t<is_scalar_type_v<S>>>
    D& operator/=(const S& s) {
        detail::matrix_assign_scalar<scalar_divides_assign>(self(), s);
        return self();
    }

    // ---- 由 detail::matrix_assign / matrix_assign_scalar 回调 -------------
    template <class F, class E>
    void sparse_assign(const E& e) {
        static_assert(F::kind != assign_kind::multiplicative, "element-wise *= on sparse matrices is not supported");
        if constexpr (F::kind == assign_kind::assign) {
            self().assign_sorted(collect(e));
        } else {
            for (const auto& en : collect(e)) {
                T* p = self().find(en.major, en.minor);
                T y = p ? *p : T();
                F::apply(y, en.value);
                if (p) *p = y;
                else if (y != T()) self().insert(en.major, en.minor) = y;
            }
        }
    }
    template <class F, class S>
    void apply_to_stored(const S& s) {
        self().for_each_value([&](T& x) { F::apply(x, s); });
    }

private:
    // 沿主方向用 e 的访问者收集非零元：结果天然按 (M, mi) 递增。
    // 稠密源走基类默认访问者（逐个求值），稀疏/结构化源只走结构非零元。
    template <class E>
    sparse_entries<T> collect(const E& e) const {
        sparse_entries<T> nz;
        const size_type sM = size_major();
        for (size_type M = 0; M < sM; ++M) {
            auto push = [&](size_type mi, const auto& v) {
                const T x(v);
                if (x != T()) nz.push_back({M, mi, x});
            };
            if constexpr (is_row_major_v<L>) e.visit_row(M, push);
            else e.visit_col(M, push);
        }
        return nz;
    }
};

}  // namespace detail

// ===========================================================================
// mapped_matrix：std::map<key, T>，key = M · size_minor + mi
// 键按 (M, mi) 的字典序排列，所以一条主向量是 map 中一段连续区间。
// ===========================================================================
template <class T, class L = row_major, class A = std::map<size_type, T>>
class mapped_matrix : public detail::sparse_matrix_ops<mapped_matrix<T, L, A>, T, L> {
    using self_type = mapped_matrix<T, L, A>;
    using base_type = detail::sparse_matrix_ops<self_type, T, L>;

public:
    using base_type::operator=;
    using array_type = A;

    mapped_matrix() = default;
    mapped_matrix(size_type m, size_type n, size_type nnz = 0) : size1_(m), size2_(n) { (void)nnz; }
    template <class E>
    mapped_matrix(const matrix_expression<E>& e) : size1_(e().size1()), size2_(e().size2()) {
        this->template sparse_assign<scalar_assign>(e());
    }
    mapped_matrix(const mapped_matrix&) = default;
    mapped_matrix(mapped_matrix&&) noexcept = default;
    mapped_matrix& operator=(const mapped_matrix&) = default;
    mapped_matrix& operator=(mapped_matrix&&) noexcept = default;

    size_type size1() const { return size1_; }
    size_type size2() const { return size2_; }
    size_type nnz() const { return data_.size(); }
    void reserve(size_type) {}
    void clear() { data_.clear(); }
    const array_type& data() const { return data_; }

    void swap(mapped_matrix& m) noexcept {
        std::swap(size1_, m.size1_);
        std::swap(size2_, m.size2_);
        data_.swap(m.data_);
    }
    friend void swap(mapped_matrix& a, mapped_matrix& b) noexcept { a.swap(b); }

    // ---- 原语 -----------------------------------------------------------
    const T* find(size_type M, size_type mi) const {
        auto it = data_.find(key(M, mi));
        return it == data_.end() ? nullptr : &it->second;
    }
    T* find(size_type M, size_type mi) {
        auto it = data_.find(key(M, mi));
        return it == data_.end() ? nullptr : &it->second;
    }
    T& insert(size_type M, size_type mi) { return data_[key(M, mi)]; }
    void erase(size_type M, size_type mi) { data_.erase(key(M, mi)); }
    template <class F>
    void visit_major(size_type M, F&& f) const {
        const size_type base = key(M, 0);
        const auto last = data_.lower_bound(base + this->size_minor());
        for (auto it = data_.lower_bound(base); it != last; ++it) f(it->first - base, it->second);
    }
    void assign_sorted(const detail::sparse_entries<T>& nz) {
        data_.clear();
        for (const auto& e : nz) data_.emplace_hint(data_.end(), key(e.major, e.minor), e.value);
    }
    template <class F>
    void for_each_value(F&& f) {
        for (auto& p : data_) f(p.second);
    }
    void reshape(size_type m, size_type n) {
        data_.clear();
        size1_ = m;
        size2_ = n;
    }

private:
    size_type key(size_type M, size_type mi) const { return M * this->size_minor() + mi; }

    size_type size1_ = 0;
    size_type size2_ = 0;
    array_type data_;
};

// ===========================================================================
// compressed_matrix：CSR / CSC
//
//   ptr_   长度 size_major + 1；第 M 条主向量的元素在 [ptr_[M], ptr_[M+1])
//   index_ 每个元素的次下标（每段内递增）
//   value_ 每个元素的值
//
// 例：row_major 的
//     [1 0 2]
//     [0 0 3]      ptr_ = {0, 2, 3, 4}, index_ = {0, 2, 2, 0}, value_ = {1, 2, 3, 4}
//     [4 0 0]
// ===========================================================================
template <class T, class L = row_major>
class compressed_matrix : public detail::sparse_matrix_ops<compressed_matrix<T, L>, T, L> {
    using self_type = compressed_matrix<T, L>;
    using base_type = detail::sparse_matrix_ops<self_type, T, L>;

public:
    using base_type::operator=;

    compressed_matrix() : ptr_(1, 0) {}
    compressed_matrix(size_type m, size_type n, size_type nnz = 0)
        : size1_(m), size2_(n), ptr_(L::size_M(m, n) + 1, 0) {
        reserve(nnz);
    }
    template <class E>
    compressed_matrix(const matrix_expression<E>& e)
        : size1_(e().size1()), size2_(e().size2()), ptr_(L::size_M(size1_, size2_) + 1, 0) {
        this->template sparse_assign<scalar_assign>(e());
    }
    compressed_matrix(const compressed_matrix&) = default;
    compressed_matrix(compressed_matrix&&) noexcept = default;
    compressed_matrix& operator=(const compressed_matrix&) = default;
    compressed_matrix& operator=(compressed_matrix&&) noexcept = default;

    size_type size1() const { return size1_; }
    size_type size2() const { return size2_; }
    size_type nnz() const { return index_.size(); }
    size_type nnz_capacity() const { return index_.capacity(); }
    void reserve(size_type nnz) {
        index_.reserve(nnz);
        value_.reserve(nnz);
    }
    void clear() {
        std::fill(ptr_.begin(), ptr_.end(), size_type(0));
        index_.clear();
        value_.clear();
    }

    // 原始 CSR/CSC 数组（Boost 中的 index1_data / index2_data / value_data）
    const std::vector<size_type>& index1_data() const { return ptr_; }
    const std::vector<size_type>& index2_data() const { return index_; }
    const std::vector<T>& value_data() const { return value_; }

    void swap(compressed_matrix& m) noexcept {
        std::swap(size1_, m.size1_);
        std::swap(size2_, m.size2_);
        ptr_.swap(m.ptr_);
        index_.swap(m.index_);
        value_.swap(m.value_);
    }
    friend void swap(compressed_matrix& a, compressed_matrix& b) noexcept { a.swap(b); }

    // ---- 原语 -----------------------------------------------------------
    const T* find(size_type M, size_type mi) const {
        const size_type k = lower(M, mi);
        return k < ptr_[M + 1] && index_[k] == mi ? &value_[k] : nullptr;
    }
    T* find(size_type M, size_type mi) {
        const size_type k = lower(M, mi);
        return k < ptr_[M + 1] && index_[k] == mi ? &value_[k] : nullptr;
    }
    // 中间插入：移动后续元素 O(nnz)，并把后面各段的起点 +1 O(size_major)
    T& insert(size_type M, size_type mi) {
        const size_type k = lower(M, mi);
        index_.insert(index_.begin() + k, mi);
        value_.insert(value_.begin() + k, T());
        for (size_type q = M + 1; q < ptr_.size(); ++q) ++ptr_[q];
        return value_[k];
    }
    void erase(size_type M, size_type mi) {
        const size_type k = lower(M, mi);
        if (k < ptr_[M + 1] && index_[k] == mi) {
            index_.erase(index_.begin() + k);
            value_.erase(value_.begin() + k);
            for (size_type q = M + 1; q < ptr_.size(); ++q) --ptr_[q];
        }
    }
    template <class F>
    void visit_major(size_type M, F&& f) const {
        for (size_type k = ptr_[M]; k < ptr_[M + 1]; ++k) f(index_[k], value_[k]);
    }
    // 计数排序式的构建：先数每段的元素个数，再做前缀和，O(nnz + size_major)
    void assign_sorted(const detail::sparse_entries<T>& nz) {
        std::fill(ptr_.begin(), ptr_.end(), size_type(0));
        for (const auto& e : nz) ++ptr_[e.major + 1];
        std::partial_sum(ptr_.begin(), ptr_.end(), ptr_.begin());
        index_.clear();
        value_.clear();
        reserve(nz.size());
        for (const auto& e : nz) {
            index_.push_back(e.minor);
            value_.push_back(e.value);
        }
    }
    template <class F>
    void for_each_value(F&& f) {
        for (auto& x : value_) f(x);
    }
    void reshape(size_type m, size_type n) {
        size1_ = m;
        size2_ = n;
        ptr_.assign(L::size_M(m, n) + 1, 0);
        index_.clear();
        value_.clear();
    }

private:
    // 第 M 段中第一个次下标 >= mi 的位置
    size_type lower(size_type M, size_type mi) const {
        const auto first = index_.begin() + ptr_[M], last = index_.begin() + ptr_[M + 1];
        return size_type(std::lower_bound(first, last, mi) - index_.begin());
    }

    size_type size1_ = 0;
    size_type size2_ = 0;
    std::vector<size_type> ptr_;
    std::vector<size_type> index_;
    std::vector<T> value_;
};

// ===========================================================================
// coordinate_matrix：COO 三元组
//
//   append_element(i, j, x)  O(1) 追加，允许乱序、允许重复（重复项在排序时相加）
//   sort()                   按 (M, mi) 排序并合并重复项；任何读取操作都会先自动调用它
//
// 典型用法（有限元组装）：
//   coordinate_matrix<double> K(n, n);
//   for (auto& elem : elements) for (...) K.append_element(i, j, k_ij);  // 大量乱序追加
//   compressed_matrix<double> A(K);   // 一次性转成 CSR 用于计算
//
// 实现上把三元组编码成 (key = M · size_minor + mi, value) 两个数组；
// 排序状态是 mutable 的，所以 const 对象也能"惰性排序"——这意味着
// 同一个 coordinate_matrix 不能在多个线程中同时读取，除非先显式调用 sort()。
// ===========================================================================
template <class T, class L = row_major>
class coordinate_matrix : public detail::sparse_matrix_ops<coordinate_matrix<T, L>, T, L> {
    using self_type = coordinate_matrix<T, L>;
    using base_type = detail::sparse_matrix_ops<self_type, T, L>;

public:
    using base_type::operator=;

    coordinate_matrix() = default;
    coordinate_matrix(size_type m, size_type n, size_type nnz = 0) : size1_(m), size2_(n) { reserve(nnz); }
    template <class E>
    coordinate_matrix(const matrix_expression<E>& e) : size1_(e().size1()), size2_(e().size2()) {
        this->template sparse_assign<scalar_assign>(e());
    }
    coordinate_matrix(const coordinate_matrix&) = default;
    coordinate_matrix(coordinate_matrix&&) noexcept = default;
    coordinate_matrix& operator=(const coordinate_matrix&) = default;
    coordinate_matrix& operator=(coordinate_matrix&&) noexcept = default;

    size_type size1() const { return size1_; }
    size_type size2() const { return size2_; }
    size_type nnz() const {
        sort();
        return key_.size();
    }
    void reserve(size_type nnz) {
        key_.reserve(nnz);
        value_.reserve(nnz);
    }
    void clear() {
        key_.clear();
        value_.clear();
        sorted_ = true;
    }
    bool sorted() const { return sorted_; }

    // 追加一个三元组（不查重）。若恰好按顺序追加，仍保持"已排序"状态
    void append_element(size_type i, size_type j, const T& x) {
        MUBLAS_CHECK_INDEX(i, size1_);
        MUBLAS_CHECK_INDEX(j, size2_);
        const size_type k = key(this->major_of(i, j), this->minor_of(i, j));
        if (!key_.empty() && key_.back() >= k) sorted_ = false;
        key_.push_back(k);
        value_.push_back(x);
    }

    // 稳定排序 + 合并重复键。稳定性保证重复项按追加顺序相加（浮点结果可复现）
    void sort() const {
        if (sorted_) return;
        std::vector<size_type> perm(key_.size());
        std::iota(perm.begin(), perm.end(), size_type(0));
        std::stable_sort(perm.begin(), perm.end(), [&](size_type a, size_type b) { return key_[a] < key_[b]; });
        std::vector<size_type> k2;
        std::vector<T> v2;
        k2.reserve(key_.size());
        v2.reserve(key_.size());
        for (size_type p : perm) {
            if (!k2.empty() && k2.back() == key_[p])
                v2.back() += value_[p];
            else {
                k2.push_back(key_[p]);
                v2.push_back(value_[p]);
            }
        }
        key_.swap(k2);
        value_.swap(v2);
        sorted_ = true;
    }

    void swap(coordinate_matrix& m) noexcept {
        std::swap(size1_, m.size1_);
        std::swap(size2_, m.size2_);
        key_.swap(m.key_);
        value_.swap(m.value_);
        std::swap(sorted_, m.sorted_);
    }
    friend void swap(coordinate_matrix& a, coordinate_matrix& b) noexcept { a.swap(b); }

    // ---- 原语（都先确保已排序）-------------------------------------------
    const T* find(size_type M, size_type mi) const {
        const size_type p = lower(key(M, mi));
        return p < key_.size() && key_[p] == key(M, mi) ? &value_[p] : nullptr;
    }
    T* find(size_type M, size_type mi) {
        const size_type p = lower(key(M, mi));
        return p < key_.size() && key_[p] == key(M, mi) ? &value_[p] : nullptr;
    }
    T& insert(size_type M, size_type mi) {
        const size_type p = lower(key(M, mi));
        key_.insert(key_.begin() + p, key(M, mi));
        value_.insert(value_.begin() + p, T());
        return value_[p];
    }
    void erase(size_type M, size_type mi) {
        const size_type p = lower(key(M, mi));
        if (p < key_.size() && key_[p] == key(M, mi)) {
            key_.erase(key_.begin() + p);
            value_.erase(value_.begin() + p);
        }
    }
    template <class F>
    void visit_major(size_type M, F&& f) const {
        const size_type base = key(M, 0);
        const size_type last = lower(base + this->size_minor());
        for (size_type p = lower(base); p < last; ++p) f(key_[p] - base, value_[p]);
    }
    void assign_sorted(const detail::sparse_entries<T>& nz) {
        clear();
        reserve(nz.size());
        for (const auto& e : nz) {
            key_.push_back(key(e.major, e.minor));
            value_.push_back(e.value);
        }
    }
    template <class F>
    void for_each_value(F&& f) {
        sort();
        for (auto& x : value_) f(x);
    }
    void reshape(size_type m, size_type n) {
        clear();
        size1_ = m;
        size2_ = n;
    }

private:
    size_type key(size_type M, size_type mi) const { return M * this->size_minor() + mi; }
    size_type lower(size_type k) const {
        sort();
        return size_type(std::lower_bound(key_.begin(), key_.end(), k) - key_.begin());
    }

    size_type size1_ = 0;
    size_type size2_ = 0;
    mutable std::vector<size_type> key_;
    mutable std::vector<T> value_;
    mutable bool sorted_ = true;
};

}  // namespace mublas
