// expression.hpp —— 表达式模板的基石
//
//  * vector_expression<E> / vector_container<C>：CRTP 基类
//  * vector_reference<E>：容器在表达式树中的"闭包"（持有引用）
//  * indexed_iterator：基于 "下标 + operator()" 的通用迭代器
//  * noalias()：跳过临时量的直接赋值
//
// ---------------------------------------------------------------------------
// 闭包 (closure) 规则 —— 每个向量类型都要声明两个类型：
//   const_closure_type : 在表达式中以只读方式持有自己时使用的类型
//   closure_type       : 在代理中以可写方式持有自己时使用的类型
// 容器（vector 等）体积大且生命周期由用户管理 —— 闭包是 vector_reference（引用）；
// 表达式节点与代理体积小、常为临时对象 —— 闭包就是自身（按值拷贝）。
// ---------------------------------------------------------------------------
#pragma once

#include "functional.hpp"

#include <iterator>
#include <type_traits>
#include <utility>

namespace mublas {

// ===========================================================================
// CRTP 基类
// ===========================================================================
template <class E>
class vector_expression {
public:
    using expression_type = E;

    // 取回派生类对象。派生类会定义 operator()(size_type) 而隐藏这里的 operator()()，
    // 所以只能通过基类引用调用：  void f(const vector_expression<E>& e) { e().size(); }
    const E& operator()() const { return static_cast<const E&>(*this); }
    E& operator()() { return static_cast<E&>(*this); }

protected:
    vector_expression() = default;
    ~vector_expression() = default;
};

// 容器：拥有存储的向量（vector / bounded_vector / 稀疏向量）
template <class C>
class vector_container : public vector_expression<C> {
public:
    using container_type = C;
    using vector_expression<C>::operator();

protected:
    vector_container() = default;
    ~vector_container() = default;
};

// ===========================================================================
// indexed_iterator：用 (*c)(i) 访问元素的通用前向/双向迭代器
// 对稠密表达式而言，"遍历全部下标" 就是正确的结构遍历。
// ===========================================================================
template <class C, class Ref>
class indexed_iterator {
public:
    using iterator_category = std::bidirectional_iterator_tag;
    using value_type = typename std::remove_const_t<C>::value_type;
    using difference_type = std::ptrdiff_t;
    using reference = Ref;
    using pointer = void;

    indexed_iterator() = default;
    indexed_iterator(C& c, size_type i) : c_(&c), i_(i) {}

    reference operator*() const { return (*c_)(i_); }
    size_type index() const { return i_; }

    indexed_iterator& operator++() { ++i_; return *this; }
    indexed_iterator operator++(int) { auto t = *this; ++i_; return t; }
    indexed_iterator& operator--() { --i_; return *this; }
    indexed_iterator operator--(int) { auto t = *this; --i_; return t; }

    friend bool operator==(const indexed_iterator& a, const indexed_iterator& b) { return a.i_ == b.i_; }
    friend bool operator!=(const indexed_iterator& a, const indexed_iterator& b) { return a.i_ != b.i_; }

private:
    C* c_ = nullptr;
    size_type i_ = 0;
};

// ===========================================================================
// vector_reference<E>：容器的闭包
//
// 浅 const 语义：即使 vector_reference 本身是 const，只要 E 不是 const，
// operator() 仍返回可写引用 —— 它就像一个"指针"。
// ===========================================================================
template <class E>
class vector_reference : public vector_expression<vector_reference<E>> {
    using plain_type = std::remove_const_t<E>;

public:
    using referred_type = E;
    using value_type = typename plain_type::value_type;
    using const_reference = typename plain_type::const_reference;
    using reference = std::conditional_t<std::is_const_v<E>, const_reference, typename plain_type::reference>;
    using storage_category = typename plain_type::storage_category;
    using const_closure_type = vector_reference;
    using closure_type = vector_reference;
    using const_iterator = typename plain_type::const_iterator;
    using iterator =
        std::conditional_t<std::is_const_v<E>, const_iterator, typename plain_type::iterator>;

    explicit vector_reference(E& e) : e_(&e) {}

    E& expression() const { return *e_; }

    size_type size() const { return e_->size(); }
    reference operator()(size_type i) const { return (*e_)(i); }
    reference operator[](size_type i) const { return (*e_)(i); }

    const_iterator cbegin() const { return static_cast<const plain_type&>(*e_).begin(); }
    const_iterator cend() const { return static_cast<const plain_type&>(*e_).end(); }
    const_iterator begin() const { return cbegin(); }
    const_iterator end() const { return cend(); }

private:
    E* e_;
};

// ===========================================================================
// noalias：声明"左值不出现在右侧表达式中"，从而直接赋值、不建临时量
//
//   noalias(v) = a + b;     // 直接写 v
//   noalias(row(m, 0)) += w; // 也可以作用于临时代理（按值保存）
// ===========================================================================
template <class C>
class noalias_proxy {
    // C 为左值引用时保存引用；为右值（临时代理）时按值保存
    using holder_type = std::conditional_t<std::is_lvalue_reference_v<C>, C, std::remove_reference_t<C>>;

public:
    explicit noalias_proxy(C&& c) : lval_(std::forward<C>(c)) {}

    template <class E>
    noalias_proxy& operator=(const E& e) {
        lval_.assign(e);
        return *this;
    }
    template <class E>
    noalias_proxy& operator+=(const E& e) {
        lval_.plus_assign(e);
        return *this;
    }
    template <class E>
    noalias_proxy& operator-=(const E& e) {
        lval_.minus_assign(e);
        return *this;
    }

private:
    holder_type lval_;
};

template <class C>
noalias_proxy<C&&> noalias(C&& c) {
    return noalias_proxy<C&&>(std::forward<C>(c));
}

// ===========================================================================
// 矩阵 CRTP 基类
//
// 结构感知遍历（visitor）：
//   e.visit_row(i, f)  对第 i 行中"结构上可能非零"的元素按列号递增调用 f(j, value)
//   e.visit_col(j, f)  对第 j 列中"结构上可能非零"的元素按行号递增调用 f(i, value)
// 基类给出遍历全部元素的默认实现；带状、三角、稀疏矩阵以及相关表达式节点覆盖它。
// 调用方总是通过派生类对象调用（e().visit_row），因此派生类的同名函数会"隐藏"
// 这里的默认版本——这就是 CRTP 下的静态"重写"。
// ===========================================================================
template <class E>
class matrix_expression {
public:
    using expression_type = E;

    const E& operator()() const { return static_cast<const E&>(*this); }
    E& operator()() { return static_cast<E&>(*this); }

    template <class F>
    void visit_row(size_type i, F&& f) const {
        const E& e = (*this)();
        const size_type n = e.size2();
        for (size_type j = 0; j < n; ++j) f(j, e(i, j));
    }
    template <class F>
    void visit_col(size_type j, F&& f) const {
        const E& e = (*this)();
        const size_type m = e.size1();
        for (size_type i = 0; i < m; ++i) f(i, e(i, j));
    }

protected:
    matrix_expression() = default;
    ~matrix_expression() = default;
};

template <class C>
class matrix_container : public matrix_expression<C> {
public:
    using container_type = C;
    using matrix_expression<C>::operator();

protected:
    matrix_container() = default;
    ~matrix_container() = default;
};

// matrix_reference<E>：矩阵容器的闭包，语义同 vector_reference
template <class E>
class matrix_reference : public matrix_expression<matrix_reference<E>> {
    using plain_type = std::remove_const_t<E>;

public:
    using referred_type = E;
    using value_type = typename plain_type::value_type;
    using const_reference = typename plain_type::const_reference;
    using reference = std::conditional_t<std::is_const_v<E>, const_reference, typename plain_type::reference>;
    using storage_category = typename plain_type::storage_category;
    using const_closure_type = matrix_reference;
    using closure_type = matrix_reference;

    explicit matrix_reference(E& e) : e_(&e) {}

    E& expression() const { return *e_; }

    size_type size1() const { return e_->size1(); }
    size_type size2() const { return e_->size2(); }
    reference operator()(size_type i, size_type j) const { return (*e_)(i, j); }

    // 必须转发访问者，否则会退化为基类的"遍历全部"
    template <class F>
    void visit_row(size_type i, F&& f) const {
        static_cast<const plain_type&>(*e_).visit_row(i, std::forward<F>(f));
    }
    template <class F>
    void visit_col(size_type j, F&& f) const {
        static_cast<const plain_type&>(*e_).visit_col(j, std::forward<F>(f));
    }

private:
    E* e_;
};

}  // namespace mublas
