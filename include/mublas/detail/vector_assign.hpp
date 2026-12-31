// detail/vector_assign.hpp —— 向量赋值算法：按存储类别分派
//
// 所有形如 v = e、v += e、noalias(v) -= e 的操作最终都调用
//   detail::vector_assign<F>(v, e)
// 其中 F 是 functional.hpp 中的赋值函子。这是表达式模板真正"求值"的地方：
// 一次循环里对每个下标调用 e(i)，整个表达式树在这里被内联展开。
#pragma once

#include "../expression.hpp"

namespace mublas {
namespace detail {

// v op= e
template <class F, class V, class E>
void vector_assign(V& v, const vector_expression<E>& ae) {
    const E& e = ae();
    MUBLAS_CHECK_SIZE(v.size(), e.size());
    using source_tag = typename E::storage_category;
    using target_tag = typename V::storage_category;

    if constexpr (is_sparse_v<target_tag>) {
        // 稀疏目标：由稀疏容器自己实现（第 12 步）
        v.template sparse_assign<F>(e);
    } else if constexpr (!is_dense_v<source_tag> && F::kind == assign_kind::assign) {
        // 稠密目标 = 稀疏源：先清零，再只写入源的非零元
        for (size_type i = 0; i < v.size(); ++i) v(i) = typename V::value_type();
        for (auto it = e.begin(); it != e.end(); ++it) F::apply(v(it.index()), *it);
    } else if constexpr (!is_dense_v<source_tag> && F::kind == assign_kind::additive) {
        // 稠密目标 += 稀疏源：零元是无操作，只需遍历非零元
        for (auto it = e.begin(); it != e.end(); ++it) F::apply(v(it.index()), *it);
    } else {
        // 一般情形：逐下标求值
        const size_type n = v.size();
        for (size_type i = 0; i < n; ++i) F::apply(v(i), e(i));
    }
}

// v op= 标量（*= 与 /=）
template <class F, class V, class T>
void vector_assign_scalar(V& v, const T& t) {
    if constexpr (is_sparse_v<typename V::storage_category>) {
        // 稀疏向量只需作用于已存储元素
        for (auto it = v.begin(); it != v.end(); ++it) F::apply(*it, t);
    } else {
        const size_type n = v.size();
        for (size_type i = 0; i < n; ++i) F::apply(v(i), t);
    }
}

}  // namespace detail
}  // namespace mublas
