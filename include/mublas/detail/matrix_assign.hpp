// detail/matrix_assign.hpp —— 矩阵赋值算法：按存储类别与布局分派
#pragma once

#include "../expression.hpp"

#include <type_traits>

namespace mublas {
namespace detail {

// 目标类型若声明了 layout_type 就按其布局顺序遍历，否则按行主序
template <class M, class = void>
struct layout_of {
    using type = row_major;
};
template <class M>
struct layout_of<M, std::void_t<typename M::layout_type>> {
    using type = typename M::layout_type;
};
template <class M>
using layout_of_t = typename layout_of<M>::type;

}  // namespace detail

template <class E, class F>
class matrix_unary2;

namespace detail {

// 推断矩阵表达式"底层数据"的布局，用来为 gmv、三角求解等选择访存友好的循环顺序：
//   matrix<T, L>        -> L
//   matrix_reference<M> -> M 的布局
//   trans(e) / herm(e)  -> e 布局的转置（列主序矩阵的转置按行是连续的）
//   其他表达式           -> row_major
template <class E>
struct preferred_layout {
    using type = layout_of_t<E>;
};
template <class E>
using preferred_layout_t = typename preferred_layout<E>::type;
template <class E>
struct preferred_layout<matrix_reference<E>> {
    using type = preferred_layout_t<std::remove_const_t<E>>;
};
template <class E, class F>
struct preferred_layout<matrix_unary2<E, F>> {
    using type = typename preferred_layout_t<E>::transposed_layout;
};

// 按布局顺序（major 外层、minor 内层）遍历全部 (i, j)
template <class L, class Fn>
void for_each_index(size_type m, size_type n, Fn&& fn) {
    const size_type sM = L::size_M(m, n), sm = L::size_m(m, n);
    for (size_type M = 0; M < sM; ++M)
        for (size_type mi = 0; mi < sm; ++mi) fn(L::index1(M, mi), L::index2(M, mi));
}

// m op= e
template <class F, class M, class E>
void matrix_assign(M& m, const matrix_expression<E>& ae) {
    const E& e = ae();
    MUBLAS_CHECK_SIZE(m.size1(), e.size1());
    MUBLAS_CHECK_SIZE(m.size2(), e.size2());
    using source_tag = typename E::storage_category;
    using target_tag = typename M::storage_category;
    using L = layout_of_t<M>;

    if constexpr (is_sparse_v<target_tag>) {
        // 稀疏目标：由稀疏容器实现（第 12 步）
        m.template sparse_assign<F>(e);
    } else if constexpr (is_packed_v<target_tag>) {
        // packed 目标：只遍历目标的存储区域（第 9 步）
        m.template packed_assign<F>(e);
    } else if constexpr (!is_dense_v<source_tag> && F::kind == assign_kind::assign) {
        // 稠密目标 = 结构化/稀疏源：清零后只写入源的结构非零元
        using value_type = typename M::value_type;
        for_each_index<L>(m.size1(), m.size2(), [&](size_type i, size_type j) { m(i, j) = value_type(); });
        for (size_type i = 0; i < e.size1(); ++i)
            e.visit_row(i, [&](size_type j, const auto& v) { F::apply(m(i, j), v); });
    } else if constexpr (!is_dense_v<source_tag> && F::kind == assign_kind::additive) {
        // 稠密目标 += 结构化/稀疏源：零元是无操作
        for (size_type i = 0; i < e.size1(); ++i)
            e.visit_row(i, [&](size_type j, const auto& v) { F::apply(m(i, j), v); });
    } else {
        for_each_index<L>(m.size1(), m.size2(), [&](size_type i, size_type j) { F::apply(m(i, j), e(i, j)); });
    }
}

// m op= 标量
template <class F, class M, class T>
void matrix_assign_scalar(M& m, const T& t) {
    using target_tag = typename M::storage_category;
    if constexpr (!is_dense_v<target_tag>) {
        // packed / 稀疏容器只作用于已存储元素
        m.template apply_to_stored<F>(t);
    } else {
        using L = layout_of_t<M>;
        for_each_index<L>(m.size1(), m.size2(), [&](size_type i, size_type j) { F::apply(m(i, j), t); });
    }
}

}  // namespace detail
}  // namespace mublas
