// functional.hpp —— 标量函子、赋值函子、存储类别标签、存储布局与三角类型
//
// 在 Boost.uBLAS 中，functional.hpp 是"策略 (policy)"的集中地：
//   * 表达式节点 vector_unary<E, F> 中的 F 就是这里的标量一元函子；
//   * 赋值算法 vector_assign<F>(v, e) 中的 F 就是这里的赋值函子；
//   * matrix<T, L> 中的 L 是存储布局 (row_major / column_major)；
//   * triangular_matrix<T, TRI> 中的 TRI 是三角类型 (lower / upper ...)。
// 把这些"小策略"做成只有静态成员函数的空结构体，编译器可以完全内联。
#pragma once

#include "config.hpp"
#include "traits.hpp"

namespace mublas {

// ===========================================================================
// 1. 存储类别标签 (storage category)
// ===========================================================================
struct dense_tag {};   // 每个元素都存在
struct packed_tag {};  // 只存储某个结构区域（三角 / 带状），区域外为结构零
struct sparse_tag {};  // 只存储非零元

template <class Tag>
inline constexpr bool is_dense_v = std::is_same_v<Tag, dense_tag>;
template <class Tag>
inline constexpr bool is_sparse_v = std::is_same_v<Tag, sparse_tag>;
template <class Tag>
inline constexpr bool is_packed_v = std::is_same_v<Tag, packed_tag>;

// 二元表达式的存储类别：
//   两边都稀疏              -> sparse（只需遍历两边非零元的并集）
//   两边都非稠密（含 packed）-> packed（结构仍然受限，按结构遍历）
//   否则                    -> dense
template <class A, class B>
using binary_storage_t =
    std::conditional_t<is_sparse_v<A> && is_sparse_v<B>, sparse_tag,
                       std::conditional_t<!is_dense_v<A> && !is_dense_v<B>, packed_tag, dense_tag>>;

// ===========================================================================
// 2. 标量一元函子：result_type apply(argument)
// ===========================================================================
template <class T>
struct scalar_identity {
    using argument_type = T;
    using result_type = T;
    static result_type apply(const T& t) { return t; }
};

template <class T>
struct scalar_negate {
    using argument_type = T;
    using result_type = T;
    static result_type apply(const T& t) { return -t; }
};

template <class T>
struct scalar_conj {
    using argument_type = T;
    using result_type = T;
    static result_type apply(const T& t) { return type_traits<T>::conj(t); }
};

template <class T>
struct scalar_real {
    using argument_type = T;
    using result_type = typename type_traits<T>::real_type;
    static result_type apply(const T& t) { return type_traits<T>::real(t); }
};

template <class T>
struct scalar_imag {
    using argument_type = T;
    using result_type = typename type_traits<T>::real_type;
    static result_type apply(const T& t) { return type_traits<T>::imag(t); }
};

// ===========================================================================
// 3. 标量二元函子：result_type apply(a, b)，结果类型由 promote_traits 决定
// ===========================================================================
template <class T1, class T2>
struct scalar_plus {
    using result_type = promote_t<T1, T2>;
    static result_type apply(const T1& a, const T2& b) { return result_type(a) + result_type(b); }
};

template <class T1, class T2>
struct scalar_minus {
    using result_type = promote_t<T1, T2>;
    static result_type apply(const T1& a, const T2& b) { return result_type(a) - result_type(b); }
};

template <class T1, class T2>
struct scalar_multiplies {
    using result_type = promote_t<T1, T2>;
    static result_type apply(const T1& a, const T2& b) { return result_type(a) * result_type(b); }
};

template <class T1, class T2>
struct scalar_divides {
    using result_type = promote_t<T1, T2>;
    static result_type apply(const T1& a, const T2& b) { return result_type(a) / result_type(b); }
};

// ===========================================================================
// 4. 赋值函子：apply(目标引用, 值)
//
// kind 用于赋值算法的分派：
//   assign         —— 覆盖写；源为稀疏时需要先清零目标
//   additive       —— += / -=；源中的零元是"无操作"，因此只需遍历源的非零元
//   multiplicative —— *= / /=；必须遍历全部元素
// 目标引用用模板参数 R&& 接收，这样也能接受"代理引用"（例如厄米矩阵元素代理）。
// ===========================================================================
enum class assign_kind { assign, additive, multiplicative };

struct scalar_assign {
    static constexpr assign_kind kind = assign_kind::assign;
    template <class R, class T>
    static void apply(R&& r, const T& t) { r = t; }
};

struct scalar_plus_assign {
    static constexpr assign_kind kind = assign_kind::additive;
    template <class R, class T>
    static void apply(R&& r, const T& t) { r += t; }
};

struct scalar_minus_assign {
    static constexpr assign_kind kind = assign_kind::additive;
    template <class R, class T>
    static void apply(R&& r, const T& t) { r -= t; }
};

struct scalar_multiplies_assign {
    static constexpr assign_kind kind = assign_kind::multiplicative;
    template <class R, class T>
    static void apply(R&& r, const T& t) { r *= t; }
};

struct scalar_divides_assign {
    static constexpr assign_kind kind = assign_kind::multiplicative;
    template <class R, class T>
    static void apply(R&& r, const T& t) { r /= t; }
};

// ===========================================================================
// 5. 存储布局：二维下标 (i, j) 与一维线性地址之间的映射
//
// "major" 是外层循环的维度，"minor" 是内层（连续存储）的维度：
//   row_major    : major = 行 i，minor = 列 j，地址 = i * n + j
//   column_major : major = 列 j，minor = 行 i，地址 = j * m + i
// 赋值算法按 major/minor 顺序遍历，从而总是顺序访问内存。
// ===========================================================================
struct row_major_tag {};
struct column_major_tag {};

struct column_major;

struct row_major {
    using orientation_category = row_major_tag;
    using transposed_layout = column_major;

    static size_type storage_size(size_type m, size_type n) { return m * n; }
    static size_type element(size_type i, size_type m, size_type j, size_type n) {
        (void)m;
        return i * n + j;
    }
    static size_type size_M(size_type m, size_type) { return m; }
    static size_type size_m(size_type, size_type n) { return n; }
    // 由 (major, minor) 还原 (i, j)
    static size_type index1(size_type M, size_type) { return M; }
    static size_type index2(size_type, size_type mi) { return mi; }
};

struct column_major {
    using orientation_category = column_major_tag;
    using transposed_layout = row_major;

    static size_type storage_size(size_type m, size_type n) { return m * n; }
    static size_type element(size_type i, size_type m, size_type j, size_type n) {
        (void)n;
        return j * m + i;
    }
    static size_type size_M(size_type, size_type n) { return n; }
    static size_type size_m(size_type m, size_type) { return m; }
    static size_type index1(size_type, size_type mi) { return mi; }
    static size_type index2(size_type M, size_type) { return M; }
};

template <class L>
inline constexpr bool is_row_major_v = std::is_same_v<typename L::orientation_category, row_major_tag>;

// ===========================================================================
// 6. 三角类型：既是 triangular_matrix 的模板参数，也是三角求解的标签
//
// basic_triangle<Lower, Diag>：
//   Lower = true  : 下三角 (i >= j)；false : 上三角 (i <= j)
//   Diag  = 0     : 普通（对角元为存储值）
//           1     : 单位 (unit)，对角元恒为 1，不可写
//           2     : 严格 (strict)，对角元恒为 0，不可写
// 三种对角变体共用同一种 packed 存储（对角线位置在 unit/strict 时闲置），
// 这样实现最简单，代价是多占 n 个元素的空间。
// ===========================================================================
template <bool Lower, int Diag>
struct basic_triangle {
    static constexpr bool is_lower = Lower;
    static constexpr bool is_upper = !Lower;
    static constexpr bool is_unit = Diag == 1;
    static constexpr bool is_strict = Diag == 2;

    using transpose_type = basic_triangle<!Lower, Diag>;
    using storage_triangle = basic_triangle<Lower, 0>;

    // (i, j) 位于存储三角内（含对角线）
    static constexpr bool in_storage(size_type i, size_type j) { return Lower ? i >= j : i <= j; }
    // (i, j) 是"自由"元素：由用户数据决定，可以写入
    static constexpr bool is_free(size_type i, size_type j) {
        return in_storage(i, j) && (Diag == 0 || i != j);
    }
    // (i, j) 恒为 1
    static constexpr bool is_one(size_type i, size_type j) { return Diag == 1 && i == j; }
    // (i, j) 恒为 0
    static constexpr bool is_zero(size_type i, size_type j) {
        return !in_storage(i, j) || (Diag == 2 && i == j);
    }

    static size_type packed_size(size_type n) { return n * (n + 1) / 2; }

    // packed 存储下 (i, j) 的线性地址，要求 in_storage(i, j)。
    // "下三角+行主序" 与 "上三角+列主序" 互为转置，使用同一公式；另两种同理。
    template <class L>
    static size_type element(size_type i, size_type j, size_type n) {
        constexpr bool short_rows_first = (Lower == is_row_major_v<L>);
        // M = major 下标, mi = minor 下标
        const size_type M = is_row_major_v<L> ? i : j;
        const size_type mi = is_row_major_v<L> ? j : i;
        if constexpr (short_rows_first) {
            // 第 M 条 major 线长度为 M+1：前面共 M(M+1)/2 个元素
            return M * (M + 1) / 2 + mi;
        } else {
            // 第 M 条 major 线长度为 n-M，起点 minor = M
            return M * (2 * n - M + 1) / 2 + (mi - M);
        }
    }

    // 第 i 行中结构非零（含单位对角）的列区间 [row_begin, row_end)
    static size_type row_begin(size_type i, size_type) { return Lower ? 0 : (Diag == 2 ? i + 1 : i); }
    static size_type row_end(size_type i, size_type n) { return Lower ? (Diag == 2 ? i : i + 1) : n; }
    // 第 j 列中结构非零的行区间 [col_begin, col_end)
    static size_type col_begin(size_type j, size_type) { return Lower ? (Diag == 2 ? j + 1 : j) : 0; }
    static size_type col_end(size_type j, size_type n) { return Lower ? n : (Diag == 2 ? j : j + 1); }
};

using lower = basic_triangle<true, 0>;
using upper = basic_triangle<false, 0>;
using unit_lower = basic_triangle<true, 1>;
using unit_upper = basic_triangle<false, 1>;
using strict_lower = basic_triangle<true, 2>;
using strict_upper = basic_triangle<false, 2>;

// 与 Boost 同名的求解标签
using lower_tag = lower;
using upper_tag = upper;
using unit_lower_tag = unit_lower;
using unit_upper_tag = unit_upper;

}  // namespace mublas
