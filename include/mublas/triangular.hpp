// triangular.hpp —— 三角矩阵与三角适配器
//
//   triangular_matrix<T, TRI, L, A>   packed 存储的三角矩阵，只保存 n(n+1)/2 个元素
//   triangular_adaptor<M, TRI>         把一个已有矩阵"看作"三角矩阵（不复制数据）
//
// TRI 取 lower / upper / unit_lower / unit_upper / strict_lower / strict_upper（见 functional.hpp）。
//   * 三角以外的元素恒为 0；
//   * unit_* 的对角元恒为 1，strict_* 的对角元恒为 0；
//   * 这些"结构元素"可以读，写入相同的值是无操作，写入其他值抛出 external_logic。
//
// 第 10 步：本文件末尾的三角求解 inplace_solve / solve。
#pragma once

#include "detail/structured.hpp"
#include "matrix_proxy.hpp"

namespace mublas {

template <class T, class TRI = lower, class L = row_major, class A = unbounded_array<T>>
class triangular_matrix : public matrix_container<triangular_matrix<T, TRI, L, A>>,
                          public detail::packed_matrix_ops<triangular_matrix<T, TRI, L, A>> {
    using self_type = triangular_matrix<T, TRI, L, A>;
    using storage_tri = typename TRI::storage_triangle;

public:
    using value_type = T;
    using const_reference = T;
    using reference = detail::element_reference<self_type>;
    using layout_type = L;
    using triangular_type = TRI;
    using array_type = A;
    using storage_category = packed_tag;
    using const_closure_type = matrix_reference<const self_type>;
    using closure_type = matrix_reference<self_type>;

    triangular_matrix() = default;
    explicit triangular_matrix(size_type n) : n_(n), data_(TRI::packed_size(n), T()) {}
    triangular_matrix(size_type m, size_type n) : triangular_matrix(n) {
        MUBLAS_CHECK(m == n, bad_size, "triangular_matrix must be square");
    }
    // 从任意矩阵表达式构造：只取三角部分（投影）
    template <class E>
    triangular_matrix(const matrix_expression<E>& e) : triangular_matrix(e().size1(), e().size2()) {
        this->assign(e);
    }
    triangular_matrix(const triangular_matrix&) = default;
    triangular_matrix(triangular_matrix&&) noexcept = default;
    triangular_matrix& operator=(const triangular_matrix&) = default;
    triangular_matrix& operator=(triangular_matrix&&) noexcept = default;

    // 安全赋值：先构造临时量（可以改变尺寸），再交换
    template <class E>
    triangular_matrix& operator=(const matrix_expression<E>& e) {
        self_type temp(e);
        swap(temp);
        return *this;
    }

    size_type size1() const { return n_; }
    size_type size2() const { return n_; }
    const A& data() const { return data_; }
    A& data() { return data_; }

    // ---- 结构原语 ---------------------------------------------------------
    T get(size_type i, size_type j) const {
        MUBLAS_CHECK_INDEX(i, n_);
        MUBLAS_CHECK_INDEX(j, n_);
        if (TRI::is_one(i, j)) return T(1);
        if (TRI::is_zero(i, j)) return T();
        return data_[TRI::template element<L>(i, j, n_)];
    }
    void set(size_type i, size_type j, const T& v) {
        MUBLAS_CHECK_INDEX(i, n_);
        MUBLAS_CHECK_INDEX(j, n_);
        if (TRI::is_free(i, j))
            data_[TRI::template element<L>(i, j, n_)] = v;
        else
            detail::check_structural_write(v, get(i, j));
    }
    template <class Fn>
    void for_each_free(Fn&& fn) const {
        // 按布局顺序遍历存储三角，跳过 unit/strict 的对角线
        const size_type sM = L::size_M(n_, n_), sm = L::size_m(n_, n_);
        for (size_type M = 0; M < sM; ++M)
            for (size_type mi = 0; mi < sm; ++mi) {
                const size_type i = L::index1(M, mi), j = L::index2(M, mi);
                if (TRI::is_free(i, j)) fn(i, j);
            }
    }
    template <class F, class S>
    void check_scalar(const S& t) const {
        // 单位三角矩阵乘以 t ≠ 1 后对角线不再是 1，结果无法用同一类型表示
        if constexpr (TRI::is_unit && F::kind == assign_kind::multiplicative)
            MUBLAS_CHECK(t == S(1), external_logic, "cannot scale a unit triangular matrix");
    }

    T operator()(size_type i, size_type j) const { return get(i, j); }
    reference operator()(size_type i, size_type j) { return reference(*this, i, j); }

    template <class Fn>
    void visit_row(size_type i, Fn&& f) const {
        for (size_type j = TRI::row_begin(i, n_); j < TRI::row_end(i, n_); ++j) f(j, get(i, j));
    }
    template <class Fn>
    void visit_col(size_type j, Fn&& f) const {
        for (size_type i = TRI::col_begin(j, n_); i < TRI::col_end(j, n_); ++i) f(i, get(i, j));
    }

    void resize(size_type n, bool preserve = true) {
        self_type temp(n);
        if (preserve) {
            const size_type k = std::min(n, n_);
            for_each_free([&](size_type i, size_type j) {
                if (i < k && j < k) temp.set(i, j, get(i, j));
            });
        }
        swap(temp);
    }
    void clear() {
        for (size_type k = 0; k < data_.size(); ++k) data_[k] = T();
    }
    void swap(triangular_matrix& m) {
        std::swap(n_, m.n_);
        data_.swap(m.data_);
    }

private:
    size_type n_ = 0;
    A data_;
};

// ===========================================================================
// triangular_adaptor<M, TRI>：把 M 看作 TRI 型三角矩阵
//   triangular_adaptor<matrix<double>, unit_lower> L(lu);   // LU 分解结果中的 L
// 读：三角外为 0，单位对角为 1；写：只允许写自由元素（写入底层矩阵）。
// ===========================================================================
template <class M, class TRI = lower>
class triangular_adaptor : public matrix_expression<triangular_adaptor<M, TRI>>,
                           public detail::packed_matrix_ops<triangular_adaptor<M, TRI>> {
    using self_type = triangular_adaptor<M, TRI>;
    using plain_type = std::remove_const_t<M>;
    using data_closure = detail::select_closure_t<M>;

public:
    using matrix_type = M;
    using value_type = typename plain_type::value_type;
    using const_reference = value_type;
    using reference = std::conditional_t<std::is_const_v<M>, const_reference, detail::element_reference<self_type>>;
    using layout_type = detail::layout_of_t<plain_type>;
    using triangular_type = TRI;
    using storage_category = packed_tag;
    using const_closure_type = triangular_adaptor;
    using closure_type = triangular_adaptor;

    explicit triangular_adaptor(M& m) : data_(m) {
        MUBLAS_CHECK(m.size1() == m.size2(), bad_size, "triangular_adaptor requires a square matrix");
    }
    triangular_adaptor(const triangular_adaptor&) = default;

    triangular_adaptor& operator=(const triangular_adaptor& a) {
        matrix<value_type> temp(a);
        return this->assign(temp);
    }
    template <class E>
    triangular_adaptor& operator=(const matrix_expression<E>& e) {
        matrix<value_type> temp(e);
        return this->assign(temp);
    }

    size_type size1() const { return data_.size1(); }
    size_type size2() const { return data_.size2(); }
    const data_closure& data() const { return data_; }

    value_type get(size_type i, size_type j) const {
        MUBLAS_CHECK_INDEX(i, size1());
        MUBLAS_CHECK_INDEX(j, size2());
        if (TRI::is_one(i, j)) return value_type(1);
        if (TRI::is_zero(i, j)) return value_type();
        return data_(i, j);
    }
    void set(size_type i, size_type j, const value_type& v) {
        MUBLAS_CHECK_INDEX(i, size1());
        MUBLAS_CHECK_INDEX(j, size2());
        if (TRI::is_free(i, j))
            data_(i, j) = v;
        else
            detail::check_structural_write(v, get(i, j));
    }
    template <class Fn>
    void for_each_free(Fn&& fn) const {
        detail::for_each_index<layout_type>(size1(), size2(), [&](size_type i, size_type j) {
            if (TRI::is_free(i, j)) fn(i, j);
        });
    }
    template <class F, class S>
    void check_scalar(const S& t) const {
        if constexpr (TRI::is_unit && F::kind == assign_kind::multiplicative)
            MUBLAS_CHECK(t == S(1), external_logic, "cannot scale a unit triangular matrix");
    }

    value_type operator()(size_type i, size_type j) const { return get(i, j); }
    reference operator()(size_type i, size_type j) {
        if constexpr (std::is_const_v<M>)
            return get(i, j);
        else
            return reference(*this, i, j);
    }

    template <class Fn>
    void visit_row(size_type i, Fn&& f) const {
        const size_type n = size2();
        for (size_type j = TRI::row_begin(i, n); j < TRI::row_end(i, n); ++j) f(j, get(i, j));
    }
    template <class Fn>
    void visit_col(size_type j, Fn&& f) const {
        const size_type n = size1();
        for (size_type i = TRI::col_begin(j, n); i < TRI::col_end(j, n); ++i) f(i, get(i, j));
    }

private:
    data_closure data_;
};

// ===========================================================================
// 三角求解（Fortran: ?trsv / ?tbsv / ?tpsv / ?trsm）
//
//   inplace_solve(A, b, tag)   解 A x = b，x 覆盖 b（b 是向量，或矩阵 B：解 A X = B）
//   inplace_solve(b, A, tag)   解 x A = b（即 Aᵀ xᵀ = bᵀ）
//   solve(A, b, tag) / solve(b, A, tag) / solve(A, B, tag)   返回新对象
//
// tag 取 lower / upper / unit_lower / unit_upper（与 Boost 的 lower_tag 等同名别名）。
//   * 只读取 A 中 tag 指定的那个三角：A 可以是普通的稠密矩阵（例如 LU 分解的结果），
//     另一半的内容被忽略；unit_* 不读取对角线（视为 1）。
//   * 对角元为 0 时抛出 singular。
// ===========================================================================
namespace detail {

template <class T>
inline constexpr bool is_vector_expression_v =
    std::is_base_of_v<vector_expression<std::remove_cv_t<std::remove_reference_t<T>>>,
                      std::remove_cv_t<std::remove_reference_t<T>>>;

// 解 A x = b（x 覆盖 b）。按 A 的布局选择两种等价的循环顺序：
//   行形式（点积）：x(i) = (b(i) - Σ_{j 在 i 之前} A(i,j) x(j)) / A(i,i)    —— 沿行访问 A
//   列形式（axpy）：x(j) = b(j) / A(j,j); 之后的 b(i) -= A(i,j) x(j)          —— 沿列访问 A
// 两者都通过访问者遍历，因此对三角/带状矩阵只触及结构非零元（带状三角求解即 ?tbsv）。
template <class TRI, class E, class V>
void solve_vector(const E& a, V& b) {
    static_assert(!TRI::is_strict, "strict triangular matrices are singular");
    using T = promote_t<typename E::value_type, typename std::remove_reference_t<V>::value_type>;
    const size_type n = a.size1();
    MUBLAS_CHECK(a.size1() == a.size2(), bad_size, "triangular solve requires a square matrix");
    MUBLAS_CHECK_SIZE(b.size(), n);
    // (i, j) 是否位于"已求出的那一侧"：下三角为 j < i，上三角为 j > i
    auto before = [](size_type i, size_type j) { return TRI::is_lower ? j < i : j > i; };
    auto diag = [&](size_type k) {
        const T d = a(k, k);
        MUBLAS_CHECK(d != T(), singular, "zero on the diagonal of a triangular matrix");
        return d;
    };
    auto for_each_k = [&](auto&& step) {
        if constexpr (TRI::is_lower)
            for (size_type k = 0; k < n; ++k) step(k);
        else
            for (size_type k = n; k-- > 0;) step(k);
    };

    if constexpr (is_row_major_v<preferred_layout_t<E>>) {
        for_each_k([&](size_type i) {
            T s = T(b(i));
            a.visit_row(i, [&](size_type j, const auto& v) {
                if (before(i, j)) s -= T(v) * T(b(j));
            });
            if constexpr (!TRI::is_unit) s /= diag(i);
            b(i) = s;
        });
    } else {
        for_each_k([&](size_type j) {
            T xj = T(b(j));
            if constexpr (!TRI::is_unit) {
                xj /= diag(j);
                b(j) = xj;
            }
            if (xj == T()) return;  // 这一列的更新全为 0
            a.visit_col(j, [&](size_type i, const auto& v) {
                if (before(i, j)) b(i) = T(b(i)) - T(v) * xj;
            });
        });
    }
}

}  // namespace detail

// A x = b
template <class E, class V, class TRI, std::enable_if_t<detail::is_vector_expression_v<V>, int> = 0>
void inplace_solve(const matrix_expression<E>& a, V&& b, TRI) {
    detail::solve_vector<TRI>(a(), b);
}
// A X = B：逐列求解
template <class E, class M, class TRI, std::enable_if_t<detail::is_matrix_expression_v<M>, int> = 0>
void inplace_solve(const matrix_expression<E>& a, M&& b, TRI) {
    MUBLAS_CHECK_SIZE(b.size1(), a().size1());
    for (size_type j = 0; j < b.size2(); ++j) {
        auto c = column(b, j);
        detail::solve_vector<TRI>(a(), c);
    }
}
// x A = b  <=>  Aᵀ x = b，Aᵀ 的三角类型是 TRI::transpose_type
template <class V, class E, class TRI, std::enable_if_t<detail::is_vector_expression_v<V>, int> = 0>
void inplace_solve(V&& b, const matrix_expression<E>& a, TRI) {
    auto at = trans(a);
    detail::solve_vector<typename TRI::transpose_type>(at, b);
}

template <class E1, class E2, class TRI>
auto solve(const matrix_expression<E1>& a, const vector_expression<E2>& b, TRI tag) {
    vector<promote_t<typename E1::value_type, typename E2::value_type>> x(b);
    inplace_solve(a, x, tag);
    return x;
}
template <class E1, class E2, class TRI>
auto solve(const vector_expression<E1>& b, const matrix_expression<E2>& a, TRI tag) {
    vector<promote_t<typename E1::value_type, typename E2::value_type>> x(b);
    inplace_solve(x, a, tag);
    return x;
}
template <class E1, class E2, class TRI>
auto solve(const matrix_expression<E1>& a, const matrix_expression<E2>& b, TRI tag) {
    matrix<promote_t<typename E1::value_type, typename E2::value_type>> x(b);
    inplace_solve(a, x, tag);
    return x;
}

}  // namespace mublas
