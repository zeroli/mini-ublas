// io.hpp —— 输入输出
//
// 格式与 Boost.uBLAS 相同，operator<< 与 operator>> 互为逆运算：
//   向量 [3](1,2,3)
//   矩阵 [2,2]((1,2),(3,4))
#pragma once

#include "expression.hpp"

#include <istream>
#include <ostream>
#include <sstream>
#include <vector>

namespace mublas {

template <class E>
std::ostream& operator<<(std::ostream& os, const vector_expression<E>& ve) {
    const E& v = ve();
    // 先写入字符串流再整体输出，保证 os.width() 作用于整个向量
    std::ostringstream s;
    s.flags(os.flags());
    s.imbue(os.getloc());
    s.precision(os.precision());
    s << '[' << v.size() << "](";
    for (size_type i = 0; i < v.size(); ++i) {
        if (i) s << ',';
        s << v(i);
    }
    s << ')';
    return os << s.str();
}

template <class E>
std::ostream& operator<<(std::ostream& os, const matrix_expression<E>& me) {
    const E& m = me();
    std::ostringstream s;
    s.flags(os.flags());
    s.imbue(os.getloc());
    s.precision(os.precision());
    s << '[' << m.size1() << ',' << m.size2() << "](";
    for (size_type i = 0; i < m.size1(); ++i) {
        if (i) s << ',';
        s << '(';
        for (size_type j = 0; j < m.size2(); ++j) {
            if (j) s << ',';
            s << m(i, j);
        }
        s << ')';
    }
    s << ')';
    return os << s.str();
}

// ===========================================================================
// 输入：解析与 operator<< 相同的格式
//
// 目标必须是能 resize 的容器（vector / matrix / 稀疏容器）。解析策略：
//   1) 先把全部元素读入临时缓冲区；
//   2) 任何一步失败都设置 failbit 并立即返回，目标对象保持不变（强异常安全的流版本）；
//   3) 全部成功后才 resize 目标并逐个写入。对稀疏容器，写 0 不会插入元素。
// 元素用 is >> x 读取，因此 std::complex 的 "(re,im)" 格式也能正确解析。
// ===========================================================================
namespace detail {

// 跳过空白读一个字符，若不是期望的字符则置 failbit
inline bool io_expect(std::istream& is, char c) {
    char ch;
    if (is >> ch && ch == c) return true;
    is.setstate(std::ios_base::failbit);
    return false;
}

template <class T>
bool io_read_list(std::istream& is, size_type n, std::vector<T>& out) {
    if (!io_expect(is, '(')) return false;
    for (size_type i = 0; i < n; ++i) {
        if (i && !io_expect(is, ',')) return false;
        T x;
        if (!(is >> x)) return false;
        out.push_back(x);
    }
    return io_expect(is, ')');
}

}  // namespace detail

template <class C>
std::istream& operator>>(std::istream& is, vector_container<C>& vc) {
    using T = typename C::value_type;
    size_type n = 0;
    if (!detail::io_expect(is, '[') || !(is >> n) || !detail::io_expect(is, ']')) return is;
    std::vector<T> buf;
    if (!detail::io_read_list(is, n, buf)) return is;

    C& v = vc();
    v.resize(n, false);
    for (size_type i = 0; i < n; ++i) v(i) = buf[i];
    return is;
}

template <class C>
std::istream& operator>>(std::istream& is, matrix_container<C>& mc) {
    using T = typename C::value_type;
    size_type m = 0, n = 0;
    if (!detail::io_expect(is, '[') || !(is >> m) || !detail::io_expect(is, ',') || !(is >> n) ||
        !detail::io_expect(is, ']') || !detail::io_expect(is, '('))
        return is;
    std::vector<T> buf;  // 行优先暂存
    for (size_type i = 0; i < m; ++i) {
        if (i && !detail::io_expect(is, ',')) return is;
        if (!detail::io_read_list(is, n, buf)) return is;
    }
    if (!detail::io_expect(is, ')')) return is;

    C& a = mc();
    a.resize(m, n, false);
    for (size_type i = 0; i < m; ++i)
        for (size_type j = 0; j < n; ++j) a(i, j) = buf[i * n + j];
    return is;
}

}  // namespace mublas
