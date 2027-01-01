// io.hpp —— 输入输出
//
// 输出格式与 Boost.uBLAS 相同：
//   向量 [3](1,2,3)
//   矩阵 [2,2]((1,2),(3,4))
#pragma once

#include "expression.hpp"

#include <ostream>
#include <sstream>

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

}  // namespace mublas
