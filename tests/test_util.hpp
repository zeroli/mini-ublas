// 测试辅助函数：比较向量 / 矩阵（只依赖 size()/size1()/size2() 与 operator()）
#pragma once

#include <cmath>
#include <complex>
#include <cstddef>

namespace mtest {

template <class A, class B>
bool vec_near(const A& a, const B& b, double eps = 1e-12) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (std::abs(a(i) - b(i)) > eps) return false;
    return true;
}

template <class A, class B>
bool mat_near(const A& a, const B& b, double eps = 1e-12) {
    if (a.size1() != b.size1() || a.size2() != b.size2()) return false;
    for (std::size_t i = 0; i < a.size1(); ++i)
        for (std::size_t j = 0; j < a.size2(); ++j)
            if (std::abs(a(i, j) - b(i, j)) > eps) return false;
    return true;
}

}  // namespace mtest
