// 示例 1：向量 / 矩阵基础与表达式模板
//
// 演示：构造、逐元素表达式、惰性求值、noalias、视图（行/列/子矩阵/切片）、输入输出。
#include <mublas/mublas.hpp>

#include <iostream>
#include <sstream>

using namespace mublas;

int main() {
    vector<double> x{1, 2, 3};
    vector<double> y{4, 5, 6};

    // 表达式模板：2*x + y 不会产生临时向量，赋值时才逐元素计算
    vector<double> z = 2.0 * x + y;
    std::cout << "z = 2x + y      : " << z << '\n';
    std::cout << "inner_prod(x,y) : " << inner_prod(x, y) << '\n';
    std::cout << "norm_2(x)       : " << norm_2(x) << '\n';

    matrix<double> a{{1, 2, 3}, {4, 5, 6}, {7, 8, 10}};
    std::cout << "A               : " << a << '\n';
    std::cout << "trans(A)        : " << matrix<double>(trans(a)) << '\n';
    std::cout << "A x             : " << vector<double>(prod(a, x)) << '\n';

    // noalias：已知左边与右边没有别名时，跳过临时量直接写入
    matrix<double> c(3, 3);
    noalias(c) = prod(a, a);
    std::cout << "A A             : " << c << '\n';

    // 视图：修改视图就是修改原矩阵
    row(a, 0) *= 10.0;
    column(a, 2) = x;
    subrange(a, 1, 3, 0, 2) = zero_matrix<double>(2, 2);
    std::cout << "A (after views) : " << a << '\n';

    // 输入：解析与输出相同的格式
    std::istringstream in("[2,2]((1,2),(3,4))");
    matrix<double> b;
    in >> b;
    std::cout << "parsed B        : " << b << '\n';
    return 0;
}
