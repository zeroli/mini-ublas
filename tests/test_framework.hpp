// 一个极简的单元测试框架（零依赖）。
//
// 用法：
//   TEST(vector_plus) {
//       CHECK(1 + 1 == 2);
//       CHECK_EQ(a, b);
//       CHECK_NEAR(x, 1.0, 1e-12);
//       CHECK_THROWS(f(), std::out_of_range);
//   }
//
// 每个测试文件与 test_main.cpp 链接成一个独立可执行文件；
// 所有 TEST 通过静态对象自动注册到全局表中，由 main 依次运行。
#pragma once

#include <cmath>
#include <complex>
#include <cstddef>
#include <exception>
#include <iostream>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace mtest {

struct test_case {
    const char* name;
    void (*fn)();
};

// 函数内静态变量：保证在任何静态注册对象之前完成初始化
inline std::vector<test_case>& registry() {
    static std::vector<test_case> r;
    return r;
}

// 当前测试的失败次数，由 main 在每个测试开始前清零
inline int& current_failures() {
    static int n = 0;
    return n;
}

struct registrar {
    registrar(const char* name, void (*fn)()) { registry().push_back({name, fn}); }
};

inline void report(const char* file, int line, const std::string& msg) {
    ++current_failures();
    std::cerr << "  " << file << ":" << line << ": FAILED: " << msg << "\n";
}

// 检测类型能否用 operator<< 输出，用于生成更友好的失败信息
template <class T, class = void>
struct is_printable : std::false_type {};
template <class T>
struct is_printable<T, std::void_t<decltype(std::declval<std::ostream&>() << std::declval<const T&>())>>
    : std::true_type {};

template <class T>
std::string to_string_any(const T& v) {
    if constexpr (is_printable<T>::value) {
        std::ostringstream os;
        os.precision(17);
        os << v;
        return os.str();
    } else {
        return "<unprintable>";
    }
}

// 支持实数与复数的绝对误差
template <class T>
double abs_diff(const T& a, const T& b) {
    return static_cast<double>(std::abs(a - b));
}

}  // namespace mtest

#define MTEST_CAT_(a, b) a##b
#define MTEST_CAT(a, b) MTEST_CAT_(a, b)

#define TEST(name)                                                       \
    static void name();                                                  \
    static ::mtest::registrar MTEST_CAT(name, _registrar)(#name, &name); \
    static void name()

#define CHECK(cond)                                                             \
    do {                                                                        \
        if (!(cond)) ::mtest::report(__FILE__, __LINE__, "CHECK(" #cond ")");   \
    } while (0)

#define CHECK_EQ(a, b)                                                                          \
    do {                                                                                        \
        const auto& mtest_a_ = (a);                                                             \
        const auto& mtest_b_ = (b);                                                             \
        if (!(mtest_a_ == mtest_b_))                                                            \
            ::mtest::report(__FILE__, __LINE__,                                                 \
                            "CHECK_EQ(" #a ", " #b "): " + ::mtest::to_string_any(mtest_a_) +   \
                                " != " + ::mtest::to_string_any(mtest_b_));                     \
    } while (0)

#define CHECK_NEAR(a, b, eps)                                                                   \
    do {                                                                                        \
        const auto mtest_a_ = (a);                                                              \
        const decltype(mtest_a_) mtest_b_ = (b);                                                \
        if (!(::mtest::abs_diff(mtest_a_, mtest_b_) <= (eps)))                                  \
            ::mtest::report(__FILE__, __LINE__,                                                 \
                            "CHECK_NEAR(" #a ", " #b "): " + ::mtest::to_string_any(mtest_a_) + \
                                " vs " + ::mtest::to_string_any(mtest_b_));                     \
    } while (0)

#define CHECK_THROWS(expr, ExType)                                                       \
    do {                                                                                 \
        bool mtest_ok_ = false;                                                          \
        try {                                                                            \
            (void)(expr);                                                                \
        } catch (const ExType&) {                                                        \
            mtest_ok_ = true;                                                            \
        } catch (...) {                                                                  \
        }                                                                                \
        if (!mtest_ok_)                                                                  \
            ::mtest::report(__FILE__, __LINE__, "CHECK_THROWS(" #expr ", " #ExType ")"); \
    } while (0)
