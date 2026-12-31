// 第 0 步：验证测试框架本身以及头文件可被包含
#include "test_framework.hpp"

#include <mublas/mublas.hpp>

#include <stdexcept>

TEST(framework_basic_checks) {
    CHECK(1 + 1 == 2);
    CHECK_EQ(3 * 3, 9);
    CHECK_NEAR(0.1 + 0.2, 0.3, 1e-12);
    CHECK_NEAR(std::complex<double>(1, 1), std::complex<double>(1, 1 + 1e-15), 1e-12);
    CHECK_THROWS(throw std::runtime_error("x"), std::runtime_error);
}

TEST(framework_failure_is_counted) {
    // 人为制造一次失败，确认计数器工作，然后清零以免本测试失败
    const int before = mtest::current_failures();
    std::cerr << "  (下面一行失败信息是预期的)\n";
    CHECK(false);
    CHECK_EQ(mtest::current_failures(), before + 1);
    mtest::current_failures() = before;
}

TEST(version_macros) {
    CHECK(MUBLAS_VERSION_MAJOR >= 0);
    CHECK(MUBLAS_VERSION_MINOR >= 0);
}
