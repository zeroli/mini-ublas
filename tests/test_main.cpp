// 测试入口：依次运行所有已注册的 TEST，统计失败数。
// 支持命令行参数作为子串过滤器，例如：test_vector plus
#include "test_framework.hpp"

#include <cstring>

int main(int argc, char** argv) {
    const char* filter = argc > 1 ? argv[1] : nullptr;
    int failed = 0, run = 0;
    for (const auto& t : mtest::registry()) {
        if (filter && !std::strstr(t.name, filter)) continue;
        ++run;
        mtest::current_failures() = 0;
        std::cout << "[ RUN      ] " << t.name << "\n";
        try {
            t.fn();
        } catch (const std::exception& e) {
            mtest::report(__FILE__, __LINE__, std::string("unexpected exception: ") + e.what());
        } catch (...) {
            mtest::report(__FILE__, __LINE__, "unexpected unknown exception");
        }
        if (mtest::current_failures() == 0) {
            std::cout << "[       OK ] " << t.name << "\n";
        } else {
            std::cout << "[  FAILED  ] " << t.name << "\n";
            ++failed;
        }
    }
    std::cout << "\n" << (run - failed) << "/" << run << " tests passed\n";
    return failed == 0 ? 0 : 1;
}
