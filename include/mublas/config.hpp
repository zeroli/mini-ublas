// config.hpp —— 基础配置：下标类型、异常类型与检查宏
//
// 对应 Boost.uBLAS 的 exception.hpp / detail/config.hpp。
// Boost 只在调试模式 (BOOST_UBLAS_TYPE_CHECK 等) 下检查，本库默认始终检查，
// 定义 MUBLAS_NO_CHECKS 后所有 MUBLAS_CHECK 变为空操作。
#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>

namespace mublas {

using size_type = std::size_t;
using difference_type = std::ptrdiff_t;

// 尺寸不匹配：例如两个长度不同的向量相加
struct bad_size : std::length_error {
    explicit bad_size(const std::string& s = "bad size") : std::length_error(s) {}
};

// 下标越界
struct bad_index : std::out_of_range {
    explicit bad_index(const std::string& s = "bad index") : std::out_of_range(s) {}
};

// 参数非法（例如 slice 步长与长度组合越界）
struct bad_argument : std::invalid_argument {
    explicit bad_argument(const std::string& s = "bad argument") : std::invalid_argument(s) {}
};

// 写入结构化矩阵中"结构上为零"的位置，例如下三角矩阵的上三角部分
struct external_logic : std::logic_error {
    explicit external_logic(const std::string& s = "external logic") : std::logic_error(s) {}
};

// 矩阵奇异（LU / Cholesky / 三角求解时遇到零主元）
struct singular : std::runtime_error {
    explicit singular(const std::string& s = "singular") : std::runtime_error(s) {}
};

}  // namespace mublas

// MUBLAS_CHECK(条件, 异常类型, 信息)：条件不满足时抛出指定异常
#ifdef MUBLAS_NO_CHECKS
#define MUBLAS_CHECK(cond, Ex, msg) ((void)0)
#else
// 写成表达式形式（而非 do/while 语句），因此可用于逗号表达式、初始化列表等位置
#define MUBLAS_CHECK(cond, Ex, msg) \
    ((cond) ? static_cast<void>(0) : throw Ex(std::string(msg) + " [" #cond "]"))
#endif

#define MUBLAS_CHECK_SIZE(a, b) MUBLAS_CHECK((a) == (b), ::mublas::bad_size, "size mismatch")
#define MUBLAS_CHECK_INDEX(i, n) MUBLAS_CHECK((i) < (n), ::mublas::bad_index, "index out of range")
