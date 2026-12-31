cmake_minimum_required(VERSION 3.16)
project(mini_ublas VERSION 0.0 LANGUAGES CXX)

# mini-ublas 是纯头文件库：这里只声明一个 INTERFACE 目标供测试/示例链接
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(MUBLAS_BUILD_TESTS    "构建单元测试" ON)
option(MUBLAS_BUILD_EXAMPLES "构建示例程序" ON)
option(MUBLAS_BUILD_BENCH    "构建性能测试" ON)

add_library(mublas INTERFACE)
add_library(mublas::mublas ALIAS mublas)
target_include_directories(mublas INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(mublas INTERFACE cxx_std_17)

# 统一的警告选项，供仓库内所有可执行目标使用
add_library(mublas_warnings INTERFACE)
if(MSVC)
  target_compile_options(mublas_warnings INTERFACE /W4 /utf-8 /permissive- /bigobj)
else()
  target_compile_options(mublas_warnings INTERFACE -Wall -Wextra -Wpedantic)
endif()

if(MUBLAS_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(MUBLAS_BUILD_EXAMPLES AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/examples/CMakeLists.txt)
  add_subdirectory(examples)
endif()

if(MUBLAS_BUILD_BENCH AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/bench/CMakeLists.txt)
  add_subdirectory(bench)
endif()
