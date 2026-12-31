# 每个 test_*.cpp 编译成独立的可执行文件，并注册为一个 ctest 用例。
# 这样某一步的测试编译失败不会影响阅读其它步骤的测试。
file(GLOB MUBLAS_TEST_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/test_*.cpp)
list(FILTER MUBLAS_TEST_SOURCES EXCLUDE REGEX "test_main\\.cpp$")

foreach(src ${MUBLAS_TEST_SOURCES})
  get_filename_component(name ${src} NAME_WE)
  add_executable(${name} ${src} test_main.cpp)
  target_link_libraries(${name} PRIVATE mublas::mublas mublas_warnings)
  add_test(NAME ${name} COMMAND ${name})
endforeach()
