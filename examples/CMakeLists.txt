# 示例程序：每个 .cpp 编译成独立的可执行文件
file(GLOB MUBLAS_EXAMPLE_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

foreach(src ${MUBLAS_EXAMPLE_SOURCES})
  get_filename_component(name ${src} NAME_WE)
  add_executable(example_${name} ${src})
  target_link_libraries(example_${name} PRIVATE mublas::mublas mublas_warnings)
endforeach()
