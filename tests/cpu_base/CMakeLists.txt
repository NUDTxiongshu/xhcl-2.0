
include_directories(
    ${PROJECT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    /opt/intel/oneapi/compiler/latest/include/sycl
    /opt/intel/oneapi/compiler/latest/include/
)

file(GLOB CPU_BASE_SOURCES "*.cpp")
add_library(cpu_base_lib OBJECT ${CPU_BASE_SOURCES})
