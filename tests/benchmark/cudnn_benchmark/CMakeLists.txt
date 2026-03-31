
include_directories(
    ${PROJECT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

file(GLOB CUDNN_BENCHMARK_SOURCES "cudnn_benchmark_common.cpp" "*/*.cpp")
add_library(cudnn_benchmark_lib OBJECT ${CUDNN_BENCHMARK_SOURCES})
# 链接 CUDA 和 cudnn 库
target_link_libraries(cudnn_benchmark_lib ${CUDA_LIBRARIES} ${CUDNN_LIBRARY} ${CUDA_cublas_LIBRARY})

