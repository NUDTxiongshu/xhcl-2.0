
include_directories(
    ${PROJECT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../hardcode/include/cuda
)

file(GLOB CUDNN_BASE_SOURCES "*/*.cpp")
add_library(cuda_base_lib OBJECT ${CUDNN_BASE_SOURCES})
# 链接 CUDA 和 cudnn 库
target_link_libraries(cuda_base_lib ${CUDA_LIBRARIES} ${CUDNN_LIBRARY} ${CUDA_cublas_LIBRARY})
if(NOT COREX_PLATFORM)
    target_link_libraries(cuda_base_lib hardcode_cuda)
else()
    target_link_libraries(cuda_base_lib ${CMAKE_SOURCE_DIR}/tests/hardcode/lib/libhardcode_corex.so)
endif()


enable_language(CUDA)
add_library(cuda_base_thrust_lib STATIC
    dataop/thrust_scatter.cu
    
)
target_include_directories(cuda_base_thrust_lib PUBLIC
    ${PROJECT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(cuda_base_thrust_lib PUBLIC
    ${CUDA_LIBRARIES}
)
