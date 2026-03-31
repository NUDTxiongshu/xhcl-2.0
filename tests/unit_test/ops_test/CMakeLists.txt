include_directories(
  ${PROJECT_SOURCE_DIR}/tools/doctest/
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/tests/cpu_base/include
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(CUDA_PLATFORM)
  include_directories(
    ${PROJECT_SOURCE_DIR}/tests/cuda_base/include
  )
endif()

# need rebuild buffer_test to tensor_test
######################################################
add_subdirectory(iamax)
add_subdirectory(remainder)
add_subdirectory(fusion)
add_subdirectory(normalization)
add_subdirectory(linear)
add_subdirectory(activation)
add_subdirectory(dropout)
add_subdirectory(elementwise)
add_subdirectory(clamp)
add_subdirectory(rsub)
add_subdirectory(softmax)
add_subdirectory(reduce)
add_subdirectory(gemm)
add_subdirectory(gemv)
add_subdirectory(histgram)
add_subdirectory(matmul)
add_subdirectory(scal)
add_subdirectory(axpy)
add_subdirectory(mean)
add_subdirectory(swiglu)
