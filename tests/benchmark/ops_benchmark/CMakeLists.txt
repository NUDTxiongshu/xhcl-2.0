set(BENCHMARK_LIB_REQUEST PUBLIC
  xhcl
  cpu_base_lib
  ${CMAKE_DL_LIBS})

if(CUDA_PLATFORM)
  if(COREX_PLATFORM)
    set(BENCHMARK_LIB_REQUEST PUBLIC
      ${BENCHMARK_LIB_REQUEST}
      cudnn_benchmark_lib
      cuda_base_lib
      ${CMAKE_SOURCE_DIR}/tests/hardcode/lib/libhardcode_corex.so
    )
  else()
    set(BENCHMARK_LIB_REQUEST PUBLIC
      ${BENCHMARK_LIB_REQUEST}
      cudnn_benchmark_lib
      cuda_base_lib
      hardcode_cuda
    )
  endif()
  
  add_subdirectory(iamax)
  add_subdirectory(linear)
endif()

if(ROCM_PLATFORM)
  set(BENCHMARK_LIB_REQUEST PUBLIC
    ${BENCHMARK_LIB_REQUEST}
    ${CMAKE_SOURCE_DIR}/tests/hardcode/lib/libhardcode_rocm.so
    )
endif()

if(ONEAPI_PLATFORM)
  set(BENCHMARK_LIB_REQUEST PUBLIC
    ${BENCHMARK_LIB_REQUEST}
    ${CMAKE_SOURCE_DIR}/tests/hardcode/lib/libhardcode_oneapi.so
    )
endif()

# need buffer to tensor modify
# add_subdirectory(fusion)
add_subdirectory(data_op)
add_subdirectory(activation)
add_subdirectory(mean)
add_subdirectory(dropout)
add_subdirectory(matmul)
add_subdirectory(clamp)
add_subdirectory(elementwise)
add_subdirectory(softmax)
add_subdirectory(normalization)
add_subdirectory(remainder)
add_subdirectory(reduce)
add_subdirectory(axpy)
add_subdirectory(scal)
add_subdirectory(swiglu)
add_subdirectory(histgram)
add_subdirectory(gemm)
add_subdirectory(gemv)
add_subdirectory(scatter)
