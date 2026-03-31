add_executable(pool_benchmark "avgpool2d_benchmark.cpp" "main.cpp")

target_link_libraries(pool_benchmark PUBLIC
        xhcl
        cpu_base_lib
        # cuda_base_lib
        # cudnn_benchmark_lib
        ${CMAKE_DL_LIBS}
)
if(CUDA_PLATFORM)
target_link_libraries(pool_benchmark PUBLIC
cuda_base_lib
cudnn_benchmark_lib
${CMAKE_DL_LIBS}
)
endif(CUDA_PLATFORM)

set_target_properties(pool_benchmark PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/cnn
)
