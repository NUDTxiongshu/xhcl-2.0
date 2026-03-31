#  创建 Benchmark 可执行文件
set(SCATTER_BENCH_SRCS
    main.cpp
    scatter_benchmark.cpp
)

add_executable(bench_scatter ${SCATTER_BENCH_SRCS})

#  配置 Benchmark
target_include_directories(bench_scatter PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/tests/cuda_base/include
    ${PROJECT_SOURCE_DIR}/tests/cpu_base/include
    ${PROJECT_SOURCE_DIR}/tools/nanobench
    ${PROJECT_SOURCE_DIR}/tools/doctest
)

#  链接库
target_link_libraries(bench_scatter
    PRIVATE
    xhcl                # 核心库 (SYCL)
    cpu_base_lib        # CPU 库
    cuda_base_thrust_lib  # CUDA 库
    ${CMAKE_DL_LIBS}
)

#  设置输出目录
set_target_properties(bench_scatter PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/ops_benchmark/scatter
)