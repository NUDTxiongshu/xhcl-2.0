# option(BENCHMARK "Benchmark_test Enable" ON)
# option(CUDNN "NVIDIA GPU cudnn benchmark_test" ON)

# if(BENCHMARK)
# 	add_definitions(-DBENCHMARK)
# endif(BENCHMARK)

# if(CUDNN)
# 	add_definitions(-DCUDNN)
# endif(CUDNN)

# include_directories(
#     ${CMAKE_CURRENT_SOURCE_DIR}/include
#     ${PROJECT_SOURCE_DIR}/include/
#     ${PROJECT_SOURCE_DIR}/tools/doctest/
#     ${PROJECT_SOURCE_DIR}/tools/nanobench/
# )

# add_subdirectory(test_src)
