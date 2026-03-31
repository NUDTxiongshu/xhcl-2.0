add_subdirectory(cpu_base)
add_subdirectory(unit_test)

if(CUDA_PLATFORM)
  add_subdirectory(cuda_base)
endif()

if(BUILD_BENCHMARK)
  add_subdirectory(benchmark)
endif()

add_subdirectory(hardcode)