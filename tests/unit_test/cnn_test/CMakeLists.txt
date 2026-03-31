include_directories(
  ${PROJECT_SOURCE_DIR}/tools/doctest/
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/tests/cpu_base/include
  ${PROJECT_SOURCE_DIR}/tests/cuda_base/include
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

add_subdirectory(conv)

# need cpu impl
add_subdirectory(avgpool)
if(CUDA_PLATFORM)
  add_subdirectory(maxpool)
endif()
