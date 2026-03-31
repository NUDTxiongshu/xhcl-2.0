include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    # ${CMAKE_CURRENT_SOURCE_DIR}/../cudnn_benchmark/include/
    ${PROJECT_SOURCE_DIR}/tests/cpu_base/include/
    ${PROJECT_SOURCE_DIR}/include/
    ${PROJECT_SOURCE_DIR}/tools/doctest/
    ${PROJECT_SOURCE_DIR}/tools/nanobench/
)

# add_subdirectory(conv)
add_subdirectory(conv_backward_data)
add_subdirectory(pool)