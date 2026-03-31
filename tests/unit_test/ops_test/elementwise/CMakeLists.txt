file(GLOB ELEMENTWISE_SOURCE "main.cpp" "bitwise_and_test.cpp" "cos_test.cpp" "sin_test.cpp")
# file(GLOB ELEMENTWISE_SOURCE "*.cpp")
# add_executable(elementwise div_test.cpp add_test.cpp max_test.cpp
# min_test.cpp maximum_test.cpp minimum_test.cpp
# mul_test.cpp sub_test.cpp neg_test.cpp pow_test.cpp
# reciprocal_test.cpp atan_test.cpp divide_test.cpp
# exp_test.cpp log_test.cpp sqrt_test.cpp eq_test.cpp
# gt_test.cpp lt_test.cpp ge_test.cpp bitwise_and_test.cpp
# main.cpp)

add_executable(elementwise ${ELEMENTWISE_SOURCE})

target_link_libraries(elementwise PUBLIC
  xhcl
  cpu_base_lib
  ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
  target_link_libraries(elementwise PUBLIC
    cuda_base_lib
  )
endif()

set_target_properties(elementwise PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/ops
)

# target_compile_options(elementwise PUBLIC -g)
