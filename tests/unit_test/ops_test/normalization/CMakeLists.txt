
#file(GLOB ACTIVATION_SOURCE "*.cpp")
# add_executable(normalization batch_normal_test.cpp batch_normal_inference_test.cpp layer_normal_test rms_normal_test main.cpp)
add_executable(normalization rms_normal_test main.cpp)

target_link_libraries(normalization PUBLIC
  xhcl
  cpu_base_lib
  ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
  target_link_libraries(normalization PUBLIC
    cuda_base_lib
  )
elseif(ROCM_PLATFORM)
  target_link_libraries(normalization PUBLIC
    ${CMAKE_SOURCE_DIR}/tests/hardcode/lib/libhardcode_rocm.so
  )
elseif(ONEAPI_PLATFORM)
  target_link_libraries(normalization PUBLIC
    ${CMAKE_SOURCE_DIR}/tests/hardcode/lib/libhardcode_oneapi.so
  )
endif()

set_target_properties(normalization PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/ops
)

# target_compile_options(normalization PUBLIC -g)
