# file(GLOB ACTIVATION_SOURCE "*.cpp")
add_executable(maxpool maxpool_test.cpp main.cpp)

target_link_libraries(maxpool PUBLIC
  xhcl
  cpu_base_lib
  ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
  target_link_libraries(maxpool PUBLIC
    cuda_base_lib
  )
elseif(ROCM_PLATFORM)
  target_include_directories(maxpool PRIVATE "/opt/rocm/miopen/include")
  target_link_libraries(maxpool PRIVATE /opt/rocm/lib/libamdhip64.so /opt/rocm/lib/libMIOpen.so)
endif()

set_target_properties(maxpool PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/cnn
)
