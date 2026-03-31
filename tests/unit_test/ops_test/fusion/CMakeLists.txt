
file(GLOB FUSION_SOURCE "*.cpp")
# add_executable(fusion ${FUSION_SOURCE})
add_executable(fusion main.cpp addmm_test.cpp addcdiv_test.cpp addcmul_test.cpp bmm_test.cpp)

target_link_libraries(fusion PUBLIC
  xhcl
  cpu_base_lib
  ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
  target_link_libraries(fusion PUBLIC
    cuda_base_lib
  )
endif()

set_target_properties(fusion PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/ops
)

target_compile_options(fusion PUBLIC -g)
