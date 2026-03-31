
file(GLOB ACTIVATION_SOURCE "*.cpp")
add_executable(softmax ${ACTIVATION_SOURCE})

target_link_libraries(softmax PUBLIC
        xhcl
        cpu_base_lib
        cuda_base_lib
        ${CMAKE_DL_LIBS}
)

set_target_properties(softmax PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/ops
)

target_compile_options(softmax PUBLIC -g)