
file(GLOB UPSAMPLING_NEAREST_2D_SOURCE "*.cpp")
add_executable(upsample_nearest_2d ${UPSAMPLING_NEAREST_2D_SOURCE})

target_link_libraries(upsample_nearest_2d PUBLIC
        xhcl
        cpu_base_lib
        ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
  target_link_libraries(upsample_nearest_2d PUBLIC
    cuda_base_lib
  )
endif()

set_target_properties(upsample_nearest_2d PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/data_op
)
