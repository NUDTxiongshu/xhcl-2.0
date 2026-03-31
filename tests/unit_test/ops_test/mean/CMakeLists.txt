 #file(GLOB ACTIVATION_SOURCE "*.cpp")
 add_executable(mean mean_all_row_test.cpp mean_all_col_test.cpp mean_single_row_test.cpp mean_single_col_test.cpp main.cpp)

 target_link_libraries(mean PUBLIC
 xhcl
 cpu_base_lib
 ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
 target_link_libraries(mean PUBLIC
   cuda_base_lib
 )
endif()


 set_target_properties(mean PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/ops
)
