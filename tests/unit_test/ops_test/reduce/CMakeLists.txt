 #file(GLOB REDUCE_SOURCE "*.cpp")
#  add_executable(reduce reduceadd_test.cpp reduceand_test.cpp reduceargmax_test.cpp main.cpp)
add_executable(reduce reduceand_test.cpp reduceargmax_test.cpp main.cpp)

 target_link_libraries(reduce PUBLIC
 xhcl
 cpu_base_lib
 ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
 target_link_libraries(reduce PUBLIC
   cuda_base_lib
 )
endif()


 set_target_properties(reduce PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/ops
)
