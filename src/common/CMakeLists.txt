file(GLOB COMMON_SOURCES "device/*.cpp" "*/common/*.cpp" "*/backend/sycl/sycl_*.cpp" "base_common_func/*.cpp")

if(CUDA_PLATFORM)
  file(GLOB CUDA_COMMON_SOURCES "*/backend/cuda/cuda_*.cpp")
elseif(ROCM_PLATFORM)
  file(GLOB ROCM_COMMON_SOURCES "*/backend/rocm/rocm_*.cpp")
elseif(ONEAPI_PLATFORM)
  file(GLOB ONEAPI_COMMON_SOURCES "*/backend/oneapi/oneapi_*.cpp")
elseif(VUCA_PLATFORM)
  file(GLOB VUCA_COMMON_SOURCES "*/backend/vuca/vuca_*.cpp")
endif()

set(CMAKE_POSITION_INDEPENDENT_CODE TRUE)
add_library(xhcl_common OBJECT ${COMMON_SOURCES} ${CUDA_COMMON_SOURCES} ${ROCM_COMMON_SOURCES}
                              ${ONEAPI_COMMON_SOURCES} ${VUCA_COMMON_SOURCES})

target_include_directories(xhcl_common PUBLIC ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src/include
  ${PROJECT_SOURCE_DIR}/src/include/sycl)

if(CUDA_PLATFORM)
  target_include_directories(xhcl_common PUBLIC
    ${PROJECT_SOURCE_DIR}/src/include/cuda)
  target_link_libraries(xhcl_common
    ${CUDA_LIBRARIES}
    ${CUDNN_LIBRARY}
    ${CUDA_cublas_LIBRARY}
  )
elseif(ROCM_PLATFORM)
  target_include_directories(xhcl_common PUBLIC
    ${PROJECT_SOURCE_DIR}/src/include/rocm)
  target_link_libraries(xhcl_common
    #hip
    ${HIP_LIBRARY}
    ${MIOPEN_LIBRARY}
    ${ROCBLAS_LIBRARY}
  )
elseif(ONEAPI_PLATFORM)
  target_include_directories(xhcl_common PUBLIC
    ${PROJECT_SOURCE_DIR}/src/include/oneapi)
  target_link_libraries(xhcl_common
    ${ONEDNN_LIBRARY}
  )
elseif(VUCA_PLATFORM)
  target_include_directories(xhcl_common PUBLIC
    ${PROJECT_SOURCE_DIR}/src/include/vuca)
  target_link_libraries(xhcl_common
    ${VUCA_LIBRARY}
  )
endif()

# if(NO_COMPLIER_OPS)
# set(SYCL_COMPILER_OPTION ${SYCL_COMPILER_OPTION} -fno-elide-constructors)
# endif()

target_compile_options(xhcl_common PUBLIC ${SYCL_COMPILER_OPTION})
target_link_options(xhcl_common PUBLIC ${SYCL_COMPILER_OPTION})
