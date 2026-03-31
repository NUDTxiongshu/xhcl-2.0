
file(GLOB CNN_SOURCES "*/common/*.cpp" "*/backend/sycl/sycl_*.cpp"
  "*/backend/sycl/fp32/*.cpp" "*/backend/sycl/fp16/*.cpp")

if(CUDA_PLATFORM)
  file(GLOB CUDA_CNN_SOURCES "*/backend/cuda/cuda_*.cpp")
elseif(ROCM_PLATFORM)
  file(GLOB ROCM_COMMON_SOURCES "*/backend/rocm/rocm_*.cpp")
elseif(ONEAPI_PLATFORM)
  file(GLOB ONEAPI_COMMON_SOURCES "*/backend/oneapi/oneapi_*.cpp")
elseif(VUCA_PLATFORM)
  file(GLOB VUCA_COMMON_SOURCES "*/backend/vuca/vuca_*.cpp")
endif()

if(BF16_SUP)
  file(GLOB BP16_SUP_SOURCES "*/backend/sycl/bf16/*.cpp")
endif()

if(INT8_SUP)
  file(GLOB INT8_SUP_SOURCES "*/backend/sycl/int8/*.cpp")
endif()

if(INT32_SUP)
  file(GLOB INT32_SUP_SOURCES "*/backend/sycl/int32/*.cpp")
endif()
#查找mkl库
find_package(MKL CONFIG REQUIRED)

set(CMAKE_POSITION_INDEPENDENT_CODE TRUE)
add_library(xhcl_cnn OBJECT)
target_sources(xhcl_cnn PRIVATE ${CNN_SOURCES} ${CUDA_CNN_SOURCES} ${ROCM_COMMON_SOURCES} ${VUCA_COMMON_SOURCES}
                                ${ONEAPI_COMMON_SOURCES} ${BP16_SUP_SOURCES} ${INT8_SUP_SOURCES} ${INT32_SUP_SOURCES})
# target_sources(xhcl_cnn PRIVATE ${CNN_SOURCES} ${CUDA_CNN_SOURCES} ${ROCM_COMMON_SOURCES}
#                                 ${ONEAPI_COMMON_SOURCES} ${BP16_SUP_SOURCES} ${INT32_SUP_SOURCES})

target_include_directories(xhcl_cnn PUBLIC ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src/include/
  ${PROJECT_SOURCE_DIR}/src/include/sycl)

if(CUDA_PLATFORM)
  target_include_directories(xhcl_cnn PUBLIC
    ${PROJECT_SOURCE_DIR}/src/include/cuda)
elseif(ROCM_PLATFORM)
  target_include_directories(xhcl_cnn PUBLIC
    ${PROJECT_SOURCE_DIR}/src/include/rocm)
elseif(ONEAPI_PLATFORM)
  target_include_directories(xhcl_cnn PUBLIC
    ${PROJECT_SOURCE_DIR}/src/include/oneapi)
elseif(VUCA_PLATFORM)
  target_include_directories(xhcl_cnn PUBLIC
    ${PROJECT_SOURCE_DIR}/src/include/vuca)
endif()

target_compile_options(xhcl_cnn PUBLIC ${SYCL_COMPILER_OPTION})
target_link_options(xhcl_cnn PUBLIC ${SYCL_COMPILER_OPTION})
#链接mkl库
#target_link_libraries(xhcl_cnn PUBLIC MKL::MKL_SYCL)
