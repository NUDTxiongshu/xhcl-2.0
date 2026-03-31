set(CMAKE_CXX_STANDARD 17)
set(SYCL_COMPILER_OPTION -fsycl -fPIC)

#查找mkl库
#find_package(MKL CONFIG REQUIRED)

# used for sycl select platform
if (CUDA_PLATFORM)
  if (COREX_PLATFORM)
    set(SYCL_COMPILER_OPTION ${SYCL_COMPILER_OPTION} -fsycl-targets=bi-iluvatar-ilurt)
  else()
    set(SYCL_COMPILER_OPTION ${SYCL_COMPILER_OPTION} -fsycl-targets=nvptx64-nvidia-cuda)
  endif()
elseif(ROCM_PLATFORM)
  if (HYGON_PLATFORM)
    set(SYCL_COMPILER_OPTION ${SYCL_COMPILER_OPTION} -fsycl-targets=hygon)
  else()
    set(SYCL_COMPILER_OPTION ${SYCL_COMPILER_OPTION} -fsycl-targets=amdgcn-amd-amdhsa -Xsycl-target-backend --offload-arch=gfx90a)
  endif()
elseif(ONEAPI_PLATFORM)
  set(SYCL_COMPILER_OPTION ${SYCL_COMPILER_OPTION} -fsycl-targets=spir64) 
elseif(VUCA_PLATFORM)
  set(SYCL_COMPILER_OPTION ${SYCL_COMPILER_OPTION} -fsycl-targets=vastai-unknown-unknown) 
endif()

# set(SYCL_COMPILER_OPTION ${SYCL_COMPILER_OPTION} -g)
add_subdirectory(common)
add_subdirectory(ops)
add_subdirectory(cnn)

if(BUILD_SHARED_LIBRARY)
  add_library(xhcl SHARED src_common.cpp)
else()
  add_library(xhcl src_common.cpp)
endif()

add_dependencies(xhcl xhcl_common xhcl_ops xhcl_cnn)
target_link_libraries(xhcl xhcl_common xhcl_ops xhcl_cnn)

install(TARGETS xhcl LIBRARY DESTINATION lib)
install(DIRECTORY ${CMAKE_SOURCE_DIR}/include/
  DESTINATION /usr/local/include)
