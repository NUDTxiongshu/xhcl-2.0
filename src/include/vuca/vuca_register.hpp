#ifndef __VUCA_FUNC_REGISTER_HPP__
#define __VUCA_FUNC_REGISTER_HPP__


#include "vuca_gemm_impl.hpp"

// #define VUCA_CLASS(func_name)cuda_##func_name

namespace xhcl {

using namespace ops;
using namespace cnn;

#ifdef VAST_PLATFORM
void vuca_func_register() {
  // gemm
  FACT_EASY_REGIST(gemm_factor, "gemm", gemm_vuca::creator);
}
#endif
}  // namespace xhcl

#endif  // __VUCA_FUNC_REGISTER_HPP__
