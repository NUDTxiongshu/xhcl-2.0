#ifndef __REGISTER_COMMON_HPP__
#define __REGISTER_COMMON_HPP__

#ifdef NVIDIA_PLATFORM
#include "cuda_register.hpp"
#elif defined(AMD_PLATFORM)
#include "rocm_register.hpp"
#elif defined(INTEL_PLATFORM)
#include "oneapi_register.hpp"
#elif defined(VAST_PLATFORM)
#include "vuca_register.hpp"
#endif

#include "sycl_register.hpp"

namespace xhcl {

void thrid_party_func_register(xhcl::device &device) {
  auto device_type = device.getDeviceType();
  switch (device_type) {
    case xhcl::device_type::NVIDIA:
#ifdef NVIDIA_PLATFORM
      cuda_func_register();
#endif
      break;
    case xhcl::device_type::AMD:
#ifdef AMD_PLATFORM
      rocm_func_register();
#endif
      break;
    case xhcl::device_type::INTEL:
#ifdef INTEL_PLATFORM
      oneapi_func_register();
#endif
      break;
    case xhcl::device_type::HYGON:
      // TODO(liuhao): new support;
      break;
    case xhcl::device_type::VAST:
#ifdef VAST_PLATFORM
      vuca_func_register();
#endif
      break;
    default:
      break;
  }
}

}  // namespace xhcl

#endif  // __REGISTGER_COMMON_HPP__
