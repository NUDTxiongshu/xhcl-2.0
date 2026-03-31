#ifndef __FUNC_REGISTER_CPP__
#define __FUNC_REGISTER_CPP__

#include "xhcl/register.hpp"
#include "register_common.hpp"

namespace xhcl {

void func_register(xhcl::handle &handle, xhcl::device &device) {
  // register thrid_party_support First!
  thrid_party_func_register(device);
  sycl_func_register();
}

}  // namespace xhcl

#endif  // __FUNCTION_TABLE_CPP__
