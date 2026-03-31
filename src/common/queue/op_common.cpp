#ifndef _OP_COMMON_CPP_
#define _OP_COMMON_CPP_
#include "op_common.hpp"

namespace xhcl {
op_common::op_common(xhcl::op_base &op_base)
    : op_type_(op_base.getDesc().getOpType()) {
  // ops_base.get
}

}  // namespace xhcl

#endif  // _OP_COMMON_CPP_
