#ifndef _OP_COMMON_HPP_
#define _OP_COMMON_HPP_

#include "xhcl/common.hpp"
#include "xhcl/exception.hpp"

namespace xhcl {

class op_common {
 public:
  explicit op_common(xhcl::op_base& op_base);

  xhcl::op_t getOpType() { return op_type_; }
  int getInputNum() { return num_inputs_; }
  int getOutputNum() { return num_outputs_; }
  std::vector<void*> getInputData() { return input_vec_; }
  std::vector<void*> getOutputData() { return output_vec_; }
  void* getImpl() { return op_impl_; }

 private:
  xhcl::op_t op_type_;
  int num_inputs_ = 1;
  int num_outputs_ = 1;
  std::unordered_map<std::string, void*> parameter_dtype_map_;
  std::vector<void*> input_vec_;
  std::vector<void*> output_vec_;
  void* op_impl_;
};

}  // namespace xhcl

#endif  // _OP_COMMON_HPP_
