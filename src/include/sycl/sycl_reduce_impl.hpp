#ifndef __SYCL_REDUCEADD_IMPL_HPP__
#define __SYCL_REDUCEADD_IMPL_HPP__

#include "src_common.hpp"
#include "sycl_common_impl.hpp"

#define MEAN_GROUP_SIZE 256
#define MAX_THREAD 256 * 128
#define VEC_SIZE 4
#define PINGPONG 2
namespace xhcl {
namespace ops {

// SYCL is the base impl.

class reduce_add_sycl : public reduce_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input_tensor,
            xhcl::tensor &output_tensor, void *cuda_params) override;
  static std::unique_ptr<reduce_factor> creator() {
    return std::make_unique<reduce_add_sycl>();
  }
};

class reduce_and_sycl : public reduce_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input_tensor,
            xhcl::tensor &output_tensor, void *op_params) override;
  static std::unique_ptr<reduce_factor> creator() {
    return std::make_unique<reduce_and_sycl>();
  }
};

class reduce_argmax_sycl : public reduce_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input_tensor,
            xhcl::tensor &output_tensor, void *op_params) override;
  static std::unique_ptr<reduce_factor> creator() {
    return std::make_unique<reduce_argmax_sycl>();
  }
};

namespace reduce_base {

void reduceadd_fp32(xhcl::handle &handle, ::sycl::buffer<float> *input,
                    ::sycl::buffer<float> *output, int input_size);
void reduceadd_fp16(xhcl::handle &handle, ::sycl::buffer<::sycl::half> *input,
                    ::sycl::buffer<::sycl::half> *output, int input_size);

void reduceand_int32(xhcl::handle &handle, ::sycl::buffer<int> *input,
                    ::sycl::buffer<int> *output, int input_size);
void reduceand_int16(xhcl::handle &handle, ::sycl::buffer<int16_t> *input,
                    ::sycl::buffer<int16_t> *output, int input_size);

void reduceargmax_fp32(xhcl::handle &handle, ::sycl::buffer<float> *input,
                    ::sycl::buffer<int> *output, int input_size);
void reduceargmax_fp16(xhcl::handle &handle, ::sycl::buffer<::sycl::half> *input,
                    ::sycl::buffer<int> *output, int input_size);
#ifdef INT8_SUP
void reduceadd_int8(xhcl::handle &handle, ::sycl::buffer<int8_t> *input,
                    ::sycl::buffer<int8_t> *output, int input_size);
void reduceand_int8(xhcl::handle &handle, ::sycl::buffer<int8_t> *input,
                    ::sycl::buffer<int8_t> *output, int input_size);
void reduceargmax_int8(xhcl::handle &handle, ::sycl::buffer<int8_t> *input,
                    ::sycl::buffer<int> *output, int input_size);
#endif

}  // namespace reduce_base

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_MEAN_IMPL_HPP__
