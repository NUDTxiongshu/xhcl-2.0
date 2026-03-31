#ifndef __SYCL_REMAINDER_IMPL_HPP__
#define __SYCL_REMAINDER_IMPL_HPP__

#include "src_common.hpp"
#include "sycl_common_impl.hpp"

#define MAX_GROUP_SIZE 1024
#define MAX_GROUP_NUM 256

namespace xhcl {
namespace ops {

struct remainder_params {
  xhcl::dims input0_ts_shape = {1, 1, 1, 1};
  xhcl::dims input1_ts_shape = {1, 1, 1, 1};
  size_t dim0_tag = 1;
  size_t dim1_tag = 1;
  size_t dim2_tag = 1;
  size_t dim3_tag = 1;
  size_t input0_size = 1;
  size_t input1_size = 1;
};

class remainder_sycl : public remainder_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0,
            xhcl::tensor &input1, xhcl::tensor &output) override;
  static std::unique_ptr<remainder_factor> creator() {
    return std::make_unique<remainder_sycl>();
  }
};

namespace remainder_base {

void remainder_forward_fp32(::sycl::queue *sycl_queue,
                            ::sycl::buffer<float> *input0_buffer,
                            ::sycl::buffer<float> *input1_buffer,
                            ::sycl::buffer<float> *output_buffer,
                            remainder_params remainder_params);
void remainder_forward_fp32(::sycl::queue *sycl_queue,
                            ::sycl::buffer<float> *input0_buffer,
                            ::sycl::buffer<::sycl::half> *input1_buffer,
                            ::sycl::buffer<float> *output_buffer,
                            remainder_params remainder_params);
void remainder_forward_fp32(::sycl::queue *sycl_queue,
                            ::sycl::buffer<float> *input0_buffer,
                            ::sycl::buffer<int> *input1_buffer,
                            ::sycl::buffer<float> *output_buffer,
                            remainder_params remainder_params);
void remainder_forward_fp32(::sycl::queue *sycl_queue,
                            ::sycl::buffer<::sycl::half> *input0_buffer,
                            ::sycl::buffer<float> *input1_buffer,
                            ::sycl::buffer<float> *output_buffer,
                            remainder_params remainder_params);
void remainder_forward_fp32(::sycl::queue *sycl_queue,
                            ::sycl::buffer<int> *input0_buffer,
                            ::sycl::buffer<float> *input1_buffer,
                            ::sycl::buffer<float> *output_buffer,
                            remainder_params remainder_params);

void remainder_forward_fp16(::sycl::queue *sycl_queue,
                            ::sycl::buffer<::sycl::half> *input0_buffer,
                            ::sycl::buffer<::sycl::half> *input1_buffer,
                            ::sycl::buffer<::sycl::half> *output_buffer,
                            remainder_params remainder_params);
void remainder_forward_fp16(::sycl::queue *sycl_queue,
                            ::sycl::buffer<::sycl::half> *input0_buffer,
                            ::sycl::buffer<int> *input1_buffer,
                            ::sycl::buffer<::sycl::half> *output_buffer,
                            remainder_params remainder_params);
void remainder_forward_fp16(::sycl::queue *sycl_queue,
                            ::sycl::buffer<int> *input0_buffer,
                            ::sycl::buffer<::sycl::half> *input1_buffer,
                            ::sycl::buffer<::sycl::half> *output_buffer,
                            remainder_params remainder_params);

void remainder_forward_int32(::sycl::queue *sycl_queue,
                             ::sycl::buffer<int> *input0_buffer,
                             ::sycl::buffer<int> *input1_buffer,
                             ::sycl::buffer<int> *output_buffer,
                             remainder_params remainder_params);

}  // namespace remainder_base

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_REMAINDER_IMPL_HPP__
