#ifndef __SYCL_FUSION_IMPL_HPP__
#define __SYCL_FUSION_IMPL_HPP__

#include "src_common.hpp"
#include "sycl_common_impl.hpp"

#define MEAN_GROUP_SIZE 256
#define MAX_THREAD 256 * 128
#define VEC_SIZE 4
#define PINGPONG 2

namespace xhcl {
namespace ops {

// SYCL is the base impl.

class addcdiv_sycl : public fusion_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0,
            xhcl::tensor &input1, xhcl::tensor &input2,
            xhcl::tensor &output, void *alpha, void *beta) override;
  static std::unique_ptr<fusion_factor> creator() {
    return std::make_unique<addcdiv_sycl>();
  }
};
class addcmul_sycl : public fusion_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0,
            xhcl::tensor &input1, xhcl::tensor &input2,
            xhcl::tensor &output, void *alpha, void *beta) override;
  static std::unique_ptr<fusion_factor> creator() {
    return std::make_unique<addcmul_sycl>();
  }
};
class addmm_sycl : public fusion_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0,
            xhcl::tensor &input1, xhcl::tensor &input2,
            xhcl::tensor &output, void *alpha, void *beta) override;
  static std::unique_ptr<fusion_factor> creator() {
    return std::make_unique<addmm_sycl>();
  }
};
class bmm_sycl : public fusion_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0,
            xhcl::tensor &input1, xhcl::tensor &input2,
            xhcl::tensor &output, void *alpha, void *beta) override;
  static std::unique_ptr<fusion_factor> creator() {
    return std::make_unique<bmm_sycl>();
  }
};

namespace fusion_base {
// addcmul
void addcmul_forward_fp32(xhcl::handle &handle, sycl::buffer<float> *input0,
                          sycl::buffer<float> *input1,
                          sycl::buffer<float> *input2,
                          sycl::buffer<float> *output, void *value,
                          int input_size);

void addcmul_forward_fp16(xhcl::handle &handle,
                          sycl::buffer<::sycl::half> *input0,
                          sycl::buffer<::sycl::half> *input1,
                          sycl::buffer<::sycl::half> *input2,
                          sycl::buffer<::sycl::half> *output, void *value,
                          int input_size);
// addcdiv
void addcdiv_forward_fp32(xhcl::handle &handle, sycl::buffer<float> *input0,
                          sycl::buffer<float> *input1,
                          sycl::buffer<float> *input2,
                          sycl::buffer<float> *output, void *value,
                          int input_size);

void addcdiv_forward_fp16(xhcl::handle &handle,
                          sycl::buffer<::sycl::half> *input0,
                          sycl::buffer<::sycl::half> *input1,
                          sycl::buffer<::sycl::half> *input2,
                          sycl::buffer<::sycl::half> *output, void *value,
                          int input_size);

// addmm
void addmm_forward_fp32(xhcl::handle &handle, sycl::buffer<float> *input0,
                        sycl::buffer<float> *input1,
                        sycl::buffer<float> *input2,
                        sycl::buffer<float> *output, void *alpha, void *beta,
                        xhcl::dims input0_shape, xhcl::dims input1_shape);

void addmm_forward_fp16(xhcl::handle &handle,
                        sycl::buffer<::sycl::half> *input0,
                        sycl::buffer<::sycl::half> *input1,
                        sycl::buffer<::sycl::half> *input2,
                        sycl::buffer<::sycl::half> *output, void *alpha,
                        void *beta, xhcl::dims input0_shape,
                        xhcl::dims input1_shape);

// bmm
void bmm_forward_fp32(xhcl::handle &handle, sycl::buffer<float> *input0,
                      sycl::buffer<float> *input1, sycl::buffer<float> *output,
                      xhcl::dims input0_shape, xhcl::dims input1_shape);

void bmm_forward_fp16(xhcl::handle &handle,
                      sycl::buffer<::sycl::half> *input0,
                      sycl::buffer<::sycl::half> *input1,
                      sycl::buffer<::sycl::half> *output,
                      xhcl::dims input0_shape, xhcl::dims input1_shape);
}  // namespace fusion_base

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_MEAN_IMPL_HPP__
