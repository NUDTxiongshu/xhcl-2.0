#ifndef __SYCL_NORMALIZATION_IMPL_HPP__
#define __SYCL_NORMALIZATION_IMPL_HPP__

#include "src_common.hpp"
#include "sycl_common_impl.hpp"

#define MAX_GROUP_THREAD 1024
#define GROUP_NUM 128
#define GROUP_NUM_MAX 128
#define DYNAMIC_GROUP_SZ(hw)                                 \
  ((hw <= MAX_GROUP_THREAD / 32)   ? (MAX_GROUP_THREAD / 32) \
   : (hw <= MAX_GROUP_THREAD / 16) ? (MAX_GROUP_THREAD / 32) \
   : (hw <= MAX_GROUP_THREAD / 8)  ? (MAX_GROUP_THREAD / 16) \
   : (hw <= MAX_GROUP_THREAD / 4)  ? (MAX_GROUP_THREAD / 8)  \
   : (hw <= MAX_GROUP_THREAD / 2)  ? (MAX_GROUP_THREAD / 4)  \
   : (hw <= MAX_GROUP_THREAD * 2)  ? (MAX_GROUP_THREAD / 2)  \
                                   : (MAX_GROUP_THREAD))

namespace xhcl {
namespace ops {

// SYCL is the base impl.

class batchnormal_sycl : public normalization_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &output,
            xhcl::tensor &gamma, xhcl::tensor &beta, xhcl::tensor &running_mean,
            xhcl::tensor &running_var, void *tmp_device,
            float epsilon) override;
  static std::unique_ptr<normalization_factor> creator() {
    return std::make_unique<batchnormal_sycl>();
  }
};
class layernormal_sycl : public normalization_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &output,
            xhcl::tensor &gamma, xhcl::tensor &beta, xhcl::tensor &running_mean,
            xhcl::tensor &running_var, void *tmp_device,
            float epsilon) override;
  static std::unique_ptr<normalization_factor> creator() {
    return std::make_unique<layernormal_sycl>();
  }
};

class rmsnormal_sycl : public normalization_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &output,
            xhcl::tensor &gamma, xhcl::tensor &beta, xhcl::tensor &running_mean,
            xhcl::tensor &running_var, void *tmp_device,
            float epsilon) override;
  static std::unique_ptr<normalization_factor> creator() {
    return std::make_unique<rmsnormal_sycl>();
  }
};

class batchnormal_inference_sycl : public normalization_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &output,
            xhcl::tensor &gamma, xhcl::tensor &beta, xhcl::tensor &running_mean,
            xhcl::tensor &running_var, void *tmp_device,
            float epsilon) override;
  static std::unique_ptr<normalization_factor> creator() {
    return std::make_unique<batchnormal_inference_sycl>();
  }
};
class layernormal_inference_sycl : public normalization_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &output,
            xhcl::tensor &gamma, xhcl::tensor &beta, xhcl::tensor &running_mean,
            xhcl::tensor &running_var, void *tmp_device,
            float epsilon) override;
  static std::unique_ptr<normalization_factor> creator() {
    return std::make_unique<layernormal_inference_sycl>();
  }
};

namespace normal_base {

void batchnormal_fp32(xhcl::handle &handle, sycl::buffer<float> *input,
                      sycl::buffer<float> *output, sycl::buffer<float> *gamma,
                      sycl::buffer<float> *beta,
                      sycl::buffer<float> *running_mean,
                      sycl::buffer<float> *running_var, float *tmp_device,
                      xhcl::dims idims, xhcl::format_tag format, float epsilon);
void batchnormal_fp16(xhcl::handle &handle, sycl::buffer<::sycl::half> *input,
                      sycl::buffer<::sycl::half> *output,
                      sycl::buffer<float> *gamma, sycl::buffer<float> *beta,
                      sycl::buffer<float> *running_mean,
                      sycl::buffer<float> *running_var, float *tmp_device,
                      xhcl::dims idims, xhcl::format_tag format, float epsilon);

void layernormal_fp32(xhcl::handle &handle, sycl::buffer<float> *input,
                      sycl::buffer<float> *output, sycl::buffer<float> *gamma,
                      sycl::buffer<float> *beta, float *tmp_device,
                      xhcl::dims idims, xhcl::format_tag format, float epsilon);
void layernormal_fp16(xhcl::handle &handle, sycl::buffer<::sycl::half> *input,
                      sycl::buffer<::sycl::half> *output,
                      sycl::buffer<float> *gamma, sycl::buffer<float> *beta,
                      float *tmp_device, xhcl::dims idims,
                      xhcl::format_tag format, float epsilon);

void rmsnormal_fp32(xhcl::handle &handle, sycl::buffer<float> *input,
                    sycl::buffer<float> *output, sycl::buffer<float> *gamma,
                    xhcl::dims idims, xhcl::format_tag format, float epsilon);
void rmsnormal_fp16(xhcl::handle &handle, sycl::buffer<::sycl::half> *input,
                    sycl::buffer<::sycl::half> *output, sycl::buffer<float> *gamma,
                    xhcl::dims idims, xhcl::format_tag format, float epsilon);

void batchnormal_inference_fp32(
    xhcl::handle &handle, sycl::buffer<float> *input,
    sycl::buffer<float> *output, sycl::buffer<float> *gamma,
    sycl::buffer<float> *beta, sycl::buffer<float> *running_mean,
    sycl::buffer<float> *running_var, xhcl::dims idims, xhcl::format_tag format,
    float epsilon);
void batchnormal_inference_fp16(
    xhcl::handle &handle, sycl::buffer<::sycl::half> *input,
    sycl::buffer<::sycl::half> *output, sycl::buffer<float> *gamma,
    sycl::buffer<float> *beta, sycl::buffer<float> *running_mean,
    sycl::buffer<float> *running_var, xhcl::dims idims, xhcl::format_tag format,
    float epsilon);

#ifdef BF16_SUP
void batchnormal_inference_bf16(
    xhcl::handle &handle, ::sycl::buffer<bfloat16> *input,
    ::sycl::buffer<bfloat16> *output, ::sycl::buffer<float> *gamma,
    ::sycl::buffer<float> *beta, ::sycl::buffer<float> *running_mean,
    ::sycl::buffer<float> *running_var, xhcl::dims idims,
    xhcl::format_tag format, float epsilon);
#endif

#ifdef INT8_SUP
void batchnormal_inference_int8(
    xhcl::handle &handle, sycl::buffer<int8_t> *input,
    sycl::buffer<int8_t> *output, sycl::buffer<float> *gamma,
    sycl::buffer<float> *beta, sycl::buffer<float> *running_mean,
    sycl::buffer<float> *running_var, xhcl::dims idims, xhcl::format_tag format,
    float epsilon);
#endif

void layernormal_inference_fp32(
    xhcl::handle &handle, sycl::buffer<float> *input,
    sycl::buffer<float> *output, sycl::buffer<float> *gamma,
    sycl::buffer<float> *beta, sycl::buffer<float> *running_mean,
    sycl::buffer<float> *running_var, xhcl::dims idims, xhcl::format_tag format,
    float epsilon);
void layernormal_inference_fp16(
    xhcl::handle &handle, sycl::buffer<::sycl::half> *input,
    sycl::buffer<::sycl::half> *output, sycl::buffer<float> *gamma,
    sycl::buffer<float> *beta, sycl::buffer<float> *running_mean,
    sycl::buffer<float> *running_var, xhcl::dims idims, xhcl::format_tag format,
    float epsilon);

#ifdef INT8_SUP
void layernormal_inference_int8(
    xhcl::handle &handle, sycl::buffer<int8_t> *input,
    sycl::buffer<int8_t> *output, sycl::buffer<float> *gamma,
    sycl::buffer<float> *beta, sycl::buffer<float> *running_mean,
    sycl::buffer<float> *running_var, xhcl::dims idims, xhcl::format_tag format,
    float epsilon);
#endif

}  // namespace normal_base

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_MEAN_IMPL_HPP__
