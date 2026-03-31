#ifndef __SYCL_MEAN_IMPL_HPP__
#define __SYCL_MEAN_IMPL_HPP__

#include "src_common.hpp"
#include "sycl_common_impl.hpp"

#define MEAN_GROUP_SIZE 256
#define MAX_THREAD 256 * 128
#define VEC_SIZE 4
#define PINGPONG 2

namespace xhcl {
namespace ops {

struct mean_params {
  int64_t row_dims_size;
  int64_t col_dims_size;
  size_t group_size;
  size_t thread_size;
  size_t loop_times = 1;
  size_t no_align_size = 0;
  bool is_odd = false;
  size_t start_index = 0;
  size_t per_thread_size = 1;
};

class mean_alldims_row_sycl : public mean_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input,
            xhcl::tensor &output, int dimension = 0,
            void *op_params = nullptr) override;
  static std::unique_ptr<mean_factor> creator() {
    return std::make_unique<mean_alldims_row_sycl>();
  }
};

class mean_alldims_col_sycl : public mean_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input,
            xhcl::tensor &output, int dimension = 0,
            void *op_params = nullptr) override;
  static std::unique_ptr<mean_factor> creator() {
    return std::make_unique<mean_alldims_col_sycl>();
  }
};

class mean_singledim_row_sycl : public mean_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input,
            xhcl::tensor &output, int dimension = 0,
            void *op_params = nullptr) override;
  static std::unique_ptr<mean_factor> creator() {
    return std::make_unique<mean_singledim_row_sycl>();
  }
};

class mean_singledim_col_sycl : public mean_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input,
            xhcl::tensor &output, int dimension = 0,
            void *op_params = nullptr) override;
  static std::unique_ptr<mean_factor> creator() {
    return std::make_unique<mean_singledim_col_sycl>();
  }
};

namespace mean_base {

void mean_alldims_row_fp32(::sycl::queue *sycl_queue,
                           ::sycl::buffer<float> *input,
                           ::sycl::buffer<float> *output, mean_params &params);
void mean_alldims_row_fp16(::sycl::queue *sycl_queue,
                           ::sycl::buffer<::sycl::half> *input,
                           ::sycl::buffer<::sycl::half> *output,
                           mean_params &params);

void mean_alldims_col_fp32(::sycl::queue *sycl_queue,
                           ::sycl::buffer<float> *input,
                           ::sycl::buffer<float> *output, mean_params &params);
void mean_alldims_col_fp16(::sycl::queue *sycl_queue,
                           ::sycl::buffer<::sycl::half> *input,
                           ::sycl::buffer<::sycl::half> *output,
                           mean_params &params);

void mean_singledim_row_fp32(::sycl::queue *sycl_queue,
                             ::sycl::buffer<float> *input,
                             ::sycl::buffer<float> *output,
                             mean_params &params);
void mean_singledim_row_fp16(::sycl::queue *sycl_queue,
                             ::sycl::buffer<::sycl::half> *input,
                             ::sycl::buffer<::sycl::half> *output,
                             mean_params &params);

void mean_singledim_col_fp32(::sycl::queue *sycl_queue,
                             ::sycl::buffer<float> *input,
                             ::sycl::buffer<float> *output,
                             mean_params &params);
void mean_singledim_col_fp16(::sycl::queue *sycl_queue,
                             ::sycl::buffer<::sycl::half> *input,
                             ::sycl::buffer<::sycl::half> *output,
                             mean_params &params);
}  // namespace mean_base

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_MEAN_IMPL_HPP__
