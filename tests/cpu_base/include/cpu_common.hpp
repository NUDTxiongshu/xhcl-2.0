#ifndef _CPU_COMMON_HPP_
#define _CPU_COMMON_HPP_

#include <math.h>
#include <sys/time.h>

#include <iostream>
#include <vector>

#include "xhcl/xhcl.hpp"

// used for data_type half
#ifdef NVIDIA_PLATFORM
# pragma message("NVIDIA_PLATFORM cuda_fp16.h")
#include <cublas_v2.h>
#include <cuda_fp16.h>
#elif defined(AMD_PLATFORM)
#define __HIP_PLATFORM_AMD__ 
#include "hip/hip_fp16.h"
#else
#include "CL/sycl.hpp"
typedef sycl::half half;
#endif

#define OFFSET(row, col, ld) ((row) * (ld) + (col))

namespace cpu_base {

enum class random_mode { normal, uniform, default_mode, max_mode };

template <typename T>
void random_vector(std::vector<T> &vector, int top = 10, int low = -1,
                   random_mode mode = random_mode::default_mode);

void random_testsize(std::vector<int> &vector,
                     xhcl::type datatype = xhcl::type::FP32, int size_limit = 1,
                     int n_top = 100, int other_top = 4096);

int random_1d_testsize(int min_limit, int max_limit);

template <typename T>
void relu(std::vector<T> &input, std::vector<T> &output);

template <typename T>
void sigmoid(std::vector<T> &input, std::vector<T> &output);

template <typename T>
void gelu(std::vector<T> &input, std::vector<T> &output);

template <typename T>
void silu(std::vector<T> &input, std::vector<T> &output);

template <typename T>
void tanh(std::vector<T> &input, std::vector<T> &output);

template <typename T>
void mul(std::vector<T> &input0, std::vector<T> &input1,
         std::vector<T> &output);

template <typename T>
void sub(std::vector<T> &input0, std::vector<T> &input1,
         std::vector<T> &output);

template <typename T>
void add(std::vector<T> &input0, std::vector<T> &input1,
         std::vector<T> &output);

template <typename T>
void div(std::vector<T> &input0, std::vector<T> &input1,
         std::vector<T> &output);

template <typename T>
void pow(std::vector<T> &input0, std::vector<T> &input1,
         std::vector<T> &output);

template <typename T>
void maximum(std::vector<T> &input0, std::vector<T> &input1,
             std::vector<T> &output);

template <typename T>
void minimum(std::vector<T> &input0, std::vector<T> &input1,
             std::vector<T> &output);

template <typename T>
void eq(std::vector<T> &input0, std::vector<T> &input1,
        std::vector<bool> &output);

template <typename T>
void gt(std::vector<T> &input0, std::vector<T> &input1,
        std::vector<bool> &output);

template <typename T>
void lt(std::vector<T> &input0, std::vector<T> &input1,
        std::vector<bool> &output);

template <typename T>
void ge(std::vector<T> &input0, std::vector<T> &input1,
        std::vector<bool> &output);

void bitwise_and(std::vector<int> &input0, std::vector<int> &input1,
                 std::vector<int> &output);
void bitwise_or(std::vector<int> &input0, std::vector<int> &input1,
                 std::vector<int> &output);
void bitwise_xor(std::vector<int> &input0, std::vector<int> &input1,
                 std::vector<int> &output);
void bitwise_not(std::vector<int> &input0, std::vector<int> &input1,
                 std::vector<int> &output);
void bitwise_shift_left(std::vector<int> &input0, std::vector<int> &input1,
                 std::vector<int> &output, int alpha);
void bitwise_shift_right(std::vector<int> &input0, std::vector<int> &input1,
                 std::vector<int> &output, int alpha);

template <typename T>
void neg(std::vector<T> &input, std::vector<T> &output);

template <typename T>
void reciprocal(std::vector<T> &input, std::vector<T> &output);

template <typename T>
void max(std::vector<T> &input, std::vector<T> &output);

template <typename T>
void min(std::vector<T> &input, std::vector<T> &output);

template <typename T>
void atan(std::vector<T> &input, std::vector<T> &output);

template <typename T>
void divide_(std::vector<T> &input, std::vector<T> &output);

template <typename T>
void exp(std::vector<T> &input, std::vector<T> &output);

template <typename T>
void log(std::vector<T> &input, std::vector<T> &output);

template <typename T>
void sqrt(std::vector<T> &input, std::vector<T> &output);

template <typename T>
void cos(std::vector<T> &input, std::vector<T> &output);

template <typename T>
void sin(std::vector<T> &input, std::vector<T> &output);

template <typename T>
void mean_all_row(std::vector<T> &input, std::vector<T> &output);

template <typename T>
void mean_all_col(std::vector<T> &input, std::vector<T> &output);

template <typename T>
void mean_single_row(std::vector<T> &input, std::vector<T> &output,
                     int64_t &col_dims_size, xhcl::dim *dimension);

template <typename T>
void mean_single_col(std::vector<T> &input, std::vector<T> &output,
                     int64_t &row_dims_size, int64_t &col_dims_size,
                     xhcl::dim *dimension);

template <typename T>
void clamp(std::vector<T> &input, float lower, float upper);

template <typename T>
void rsub(std::vector<T> &input0, std::vector<T> &input1,
          std::vector<T> &output);

template <typename T>
void dropout(std::vector<T> &input, std::vector<T> &output, double p);

template <typename T>
void linear(std::vector<T> &input, std::vector<T> &output,
            std::vector<T> &weight, std::vector<T> &bias);

void linear_fp16(std::vector<half> &input, std::vector<half> &output,
                 std::vector<half> &weight, std::vector<half> &bias);

template <typename T>
void linear_aten(std::vector<T> &input, std::vector<T> &output,
                 std::vector<T> &weight, std::vector<T> &bias,
                 size_t batch_size, size_t input_size);

template <typename T>
void iamax(std::vector<T> &input, std::vector<int> &output);

// gemm
template <typename T>
void gemm(std::vector<T> &l_input, std::vector<T> &r_input,
          std::vector<T> &output, int64_t M, int64_t N, int64_t K);

// bmm
template <typename T>
void bmm(std::vector<T> &l_input, std::vector<T> &r_input,
         std::vector<T> &output, int64_t B, int64_t M, int64_t N,
         int64_t K);

// direct_conv
template <typename T>
void direct_conv(std::vector<T> &in, std::vector<T> &kernel,
                 std::vector<T> &out, xhcl::cnn::conv_params &params);

template <typename T>
void softmax(xhcl::op_t runway, std::vector<T> &input, std::vector<T> &output,
             xhcl::format_tag format, xhcl::dims adims,
             xhcl::SoftmaxMode_t mode);

// template <typename T>
// void softmax_accurate(std::vector<T> &input, std::vector<T> &output,
//                       xhcl::format_tag format, xhcl::dims adims,
//                       xhcl::SoftmaxMode_t mode);

// template <typename T>
// void softmax_log(std::vector<T> &input, std::vector<T> &output,
//                  xhcl::format_tag format, xhcl::dims adims,
//                  xhcl::SoftmaxMode_t mode);

void batch_normal(std::vector<float> &input, std::vector<float> &output,
                  std::vector<float> &gamma, std::vector<float> &beta,
                  std::vector<float> &running_mean,
                  std::vector<float> &running_var, xhcl::format_tag format,
                  xhcl::dims adims);
void batch_normal_fp16(std::vector<half> &input, std::vector<half> &output,
                       std::vector<float> &gamma, std::vector<float> &beta,
                       std::vector<float> &mean, std::vector<float> &var,
                       xhcl::format_tag format, xhcl::dims adims);

void batch_normal_inference(std::vector<float> &input,
                            std::vector<float> &output,
                            std::vector<float> &gamma, std::vector<float> &beta,
                            std::vector<float> &running_mean,
                            std::vector<float> &running_var,
                            xhcl::format_tag format, xhcl::dims adims);
void batch_normal_fp16_inference(std::vector<half> &input,
                                 std::vector<half> &output,
                                 std::vector<float> &gamma,
                                 std::vector<float> &beta,
                                 std::vector<float> &mean,
                                 std::vector<float> &var,
                                 xhcl::format_tag format, xhcl::dims adims);
void batch_normal_bf16_inference(std::vector<xhcl::bfloat16> &input,
                                 std::vector<xhcl::bfloat16> &output,
                                 std::vector<float> &gamma,
                                 std::vector<float> &beta,
                                 std::vector<float> &mean,
                                 std::vector<float> &var,
                                 xhcl::format_tag format, xhcl::dims adims);

void layer_normal(std::vector<float> &input, std::vector<float> &output,
                  std::vector<float> &gamma, std::vector<float> &beta,
                  std::vector<float> &mean, std::vector<float> &var,
                  xhcl::format_tag format, xhcl::dims adims);

void layer_normal_fp16(std::vector<half> &input, std::vector<half> &output,
                       std::vector<float> &gamma, std::vector<float> &beta,
                       // std::vector<float> &mean, std::vector<float> &var,
                       xhcl::format_tag format, xhcl::dims adims);

void rms_normal(std::vector<float> &input, std::vector<float> &output,
                  std::vector<float> &gamma, std::vector<float> &var,
                  xhcl::format_tag format, xhcl::dims adims, float epsilon);

void rms_normal_fp16(std::vector<half> &input, std::vector<half> &output,
                  std::vector<float> &gamma, std::vector<float> &var,
                  xhcl::format_tag format, xhcl::dims adims, float epsilon);

template <typename T>
void avgpool2d(std::vector<T> &input, std::vector<T> &output,
               xhcl::dims &kernel_size, xhcl::dims &stride, xhcl::dims &padding,
               xhcl::dims &i_dims);

template <typename T>
void fusion_addcdiv(std::vector<T> &input0, std::vector<T> &input1,
                    std::vector<T> &input2, std::vector<T> &output,
                    void *value);
// data_op_cpu
template <typename T>
void fill(std::vector<T> &input, T value, size_t count = 0);

template <typename T>
void zeros(std::vector<T> &input, size_t count = 0);

template <typename T>
void ones(std::vector<T> &input, size_t count = 0);

template <typename T>
void copy(std::vector<T> &input, std::vector<T> &output);

template <typename T>
std::vector<T> full(size_t size, T value);

template <typename T>
void concat(std::vector<std::vector<T>> &input,
            std::vector<xhcl::dims> &input_shape, std::vector<T> &output,
            xhcl::dim d, xhcl::format_tag data_format);

void remainder(std::vector<float> &input0, std::vector<int64_t> input0_shape,
               std::vector<float> &input1, std::vector<int64_t> input1_shape,
               std::vector<float> &output);

void scal(float alpha, std::vector<float> &x, int incx);

void axpy(float alpha, std::vector<float> &x, int incx, std::vector<float> &y,
          int incy);

template <typename T>
T item(std::vector<T> &input);

template <typename T>
std::vector<T> index(std::vector<T> input, std::vector<int64_t> input_shape,
                     std::vector<int> chosen_n_idx,
                     std::vector<int> chosen_c_idx,
                     std::vector<int> chosen_h_idx,
                     std::vector<int> chosen_w_idx);

template <typename T>
std::vector<T> clone(std::vector<T> &input);

template <typename T>
void index_put(std::vector<T> &input, std::vector<int64_t> input_shape,
               std::vector<int> chosen_n_idx, std::vector<int> chosen_c_idx,
               std::vector<int> chosen_h_idx, std::vector<int> chosen_w_idx,
               std::vector<T> value, bool accumulate);

template <typename T>
std::vector<T> index_select(std::vector<T> &input,
                            std::vector<int64_t> input_shape, size_t dim,
                            std::vector<int64_t> index);
// template <typename T>
// void scatter(std::vector<T> &src, 
//              std::vector<int> &index, 
//              std::vector<T> &dst);
template <>
inline void random_vector<sycl::ext::oneapi::bfloat16>(
    std::vector<sycl::ext::oneapi::bfloat16>& vec, 
    int min, int max, random_mode mode) 
{
    std::random_device rd;
    std::mt19937 gen(rd());
    // 先生成 float
    std::uniform_real_distribution<float> dis((float)min, (float)max);

    for (auto& val : vec) {
        // 强制转换 float -> bf16
        val = static_cast<sycl::ext::oneapi::bfloat16>(dis(gen));
    }
}
template <typename T>
std::vector<T> contiguous(std::vector<T> &input,
                          std::vector<int64_t> input_shape,
                          xhcl::format_tag input_ftag,
                          xhcl::format_tag output_ftag);

template <typename T>
std::vector<T> upsample_nearest_2d(std::vector<T> &input,
                                   std::vector<int64_t> input_shape,
                                   float scal_factor_);

template <typename T>
std::vector<T> upsample_nearest_2d(std::vector<T> &input,
                                   std::vector<int64_t> input_shape,
                                   std::vector<int64_t> aim_HW);

template <typename T>
std::vector<T> upsample_nearest_2d(std::vector<T> &input,
                                   std::vector<int64_t> input_shape,
                                   float h_scal, float w_scal);

template <typename T>
std::vector<T> repeat(std::vector<T> &input, std::vector<int64_t> input_shape,
                      std::vector<int> repeats);

template <typename T>
std::vector<T> stack(std::vector<T> &input0, std::vector<T> &input1,
                     std::vector<int64_t> input_shape, int dim);

template <typename T>
void reduceadd(std::vector<T> &input, std::vector<T> &output);

template <typename T>
void reduceargmax(std::vector<T> &input, std::vector<int> &output);

template <typename T>
void reduceand(std::vector<T> &input, std::vector<T> &output);

template <typename T>
void histgram(std::vector<T> &input, std::vector<int> &output, 
                int num_levels, float lower_level, float upper_level);

template <typename T>
void swiglu(std::vector<T> &input, std::vector<T> &weight,
                std::vector<T> &bias, std::vector<T> &output, 
                float beta, int M, int N, int K);
}  // namespace cpu_base

#endif  // _CPU_COMMON_HPP_
