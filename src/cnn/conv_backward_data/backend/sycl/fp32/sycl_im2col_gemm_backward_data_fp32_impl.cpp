#ifndef __SYCL_CONV_BACKWARD_DATA_FP32_IMPL_CPP__
#define __SYCL_CONV_BACKWARD_DATA_FP32_IMPL_CPP__

#include "sycl_conv_backward_data_impl.hpp"
#include "sycl_gemm_impl.hpp"

namespace xhcl {
namespace cnn {
namespace cnn_base {

/**
 * @brief 反向数据传播（Backward Data）的隐式 GEMM Kernel (FP32)。
 * 针对 NHWC 布局进行了优化：
 * 1. 在空间像素维度 (N, H_in, W_in) 上并行。
 * 2. 对所有输入通道 (C_in) 复用相同的坐标映射计算。
 * 3. 内部循环累加标准的标量点积。
 */
template <typename T>
void implicit_gemm_backward_data_kernel(::sycl::nd_item<1> item,
                                        const int n_spatial, // 总空间像素数：N * H_in * W_in
                                        const T* grad_output,
                                        const T* filter,
                                        T* grad_input,
                                        const int n, const int c_in, const int c_out,
                                        const int in_h, const int in_w,
                                        const int out_h, const int out_w,
                                        const int k_h, const int k_w,
                                        const int pad_h, const int pad_w,
                                        const int stride_h, const int stride_w,
                                        const int dilation_h, const int dilation_w,
                                        const T alpha, const T beta) {
  
  // 在空间像素 [N, InH, InW] 上并行由于数据连续性，我们让一个线程处理一个像素点的所有输入通道
  for (int index = item.get_global_id(0); index < n_spatial;
       index += item.get_global_range(0)) {
    
    // 1. 解码循环索引 -> (n, h_in, w_in)
    // 索引映射逻辑: index = (n * in_h + h_in) * in_w + w_in   这个公式是这样理解的(n * in_h + h_in)是算出了当前是在第几个高度的像素，这个n不是指一个批次多少个矩阵，而是这个像素点前面有多少个完整的矩阵，然后乘以in_w就是算出在这一行的所有像素数，加上w_in就是当前的具体像素位置，相当于先算出行偏移再加上列偏移
    int tmp = index;
    const int w_in_idx = tmp % in_w;
    tmp /= in_w;
    const int h_in_idx = tmp % in_h;
    const int n_idx = tmp / in_h;

    // 计算当前空间位置的基础指针（对应 GradInput）
    // 由于是 NHWC，该像素点的 C_in 个通道在内存中是连续的
    T* grad_in_pixel_ptr = grad_input + index * c_in;

    // 2. 遍历所有输入通道 (C_in)
    // 我们在这个线程内顺序计算每个通道的要映射回输入梯度的空间坐标，以便复用空间索引计算结果
    for (int ci = 0; ci < c_in; ++ci) {
      T acc = (T)0;

      // 3. 卷积循环 (空间维度 + 输出通道维度)
      // 通过反向推导，找到对当前输入像素有贡献的输出像素
      for (int kh = 0; kh < k_h; ++kh) {
        for (int kw = 0; kw < k_w; ++kw) {
          // 关系推导: h_out * stride = h_in + pad - kh * dilation
          int h_numerator = h_in_idx + pad_h - kh * dilation_h;
          int w_numerator = w_in_idx + pad_w - kw * dilation_w;
        
          // 统一逻辑检查: 只有当分子非负且能被步长整除时，才存在合法的 idx
          if ((h_numerator < 0) || (h_numerator % stride_h != 0) || 
              (w_numerator < 0) || (w_numerator % stride_w != 0)) {
            continue;
          }

          int h_out_idx = h_numerator / stride_h;
          int w_out_idx = w_numerator / stride_w;
          
          // 统一边界检查: 确保索引在输出特征图范围内
          if ((h_out_idx < 0) || (h_out_idx >= out_h) || 
              (w_out_idx < 0) || (w_out_idx >= out_w)) {
            continue;
          }

          // 找到了一个有效的输出像素 (n_idx, h_out_idx, w_out_idx)
          // 它与当前的 filter 权重相结合，贡献到了当前的输入像素
          // 接下来在这个位置上对 C_out 进行累加（点积）
          
          // GradOutput 在 (n, h_out, w_out, 0) 处的指针
          const T* go_ptr = grad_output + 
                            ((n_idx * out_h + h_out_idx) * out_w + w_out_idx) * c_out;
          
          // Filter 指针计算逻辑:
          // 原 GEMM Filter 布局视图: [C_out][K_h][K_w][C_in]
          // 我们现在需要访问 Filter[co, kh, kw, ci]
          // 注意：Backward Data 中，需要对卷积核空间维度进行翻转 (Rotate 180 / Inverse)
          // 对应原 col2im 中的 k_row_inv / k_col_inv 逻辑
          int kh_inv = k_h - 1 - kh;
          int kw_inv = k_w - 1 - kw;
          
          int filter_spatial_offset = (kh_inv * k_w * c_in) + kw_inv * c_in + ci;
          int filter_co_stride = k_h * k_w * c_in;
          const T* f_ptr = filter + filter_spatial_offset;

          // 在 C_out 维度进行归约 (Reduction)
          for (int co = 0; co < c_out; ++co) {
              T go_val = go_ptr[co];
              T f_val = f_ptr[co * filter_co_stride];
              acc += go_val * f_val;
          }
        }
      } // 空间循环结束

      // 4. 写回结果到 GradInput 的对应通道
      // 结果 = alpha * 卷积结果 + beta * 旧值
      if (beta == (T)0) {
        grad_in_pixel_ptr[ci] = acc * alpha;
      } else {
        grad_in_pixel_ptr[ci] = acc * alpha + grad_in_pixel_ptr[ci] * beta;
      }

    } // C_in 循环结束
  }
}

void im2col_gemm_backward_data_fp32(xhcl::handle &handle,
                                    ::sycl::buffer<float> *grad_output_buf,
                                    ::sycl::buffer<float> *filter_buf,
                                    ::sycl::buffer<float> *grad_input_buf,
                                    xhcl::cnn::conv_params &params, void *alpha,
                                    void *beta) {
  auto queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  float alpha_val = (alpha != nullptr) ? *static_cast<float *>(alpha) : 1.0f;
  float beta_val = (beta != nullptr) ? *static_cast<float *>(beta) : 0.0f;

  int n = params.n;
  int c_in = params.c_in;
  int c_out = params.c_out;
  int k_c = params.k_c;
  int in_h = params.in_h;
  int in_w = params.in_w;
  int out_h = params.out_h;
  int out_w = params.out_w;
  int k_h = params.k_h;
  int k_w = params.k_w;
  int h_pad = params.h_pad;
  int w_pad = params.w_pad;
  int h_stride = params.h_stride;
  int w_stride = params.w_stride;
  int h_dilation = 1;
  int w_dilation = 1;

  // 隐式 GEMM 策略 (针对 NHWC 优化):
  // 仅在空间像素维度 (N * InH * InW) 上启动 Kernel。
  // 每个线程（Work Item）负责处理该像素下的所有 C_in 通道。
  
  int n_spatial = n * in_h * in_w;// 总空间像素数
  int threads = 256;
  int blocks = (n_spatial + threads - 1) / threads;//计算启动多少个 blocks，这是一个常见的向上取整计算假如101个线程，每个block256个线程，那么需要101+256-1/256=1块，向上取整就是1块

  queue->submit([&](::sycl::handler &cgh) {
      auto acc_grad_out = grad_output_buf->get_access<::sycl::access::mode::read>(cgh);// 读取梯度输出从host到device
      auto acc_filter = filter_buf->get_access<::sycl::access::mode::read>(cgh);// 读取卷积核从host到device
      auto acc_grad_in = grad_input_buf->get_access<::sycl::access::mode::read_write>(cgh);// 读取和写入梯度输入从host到device
      
      cgh.parallel_for(
          ::sycl::nd_range<1>(blocks * threads, threads),
          [=](::sycl::nd_item<1> item) {
              implicit_gemm_backward_data_kernel<float>(
                  item, n_spatial,
                  acc_grad_out.get_multi_ptr<::sycl::access::decorated::no>().get(),
                  acc_filter.get_multi_ptr<::sycl::access::decorated::no>().get(),
                  acc_grad_in.get_multi_ptr<::sycl::access::decorated::no>().get(),
                  n, c_in, c_out,
                  in_h, in_w,
                  out_h, out_w,
                  k_h, k_w,
                  h_pad, w_pad,
                  h_stride, w_stride,
                  h_dilation, w_dilation,
                  alpha_val, beta_val
              );
          });
  });
  
  queue->wait();
}

}  // namespace cnn_base
}  // namespace cnn
}  // namespace xhcl

#endif  // __SYCL_CONV_BACKWARD_DATA_FP32_IMPL_CPP__
