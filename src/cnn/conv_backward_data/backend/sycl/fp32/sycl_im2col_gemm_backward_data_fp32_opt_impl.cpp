#ifndef __SYCL_CONV_BACKWARD_DATA_FP32_OPT_IMPL_CPP__
#define __SYCL_CONV_BACKWARD_DATA_FP32_OPT_IMPL_CPP__

#include "sycl_conv_backward_data_impl.hpp"
#include "sycl_gemm_impl.hpp"

namespace xhcl {
namespace cnn {
namespace cnn_base {

/**
 * @brief FP32 的通用优化 Col2Im 内核，使用向量化 (float4)。
 * 通过处理 4 的倍数（剥离策略），支持任意通道数。
 * 
 * 逻辑：
 * 此内核将问题视为 2D 网格：[空间像素] x [通道组]。
 * 它处理通道与 4 对齐的“主要部分”。
 */
template <typename T>
void col2im_kernel_vec4_universal(::sycl::nd_item<1> item, 
                        const int n_spatial_items, // 总工作项 = (N*H*W) * (C/4)
                        const int vec_groups_per_pixel, // C / 4
                        const T* data_col,
                        const int height, const int width, const int channels,
                        const int kernel_h, const int kernel_w, const int pad_h,
                        const int pad_w, const int stride_h, const int stride_w,
                        const int dilation_h, const int dilation_w,
                        const int height_col, const int width_col, T* data_im,
                        const T alpha, const T beta) {
  
  // 辅助类型转换
  using vec_t = ::sycl::vec<T, 4>;
  
  for (int index = item.get_global_id(0); index < n_spatial_items;
       index += item.get_global_range(0)) {
    
    // 1. 将通用扁平索引解码为 (空间索引, 通道组索引)
    // 注意：为了保持内存访问合并，我们希望相邻线程处理同一像素的相邻通道组（如果 C 很大）
    // 或者相邻像素（如果 C 很小）。
    // 假设空间维度是主维度。
    // spatial_idx = index / vec_groups_per_pixel
    // group_idx   = index % vec_groups_per_pixel
    // 但由于 vec_groups 可能很小（例如对于 C=6 为 1），我们使用标准的行主序映射。
    
    const int group_idx = index % vec_groups_per_pixel;
    const int spatial_idx = index / vec_groups_per_pixel;
    
    // 2. 解码空间索引 (n, h, w)
    int tmp = spatial_idx;
    const int w_im = tmp % width;
    tmp /= width;
    const int h_im = tmp % height;
    const int n_idx = tmp / height; // 批次索引

    // 3. 确定此 float4 的基准通道
    const int c_base = group_idx * 4;
    
    // 4. 计算数据指针（物理地址）
    // 重要：缓冲区格式为 (N, H, W, C)。
    // 偏移量 = spatial_idx * channels + c_base
    // 我们需要从这个偏移量开始读取 4 个 float。
    long long global_offset = (long long)spatial_idx * channels + c_base;
    
    // 使用指针算术获取地址，然后重新解释转换为 vec4 指针
    // 注意：在某些架构上，未对齐的 float4 访问可能会很慢或出错。
    // 但是，Intel/NVIDIA GPU 通常能很好地处理未对齐的加载（只是拆分事务）。
    const vec_t* col_vec_ptr = reinterpret_cast<const vec_t*>(data_col + global_offset);
    // 实际上，我们不能简单地将 'data_col + offset' 转换为 vec_t*，因为这意味着
    // 我们正在读取该新指针的索引 '0'。
    // 正确的方法：
    // const vec_t val_loaded = *reinterpret_cast<const vec_t*>(data_col + global_offset);
    // 但是，之前的代码中 data_col_vec 是作为数组使用的。
    // 这里我们坚持使用简单的指针转换来实现内存定位逻辑。
    
    vec_t accumulated_val((T)0);

    // 5. 卷积循环（滑动窗口）
    // 这部分与标量版本相同，但我们一次处理 4 个通道。
    // h_col * stride + kh * dilation = h_im + pad
    for (int kh = 0; kh < kernel_h; ++kh) {
      int h_numerator = h_im + pad_h - kh * dilation_h;
      if (h_numerator >= 0 && h_numerator % stride_h == 0) {
        int h_col = h_numerator / stride_h;
        if (h_col < height_col) {
          
          for (int kw = 0; kw < kernel_w; ++kw) {
            int w_numerator = w_im + pad_w - kw * dilation_w;
            if (w_numerator >= 0 && w_numerator % stride_w == 0) {
              int w_col = w_numerator / stride_w;
              if (w_col < width_col) {
                
                // 反向映射
                int k_row_inv = kernel_h - 1 - kh;
                int k_col_inv = kernel_w - 1 - kw;
                
                // Col Buffer 中的地址
                // [row_in_col_buffer, col_in_col_buffer]
                // row_in_col_buffer = (n * H_col + h_col) * W_col + w_col
                
                // col_in_col_buffer 逻辑：
                // 通道是滤波器展平中最快的维度：
                // index = (k_row * W_k + k_col) * C + c
                // 所以这里：
                int filter_flat_offset_base = (k_row_inv * kernel_w + k_col_inv) * channels + c_base;
                
                // col_buffer 布局: (矩阵行) x (矩阵列)
                // 矩阵列 = C_in * K_h * K_w.
                int col_buffer_width = channels * kernel_h * kernel_w;
                
                int row_gemm = (n_idx * height_col + h_col) * width_col + w_col;
                int col_gemm = filter_flat_offset_base; // 指向 4 通道组的起始位置
                
                long long final_idx = (long long)row_gemm * col_buffer_width + col_gemm;
                
                // 从 COL BUFFER 读取
                // 我们需要在 'data_col[final_idx]' 处读取 4 个连续的 float
                // 我们假设 data_col 物理上是一个 float* 数组。
                // 我们将特定地址转换为 vec_t* 并解引用。
                const vec_t* ptr_to_load = reinterpret_cast<const vec_t*>(&data_col[final_idx]);
                accumulated_val += *ptr_to_load;
              }
            }
          }
        }
      }
    }

    // 6. 写回 (+ Beta 处理)
    vec_t* out_ptr = reinterpret_cast<vec_t*>(&data_im[global_offset]);
    
    if (beta == (T)0) {
      *out_ptr = accumulated_val * alpha;
    } else {
      vec_t existing_val = *out_ptr;
      *out_ptr = accumulated_val * alpha + existing_val * beta;
    }
  }
}

/**
 * @brief 余数标量 Col2Im 内核。
 * 处理每个像素的“尾部”通道 (C % 4)。
 */
template <typename T>
void col2im_kernel_scalar_remainder(::sycl::nd_item<1> item, 
                   const int n_items, // (N*H*W) * remainder
                   const int remainder_count, // C % 4
                   const int channel_offset, // (C / 4) * 4
                   const T* data_col,
                   const int height, const int width, const int channels,
                   const int kernel_h, const int kernel_w, const int pad_h,
                   const int pad_w, const int stride_h, const int stride_w,
                   const int dilation_h, const int dilation_w,
                   const int height_col, const int width_col, T* data_im,
                   const T alpha, const T beta) {
  
  for (int index = item.get_global_id(0); index < n_items;
       index += item.get_global_range(0)) {
    
    // 解码索引
    // spatial_idx = index / remainder_count
    // rem_idx     = index % remainder_count
    
    int rem_idx = index % remainder_count;
    int spatial_idx = index / remainder_count;
    
    // 当前正在处理的通道
    int c_im = channel_offset + rem_idx;
    
    int tmp = spatial_idx;
    const int w_im = tmp % width;
    tmp /= width;
    const int h_im = tmp % height;
    const int n_idx = tmp / height;

    T val = (T)0;

    for (int kh = 0; kh < kernel_h; ++kh) {
      int h_numerator = h_im + pad_h - kh * dilation_h;
      if (h_numerator >= 0 && h_numerator % stride_h == 0) {
        int h_col = h_numerator / stride_h;
        if (h_col < height_col) {
          
          for (int kw = 0; kw < kernel_w; ++kw) {
            int w_numerator = w_im + pad_w - kw * dilation_w;
            if (w_numerator >= 0 && w_numerator % stride_w == 0) {
              int w_col = w_numerator / stride_w;
              if (w_col < width_col) {
                
                int k_row_inv = kernel_h - 1 - kh;
                int k_col_inv = kernel_w - 1 - kw;
                
                int col_buffer_cols = channels * kernel_h * kernel_w;
                int col_in_col_buffer = (k_row_inv * kernel_w + k_col_inv) * channels + c_im;
                int row_in_col_buffer = (n_idx * height_col + h_col) * width_col + w_col;
                
                long long final_idx = (long long)row_in_col_buffer * col_buffer_cols + col_in_col_buffer;
                
                val += data_col[final_idx];
              }
            }
          }
        }
      }
    }

    long long out_index = (long long)spatial_idx * channels + c_im;
    if (beta == (T)0) {
      data_im[out_index] = val * alpha;
    } else {
      data_im[out_index] = val * alpha + data_im[out_index] * beta;
    }
  }
}

void im2col_gemm_backward_data_fp32_opt(xhcl::handle &handle,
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
  const int c_out = params.c_out; // const 避免捕获警告
  const int k_h = params.k_h;
  const int k_w = params.k_w;
  int in_h = params.in_h;
  int in_w = params.in_w;
  int out_h = params.out_h;
  int out_w = params.out_w;
  int h_pad = params.h_pad;
  int w_pad = params.w_pad;
  int h_stride = params.h_stride;
  int w_stride = params.w_stride;
  int h_dilation = 1;
  int w_dilation = 1;

  // 1. GEMM 矩阵乘法
  int dy_rows = n * out_h * out_w;
  int dy_cols = c_out;
  int w_cols = c_in * k_h * k_w;

  size_t col_buffer_size = (size_t)dy_rows * w_cols;
  ::sycl::buffer<float> col_buffer{::sycl::range<1>(col_buffer_size)};

  try {
      xhcl::ops::gemm_base::gemm_fp32(
          handle,
          grad_output_buf,
          filter_buf,
          &col_buffer,
          dy_rows,
          w_cols,
          dy_cols,
          nullptr,
          nullptr
      );
  } catch (::sycl::exception const& e) {
      std::cerr << "oneMKL GEMM exception: " << e.what() << std::endl;
      throw;
  }
  
  // 2. Col2Im: 分割策略（剥离 Peeling）
  // 部分 A: 向量化块（一次处理 4 个通道）
  // 部分 B: 标量余数（一次处理 1 个通道）
  
  int vec_groups = c_in / 4;
  int remainder = c_in % 4;
  
  int spatial_pixels = n * in_h * in_w;
  int threads = 256;

  queue->submit([&](::sycl::handler &cgh) {
      auto acc_col = col_buffer.get_access<::sycl::access::mode::read>(cgh);
      auto acc_grad_in = grad_input_buf->get_access<::sycl::access::mode::read_write>(cgh);
      
      // 2A. 如果至少有一组 4 通道，则运行向量化内核
      if (vec_groups > 0) {
          int total_vec_items = spatial_pixels * vec_groups;
          int blocks = (total_vec_items + threads - 1) / threads;
          
          cgh.parallel_for(
              ::sycl::nd_range<1>(blocks * threads, threads),
              [=](::sycl::nd_item<1> item) {
                  col2im_kernel_vec4_universal<float>(
                      item, total_vec_items, vec_groups,
                      acc_col.get_multi_ptr<::sycl::access::decorated::no>().get(),
                      in_h, in_w, c_in,
                      k_h, k_w,
                      h_pad, w_pad,
                      h_stride, w_stride,
                      h_dilation, w_dilation,
                      out_h, out_w,
                      acc_grad_in.get_multi_ptr<::sycl::access::decorated::no>().get(),
                      alpha_val, beta_val
                  );
              });
      }
  });

  queue->submit([&](::sycl::handler &cgh) {
      auto acc_col = col_buffer.get_access<::sycl::access::mode::read>(cgh);
      auto acc_grad_in = grad_input_buf->get_access<::sycl::access::mode::read_write>(cgh);

      // 2B. 运行标量内核处理剩余通道
      if (remainder > 0) {
          int total_rem_items = spatial_pixels * remainder;
          int blocks = (total_rem_items + threads - 1) / threads;
          int channel_offset = vec_groups * 4;
          
          cgh.parallel_for(
              ::sycl::nd_range<1>(blocks * threads, threads),
              [=](::sycl::nd_item<1> item) {
                  col2im_kernel_scalar_remainder<float>(
                      item, total_rem_items, remainder, channel_offset,
                      acc_col.get_multi_ptr<::sycl::access::decorated::no>().get(),
                      in_h, in_w, c_in,
                      k_h, k_w,
                      h_pad, w_pad,
                      h_stride, w_stride,
                      h_dilation, w_dilation,
                      out_h, out_w,
                      acc_grad_in.get_multi_ptr<::sycl::access::decorated::no>().get(),
                      alpha_val, beta_val
                  );
              });
      }
  });
  
  queue->wait();
}

}  // namespace cnn_base
}  // namespace cnn
}  // namespace xhcl

#endif  // __SYCL_CONV_BACKWARD_DATA_FP32_OPT_IMPL_CPP__
