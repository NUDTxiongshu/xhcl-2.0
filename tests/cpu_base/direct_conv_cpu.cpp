#include "cpu_common.hpp"

namespace cpu_base {

template void direct_conv(std::vector<float>& in, std::vector<float>& kernel,
                          std::vector<float>& out,
                          xhcl::cnn::conv_params& params);
template void direct_conv(std::vector<half>& in, std::vector<half>& kernel,
                          std::vector<half>& out,
                          xhcl::cnn::conv_params& params);
template void direct_conv(std::vector<int8_t>& in, std::vector<int8_t>& kernel,
                          std::vector<int8_t>& out,
                          xhcl::cnn::conv_params& params);

template <typename T>
void direct_conv(std::vector<T>& in, std::vector<T>& kernel,
                 std::vector<T>& out, xhcl::cnn::conv_params& params) {
  int batch_size = params.n;
  int inC = params.c_in;
  int inH = params.in_h;
  int inW = params.in_w;
  int outC = params.c_out;
  int outH = params.out_h;
  int outW = params.out_w;
  int kernelH = params.k_h;
  int kernelW = params.k_w;
  int h_pad = params.h_pad;
  int w_pad = params.w_pad;
  int h_stride = params.h_stride;
  int w_stride = params.w_stride;
  int k_c = params.k_c;

  float val;
  int out_pos, in_pos, kernel_pos;
  for (int oc = 0; oc < outC; oc++) {
    for (int i = 0; i < outH; i++) {
      for (int j = 0; j < outW; j++) {
        val = 0.0f;
        out_pos = oc * outH * outW + OFFSET(i, j, outW);
        if (k_c == 1) {
          for (int ii = 0; ii < kernelH; ii++) {
            for (int jj = 0; jj < kernelW; jj++) {
              int in_h = i * h_stride + ii - h_pad;
              int in_w = j * w_stride + jj - w_pad;
              in_pos = oc * inH * inW + in_h * inW + in_w;
              kernel_pos =
                  oc * k_c * kernelH * kernelW + OFFSET(ii, jj, kernelW);
              if (in_h >= 0 && in_h < inH && in_w >= 0 && in_w < inW) {
                val += static_cast<float>(in[in_pos] * kernel[kernel_pos]);
              }
            }
          }
        } else {
          for (int ic = 0; ic < inC; ic++) {
            for (int ii = 0; ii < kernelH; ii++) {
              for (int jj = 0; jj < kernelW; jj++) {
                int in_h = i * h_stride + ii - h_pad;
                int in_w = j * w_stride + jj - w_pad;
                in_pos = ic * inH * inW + in_h * inW + in_w;
                kernel_pos = oc * k_c * kernelH * kernelW +
                             ic * kernelH * kernelW + OFFSET(ii, jj, kernelW);
                if (in_h >= 0 && in_h < inH && in_w >= 0 && in_w < inW) {
                  val += static_cast<float>(in[in_pos]) * static_cast<float>(kernel[kernel_pos]);
                }
              }
            }
          }
        }
        out[out_pos] = val;
      }
    }
  }
}

}  // namespace cpu_base
