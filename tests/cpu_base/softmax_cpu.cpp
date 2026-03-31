#include "cpu_common.hpp"

namespace cpu_base {
template void softmax(xhcl::op_t runway, std::vector<float> &input,
                      std::vector<float> &output, xhcl::format_tag format,
                      xhcl::dims adims, xhcl::SoftmaxMode_t mode);
template void softmax(xhcl::op_t runway, std::vector<half> &input,
                      std::vector<half> &output, xhcl::format_tag format,
                      xhcl::dims adims, xhcl::SoftmaxMode_t mode);

template <typename T>
void softmax(xhcl::op_t runway, std::vector<T> &input, std::vector<T> &output,
             xhcl::format_tag format, xhcl::dims adims,
             xhcl::SoftmaxMode_t mode) {
  int N = 1;
  int C = 0;
  int H = 0;
  int W = 0;
  if (format == xhcl::format_tag::CHW) {
    C = adims[0];
    H = adims[1];
    W = adims[2];
  } else if (format == xhcl::format_tag::NHWC) {
    N = adims[0];
    H = adims[1];
    W = adims[2];
    C = adims[3];
  } else {
    N = adims[0];
    C = adims[1];
    H = adims[2];
    W = adims[3];
  }
  int dims[3] = {0};
  bool is_col =
      (mode == xhcl::SoftmaxMode_t::channel &&
       (format == xhcl::format_tag::NCHW || format == xhcl::format_tag::CHW));
  if (is_col) {  // NCHW CHANNEL
    dims[0] = N;
    dims[1] = C;
    dims[2] = H * W;
  } else {
    if (mode == xhcl::SoftmaxMode_t::channel) {  // NHWC CHANNEL
      dims[0] = 1;
      dims[1] = N * H * W;
      dims[2] = C;
    } else {  // INSTANCE
      dims[0] = 1;
      dims[1] = N;
      dims[2] = W * C * H;
    }
  }

  if (runway == xhcl::op_t::softmax_fast) {
    if (is_col) {
      int row = dims[1];
      int col = dims[2];
      float host_sum = 0.0f;
      for (int n = 0; n < dims[0]; n++) {
        for (int c = 0; c < col; c++) {
          host_sum = 0.0f;
          for (int r = 0; r < row; r++) {
            host_sum = host_sum + std::exp(static_cast<float>(
                                      input[n * row * col + r * col + c]));
          }
          for (int r = 0; r < row; r++) {
            output[n * row * col + r * col + c] =
                static_cast<T>(std::exp(static_cast<float>(
                                   input[n * row * col + r * col + c])) /
                               host_sum);
          }
        }
      }
    } else {
      int row = dims[1];
      int col = dims[2];
      float host_sum = 0.0f;
      for (int r = 0; r < row; r++) {
        host_sum = 0.0f;
        for (int c = 0; c < col; c++) {
          host_sum =
              host_sum + std::exp(static_cast<float>(input[r * col + c]));
        }
        for (int c = 0; c < col; c++) {
          output[r * col + c] = static_cast<T>(
              std::exp(static_cast<float>(input[r * col + c])) / host_sum);
        }
      }
    }
  } else if (runway == xhcl::op_t::softmax_accurate) {
    if (is_col) {
      int row = dims[1];
      int col = dims[2];
      float host_sum = 0.0f;
      float host_max = 0.0f;
      for (int n = 0; n < dims[0]; n++) {
        for (int c = 0; c < col; c++) {
          host_max = static_cast<float>(input[n * row * col + c]);
          for (int r = 0; r < row; r++) {
            if (static_cast<float>(input[n * row * col + r * col + c]) >
                host_max) {
              host_max = static_cast<float>(input[n * row * col + r * col + c]);
            }
          }
          host_sum = 0.0f;
          for (int r = 0; r < row; r++) {
            host_sum += std::exp(
                static_cast<float>(input[n * row * col + r * col + c]) -
                host_max);
          }
          for (int r = 0; r < row; r++) {
            output[n * row * col + r * col + c] = static_cast<T>(
                std::exp(
                    static_cast<float>(input[n * row * col + r * col + c]) -
                    host_max) /
                host_sum);
          }
        }
      }
    } else {
      int row = dims[1];
      int col = dims[2];
      float host_sum = 0.0f;
      float host_max = 0.0f;
      for (int r = 0; r < row; r++) {
        host_max = static_cast<float>(input[r * col]);
        for (int c = 0; c < col; c++) {
          if (static_cast<float>(input[r * col + c]) > host_max) {
            host_max = static_cast<float>(input[r * col + c]);
          }
        }
        host_sum = 0.0f;
        for (int c = 0; c < col; c++) {
          host_sum +=
              std::exp(static_cast<float>(input[r * col + c]) - host_max);
        }
        for (int c = 0; c < col; c++) {
          output[r * col + c] = static_cast<T>(
              std::exp(static_cast<float>(input[r * col + c]) - host_max) /
              host_sum);
        }
      }
    }
  } else if (runway == xhcl::op_t::softmax_log) {
    if (is_col) {
      int row = dims[1];
      int col = dims[2];
      float host_sum = 0.0f;
      float host_max = 0.0f;
      for (int n = 0; n < dims[0]; n++) {
        for (int c = 0; c < col; c++) {
          host_max = static_cast<float>(input[n * row * col + c]);
          for (int r = 0; r < row; r++) {
            if (static_cast<float>(input[n * row * col + r * col + c]) > host_max) {
              host_max = static_cast<float>(input[n * row * col + r * col + c]);
            }
          }
          host_sum = 0.0f;
          for (int r = 0; r < row; r++) {
            host_sum += std::exp(
                static_cast<float>(input[n * row * col + r * col + c]) -
                host_max);
          }
          for (int r = 0; r < row; r++) {
            output[n * row * col + r * col + c] = static_cast<T>(
                static_cast<float>(input[n * row * col + r * col + c]) -
                host_max - std::log(host_sum));
          }
        }
      }
    } else {
      int row = dims[1];
      int col = dims[2];
      float host_sum = 0.0f;
      float host_max = 0.0f;
      for (int r = 0; r < row; r++) {
        host_max = static_cast<float>(input[r * col]);
        for (int c = 0; c < col; c++) {
          if (static_cast<float>(input[r * col + c]) > host_max) {
            host_max = static_cast<float>(input[r * col + c]);
          }
        }
        host_sum = 0.0f;
        for (int c = 0; c < col; c++) {
          host_sum +=
              std::exp(static_cast<float>(input[r * col + c]) - host_max);
        }
        fflush(stdin);
        for (int c = 0; c < col; c++) {
          output[r * col + c] =
              static_cast<T>(static_cast<float>(input[r * col + c]) - host_max -
                             std::log(host_sum));
        }
      }
    }
  }
}

}  // namespace cpu_base
