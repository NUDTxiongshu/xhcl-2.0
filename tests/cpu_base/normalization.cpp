#include "cpu_common.hpp"

namespace cpu_base {
// Batch Normalization function
void batch_normal(std::vector<float> &input, std::vector<float> &output,
                  std::vector<float> &gamma, std::vector<float> &beta,
                  std::vector<float> &mean, std::vector<float> &var,
                  xhcl::format_tag format, xhcl::dims adims) {
  const float EPSILON = 1e-5;
  const size_t N = adims[0];
  const size_t C = adims[1];
  const size_t H = adims[2];
  const size_t W = adims[3];
  const size_t size = input.size();

  // Initialize mean and var vectors

  if (format == xhcl::format_tag::NCHW) {
    // Compute mean and variance per channel
    for (size_t c = 0; c < C; ++c) {
      for (size_t n = 0; n < N; ++n) {
        for (size_t h = 0; h < H; ++h) {
          for (size_t w = 0; w < W; ++w) {
            size_t idx = n * C * H * W + c * H * W + h * W + w;
            mean[c] += input[idx];
          }
        }
      }
      mean[c] /= N * H * W;
    }
    for (size_t c = 0; c < C; ++c) {
      for (size_t n = 0; n < N; ++n) {
        for (size_t h = 0; h < H; ++h) {
          for (size_t w = 0; w < W; ++w) {
            size_t idx = n * C * H * W + c * H * W + h * W + w;
            var[c] += input[idx] * input[idx];
          }
        }
      }
      var[c] /= static_cast<float>(N * H * W);
      var[c] -= mean[c] * mean[c];
    }
    // Apply batch normalization
    for (size_t i = 0; i < size; ++i) {
      size_t c = (i / (H * W)) % C;
      float inv_sqrt_var = 1.0f / std::sqrt(var[c] + EPSILON);
      input[i] = (input[i] - mean[c]) * inv_sqrt_var;
      output[i] = gamma[c] * input[i] + beta[c];
    }

  } else if (format == xhcl::format_tag::NHWC) {
    // Compute mean and variance per channel
    for (size_t c = 0; c < C; ++c) {
      for (size_t n = 0; n < N; ++n) {
        for (size_t h = 0; h < H; ++h) {
          for (size_t w = 0; w < W; ++w) {
            size_t idx = n * H * W * C + h * W * C + w * C + c;
            mean[c] += input[idx];
          }
        }
      }
      mean[c] /= N * H * W;
    }
    for (size_t c = 0; c < C; ++c) {
      for (size_t n = 0; n < N; ++n) {
        for (size_t h = 0; h < H; ++h) {
          for (size_t w = 0; w < W; ++w) {
            size_t idx = n * H * W * C + h * W * C + w * C + c;
            var[c] += input[idx] * input[idx];
          }
        }
      }
      var[c] /= static_cast<float>(N * H * W);
      var[c] -= mean[c] * mean[c];
    }

    // Apply batch normalization
    for (size_t i = 0; i < size; ++i) {
      size_t c = i % C;
      float inv_sqrt_var = 1.0f / std::sqrt(var[c] + EPSILON);
      input[i] = (input[i] - mean[c]) * inv_sqrt_var;
      output[i] = gamma[c] * input[i] + beta[c];
    }
  }
}

void batch_normal_fp16(std::vector<half> &input, std::vector<half> &output,
                       std::vector<float> &gamma, std::vector<float> &beta,
                       std::vector<float> &mean, std::vector<float> &var,
                       xhcl::format_tag format, xhcl::dims adims) {
  const float EPSILON = 1e-5;
  const size_t N = adims[0];
  const size_t C = adims[1];
  const size_t H = adims[2];
  const size_t W = adims[3];
  const size_t size = input.size();

  float sum_size = static_cast<float>(N * H * W);
  // Initialize mean and var vectors

  if (format == xhcl::format_tag::NCHW) {
    // Compute mean and variance per channel
    for (size_t c = 0; c < C; ++c) {
      float sum = 0.0f;
      for (size_t n = 0; n < N; ++n) {
        for (size_t h = 0; h < H; ++h) {
          for (size_t w = 0; w < W; ++w) {
            size_t idx = n * C * H * W + c * H * W + h * W + w;
            float input_data = static_cast<float>(input[idx]);
            sum = sum + input_data;
          }
        }
      }
      mean[c] = (sum / sum_size);
    }
    for (size_t c = 0; c < C; ++c) {
      float sum = 0.0f;
      for (size_t n = 0; n < N; ++n) {
        for (size_t h = 0; h < H; ++h) {
          for (size_t w = 0; w < W; ++w) {
            size_t idx = n * C * H * W + c * H * W + h * W + w;
            float input_data = static_cast<float>(input[idx]);
            sum = sum + input_data * input_data;
          }
        }
      }
      sum = sum / sum_size;
      float mean_data = static_cast<float>(mean[c]);
      var[c] = (sum - mean_data * mean_data);
    }
    // Apply batch normalization
    for (size_t i = 0; i < size; ++i) {
      size_t c = (i / (H * W)) % C;
      float input_data = static_cast<float>(input[i]);
      float mean_data = static_cast<float>(mean[c]);
      float var_data = static_cast<float>(var[c]);
      float inv_sqrt_var = 1.0f / std::sqrt(var_data + EPSILON);
      float tmp = (input_data - mean_data) * inv_sqrt_var;
      float tmp_out =
          static_cast<float>(gamma[c]) * tmp + static_cast<float>(beta[c]);
      if (i < 10) {
        printf("input_data = %f\n", input_data);
        printf("mean_data = %f\n", mean_data);
        printf("var_data = %f\n", var_data);
        printf("inv_sqrt_var = %f\n", inv_sqrt_var);
        printf("tmp_out = %f\n", tmp_out);
      }
      output[i] = static_cast<half>(tmp_out);
      // output[i] = static_cast<half>()
    }

  } else if (format == xhcl::format_tag::NHWC) {
    // Compute mean and variance per channel
    for (size_t c = 0; c < C; ++c) {
      float sum = 0.0f;
      for (size_t n = 0; n < N; ++n) {
        for (size_t h = 0; h < H; ++h) {
          for (size_t w = 0; w < W; ++w) {
            size_t idx = n * H * W * C + h * W * C + w * C + c;
            float input_data = static_cast<float>(input[idx]);
            sum = sum + input_data;
          }
        }
      }
      mean[c] = static_cast<half>(sum / (N * H * W));
    }
    for (size_t c = 0; c < C; ++c) {
      float sum = 0.0f;
      for (size_t n = 0; n < N; ++n) {
        for (size_t h = 0; h < H; ++h) {
          for (size_t w = 0; w < W; ++w) {
            size_t idx = n * H * W * C + h * W * C + w * C + c;
            float input_data = static_cast<float>(input[idx]);
            sum = sum + input_data * input_data;
          }
        }
      }
      sum = sum / (N * H * W);
      float mean_data = static_cast<float>(mean[c]);
      var[c] = static_cast<half>(sum - mean_data * mean_data);
    }

    // Apply batch normalization
    for (size_t i = 0; i < size; ++i) {
      size_t c = i % C;
      float input_data = static_cast<float>(input[i]);
      float mean_data = static_cast<float>(mean[c]);
      float var_data = static_cast<float>(var[c]);
      float inv_sqrt_var = 1.0f / std::sqrt(var_data + EPSILON);
      float tmp = (input_data - mean_data) * inv_sqrt_var;
      output[i] = static_cast<half>(static_cast<float>(gamma[c]) * tmp +
                                    static_cast<float>(beta[c]));
    }
  }
}

void layer_normal(std::vector<float> &input, std::vector<float> &output,
                  std::vector<float> &gamma, std::vector<float> &beta,
                  std::vector<float> &mean, std::vector<float> &var,
                  xhcl::format_tag format, xhcl::dims adims) {
  const float EPSILON = 1e-5;
  const size_t N = adims[0];
  const size_t C = adims[1];
  const size_t H = adims[2];
  const size_t W = adims[3];
  const size_t size = input.size();
  // std::vector<float> mean(N, 0.0f);
  // std::vector<float> var(N, 0.0f);

  // Initialize mean and var vectors
  const size_t amount = C * H * W;

  // if (format == xhcl::format_tag::NCHW) {
  // Compute mean and variance per channel
  for (size_t n = 0; n < N; ++n) {
    for (size_t c = 0; c < C; ++c) {
      for (size_t h = 0; h < H; ++h) {
        for (size_t w = 0; w < W; ++w) {
          size_t idx = n * C * H * W + c * H * W + h * W + w;
          mean[n] += input[idx];
        }
      }
    }
    mean[n] /= amount;
  }
  // std::cout << mean[0] << std::endl;
  for (size_t n = 0; n < N; ++n) {
    for (size_t c = 0; c < C; ++c) {
      for (size_t h = 0; h < H; ++h) {
        for (size_t w = 0; w < W; ++w) {
          size_t idx = n * C * H * W + c * H * W + h * W + w;
          var[n] += input[idx] * input[idx];
        }
      }
    }
    var[n] /= amount;
    var[n] -= mean[n] * mean[n];
  }
  // std::cout << var[0] << std::endl;
  // Apply batch normalization
  for (size_t i = 0; i < size; ++i) {
    size_t n = i / amount;
    float inv_sqrt_var = 1.0f / std::sqrt(var[n] + EPSILON);
    float normal_tmp = (input[i] - mean[n]) * inv_sqrt_var;
    output[i] = gamma[n] * normal_tmp + beta[n];
  }
}

void layer_normal_fp16(std::vector<half> &input, std::vector<half> &output,
                       std::vector<float> &gamma, std::vector<float> &beta,
                       // std::vector<float> &mean, std::vector<float> &var,
                       xhcl::format_tag format, xhcl::dims adims) {
  const float EPSILON = 1e-5;
  const size_t N = adims[0];
  const size_t C = adims[1];
  const size_t H = adims[2];
  const size_t W = adims[3];
  const size_t size = input.size();
  std::vector<float> mean(N, 0.0f);
  std::vector<float> var(N, 0.0f);

  // Initialize mean and var vectors
  const size_t amount = C * H * W;
  // std::cout << "111111mean[0]=" << mean[0] << std::endl;
  if (format == xhcl::format_tag::NCHW) {
    // Compute mean and variance per channel
    for (size_t n = 0; n < N; ++n) {
      for (size_t c = 0; c < C; ++c) {
        for (size_t h = 0; h < H; ++h) {
          for (size_t w = 0; w < W; ++w) {
            size_t idx = n * C * H * W + c * H * W + h * W + w;
            float input_t = static_cast<float>(input[idx]);
            mean[n] += input_t;
          }
        }
      }
      mean[n] /= amount;
    }
    float input_tmp = static_cast<float>(input[0]);
    std::cout << "mean[0]=" << mean[0] << "input[0] = " << input_tmp
              << std::endl;
    for (size_t n = 0; n < N; ++n) {
      for (size_t c = 0; c < C; ++c) {
        for (size_t h = 0; h < H; ++h) {
          for (size_t w = 0; w < W; ++w) {
            size_t idx = n * C * H * W + c * H * W + h * W + w;
            var[n] +=
                static_cast<float>(input[idx]) * static_cast<float>(input[idx]);
          }
        }
      }
      var[n] /= amount;
      var[n] -= mean[n] * mean[n];
      var[n] = std::abs(var[n]);
    }
    std::cout << var[0] << std::endl;
    // Apply batch normalization
    for (size_t i = 0; i < size; ++i) {
      size_t n = i / amount;
      float inv_sqrt_var = 1.0f / std::sqrt(var[n] + EPSILON);
      float normal_tmp =
          (static_cast<float>(input[i]) - mean[n]) * inv_sqrt_var;
      output[i] = static_cast<half>(gamma[n] * normal_tmp + beta[n]);
    }

  } else if (format == xhcl::format_tag::NHWC) {
    // Compute mean and variance per channel
    for (size_t n = 0; n < N; ++n) {
      for (size_t c = 0; c < C; ++c) {
        for (size_t h = 0; h < H; ++h) {
          for (size_t w = 0; w < W; ++w) {
            size_t idx = n * H * W * C + h * W * C + w * C + c;
            mean[n] += static_cast<float>(input[idx]);
          }
        }
      }
      mean[n] /= amount;
    }
    float input_tmp = static_cast<float>(input[0]);
    std::cout <<"mean[0]=" << mean[0] << "input[0] = " << input_tmp
              << std::endl;
    for (size_t n = 0; n < N; ++n) {
      for (size_t c = 0; c < C; ++c) {
        for (size_t h = 0; h < H; ++h) {
          for (size_t w = 0; w < W; ++w) {
            size_t idx = n * H * W * C + h * W * C + w * C + c;
            var[n] +=
                static_cast<float>(input[idx]) * static_cast<float>(input[idx]);
          }
        }
      }
      var[n] /= amount;
      var[n] -= mean[n] * mean[n];
      var[n] = std::abs(var[n]);
    }

    // Apply batch normalization
    for (size_t i = 0; i < size; ++i) {
      size_t n = i / (C * H * W);
      float inv_sqrt_var = 1.0f / std::sqrt(var[n] + EPSILON);
      float normal_tmp =
          (static_cast<float>(input[i]) - mean[n]) * inv_sqrt_var;
      output[i] = static_cast<half>(gamma[n] * normal_tmp + beta[n]);
    }
  }
}

void rms_normal(std::vector<float> &input, std::vector<float> &output,
                  std::vector<float> &gamma, std::vector<float> &var,
                  xhcl::format_tag format, xhcl::dims adims, float epsilon) {
  const size_t N = adims[0];
  const size_t C = adims[1];
  const size_t H = adims[2];
  const size_t W = adims[3];
  const size_t size = input.size();

  // Initialize mean and var vectors
  const size_t amount = C * H * W;

  for (size_t n = 0; n < N; ++n) {
    var[n] = 0;
    for (size_t c = 0; c < C; ++c) {
      for (size_t h = 0; h < H; ++h) {
        for (size_t w = 0; w < W; ++w) {
          size_t idx = n * C * H * W + c * H * W + h * W + w;
          var[n] += input[idx] * input[idx];
        }
      }
    }
    var[n] /= amount;
  }
  // std::cout << var[0] << std::endl;
  // Apply batch normalization
  for (size_t i = 0; i < size; ++i) {
    size_t n = i / amount;
    float inv_sqrt_var = 1.0f / std::sqrt(var[n] + epsilon);
    output[i] = gamma[i % amount] * input[i] * inv_sqrt_var;
  }
}

void rms_normal_fp16(std::vector<half> &input, std::vector<half> &output,
                  std::vector<float> &gamma, std::vector<float> &var,
                  xhcl::format_tag format, xhcl::dims adims, float epsilon) {
  const size_t N = adims[0];
  const size_t C = adims[1];
  const size_t H = adims[2];
  const size_t W = adims[3];
  const size_t size = input.size();

  // Initialize mean and var vectors
  const size_t amount = C * H * W;

  for (size_t n = 0; n < N; ++n) {
    for (size_t c = 0; c < C; ++c) {
      for (size_t h = 0; h < H; ++h) {
        for (size_t w = 0; w < W; ++w) {
          size_t idx = n * C * H * W + c * H * W + h * W + w;
          float in = static_cast<float>(input[idx]);
          var[n] += in * in;
        }
      }
    }
    var[n] /= amount;
  }
  // std::cout << var[0] << std::endl;
  // Apply batch normalization
  for (size_t i = 0; i < size; ++i) {
    size_t n = i / amount;
    float inv_sqrt_var = 1.0f / std::sqrt(var[n] + epsilon);
    output[i] = gamma[i % amount] * static_cast<float>(input[i]) * inv_sqrt_var;
  }
}

void batch_normal_inference(std::vector<float> &input,
                            std::vector<float> &output,
                            std::vector<float> &gamma, std::vector<float> &beta,
                            std::vector<float> &mean, std::vector<float> &var,
                            xhcl::format_tag format, xhcl::dims adims) {
  const float EPSILON = 1e-5;
  const size_t N = adims[0];
  const size_t C = adims[1];
  const size_t H = adims[2];
  const size_t W = adims[3];
  const size_t size = input.size();
  // Initialize mean and var vectors

  if (format == xhcl::format_tag::NCHW) {
    // Apply batch normalization
    for (size_t i = 0; i < size; ++i) {
      size_t c = (i / (H * W)) % C;
      float inv_sqrt_var = 1.0f / std::sqrt(var[c] + EPSILON);
      input[i] = (input[i] - mean[c]) * inv_sqrt_var;
      output[i] = gamma[c] * input[i] + beta[c];
    }

  } else if (format == xhcl::format_tag::NHWC) {
    // Apply batch normalization
    for (size_t i = 0; i < size; ++i) {
      size_t c = i % C;
      float inv_sqrt_var = 1.0f / std::sqrt(var[c] + EPSILON);
      input[i] = (input[i] - mean[c]) * inv_sqrt_var;
      output[i] = gamma[c] * input[i] + beta[c];
    }
  }
}

void batch_normal_fp16_inference(std::vector<half> &input,
                                 std::vector<half> &output,
                                 std::vector<float> &gamma,
                                 std::vector<float> &beta,
                                 std::vector<float> &mean,
                                 std::vector<float> &var,
                                 xhcl::format_tag format, xhcl::dims adims) {
  const float EPSILON = 1e-5;
  const size_t N = adims[0];
  const size_t C = adims[1];
  const size_t H = adims[2];
  const size_t W = adims[3];
  const size_t size = input.size();

  float sum_size = static_cast<float>(N * H * W);
  // Initialize mean and var vectors

  if (format == xhcl::format_tag::NCHW) {
    // Apply batch normalization
    for (size_t i = 0; i < size; ++i) {
      size_t c = (i / (H * W)) % C;
      float input_data = static_cast<float>(input[i]);
      float mean_data = static_cast<float>(mean[c]);
      float var_data = static_cast<float>(var[c]);
      float inv_sqrt_var = 1.0f / std::sqrt(var_data + EPSILON);
      float tmp = (input_data - mean_data) * inv_sqrt_var;
      float tmp_out =
          static_cast<float>(gamma[c]) * tmp + static_cast<float>(beta[c]);
      // if (i < 10) {
      //   printf("input_data = %f\n", input_data);
      //   printf("mean_data = %f\n", mean_data);
      //   printf("var_data = %f\n", var_data);
      //   printf("inv_sqrt_var = %f\n", inv_sqrt_var);
      //   printf("tmp_out = %f\n", tmp_out);
      // }
      output[i] = static_cast<half>(tmp_out);
      // output[i] = static_cast<half>()
    }

  } else if (format == xhcl::format_tag::NHWC) {
    // Apply batch normalization
    for (size_t i = 0; i < size; ++i) {
      size_t c = i % C;
      float input_data = static_cast<float>(input[i]);
      float mean_data = static_cast<float>(mean[c]);
      float var_data = static_cast<float>(var[c]);
      float inv_sqrt_var = 1.0f / std::sqrt(var_data + EPSILON);
      float tmp = (input_data - mean_data) * inv_sqrt_var;
      output[i] = static_cast<half>(static_cast<float>(gamma[c]) * tmp +
                                    static_cast<float>(beta[c]));
    }
  }
}

void batch_normal_bf16_inference(std::vector<xhcl::bfloat16> &input,
                                 std::vector<xhcl::bfloat16> &output,
                                 std::vector<float> &gamma,
                                 std::vector<float> &beta,
                                 std::vector<float> &mean,
                                 std::vector<float> &var,
                                 xhcl::format_tag format, xhcl::dims adims) {
  const float EPSILON = 1e-5;
  const size_t N = adims[0];
  const size_t C = adims[1];
  const size_t H = adims[2];
  const size_t W = adims[3];
  const size_t size = input.size();

  float sum_size = static_cast<float>(N * H * W);
  // Initialize mean and var vectors

  if (format == xhcl::format_tag::NCHW) {
    // Apply batch normalization
    for (size_t i = 0; i < size; ++i) {
      size_t c = (i / (H * W)) % C;
      float input_data = static_cast<float>(input[i]);
      float mean_data = static_cast<float>(mean[c]);
      float var_data = static_cast<float>(var[c]);
      float inv_sqrt_var = 1.0f / std::sqrt(var_data + EPSILON);
      float tmp = (input_data - mean_data) * inv_sqrt_var;
      float tmp_out =
          static_cast<float>(gamma[c]) * tmp + static_cast<float>(beta[c]);
      // if (i < 10) {
      //   printf("input_data = %f\n", input_data);
      //   printf("mean_data = %f\n", mean_data);
      //   printf("var_data = %f\n", var_data);
      //   printf("inv_sqrt_var = %f\n", inv_sqrt_var);
      //   printf("tmp_out = %f\n", tmp_out);
      // }
      output[i] = static_cast<half>(tmp_out);
      // output[i] = static_cast<half>()
    }

  } else if (format == xhcl::format_tag::NHWC) {
    // Apply batch normalization
    for (size_t i = 0; i < size; ++i) {
      size_t c = i % C;
      float input_data = static_cast<float>(input[i]);
      float mean_data = static_cast<float>(mean[c]);
      float var_data = static_cast<float>(var[c]);
      float inv_sqrt_var = 1.0f / std::sqrt(var_data + EPSILON);
      float tmp = (input_data - mean_data) * inv_sqrt_var;
      output[i] = static_cast<half>(static_cast<float>(gamma[c]) * tmp +
                                    static_cast<float>(beta[c]));
    }
  }
}

}  // namespace cpu_base
