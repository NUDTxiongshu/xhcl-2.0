#include "doctest.h"
#include "ops_test.hpp"

#define TEST_TIME 1

#define FP32_DEMO
#define FP16_DEMO

extern std::vector<int64_t> testSize_N;
extern std::vector<int64_t> testSize_C;
extern std::vector<int64_t> testSize_HW;

void nchw_to_cnhw_cpu(float *input, float *output, int N, int C, int H, int W) {
  for (int n = 0; n < N; ++n) {
    for (int c = 0; c < C; ++c) {
      for (int h = 0; h < H; ++h) {
        for (int w = 0; w < W; ++w) {
          int input_index = n * C * H * W + c * H * W + h * W + w;
          int output_index = c * N * H * W + n * H * W + h * W + w;
          output[output_index] = input[input_index];
        }
      }
    }
  }
}

void nchw_to_cnhw_cpu(half *input, half *output, int N, int C, int H, int W) {
  for (int n = 0; n < N; ++n) {
    for (int c = 0; c < C; ++c) {
      for (int h = 0; h < H; ++h) {
        for (int w = 0; w < W; ++w) {
          int input_index = n * C * H * W + c * H * W + h * W + w;
          int output_index = c * N * H * W + n * H * W + h * W + w;
          output[output_index] = input[input_index];
        }
      }
    }
  }
}

void cnhw_to_nchw_cpu(float *input, float *output, int N, int C, int H, int W) {
  for (int c = 0; c < C; ++c) {
    for (int n = 0; n < N; ++n) {
      for (int h = 0; h < H; ++h) {
        for (int w = 0; w < W; ++w) {
          int input_index = c * N * H * W + n * H * W + h * W + w;
          int output_index = n * C * H * W + c * H * W + h * W + w;
          output[output_index] = input[input_index];
        }
      }
    }
  }
}

void cnhw_to_nchw_cpu(half *input, half *output, int N, int C, int H, int W) {
  for (int c = 0; c < C; ++c) {
    for (int n = 0; n < N; ++n) {
      for (int h = 0; h < H; ++h) {
        for (int w = 0; w < W; ++w) {
          int input_index = c * N * H * W + n * H * W + h * W + w;
          int output_index = n * C * H * W + c * H * W + h * W + w;
          output[output_index] = input[input_index];
        }
      }
    }
  }
}

template <typename T>
void nchw_to_cnhw_cpu(T *input, T *output, int N, int C, int H, int W) {
  for (int n = 0; n < N; ++n) {
    for (int c = 0; c < C; ++c) {
      for (int h = 0; h < H; ++h) {
        for (int w = 0; w < W; ++w) {
          int input_index = n * C * H * W + c * H * W + h * W + w;
          int output_index = c * N * H * W + n * H * W + h * W + w;
          output[output_index] = input[input_index];
        }
      }
    }
  }
}
template <typename T>
void cnhw_to_nchw_cpu(T *input, T *output, int N, int C, int H, int W) {
  for (int c = 0; c < C; ++c) {
    for (int n = 0; n < N; ++n) {
      for (int h = 0; h < H; ++h) {
        for (int w = 0; w < W; ++w) {
          int input_index = c * N * H * W + n * H * W + h * W + w;
          int output_index = n * C * H * W + c * H * W + h * W + w;
          output[output_index] = input[input_index];
        }
      }
    }
  }
}

template <typename T>
void layer_normal_test(std::vector<T> &input, std::vector<T> &output,
                      std::vector<float> &gamma, std::vector<float> &beta, xhcl::dims i_shape) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input.size(); i++) {
    std::cout << "before batch_normal, input[" << i
              << "] = " << input[i] << std::endl;
  }
  std::cout << "--------------------------------------------" << std::endl;
#endif
  // std::cout << "--gamma=" << gamma.vec_data[1] << std::endl;
  int N = i_shape[0];

  auto i_tensor = xhcl::tensor(
      handle, input.data(), {N, i_shape[1], i_shape[2], i_shape[3]},
      sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32,
      xhcl::format_tag::NHWC);
  auto o_tensor = xhcl::tensor(
      handle, output.data(), {N, i_shape[1], i_shape[2], i_shape[3]},
      sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32,
      xhcl::format_tag::NHWC);
  auto g_tensor =
      xhcl::tensor(handle, gamma.data(), {N, 1, 1, 1},
                      xhcl::type::FP32, xhcl::format_tag::NHWC);
  auto b_tensor =
      xhcl::tensor(handle, beta.data(), {N, 1, 1, 1},
                      xhcl::type::FP32, xhcl::format_tag::NHWC);

  xhcl::ops::normalization layer_normal(handle, xhcl::op_t::layer_norm,
                                           i_tensor, o_tensor, g_tensor,
                                           b_tensor);

  // now use cuda_impl
  layer_normal.run();

  handle.sync();

  // output_mem.dataTransfer(handle.getStream(), output.data(),
  //                         xhcl::trans_direct::D2H);

  xhcl::memcpy_d2h(o_tensor, output.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output.size(); i++) {
    std::cout << "after batch_normal, output[" << i
              << "] = " << output[i] << std::endl;
  }
#endif

  handle.destroy();
}

#ifdef FP32_DEMO
TEST_CASE("-----[Format : NCHW] LayerNormal_Trainning_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize, xhcl::type::FP32, 1, 100, 512);
    } while (testSize[0] > 16 || testSize[1] * testSize[2] * testSize[3] >= 2 * 512 * 512);
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NCHW;
    xhcl::dims adims{N, C, H, W};
    xhcl::dims batchg_adims{1, 1, 1, N};
    printf(
        "-----[Format : NCHW] LayerNormal float test size N:%d  C:%d "
        " "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    auto size = N * C * H * W;
    std::vector<float> vec_src(size, 1.0f);
    std::vector<float> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(N, 1.0f);
    std::vector<float> vec_beta(N, 0.0f);
    std::vector<float> cpu_mean(N, 0.0f);
    std::vector<float> cpu_var(N, 0.0f);
    std::vector<float> vec_src_cpu(size, 1.0f);
    cpu_base::random_vector(vec_src, 1);

    layer_normal_test(vec_src, vec_dst, vec_gamma, vec_beta, adims);

    std::vector<float> expected_result(size, 0.0f);

    cpu_base::layer_normal(vec_src, expected_result, vec_gamma,
        vec_beta, cpu_mean, cpu_var, format, adims);

    CHECK(ApproxEqual<float>(expected_result, vec_dst, 4E-3));
  }
}

TEST_CASE("-----[Format : NCHW] LayerNormal_Trainning_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize, xhcl::type::FP32, 1, 100, 512);
    } while (testSize[0] <= 16 || testSize[1] * testSize[2] * testSize[3] >= 2 * 512 * 512);
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NCHW;
    xhcl::dims adims{N, C, H, W};
    xhcl::dims batchg_adims{1, 1, 1, N};
    printf(
        "-----[Format : NCHW] LayerNormal float test size N:%d  C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    auto size = N * C * H * W;
    std::vector<float> vec_src(size, 1.0f);
    std::vector<float> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(N, 1.0f);
    std::vector<float> vec_beta(N, 0.0f);
    std::vector<float> cpu_mean(N, 0.0f);
    std::vector<float> cpu_var(N, 0.0f);
    std::vector<float> vec_src_cpu(size, 1.0f);
    cpu_base::random_vector(vec_src, 1);
    
    layer_normal_test(vec_src, vec_dst, vec_gamma, vec_beta, adims);
    std::vector<float> expected_result(size, 0.0f);
    std::vector<float> expected_result_trans(size, 0.0f);

    cpu_base::layer_normal(vec_src, expected_result_trans, vec_gamma,
        vec_beta, cpu_mean, cpu_var, format, adims);
    
    CHECK(ApproxEqual<float>(expected_result_trans, vec_dst, 4E-3));
  }
}

TEST_CASE("-----[Format : NHWC] LayerNormal_Trainning_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize, xhcl::type::FP32, 1, 100, 512);
    } while (testSize[0] > 16 || testSize[1] * testSize[2] * testSize[3] >= 2 * 512 * 512);

    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NHWC;
    xhcl::dims adims{N, H, W, C};
    xhcl::dims batchg_adims{1, 1, 1, N};
    printf(
        "-----[Format : NHWC] LayerNormal float test size N:%d  C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    auto size = N * C * H * W;
    std::vector<float> vec_src(size, 1.0f);
    std::vector<float> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(N, 1.0f);
    std::vector<float> vec_beta(N, 0.0f);
    std::vector<float> cpu_mean(N, 0.0f);
    std::vector<float> cpu_var(N, 0.0f);
    std::vector<float> vec_src_cpu(size, 1.0f);
    cpu_base::random_vector(vec_src, 1);

    layer_normal_test(vec_src, vec_dst, vec_gamma, vec_beta, adims);

    std::vector<float> expected_result(size, 0.0f);
    std::vector<float> expected_result_trans(size, 0.0f);

    cpu_base::layer_normal(vec_src, expected_result_trans, vec_gamma,
        vec_beta, cpu_mean, cpu_var, format, adims);
    
    CHECK(ApproxEqual<float>(expected_result_trans, vec_dst, 4E-3));
  }
}

TEST_CASE("-----[Format : NHWC] LayerNormal_Trainning_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize, xhcl::type::FP32, 1, 100, 512);
    } while (testSize[0] <= 16 || testSize[1] * testSize[2] * testSize[3] >= 2 * 512 * 512);

    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NHWC;
    xhcl::dims adims{N, H, W, C};
    xhcl::dims batchg_adims{1, 1, 1, N};
    printf(
        "-----[Format : NHWC] LayerNormal float test size N:%d  C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    auto size = N * C * H * W;
    std::vector<float> vec_src(size, 1.0f);
    std::vector<float> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(N, 1.0f);
    std::vector<float> vec_beta(N, 0.0f);
    std::vector<float> cpu_mean(N, 0.0f);
    std::vector<float> cpu_var(N, 0.0f);
    std::vector<float> vec_src_cpu(size, 1.0f);
    cpu_base::random_vector(vec_src, 1);

    layer_normal_test(vec_src, vec_dst, vec_gamma, vec_beta, adims);

    std::vector<float> expected_result(size, 0.0f);
    std::vector<float> expected_result_trans(size, 0.0f);
    
    cpu_base::layer_normal(vec_src, expected_result_trans, vec_gamma,
        vec_beta, cpu_mean, cpu_var, format, adims);
   
    CHECK(ApproxEqual<float>(expected_result_trans, vec_dst, 4E-3));
  }
}

#endif

#ifdef FP16_DEMO
TEST_CASE("-----[Format : NCHW] LayerNormal_Trainning_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize, xhcl::type::FP16, 1, 100, 512);
    } while (testSize[0] > 16 || testSize[1] * testSize[2] * testSize[3] >= 32 * 512 * 512);
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NCHW;
    xhcl::dims adims{N, C, H, W};
    xhcl::dims batchg_adims{1, 1, 1, N};
    printf(
        "-----[Format : NCHW] LayerNormal half test size N:%d  C:%d "
        " "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    auto size = N * C * H * W;
    std::vector<half> vec_src(size, 1.0f);
    std::vector<half> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(N, 1.0f);
    std::vector<float> vec_beta(N, 0.0f);
    std::vector<float> cpu_mean(N, 0.0f);
    std::vector<float> cpu_var(N, 0.0f);
    std::vector<half> vec_src_cpu(size, 1.0f);
    cpu_base::random_vector(vec_src, 1);

    layer_normal_test(vec_src, vec_dst, vec_gamma, vec_beta, adims);

    std::vector<half> expected_result(size, 0.0f);

    cpu_base::layer_normal_fp16(vec_src, expected_result, vec_gamma,
        vec_beta, format, adims);

    CHECK(ApproxEqual<half>(expected_result, vec_dst, 1E-2));
  }
}

TEST_CASE("-----[Format : NCHW] LayerNormal_Trainning_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize, xhcl::type::FP16, 1, 100, 512);
    } while (testSize[0] <= 16 || testSize[1] * testSize[2] * testSize[3] >= 32 * 512 * 512);
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NCHW;
    xhcl::dims adims{N, C, H, W};
    xhcl::dims batchg_adims{1, 1, 1, N};
    printf(
        "-----[Format : NCHW] LayerNormal half test size N:%d  C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    auto size = N * C * H * W;
    std::vector<half> vec_src(size, 1.0f);
    std::vector<half> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(N, 1.0f);
    std::vector<float> vec_beta(N, 0.0f);
    std::vector<float> cpu_mean(N, 0.0f);
    std::vector<float> cpu_var(N, 0.0f);
    std::vector<half> vec_src_cpu(size, 1.0f);
    cpu_base::random_vector(vec_src, 1);
    
    layer_normal_test(vec_src, vec_dst, vec_gamma, vec_beta, adims);
    std::vector<half> expected_result(size, 0.0f);

    cpu_base::layer_normal_fp16(vec_src, expected_result, vec_gamma,
        vec_beta, format, adims);
    
    CHECK(ApproxEqual<half>(expected_result, vec_dst, 1E-2));
  }
}

TEST_CASE("-----[Format : NHWC] LayerNormal_Trainning_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize, xhcl::type::FP16, 1, 100, 512);
    } while (testSize[0] > 16 || testSize[1] * testSize[2] * testSize[3] >= 32 * 512 * 512);

    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NHWC;
    xhcl::dims adims{N, H, W, C};
    xhcl::dims batchg_adims{1, 1, 1, N};
    printf(
        "-----[Format : NHWC] LayerNormal half test size N:%d  C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    auto size = N * C * H * W;
    std::vector<half> vec_src(size, 1.0f);
    std::vector<half> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(N, 1.0f);
    std::vector<float> vec_beta(N, 0.0f);
    std::vector<float> cpu_mean(N, 0.0f);
    std::vector<float> cpu_var(N, 0.0f);
    std::vector<half> vec_src_cpu(size, 1.0f);
    cpu_base::random_vector(vec_src, 1);

    layer_normal_test(vec_src, vec_dst, vec_gamma, vec_beta, adims);

    std::vector<half> expected_result(size, 0.0f);

    cpu_base::layer_normal_fp16(vec_src, expected_result, vec_gamma,
        vec_beta, format, adims);
    
    CHECK(ApproxEqual<half>(expected_result, vec_dst, 1E-2));
  }
}

TEST_CASE("-----[Format : NHWC] LayerNormal_Trainning_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize, xhcl::type::FP16, 1, 100, 512);
    } while (testSize[0] <= 16 || testSize[1] * testSize[2] * testSize[3] >= 32 * 512 * 512);

    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NHWC;
    xhcl::dims adims{N, H, W, C};
    xhcl::dims batchg_adims{1, 1, 1, N};
    printf(
        "-----[Format : NHWC] LayerNormal half test size N:%d  C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    auto size = N * C * H * W;
    std::vector<half> vec_src(size, 1.0f);
    std::vector<half> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(N, 1.0f);
    std::vector<float> vec_beta(N, 0.0f);
    std::vector<float> cpu_mean(N, 0.0f);
    std::vector<float> cpu_var(N, 0.0f);
    std::vector<half> vec_src_cpu(size, 1.0f);
    cpu_base::random_vector(vec_src, 1);

    layer_normal_test(vec_src, vec_dst, vec_gamma, vec_beta, adims);

    std::vector<half> expected_result(size, 0.0f);
    
    cpu_base::layer_normal_fp16(vec_src, expected_result, vec_gamma,
        vec_beta, format, adims);
   
    CHECK(ApproxEqual<half>(expected_result, vec_dst, 1E-2));
  }
}

#endif