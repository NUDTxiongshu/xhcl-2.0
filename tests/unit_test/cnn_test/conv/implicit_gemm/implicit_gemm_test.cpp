#include "cnn_test.hpp"
#include "doctest.h"

// #define NET_TEST
extern std::vector<std::vector<int64_t>> input_shape;

TEST_CASE("-----implicit_gemm_fp32_function_test") {
  printf("-----implicit_gemm fp32 test-----\n");
  for (int i = 0; i < input_shape.size(); i++) {
    auto shape = input_shape[i];
    int N = shape[0];
    int Cin = shape[1];
    int H = shape[2];
    int W = shape[3];
    int Cout = Cin * 2;
    printf("---------input_shape = [%d, %d, %d, %d]\n ", N, Cin, H, W);
    printf("---------filter_shape = [%d, %d, %d, %d]\n ", Cout, Cin, 3, 3);
    xhcl::handle handle;

    std::vector<float> input(N * Cin * H * W, 0.0f);
    std::vector<float> filter(Cout * Cin * 3 * 3, 1.0f);
    cpu_base::random_vector(input, 1);
    for (int i = 0; i < filter.size(); i++) {
      if (i % 2) {
        filter[i] = 0.0f;
      } else {
        filter[i] = 1.0f;
      }
    }

    auto input_ts = xhcl::tensor(handle, input.data(), {N, Cin, H, W},
                                 xhcl::type::FP32, xhcl::format_tag::NCHW);
    auto filter_ts = xhcl::tensor(handle, filter.data(), {Cout, Cin, 3, 3},
                                  xhcl::type::FP32, xhcl::format_tag::NCHW);

    auto conv_params = xhcl::cnn::conv_params_calc(input_ts, filter_ts);

    int Hout = conv_params.out_h;
    int Wout = conv_params.out_w;
    printf("---------output_shape = [%d, %d, %d, %d]\n ", N, Cin, Hout, Wout);
    printf("================================================\n");
    std::vector<float> output(N * Cout * Hout * Wout, 0.0f);
    auto output_ts = xhcl::tensor(handle, output.data(), {N, Cout, Hout, Wout},
                                  xhcl::type::FP32, xhcl::format_tag::NCHW);

    xhcl::memcpy_h2d(input.data(), input_ts);
    xhcl::memcpy_h2d(filter.data(), filter_ts);

    xhcl::cnn::convolution implicit_gemm_ts(
        handle, input_ts, filter_ts, output_ts, xhcl::op_t::implicit_gemm,
        conv_params);

    implicit_gemm_ts.run();
    handle.sync();

    xhcl::memcpy_d2h(output_ts, output.data());

    std::vector<float> expected_output(N * Cout * Hout * Wout, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::conv_test(input.data(), filter.data(), expected_output.data(),
                         conv_params);
#else
    cpu_base::direct_conv(input, filter, expected_output, conv_params);
#endif
    CHECK(ApproxEqual<float>(expected_output, output, 1E-4));
    handle.destroy();
  }
}

TEST_CASE("-----implicit_gemm_fp16_function_test") {
  printf("-----implicit_gemm fp16 test-----\n");
  for (int i = 0; i < input_shape.size(); i++) {
    auto shape = input_shape[i];
    int N = shape[0];
    int Cin = shape[1];
    int H = shape[2];
    int W = shape[3];
    int Cout = Cin * 2;
    printf("---------input_shape = [%d, %d, %d, %d]\n ", N, Cin, H, W);
    printf("---------filter_shape = [%d, %d, %d, %d]\n ", Cout, Cin, 3, 3);
    xhcl::handle handle;

    std::vector<half> input(N * Cin * H * W, 0.0f);
    std::vector<half> filter(Cout * Cin * 3 * 3, 1.0f);
    cpu_base::random_vector(input, 1);
    for (int i = 0; i < filter.size(); i++) {
      if (i % 2) {
        filter[i] = 0.0;
      } else {
        filter[i] = 1.0;
      }
    }

    auto input_ts = xhcl::tensor(handle, input.data(), {N, Cin, H, W},
                                 xhcl::type::FP16, xhcl::format_tag::NCHW);
    auto filter_ts = xhcl::tensor(handle, filter.data(), {Cout, Cin, 3, 3},
                                  xhcl::type::FP16, xhcl::format_tag::NCHW);

    auto conv_params = xhcl::cnn::conv_params_calc(input_ts, filter_ts);

    int Hout = conv_params.out_h;
    int Wout = conv_params.out_w;
    printf("---------output_shape = [%d, %d, %d, %d]\n ", N, Cin, Hout, Wout);
    printf("================================================\n");
    std::vector<half> output(N * Cout * Hout * Wout, 0.0f);
    auto output_ts = xhcl::tensor(handle, output.data(), {N, Cout, Hout, Wout},
                                  xhcl::type::FP16, xhcl::format_tag::NCHW);

    xhcl::memcpy_h2d(input.data(), input_ts);
    xhcl::memcpy_h2d(filter.data(), filter_ts);

    xhcl::cnn::convolution implicit_gemm_ts(
        handle, input_ts, filter_ts, output_ts, xhcl::op_t::implicit_gemm,
        conv_params);

    implicit_gemm_ts.run();
    handle.sync();

    xhcl::memcpy_d2h(output_ts, output.data());

    std::vector<half> expected_output(N * Cout * Hout * Wout, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::conv_test(input.data(), filter.data(), expected_output.data(),
                         conv_params);
#else
    cpu_base::direct_conv(input, filter, expected_output, conv_params);
#endif
    CHECK(ApproxEqual<half>(expected_output, output, 1E-4));
    handle.destroy();
  }
}

#ifdef INT8_SUP
TEST_CASE("-----implicit_gemm_int8_function_test") {
  printf("-----implicit_gemm int8 test-----\n");
  for (int i = 0; i < input_shape.size(); i++) {
    auto shape = input_shape[i];
    int N = shape[0];
    int Cin = shape[1];
    int H = shape[2];
    int W = shape[3];
    int Cout = Cin * 2;
    printf("---------input_shape = [%d, %d, %d, %d]\n ", N, Cin, H, W);
    printf("---------filter_shape = [%d, %d, %d, %d]\n ", Cout, Cin, 3, 3);
    xhcl::handle handle;

    std::vector<int8_t> input(N * Cin * H * W, 0);
    std::vector<int8_t> filter(Cout * Cin * 3 * 3, 1);
    cpu_base::random_vector(input, 1);
    for (int i = 0; i < filter.size(); i++) {
      if (i % 2) {
        filter[i] = 0;
      } else {
        filter[i] = 1;
      }
    }

    auto input_ts = xhcl::tensor(handle, input.data(), {N, Cin, H, W},
                                 xhcl::type::INT8, xhcl::format_tag::NCHW);
    auto filter_ts = xhcl::tensor(handle, filter.data(), {Cout, Cin, 3, 3},
                                  xhcl::type::INT8, xhcl::format_tag::NCHW);

    auto conv_params = xhcl::cnn::conv_params_calc(input_ts, filter_ts);

    int Hout = conv_params.out_h;
    int Wout = conv_params.out_w;
    printf("---------output_shape = [%d, %d, %d, %d]\n ", N, Cin, Hout, Wout);
    printf("================================================\n");
    std::vector<int8_t> output(N * Cout * Hout * Wout, 0);
    auto output_ts = xhcl::tensor(handle, output.data(), {N, Cout, Hout, Wout},
                                  xhcl::type::INT8, xhcl::format_tag::NCHW);

    xhcl::memcpy_h2d(input.data(), input_ts);
    xhcl::memcpy_h2d(filter.data(), filter_ts);

    xhcl::cnn::convolution implicit_gemm_ts(
        handle, input_ts, filter_ts, output_ts, xhcl::op_t::implicit_gemm,
        conv_params);

    implicit_gemm_ts.run();
    handle.sync();

    xhcl::memcpy_d2h(output_ts, output.data());

    std::vector<int8_t> expected_output(N * Cout * Hout * Wout, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::conv_test(input.data(), filter.data(), expected_output.data(),
                         conv_params);
#else
    cpu_base::direct_conv(input, filter, expected_output, conv_params);
#endif

    CHECK(ApproxEqual<int8_t>(expected_output, output));
    handle.destroy();
  }
}
#endif

#ifdef NET_TEST
extern std::vector<std::pair<std::vector<int64_t>, std::vector<int64_t>>>
    data_shape;

TEST_CASE("-----implicit_gemm_fp32_function_test") {
  printf("-----implicit_gemm fp32 test-----\n");
  for (int i = 0; i < data_shape.size(); i++) {
    auto i_shape = data_shape[i].first;
    int N = i_shape[0];
    int Cin = i_shape[1];
    int H = i_shape[2];
    int W = i_shape[3];
    auto p_shape = data_shape[i].second;
    int Cout = p_shape[0];
    int K_C = p_shape[1];
    int K_H = p_shape[2];
    int K_W = p_shape[3];

    int h_stride = p_shape[4];
    int w_stride = p_shape[5];
    int h_pad = p_shape[6];
    int w_pad = p_shape[7];

    xhcl::handle handle;

    std::vector<float> input(N * Cin * H * W, 0.0f);
    std::vector<float> filter(Cout * K_C * K_H * K_W, 1.0f);
    printf("---------data_shape = [%d, %d, %d, %d]\n ", N, Cin, H, W);
    printf("---------filter_shape = [%d, %d, %d, %d]\n ", Cout, K_C, K_H, K_W);
    printf("\tstride = {%d, %d}\n", h_stride, w_stride);
    printf("\tpad = {%d, %d}\n", h_pad, w_pad);
    cpu_base::random_vector(input, 1, 0);
    for (int i = 0; i < filter.size(); i++) {
      if (i % 2) {
        filter[i] = 0.0f;
      } else {
        filter[i] = 1.0f;
      }
    }

    auto input_ts = xhcl::tensor(handle, input.data(), {N, Cin, H, W},
                                 xhcl::type::FP32, xhcl::format_tag::NCHW);
    auto filter_ts = xhcl::tensor(handle, filter.data(), {Cout, K_C, K_H, K_W},
                                  xhcl::type::FP32, xhcl::format_tag::NCHW);

    auto conv_params = xhcl::cnn::conv_params_calc(input_ts, filter_ts, h_pad,
                                                   w_pad, h_stride, w_stride);

    int Hout = conv_params.out_h;
    int Wout = conv_params.out_w;
    std::vector<float> output(N * Cout * Hout * Wout, 0.0f);
    printf("---------output_shape = [%d, %d, %d, %d]\n ", N, Cout, Hout, Wout);
    auto output_ts = xhcl::tensor(handle, output.data(), {N, Cout, Hout, Wout},
                                  xhcl::type::FP32, xhcl::format_tag::NCHW);

    xhcl::memcpy_h2d(input.data(), input_ts);
    xhcl::memcpy_h2d(filter.data(), filter_ts);

    xhcl::cnn::convolution implicit_gemm_ts(
        handle, input_ts, filter_ts, output_ts, xhcl::op_t::implicit_gemm,
        conv_params);

    implicit_gemm_ts.run();
    handle.sync();

    xhcl::memcpy_d2h(output_ts, output.data());

    std::vector<float> expected_output(N * Cout * Hout * Wout, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::conv_test(input.data(), filter.data(), expected_output.data(),
                         conv_params);
#else
    cpu_base::direct_conv(input, filter, expected_output, conv_params);
#endif
    CHECK(ApproxEqual<float>(expected_output, output, 1E-4));
    printf("\n========================================================\n");
  }
}
#endif
