#include "cnn_test.hpp"
#include "doctest.h"

extern std::vector<std::pair<std::vector<int64_t>, std::vector<int64_t>>>
    input_shape;

TEST_CASE("-----direct_conv_function_test") {
  printf("-----direct_conv float test-----\n");
  for (int i = 0; i < input_shape.size(); i++) {
    auto i_shape = input_shape[i].first;
    int N = i_shape[0];
    int Cin = i_shape[1];
    int H = i_shape[2];
    int W = i_shape[3];
    auto p_shape = input_shape[i].second;
    int Cout = p_shape[0];
    int K_C = p_shape[1];
    int K_H = p_shape[2];
    int K_W = p_shape[3];

    int h_stride = p_shape[4];
    int w_stride = p_shape[5];
    int h_pad = p_shape[6];
    int w_pad = p_shape[7];

    // printf("---------Cin = %d\n ", Cin);
    xhcl::handle handle;

    std::vector<float> input(N * Cin * H * W, 0.0f);
    std::vector<float> filter(Cout * K_C * K_H * K_W, 1.0f);
    printf("\tinput_shape = {%d, %d, %d, %d}\n", N, Cin, H, W);
    printf("\tfilter_shape = {%d, %d, %d, %d}\n", Cout, K_C, K_H, K_W);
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
    printf("\toutput_shape = {%d, %d, %d, %d}\n", N, Cout, Hout, Wout);
    auto output_ts = xhcl::tensor(handle, output.data(), {N, Cout, Hout, Wout},
                                  xhcl::type::FP32, xhcl::format_tag::NCHW);

    xhcl::memcpy_h2d(input.data(), input_ts);
    xhcl::memcpy_h2d(filter.data(), filter_ts);

    xhcl::cnn::convolution direct_conv_ts(handle, input_ts, filter_ts,
                                          output_ts, xhcl::op_t::direct_conv,
                                          conv_params);

    direct_conv_ts.run();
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
    // printf("input = [\n");
    // for (int i_h = 0; i_h < 3; i_h++) {
    //   for (int i_w = 48 * 2; i_w < 48 * 2 + 3; i_w++) {
    //     printf(" %f ", input[i_h * W + i_w]);
    //   }
    //   printf("\n");
    // }
    // printf("]\n");

    // printf("filter = [\n");
    // for (int f_h = 0; f_h < 3; f_h++) {
    //   for (int f_w = 0; f_w < 3; f_w++) {
    //     printf(" %f ", filter[f_h * W + f_w]);
    //   }
    //   printf("\n");
    // }
    // printf("]\n");
    printf("\n========================================================\n");
  }
}

#ifdef TEST
TEST_CASE("-----direct_conv_function_test") {
  printf("-----direct_conv half test-----\n");
  for (int i = 0; i < input_shape.size(); i++) {
    auto shape = input_shape[i];
    int N = shape[0];
    int Cin = shape[1];
    int H = shape[2];
    int W = shape[3];
    int Cout = 3;
    printf("---------Cin = %d\n ", Cin);
    xhcl::handle handle;

    std::vector<half> input(N * Cin * H * W, 0.0f);
    std::vector<half> filter(Cout * Cin * 3 * 3, 1.0f);
    cpu_base::random_vector(input);
    for (int i = 0; i < filter.size(); i++) {
      if (i % 2) {
        filter[i] = 0.0f;
      } else {
        filter[i] = 1.0f;
      }
    }

    auto input_ts = xhcl::tensor(handle, input.data(), {N, Cin, H, W},
                                 xhcl::type::FP16, xhcl::format_tag::NCHW);
    auto filter_ts = xhcl::tensor(handle, filter.data(), {Cout, Cin, 3, 3},
                                  xhcl::type::FP16, xhcl::format_tag::NCHW);

    auto conv_params = xhcl::cnn::conv_params_calc(input_ts, filter_ts);

    int Hout = conv_params.out_h;
    int Wout = conv_params.out_w;
    std::vector<half> output(N * Cout * Hout * Wout, 0.0f);
    auto output_ts = xhcl::tensor(handle, output.data(), {N, Cout, Hout, Wout},
                                  xhcl::type::FP16, xhcl::format_tag::NCHW);

    xhcl::memcpy_h2d(input.data(), input_ts);
    xhcl::memcpy_h2d(filter.data(), filter_ts);

    xhcl::cnn::convolution direct_conv_ts(handle, input_ts, filter_ts,
                                          output_ts, xhcl::op_t::direct_conv,
                                          conv_params);

    direct_conv_ts.run();
    handle.sync();

    xhcl::memcpy_d2h(output_ts, output.data());

    std::vector<half> expected_output(N * Cout * Hout * Wout, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::conv_test(input.data(), filter.data(), expected_output.data(),
                         conv_params);
#else
    cpu_base::direct_conv(input, filter, expected_output, conv_params);
#endif
    CHECK(ApproxEqual<half>(expected_output, output, 1E-2));
    handle.destroy();
  }
}

TEST_CASE("-----direct_conv_function_test") {
  printf("-----direct_conv int8 test-----\n");
  for (int i = 0; i < input_shape.size(); i++) {
    auto shape = input_shape[i];
    int N = shape[0];
    int Cin = shape[1];
    int H = shape[2];
    int W = shape[3];
    int Cout = 3;
    printf("---------Cin = %d\n ", Cin);
    xhcl::handle handle;

    std::vector<int8_t> input(N * Cin * H * W, 0.0f);
    std::vector<int8_t> filter(Cout * Cin * 3 * 3, 1.0f);
    cpu_base::random_vector(input);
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
    std::vector<int8_t> output(N * Cout * Hout * Wout, 0.0f);
    auto output_ts = xhcl::tensor(handle, output.data(), {N, Cout, Hout, Wout},
                                  xhcl::type::INT8, xhcl::format_tag::NCHW);

    xhcl::memcpy_h2d(input.data(), input_ts);
    xhcl::memcpy_h2d(filter.data(), filter_ts);

    xhcl::cnn::convolution direct_conv_ts(handle, input_ts, filter_ts,
                                          output_ts, xhcl::op_t::direct_conv,
                                          conv_params);

    direct_conv_ts.run();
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
