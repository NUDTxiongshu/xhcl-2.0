#include "benchmark_common.hpp"

// #define CUDNN_BENCHMARK

// #define BATCHNORMAL_NCHW_FP16
// #define BATCHNORMAL_NCHW_FP32
// #define BATCHNORMAL_NHWC_FP16
// #define BATCHNORMAL_NHWC_FP32

extern int32_t warmup;
extern int32_t epochs;

extern std::vector<xhcl::dims> testSizes;

#ifdef BATCHNORMAL_NCHW_FP32
TEST_CASE("testing batchnormal&cudnn NCHW") {
  for (auto dimSize : testSizes) {
    int64_t size = dimSize[0] * dimSize[1] * dimSize[2] * dimSize[3];
    SUBCASE(("test_size is :" + std::to_string(size * 4 / 1024 / 1024) + "MB")
                .c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;

      b.title("batchnormal size :" + std::to_string(size * 4 / 1024 / 1024) +
              " MB")
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<float> input;
      while (input.size() < size) {
        input.push_back(rng());
      }

      int64_t C = dimSize[1];
      std::vector<float> output(size, 0.0f);
      std::vector<float> compare_output(size, 0.0f);
      std::vector<float> gamma(C, 1.0f);
      std::vector<float> beta(C, 0.0f);
      std::vector<float> mean(C, 0.0f);
      std::vector<float> variance(C, 0.0f);
      // auto input_desc =
      //     xhcl::buffer::desc({dimSize[0], C, dimSize[2], dimSize[3]},
      //                           xhcl::type::FP32,
      //                           xhcl::format_tag::NCHW);
      // auto output_desc =
      //     xhcl::buffer::desc({dimSize[0], C, dimSize[2], dimSize[3]},
      //                           xhcl::type::FP32,
      //                           xhcl::format_tag::NCHW);
      // auto gamma_desc = xhcl::buffer::desc({1, C, 1, 1},
      // xhcl::type::FP32,
      //                                         xhcl::format_tag::NCHW);
      // auto beta_desc = xhcl::buffer::desc({1, C, 1, 1},
      // xhcl::type::FP32,
      //                                        xhcl::format_tag::NCHW);
      // auto mean_desc = xhcl::buffer::desc({1, C, 1, 1},
      // xhcl::type::FP32,
      //                                        xhcl::format_tag::NCHW);
      // auto var_desc = xhcl::buffer::desc({1, C, 1, 1},
      // xhcl::type::FP32,
      //                                       xhcl::format_tag::NCHW);

      // auto input_mem = xhcl::buffer(handle, input.data(), input_desc);
      // auto output_mem = xhcl::buffer(handle, output.data(), output_desc);
      // auto gamma_mem = xhcl::buffer(handle, gamma.data(), gamma_desc);
      // auto beta_mem = xhcl::buffer(handle, beta.data(), beta_desc);
      // auto mean_mem = xhcl::buffer(handle, mean.data(), mean_desc);
      // auto var_mem = xhcl::buffer(handle, variance.data(), var_desc);

      // xhcl::ops::normalization::desc normal_desc(
      //     handle, xhcl::op_t::batch_norm, input_desc, output_desc,
      //     gamma_desc, beta_desc, mean_desc, var_desc);
      // xhcl::ops::normalization normal(normal_desc);

      auto i_tensor = xhcl::tensor(
          handle, input.data(), {dimSize[0], C, dimSize[2], dimSize[3]},
          xhcl::type::FP32, xhcl::format_tag::NCHW);
      auto o_tensor = xhcl::tensor(
          handle, output.data(), {dimSize[0], C, dimSize[2], dimSize[3]},
          xhcl::type::FP32, xhcl::format_tag::NCHW);
      auto g_tensor =
          xhcl::tensor(handle, gamma.data(), {1, C, 1, 1},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);
      auto b_tensor =
          xhcl::tensor(handle, beta.data(), {1, C, 1, 1},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);
      auto m_tensor =
          xhcl::tensor(handle, mean.data(), {1, C, 1, 1},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);
      auto v_tensor =
          xhcl::tensor(handle, variance.data(), {1, C, 1, 1},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);

      xhcl::ops::normalization normal(handle, xhcl::op_t::batch_norm,
                                         i_tensor, o_tensor, g_tensor, b_tensor,
                                         m_tensor, v_tensor);
      // float alpha = 1.0;
      // float beta = 0;
#ifdef CUDNN_BENCHMARK
      cudnn_benchmark::cudnn_common cudnn_common;
      cudnn_benchmark::cudnn_init<float>(cudnn_common, dimSize[0], C,
                                         dimSize[2], dimSize[3], input.data(),
                                         nullptr);
      float *d_scale, *d_bias, *d_runningMean, *d_runningVariance, *d_savedMean,
          *d_savedInvVariance;
      CUDA_CALL(cudaMalloc(&d_scale, C * sizeof(float)));
      CUDA_CALL(cudaMalloc(&d_bias, C * sizeof(float)));
      CUDA_CALL(cudaMalloc(&d_runningMean, C * sizeof(float)));
      CUDA_CALL(cudaMalloc(&d_runningVariance, C * sizeof(float)));
      CUDA_CALL(cudaMalloc(&d_savedMean, C * sizeof(float)));
      CUDA_CALL(cudaMalloc(&d_savedInvVariance, C * sizeof(float)));
      CUDA_CALL(cudaMemcpy(d_runningMean, mean.data(), C * sizeof(float),
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMemcpy(d_runningVariance, variance.data(),
                           C * sizeof(float), cudaMemcpyHostToDevice));

      cudnnTensorDescriptor_t bnScaleBiasMeanVarDesc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&bnScaleBiasMeanVarDesc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(bnScaleBiasMeanVarDesc,
                                            CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                                            1, C, 1, 1));

      float alpha = 1.0f;
      float beta_ = 0.0f;
      float epsilon = 1e-5;
      // int cnt_cudnn = 0;
      b.run("batchnormal_cudnn_gpu_fp32", [&]() {
        // cnt_cudnn++;
        cudnn_benchmark::batchnormal(
            cudnn_common, bnScaleBiasMeanVarDesc, d_scale, d_bias,
            d_runningMean, d_runningVariance, d_savedMean, d_savedInvVariance,
            &alpha, &beta_, epsilon);
      });

      CUDNN_CALL(cudnnDestroyTensorDescriptor(bnScaleBiasMeanVarDesc));
      CUDA_CALL(cudaFree(d_scale));
      CUDA_CALL(cudaFree(d_bias));
      CUDA_CALL(cudaFree(d_runningMean));
      CUDA_CALL(cudaFree(d_runningVariance));
      CUDA_CALL(cudaFree(d_savedMean));
      CUDA_CALL(cudaFree(d_savedInvVariance));
      cudnn_benchmark::cudnn_release(cudnn_common);
#endif
#ifdef CPU_BENCHMARK
      b.run("add_cpu_fp32",
            [&]() { cpu_base::add(input0, input1, compare_output); });
#endif
      b.run("batch_normal_sycl", [&]() { normal.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef BATCHNORMAL_NHWC_FP32
TEST_CASE("testing batchnormal&cudnn NHWC") {
  for (auto dimSize : testSizes) {
    int64_t size = dimSize[0] * dimSize[1] * dimSize[2] * dimSize[3];
    SUBCASE(("test_size is :" + std::to_string(size * 4 / 1024 / 1024) + "MB")
                .c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;

      b.title("batchnormal size :" + std::to_string(size * 4 / 1024 / 1024) +
              " MB")
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<float> input;
      while (input.size() < size) {
        input.push_back(rng());
      }

      int64_t C = dimSize[1];
      std::vector<float> output(size, 0.0f);
      std::vector<float> compare_output(size, 0.0f);
      std::vector<float> gamma(C, 1.0f);
      std::vector<float> beta(C, 0.0f);
      std::vector<float> mean(C, 0.0f);
      std::vector<float> variance(C, 0.0f);
      // auto input_desc =
      //     xhcl::buffer::desc({dimSize[0], C, dimSize[2], dimSize[3]},
      //                           xhcl::type::FP32,
      //                           xhcl::format_tag::NHWC);
      // auto output_desc =
      //     xhcl::buffer::desc({dimSize[0], C, dimSize[2], dimSize[3]},
      //                           xhcl::type::FP32,
      //                           xhcl::format_tag::NHWC);
      // auto gamma_desc = xhcl::buffer::desc({1, C, 1, 1},
      // xhcl::type::FP32,
      //                                         xhcl::format_tag::NHWC);
      // auto beta_desc = xhcl::buffer::desc({1, C, 1, 1},
      // xhcl::type::FP32,
      //                                        xhcl::format_tag::NHWC);
      // auto mean_desc = xhcl::buffer::desc({1, C, 1, 1},
      // xhcl::type::FP32,
      //                                        xhcl::format_tag::NHWC);
      // auto var_desc = xhcl::buffer::desc({1, C, 1, 1},
      // xhcl::type::FP32,
      //                                       xhcl::format_tag::NHWC);

      // auto input_mem = xhcl::buffer(handle, input.data(), input_desc);
      // auto output_mem = xhcl::buffer(handle, output.data(), output_desc);
      // auto gamma_mem = xhcl::buffer(handle, gamma.data(), gamma_desc);
      // auto beta_mem = xhcl::buffer(handle, beta.data(), beta_desc);
      // auto mean_mem = xhcl::buffer(handle, mean.data(), mean_desc);
      // auto var_mem = xhcl::buffer(handle, variance.data(), var_desc);

      // xhcl::ops::normalization::desc normal_desc(
      //     handle, xhcl::op_t::batch_norm, input_desc, output_desc,
      //     gamma_desc, beta_desc, mean_desc, var_desc);
      // xhcl::ops::normalization normal(normal_desc);
      auto i_tensor = xhcl::tensor(
          handle, input.data(), {dimSize[0], C, dimSize[2], dimSize[3]},
          xhcl::type::FP32, xhcl::format_tag::NHWC);
      auto o_tensor = xhcl::tensor(
          handle, output.data(), {dimSize[0], C, dimSize[2], dimSize[3]},
          xhcl::type::FP32, xhcl::format_tag::NHWC);
      auto g_tensor =
          xhcl::tensor(handle, gamma.data(), {1, C, 1, 1},
                          xhcl::type::FP32, xhcl::format_tag::NHWC);
      auto b_tensor =
          xhcl::tensor(handle, beta.data(), {1, C, 1, 1},
                          xhcl::type::FP32, xhcl::format_tag::NHWC);
      auto m_tensor =
          xhcl::tensor(handle, mean.data(), {1, C, 1, 1},
                          xhcl::type::FP32, xhcl::format_tag::NHWC);
      auto v_tensor =
          xhcl::tensor(handle, variance.data(), {1, C, 1, 1},
                          xhcl::type::FP32, xhcl::format_tag::NHWC);

      xhcl::ops::normalization normal(handle, xhcl::op_t::batch_norm,
                                         i_tensor, o_tensor, g_tensor, b_tensor,
                                         m_tensor, v_tensor);
      // float alpha = 1.0;
      // float beta = 0;
#ifdef CUDNN_BENCHMARK
      cudnn_benchmark::cudnn_common cudnn_common;
      cudnn_common.format = CUDNN_TENSOR_NHWC;
      cudnn_benchmark::cudnn_init<float>(cudnn_common, dimSize[0], C,
                                         dimSize[2], dimSize[3], input.data(),
                                         nullptr);
      float *d_scale, *d_bias, *d_runningMean, *d_runningVariance, *d_savedMean,
          *d_savedInvVariance;
      CUDA_CALL(cudaMalloc(&d_scale, C * sizeof(float)));
      CUDA_CALL(cudaMalloc(&d_bias, C * sizeof(float)));
      CUDA_CALL(cudaMalloc(&d_runningMean, C * sizeof(float)));
      CUDA_CALL(cudaMalloc(&d_runningVariance, C * sizeof(float)));
      CUDA_CALL(cudaMalloc(&d_savedMean, C * sizeof(float)));
      CUDA_CALL(cudaMalloc(&d_savedInvVariance, C * sizeof(float)));
      CUDA_CALL(cudaMemcpy(d_runningMean, mean.data(), C * sizeof(float),
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMemcpy(d_runningVariance, variance.data(),
                           C * sizeof(float), cudaMemcpyHostToDevice));

      cudnnTensorDescriptor_t bnScaleBiasMeanVarDesc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&bnScaleBiasMeanVarDesc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(bnScaleBiasMeanVarDesc,
                                            CUDNN_TENSOR_NHWC, CUDNN_DATA_FLOAT,
                                            1, C, 1, 1));

      float alpha = 1.0f;
      float beta_ = 0.0f;
      float epsilon = 1e-5;
      // int cnt_cudnn = 0;
      b.run("batchnormal_cudnn_gpu_fp32", [&]() {
        // cnt_cudnn++;
        cudnn_benchmark::batchnormal(
            cudnn_common, bnScaleBiasMeanVarDesc, d_scale, d_bias,
            d_runningMean, d_runningVariance, d_savedMean, d_savedInvVariance,
            &alpha, &beta_, epsilon);
      });

      CUDNN_CALL(cudnnDestroyTensorDescriptor(bnScaleBiasMeanVarDesc));
      CUDA_CALL(cudaFree(d_scale));
      CUDA_CALL(cudaFree(d_bias));
      CUDA_CALL(cudaFree(d_runningMean));
      CUDA_CALL(cudaFree(d_runningVariance));
      CUDA_CALL(cudaFree(d_savedMean));
      CUDA_CALL(cudaFree(d_savedInvVariance));
      cudnn_benchmark::cudnn_release(cudnn_common);
#endif
#ifdef CPU_BENCHMARK
      b.run("batchnormal_cpu_fp32", [&]() {
        cpu_base::batch_normal(input, output, gamma, beta, mean, variance,
                               xhcl::format_tag::NHWC, dimSize);
      });
#endif
      // b.run("batch_normal_cudnn", [&]() {
      //   cuda_base::batchnormal_test<float>(
      //       input.data(), compare_output.data(), gamma.data(),
      beta.data(),
          //       mean.data(), variance.data(), xhcl::format_tag::NCHW,
          //       {32, C, 256, 32});
          // });
          // int cnt = 0;
          b.run("batch_normal_sycl", [&]() {
            // cnt++;
            normal.run();
            // std::cout << "demo11111111111111\n";
          });
      handle.sync();
      // printf("====Demo cnt = %d, cnt_cudnn = %d\n",cnt,cnt_cudnn);

      handle.destroy();
    }
  }
}
#endif

#ifdef BATCHNORMAL_NCHW_FP16
TEST_CASE("testing batchnormal&cudnn NCHW half") {
  for (auto dimSize : testSizes) {
    int64_t size = dimSize[0] * dimSize[1] * dimSize[2] * dimSize[3];
    SUBCASE(("test_size is :" + std::to_string(size * 2 / 1024 / 1024) + "MB")
                .c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;

      b.title("batchnormal size :" + std::to_string(size * 2 / 1024 / 1024) +
              " MB")
          .unit("half")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<half> input(size, 0.0f);
      // while (input.size() < size) {
      //   input.push_back(rng());
      // }
      cpu_base::random_vector(input, 1);

      int64_t C = dimSize[1];
      std::vector<half> output(size, 0.0f);
      std::vector<half> compare_output(size, 0.0f);
      std::vector<float> gamma(C, 1.0f);
      std::vector<float> beta(C, 0.0f);
      std::vector<float> mean(C, 0.0f);
      std::vector<float> variance(C, 0.0f);
      // auto input_desc =
      //     xhcl::buffer::desc({dimSize[0], C, dimSize[2], dimSize[3]},
      //                           xhcl::type::FP16,
      //                           xhcl::format_tag::NCHW);
      // auto output_desc =
      //     xhcl::buffer::desc({dimSize[0], C, dimSize[2], dimSize[3]},
      //                           xhcl::type::FP16,
      //                           xhcl::format_tag::NCHW);
      // auto gamma_desc = xhcl::buffer::desc({1, C, 1, 1},
      // xhcl::type::FP32,
      //                                         xhcl::format_tag::NCHW);
      // auto beta_desc = xhcl::buffer::desc({1, C, 1, 1},
      // xhcl::type::FP32,
      //                                        xhcl::format_tag::NCHW);
      // auto mean_desc = xhcl::buffer::desc({1, C, 1, 1},
      // xhcl::type::FP32,
      //                                        xhcl::format_tag::NCHW);
      // auto var_desc = xhcl::buffer::desc({1, C, 1, 1},
      // xhcl::type::FP32,
      //                                       xhcl::format_tag::NCHW);

      // auto input_mem = xhcl::buffer(handle, input.data(), input_desc);
      // auto output_mem = xhcl::buffer(handle, output.data(), output_desc);

      // auto gamma_mem = xhcl::buffer(handle, gamma.data(), gamma_desc);
      // auto beta_mem = xhcl::buffer(handle, beta.data(), beta_desc);
      // auto mean_mem = xhcl::buffer(handle, mean.data(), mean_desc);
      // auto var_mem = xhcl::buffer(handle, variance.data(), var_desc);

      // xhcl::ops::normalization::desc normal_desc(
      //     handle, xhcl::op_t::batch_norm, input_desc, output_desc,
      //     gamma_desc, beta_desc, mean_desc, var_desc);
      // xhcl::ops::normalization normal(normal_desc);
      auto i_tensor = xhcl::tensor(
          handle, input.data(), {dimSize[0], C, dimSize[2], dimSize[3]},
          xhcl::type::FP16, xhcl::format_tag::NCHW);
      auto o_tensor = xhcl::tensor(
          handle, output.data(), {dimSize[0], C, dimSize[2], dimSize[3]},
          xhcl::type::FP16, xhcl::format_tag::NCHW);
      auto g_tensor =
          xhcl::tensor(handle, gamma.data(), {1, C, 1, 1},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);
      auto b_tensor =
          xhcl::tensor(handle, beta.data(), {1, C, 1, 1},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);
      auto m_tensor =
          xhcl::tensor(handle, mean.data(), {1, C, 1, 1},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);
      auto v_tensor =
          xhcl::tensor(handle, variance.data(), {1, C, 1, 1},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);

      xhcl::ops::normalization normal(handle, xhcl::op_t::batch_norm,
                                         i_tensor, o_tensor, g_tensor, b_tensor,
                                         m_tensor, v_tensor);
      // float alpha = 1.0;
      // float beta = 0;
#ifdef CUDNN_BENCHMARK
      cudnn_benchmark::cudnn_common cudnn_common;
      cudnn_benchmark::cudnn_init<half>(cudnn_common, dimSize[0], C, dimSize[2],
                                        dimSize[3], input.data(), nullptr);
      float *d_scale, *d_bias, *d_runningMean, *d_runningVariance, *d_savedMean,
          *d_savedInvVariance;
      CUDA_CALL(cudaMalloc(&d_scale, C * sizeof(float)));
      CUDA_CALL(cudaMalloc(&d_bias, C * sizeof(float)));
      CUDA_CALL(cudaMalloc(&d_runningMean, C * sizeof(float)));
      CUDA_CALL(cudaMalloc(&d_runningVariance, C * sizeof(float)));
      CUDA_CALL(cudaMalloc(&d_savedMean, C * sizeof(float)));
      CUDA_CALL(cudaMalloc(&d_savedInvVariance, C * sizeof(float)));
      CUDA_CALL(cudaMemcpy(d_runningMean, mean.data(), C * sizeof(float),
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMemcpy(d_runningVariance, variance.data(),
                           C * sizeof(float), cudaMemcpyHostToDevice));

      cudnnTensorDescriptor_t bnScaleBiasMeanVarDesc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&bnScaleBiasMeanVarDesc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(bnScaleBiasMeanVarDesc,
                                            CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                                            1, C, 1, 1));

      float alpha = 1.0f;
      float beta_ = 0.0f;
      float epsilon = 1e-5;
      // int cnt_cudnn = 0;
      b.run("batchnormal_cudnn_gpu_fp16", [&]() {
        // cnt_cudnn++;
        cudnn_benchmark::batchnormal(
            cudnn_common, bnScaleBiasMeanVarDesc, d_scale, d_bias,
            d_runningMean, d_runningVariance, d_savedMean, d_savedInvVariance,
            &alpha, &beta_, epsilon);
      });

      CUDNN_CALL(cudnnDestroyTensorDescriptor(bnScaleBiasMeanVarDesc));
      CUDA_CALL(cudaFree(d_scale));
      CUDA_CALL(cudaFree(d_bias));
      CUDA_CALL(cudaFree(d_runningMean));
      CUDA_CALL(cudaFree(d_runningVariance));
      CUDA_CALL(cudaFree(d_savedMean));
      CUDA_CALL(cudaFree(d_savedInvVariance));
      cudnn_benchmark::cudnn_release(cudnn_common);
#endif
#ifdef CPU_BENCHMARK
      b.run("add_cpu_fp32",
            [&]() { cpu_base::add(input0, input1, compare_output); });
#endif
      // b.run("batch_normal_cudnn", [&]() {
      //   cuda_base::batchnormal_test<float>(
      //       input.data(), compare_output.data(), gamma.data(),
      beta.data(),
          //       mean.data(), variance.data(), xhcl::format_tag::NCHW,
          //       {32, C, 256, 32});
          // });
          // int cnt = 0;
          b.run("batch_normal_sycl", [&]() {
            // cnt++;
            normal.run();
            // std::cout << "demo11111111111111\n";
          });
      handle.sync();
      // printf("====Demo cnt = %d, cnt_cudnn = %d\n",cnt,cnt_cudnn);

      handle.destroy();
    }
  }
}
#endif

#ifdef BATCHNORMAL_NHWC_FP16
TEST_CASE("testing batchnormal&cudnn NHWC half") {
  for (auto dimSize : testSizes) {
    int64_t size = dimSize[0] * dimSize[1] * dimSize[2] * dimSize[3];
    SUBCASE(("test_size is :" + std::to_string(size * 2 / 1024 / 1024) + "MB")
                .c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;

      b.title("batchnormal size :" + std::to_string(size * 2 / 1024 / 1024) +
              " MB")
          .unit("half")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<half> input(size, 0.0f);
      // while (input.size() < size) {
      //   input.push_back(rng());
      // }
      cpu_base::random_vector(input, 1);
      int64_t C = dimSize[1];
      std::vector<half> output(size, 0.0f);
      std::vector<half> compare_output(size, 0.0f);
      std::vector<float> gamma(C, 1.0f);
      std::vector<float> beta(C, 0.0f);
      std::vector<float> mean(C, 0.0f);
      std::vector<float> variance(C, 0.0f);
      // auto input_desc =
      //     xhcl::buffer::desc({dimSize[0], C, dimSize[2], dimSize[3]},
      //                           xhcl::type::FP16,
      //                           xhcl::format_tag::NHWC);
      // auto output_desc =
      //     xhcl::buffer::desc({dimSize[0], C, dimSize[2], dimSize[3]},
      //                           xhcl::type::FP16,
      //                           xhcl::format_tag::NHWC);
      // auto gamma_desc = xhcl::buffer::desc({1, C, 1, 1},
      // xhcl::type::FP32,
      //                                         xhcl::format_tag::NHWC);
      // auto beta_desc = xhcl::buffer::desc({1, C, 1, 1},
      // xhcl::type::FP32,
      //                                        xhcl::format_tag::NHWC);
      // auto mean_desc = xhcl::buffer::desc({1, C, 1, 1},
      // xhcl::type::FP32,
      //                                        xhcl::format_tag::NHWC);
      // auto var_desc = xhcl::buffer::desc({1, C, 1, 1},
      // xhcl::type::FP32,
      //                                       xhcl::format_tag::NHWC);

      // auto input_mem = xhcl::buffer(handle, input.data(), input_desc);
      // auto output_mem = xhcl::buffer(handle, output.data(), output_desc);
      // auto gamma_mem = xhcl::buffer(handle, gamma.data(), gamma_desc);
      // auto beta_mem = xhcl::buffer(handle, beta.data(), beta_desc);
      // auto mean_mem = xhcl::buffer(handle, mean.data(), mean_desc);
      // auto var_mem = xhcl::buffer(handle, variance.data(), var_desc);

      // xhcl::ops::normalization::desc normal_desc(
      //     handle, xhcl::op_t::batch_norm, input_desc, output_desc,
      //     gamma_desc, beta_desc, mean_desc, var_desc);
      // xhcl::ops::normalization normal(normal_desc);
      auto i_tensor = xhcl::tensor(
          handle, input.data(), {dimSize[0], C, dimSize[2], dimSize[3]},
          xhcl::type::FP16, xhcl::format_tag::NHWC);
      auto o_tensor = xhcl::tensor(
          handle, output.data(), {dimSize[0], C, dimSize[2], dimSize[3]},
          xhcl::type::FP16, xhcl::format_tag::NHWC);
      auto g_tensor =
          xhcl::tensor(handle, gamma.data(), {1, C, 1, 1},
                          xhcl::type::FP32, xhcl::format_tag::NHWC);
      auto b_tensor =
          xhcl::tensor(handle, beta.data(), {1, C, 1, 1},
                          xhcl::type::FP32, xhcl::format_tag::NHWC);
      auto m_tensor =
          xhcl::tensor(handle, mean.data(), {1, C, 1, 1},
                          xhcl::type::FP32, xhcl::format_tag::NHWC);
      auto v_tensor =
          xhcl::tensor(handle, variance.data(), {1, C, 1, 1},
                          xhcl::type::FP32, xhcl::format_tag::NHWC);

      xhcl::ops::normalization normal(handle, xhcl::op_t::batch_norm,
                                         i_tensor, o_tensor, g_tensor, b_tensor,
                                         m_tensor, v_tensor);
      // float alpha = 1.0;
      // float beta = 0;
#ifdef CUDNN_BENCHMARK
      cudnn_benchmark::cudnn_common cudnn_common;
      cudnn_common.format = CUDNN_TENSOR_NHWC;
      cudnn_benchmark::cudnn_init<half>(cudnn_common, dimSize[0], C, dimSize[2],
                                        dimSize[3], input.data(), nullptr);
      float *d_scale, *d_bias, *d_runningMean, *d_runningVariance, *d_savedMean,
          *d_savedInvVariance;
      CUDA_CALL(cudaMalloc(&d_scale, C * sizeof(float)));
      CUDA_CALL(cudaMalloc(&d_bias, C * sizeof(float)));
      CUDA_CALL(cudaMalloc(&d_runningMean, C * sizeof(float)));
      CUDA_CALL(cudaMalloc(&d_runningVariance, C * sizeof(float)));
      CUDA_CALL(cudaMalloc(&d_savedMean, C * sizeof(float)));
      CUDA_CALL(cudaMalloc(&d_savedInvVariance, C * sizeof(float)));
      CUDA_CALL(cudaMemcpy(d_runningMean, mean.data(), C * sizeof(float),
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMemcpy(d_runningVariance, variance.data(),
                           C * sizeof(float), cudaMemcpyHostToDevice));

      cudnnTensorDescriptor_t bnScaleBiasMeanVarDesc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&bnScaleBiasMeanVarDesc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(bnScaleBiasMeanVarDesc,
                                            CUDNN_TENSOR_NHWC, CUDNN_DATA_FLOAT,
                                            1, C, 1, 1));

      float alpha = 1.0f;
      float beta_ = 0.0f;
      float epsilon = 1e-5;
      // int cnt_cudnn = 0;
      b.run("batchnormal_cudnn_gpu_fp32", [&]() {
        // cnt_cudnn++;
        cudnn_benchmark::batchnormal(
            cudnn_common, bnScaleBiasMeanVarDesc, d_scale, d_bias,
            d_runningMean, d_runningVariance, d_savedMean, d_savedInvVariance,
            &alpha, &beta_, epsilon);
      });

      CUDNN_CALL(cudnnDestroyTensorDescriptor(bnScaleBiasMeanVarDesc));
      CUDA_CALL(cudaFree(d_scale));
      CUDA_CALL(cudaFree(d_bias));
      CUDA_CALL(cudaFree(d_runningMean));
      CUDA_CALL(cudaFree(d_runningVariance));
      CUDA_CALL(cudaFree(d_savedMean));
      CUDA_CALL(cudaFree(d_savedInvVariance));
      cudnn_benchmark::cudnn_release(cudnn_common);
#endif
#ifdef CPU_BENCHMARK
      b.run("batchnormal_cpu_fp32", [&]() {
        cpu_base::batch_normal(input, output, gamma, beta, mean, variance,
                               xhcl::format_tag::NHWC, dimSize);
      });
#endif

      b.run("batch_normal_sycl", [&]() {
        // cnt++;
        normal.run();
        // std::cout << "demo11111111111111\n";
      });
      handle.sync();
      // printf("====Demo cnt = %d, cnt_cudnn = %d\n",cnt,cnt_cudnn);

      handle.destroy();
    }
  }
}
#endif
