#include "benchmark_common.hpp"

#define ADDMUL_TEST_CASE

extern int32_t warmup;
extern int32_t epochs;

extern std::vector<int32_t> testSizes;

#ifdef ADDMUL_TEST_CASE
TEST_CASE("testing addcmul&cudnn NCHW") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size * 4 / 1024 / 1024) + "MB")
                .c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;

      b.title("addcmul size :" + std::to_string(size * 4 / 1024 / 1024) + " MB")
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<float> input0;
      std::vector<float> input1;
      std::vector<float> input2;
      while (input0.size() < size) {
        input0.push_back(rng());
        input1.push_back(rng());
        input2.push_back(rng());
      }

      std::vector<float> output(size, 0.0f);
      float value = 1.0f;
      auto i0_tensor =
          xhcl::tensor(handle, input0.data(), {1, 1, 1, size},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);
      auto o_tensor =
          xhcl::tensor(handle, output.data(), {1, 1, 1, size},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);
      auto i1_tensor =
          xhcl::tensor(handle, input1.data(), {1, 1, 1, size},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);
      auto i2_tensor =
          xhcl::tensor(handle, input2.data(), {1, 1, 1, size},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);

      xhcl::ops::fusion fusion(handle, xhcl::op_t::addcmul, i0_tensor,
                                  i1_tensor, i2_tensor, o_tensor);
      // float alpha = 1.0;
      // float beta = 0;
#ifdef CUDNN_BENCHMARK
      cudnnHandle_t cudnnHandle;
      CUDNN_CALL(cudnnCreate(&cudnnHandle));

      auto cudnn_data_type = CUDNN_DATA_FLOAT;

      // 创建和设置输入和输出张量描述符
      cudnnTensorDescriptor_t inputDesc, outputDesc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                            cudnn_data_type, 1, 1, 1, size));

      CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NCHW,
                                            cudnn_data_type, 1, 1, 1, size));
      float *d_input0, *d_input1, *d_input2, *d_output_t, *d_output;

      CUDA_CALL(cudaMalloc(&d_input0, size * sizeof(float)));
      CUDA_CALL(cudaMemcpy(d_input0, input0.data(), size * sizeof(float),
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMalloc(&d_input1, size * sizeof(float)));
      CUDA_CALL(cudaMemcpy(d_input1, input1.data(), size * sizeof(float),
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMalloc(&d_input2, size * sizeof(float)));
      CUDA_CALL(cudaMemcpy(d_input2, input2.data(), size * sizeof(float),
                           cudaMemcpyHostToDevice));

      CUDA_CALL(cudaMalloc(&d_output_t, size * sizeof(float)));
      CUDA_CALL(cudaMalloc(&d_output, size * sizeof(float)));

      // 激活函数描述符
      cudnnOpTensorDescriptor_t elementwiseDesc1;
      cudnnOpTensorDescriptor_t elementwiseDesc2;
      cudnnOpTensorOp_t cudnn_elementwise_mode1;
      cudnnOpTensorOp_t cudnn_elementwise_mode2;

      cudnn_elementwise_mode1 = CUDNN_OP_TENSOR_MUL;
      cudnn_elementwise_mode2 = CUDNN_OP_TENSOR_ADD;

      CUDNN_CALL(cudnnCreateOpTensorDescriptor(&elementwiseDesc1));
      CUDNN_CALL(cudnnSetOpTensorDescriptor(
          elementwiseDesc1, cudnn_elementwise_mode1, CUDNN_DATA_FLOAT,
          CUDNN_NOT_PROPAGATE_NAN));
      CUDNN_CALL(cudnnCreateOpTensorDescriptor(&elementwiseDesc2));
      CUDNN_CALL(cudnnSetOpTensorDescriptor(
          elementwiseDesc2, cudnn_elementwise_mode2, CUDNN_DATA_FLOAT,
          CUDNN_NOT_PROPAGATE_NAN));

      float alpha1 = 1.0f;
      float alpha2 = 0.0f;
      float beta = 0;
      // int cnt_cudnn = 0;
      b.run("addcmul_cudnn_gpu_fp32", [&]() {
        // cnt_cudnn++;
        cudnn_benchmark::fusion_addcmul(
            cudnnHandle, elementwiseDesc1, elementwiseDesc2, &alpha1, &alpha2,
            inputDesc, d_input0, d_input1, d_input2, d_output_t, d_output,
            &beta, outputDesc);
      });
      // 将结果复制回主机内存
      CUDA_CALL(cudaMemcpy(output.data(), d_output, size * sizeof(float),
                           cudaMemcpyDeviceToHost));

      // 清理资源
      CUDA_CALL(cudaFree(d_input0));
      CUDA_CALL(cudaFree(d_input1));
      CUDA_CALL(cudaFree(d_input2));
      CUDA_CALL(cudaFree(d_output_t));
      CUDA_CALL(cudaFree(d_output));
      CUDNN_CALL(cudnnDestroyOpTensorDescriptor(elementwiseDesc1));
      CUDNN_CALL(cudnnDestroyOpTensorDescriptor(elementwiseDesc2));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
      CUDNN_CALL(cudnnDestroy(cudnnHandle));
#endif
#ifdef CPU_BENCHMARK
      b.run("addcmul_cudnn_cpu_fp32",
            [&]() { cpu_base::add(input0, input1, compare_output); });
#endif
      b.run("addcmul_cudnn_sycl_fp32", [&]() {
        // cnt++;
        fusion.run();
        // std::cout << "demo11111111111111\n";
      });
      handle.sync();
      // printf("====Demo cnt = %d, cnt_cudnn = %d\n",cnt,cnt_cudnn);

      handle.destroy();
    }
  }
}

#endif
