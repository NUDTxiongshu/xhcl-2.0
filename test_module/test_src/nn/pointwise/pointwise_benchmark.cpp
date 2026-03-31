#include "doctest.h"
#include "nanobench.h"
#include "test_module_common.hpp"

extern int32_t warmup;
extern int32_t epochs;

TEST_CASE("testing fast pointwise fp32") {
  std::vector<int64_t> test_shape = {1, 256, 128, 128};
  int64_t size = 1;
  for (int j = 0; j < test_shape.size(); j++) {
    size *= test_shape[j];
  }
  int64_t N = test_shape[0];
  int64_t C = test_shape[1];
  int64_t H = test_shape[2];
  int64_t W = test_shape[3];

  std::string test_info;

  test_info = "PointWise TEST";
  std::string per_dims_size = "[" + std::to_string(N) + ", " +
                              std::to_string(C) + ", " + std::to_string(H) +
                              ", " + std::to_string(W) + "]";

  std::vector<float> input0(size, 1.0f);
  std::vector<float> input1(size, 1.0f);
  test_base::random_vector(input0);
  test_base::random_vector(input1);

  std::vector<float> output(size, 0.0f);
  std::vector<float> compare_output(size, 0.0f);

  float alpha1 = 1.0f;
  float alpha2 = 1.0f;
  float beta = 0.0f;

#ifdef CUDNN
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

  float *d_input_l, *d_input_r, *d_output;
  CUDA_CALL(cudaMalloc(&d_input_l, size * sizeof(float)));
  CUDA_CALL(cudaMemcpy(d_input_l, input0.data(), size * sizeof(float),
                       cudaMemcpyHostToDevice));

  CUDA_CALL(cudaMalloc(&d_output, size * sizeof(float)));

  // 激活函数描述符
  cudnnOpTensorDescriptor_t elementwiseDesc;
  cudnnOpTensorOp_t cudnn_elementwise_mode;
  cudnn_elementwise_mode = CUDNN_OP_TENSOR_ADD;
  CUDA_CALL(cudaMalloc(&d_input_r, size * sizeof(float)));
  CUDA_CALL(cudaMemcpy(d_input_r, input1.data(), size * sizeof(float),
                       cudaMemcpyHostToDevice));

  CUDNN_CALL(cudnnCreateOpTensorDescriptor(&elementwiseDesc));
  CUDNN_CALL(cudnnSetOpTensorDescriptor(elementwiseDesc, cudnn_elementwise_mode,
                                        CUDNN_DATA_FLOAT,
                                        CUDNN_NOT_PROPAGATE_NAN));

  CUDNN_CALL(cudnnOpTensor(cudnnHandle,
                           elementwiseDesc,  // 操作类型
                           &alpha1,          // 缩放因子 alpha
                           inputDesc, d_input_l,  // 第一个输入张量和描述符
                           &alpha2,               // 缩放因子 alpha
                           inputDesc, d_input_r,  // 第二个输入张量和描述符
                           &beta,                 // 缩放因子 bera
                           outputDesc, d_output));  // 输出张量和描述符
  cudaDeviceSynchronize();
  // 将结果复制回主机内存
  CUDA_CALL(cudaMemcpy(compare_output.data(), d_output, size * sizeof(float),
                       cudaMemcpyDeviceToHost));

#endif

  xhcl::handle handle;

  xhcl::format_tag format = xhcl::format_tag::NCHW;

  xhcl::tensor input0_tensor =
      xhcl::tensor(handle, {1, 1, 1, size}, xhcl::type::FP32, format);
  xhcl::tensor input1_tensor =
      xhcl::tensor(handle, {1, 1, 1, size}, xhcl::type::FP32, format);
  xhcl::tensor output_tensor =
      xhcl::tensor(handle, {1, 1, 1, size}, xhcl::type::FP32, format);

  xhcl::memcpy_h2d(input0.data(), input0_tensor);
  xhcl::memcpy_h2d(input1.data(), input1_tensor);

  xhcl::ops::elementwise add(handle, xhcl::op_t::add, input0_tensor,
                                input1_tensor, output_tensor);

  add.run();
  handle.sync();
  xhcl::memcpy_d2h(output_tensor, output.data());
  CHECK(test_base::ApproxEqual<float>(compare_output, output, 1E-6));

#ifdef HIP
/*TODO*/
#endif

#ifdef VENDOR1
/*TODO*/
#endif

#ifdef VENDOR2
/*TODO*/
#endif

#ifdef VENDOR3
/*TODO*/
#endif

#ifdef BENCHMARK
  ankerl::nanobench::Bench b;
  b.title(test_info + per_dims_size)
      .unit("float")
      .warmup(warmup)
      .epochs(epochs)
      .relative(true)
      .epochIterations(200);
  b.performanceCounters(true);

#ifdef CUDNN
  b.run("pointwise_cudnn_fp32", [&]() {
    CUDNN_CALL(cudnnOpTensor(cudnnHandle,
                             elementwiseDesc,  // 操作类型
                             &alpha1,          // 缩放因子 alpha
                             inputDesc, d_input_l,  // 第一个输入张量和描述符
                             &alpha2,               // 缩放因子 alpha
                             inputDesc, d_input_r,  // 第二个输入张量和描述符
                             &beta,                 // 缩放因子 bera
                             outputDesc, d_output));  // 输出张量和描述符
    cudaDeviceSynchronize();
  });

  // 清理资源
  CUDA_CALL(cudaFree(d_input_l));
  CUDA_CALL(cudaFree(d_input_r));
  CUDA_CALL(cudaFree(d_output));
  CUDNN_CALL(cudnnDestroyOpTensorDescriptor(elementwiseDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
  CUDNN_CALL(cudnnDestroy(cudnnHandle));
#endif

#ifdef HIP
/*TODO*/
#endif

#ifdef VENDOR1
/*TODO*/
#endif

#ifdef VENDOR2
/*TODO*/
#endif

#ifdef VENDOR3
/*TODO*/
#endif

  b.run("pointwise_sycl_fp32", [&]() {
    add.run();
    handle.sync();
  });
#endif
}
