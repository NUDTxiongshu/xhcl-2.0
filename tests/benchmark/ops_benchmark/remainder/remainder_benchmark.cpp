#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<std::vector<xhcl::dim>> testShape0;
extern std::vector<std::vector<xhcl::dim>> testShape1;

#define REMAINDER_FP32

#ifdef REMAINDER_FP32
TEST_CASE("testing remainder fp32") {
  for (int i = 0; i < testShape0.size(); i++) {
    auto shape0 = testShape0[i];
    auto shape1 = testShape1[i];
    // auto shape1 = testShape1[0];
    auto size0 = shape0[0] * shape0[1] * shape0[2] * shape0[3];
    auto size1 = shape1[0] * shape1[1] * shape1[2] * shape1[3];
    SUBCASE(("test_size is :" + std::to_string(size0)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size0, sizeof(float));
      b.title("remainder size :" + std::to_string(size0) + data_str)
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      std::vector<float> input0(size0, 1.0f);
      std::vector<float> input1(size1, 1.0f);
      std::vector<float> output(size0, 0.0f);
      cpu_base::random_vector(input0, 10);
      cpu_base::random_vector(input1, 10);

      xhcl::handle handle;
      xhcl::op_t runway = xhcl::op_t::forward;
      auto input0_tensor = xhcl::tensor(handle, shape0, xhcl::type::FP32,
                                        xhcl::format_tag::NCHW);
      auto input1_tensor = xhcl::tensor(handle, shape1, xhcl::type::FP32,
                                        xhcl::format_tag::NCHW);
      auto output_tensor = xhcl::tensor(handle, shape0, xhcl::type::FP32,
                                        xhcl::format_tag::NCHW);
      xhcl::memcpy_h2d(input0.data(), input0_tensor);
      xhcl::memcpy_h2d(input1.data(), input1_tensor);

      // xhcl::handle handle;
      //   auto input0_buffer_desc = xhcl::buffer::desc(
      //       shape0, xhcl::type::FP32, xhcl::format_tag::NCHW);
      //   auto input1_buffer_desc = xhcl::buffer::desc(
      //       shape1, xhcl::type::FP32, xhcl::format_tag::NCHW);
      //   auto output_buffer_desc = xhcl::buffer::desc(
      //       shape0, xhcl::type::FP32, xhcl::format_tag::NCHW);
      //   auto input0_buffer =
      //       xhcl::buffer(handle, input0.data(), input0_buffer_desc);
      //   auto input1_buffer =
      //       xhcl::buffer(handle, input1.data(), input1_buffer_desc);
      //   auto output_buffer =
      //       xhcl::buffer(handle, output.data(), output_buffer_desc);

      std::vector<float> compare_output(size0, 0.0f);
#ifdef CUDNN_BENCHMARK
      cudnnHandle_t cudnnHandle;
      CUDNN_CALL(cudnnCreate(&cudnnHandle));
      cudnnTensorDescriptor_t inputDesc, outputDesc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                            CUDNN_DATA_FLOAT, shape1[0],
                                            shape1[1], shape1[2], shape1[3]));
      CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NCHW,
                                            CUDNN_DATA_FLOAT, shape0[0],
                                            shape0[1], shape0[2], shape0[3]));

      void *d_input0, *d_input1, *d_output;
      CUDA_CALL(cudaMalloc(&d_input0, size0 * sizeof(float)));
      CUDA_CALL(cudaMemcpy(d_input0, input0.data(), size0 * sizeof(float),
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMalloc(&d_input1, size1 * sizeof(float)));
      CUDA_CALL(cudaMemcpy(d_input1, input1.data(), size1 * sizeof(float),
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMalloc(&d_output, size0 * sizeof(float)));

      cudnnOpTensorDescriptor_t remainder_desc0, remainder_desc1;
      CUDNN_CALL(cudnnCreateOpTensorDescriptor(&remainder_desc0));
      CUDNN_CALL(cudnnCreateOpTensorDescriptor(&remainder_desc1));
      CUDNN_CALL(cudnnSetOpTensorDescriptor(
          remainder_desc0, CUDNN_OP_TENSOR_MUL, CUDNN_DATA_FLOAT,
          CUDNN_NOT_PROPAGATE_NAN));
      CUDNN_CALL(cudnnSetOpTensorDescriptor(
          remainder_desc1, CUDNN_OP_TENSOR_MUL, CUDNN_DATA_FLOAT,
          CUDNN_NOT_PROPAGATE_NAN));

      float alpha1 = 1.0f;  // 用于计算平均值
      float alpha2 = 1.0f;
      float beta = 0.0f;
      size_t memcpy_size = size0 * sizeof(float);

      b.run("remainder_cudnn_gpu_fp32", [&]() {
        cudnn_benchmark::remainder(cudnnHandle, d_input0, d_input1, inputDesc,
                                   d_output, outputDesc, memcpy_size,
                                   remainder_desc0, remainder_desc1, &alpha1,
                                   &alpha2, &beta);
      });

      CUDA_CALL(cudaFree(d_input0));
      CUDA_CALL(cudaFree(d_input1));
      CUDA_CALL(cudaFree(d_output));
      CUDNN_CALL(cudnnDestroyOpTensorDescriptor(remainder_desc0));
      CUDNN_CALL(cudnnDestroyOpTensorDescriptor(remainder_desc1));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
      CUDNN_CALL(cudnnDestroy(cudnnHandle));

#endif
#ifdef CPU_BENCHMARK
      b.run("remainder_cpu_fp32", [&]() {
        cpu_base::remainder(input0, shape0, input1, shape1, compare_output);
      });
#endif
      xhcl::ops::remainder remainder(handle, runway, input0_tensor,
                                     input1_tensor, output_tensor);

      b.run("remainder_sycl_gpu_fp32", [&]() { remainder.run(); });

      //   b.run("remainder_sycl::usm_gpu_fp32", [&]() {
      //     xhcl::remainder(handle, input0_buffer, input1_buffer,
      //                        output_buffer);
      //   });
      //   handle.sync();
      //   xhcl::memcpy_d2h(output_buffer, compare_output.data());
      //   b.run("remainder_sycl::buffer_gpu_fp32", [&]() {
      //     xhcl::remainder(handle, input0_tensor, input1_tensor,
      //                        output_tensor);
      //   });
      //   handle.sync();
      //   xhcl::memcpy_d2h(output_tensor, output.data());

      //   input0_buffer.free();
      //   input1_buffer.free();
      //   output_buffer.free();
      handle.destroy();
    }
  }
}
#endif
