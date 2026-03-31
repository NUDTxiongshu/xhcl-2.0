
#include "doctest.h"
#include "nanobench.h"
#include "test_module_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int64_t> testSizes;

template <typename T>
void axpy_cpu(std::vector<T> &input0, std::vector<T> &input1, T alpha) {
  for (int i = 0; i < input0.size(); i++) {
    input1[i] = input0[i] * alpha + input1[i];
  }
}

#define AXPY_FP32
#define AXPY_FP16

#ifdef AXPY_FP32
TEST_CASE("testing axpy fp32") {
  for (int shape_idx = 0; shape_idx < testSizes.size(); shape_idx++) {
    auto asize = testSizes[shape_idx];
    auto size = asize / 2;
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      std::vector<float> input0(size, 0.0f);
      std::vector<float> input1(size, 0.0f);
      test_base::random_vector(input0);
      test_base::random_vector(input1);
      float alpha1 = 1.0f;
      float alpha2 = 1.0f;
      float beta = 0.0f;
#ifdef CUDNN
      std::vector<float> axpy_input(1, 1.5f);
      cudnnHandle_t cudnn_handle;
      CUDNN_CALL(cudnnCreate(&cudnn_handle));
      cudnnTensorDescriptor_t input_desc, axpy_value_desc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&input_desc));
      CUDNN_CALL(cudnnCreateTensorDescriptor(&axpy_value_desc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(input_desc, CUDNN_TENSOR_NCHW,
                                            CUDNN_DATA_FLOAT, 1, 1, 1, size));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(axpy_value_desc, CUDNN_TENSOR_NCHW,
                                            CUDNN_DATA_FLOAT, 1, 1, 1, 1));

      float *d_input0, *d_axpy, *d_input1;
      CUDA_CALL(cudaMalloc(&(d_input0), size * sizeof(float)));
      CUDA_CALL(cudaMemcpy(d_input0, input0.data(), size * sizeof(float),
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMalloc(&(d_axpy), 1 * sizeof(float)));
      CUDA_CALL(cudaMemcpy(d_axpy, axpy_input.data(), 1 * sizeof(float),
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMalloc(&(d_input1), size * sizeof(float)));
      CUDA_CALL(cudaMemcpy(d_input1, input1.data(), size * sizeof(float),
                           cudaMemcpyHostToDevice));

      cudnnOpTensorDescriptor_t mul_desc;
      CUDNN_CALL(cudnnCreateOpTensorDescriptor(&mul_desc));
      CUDNN_CALL(cudnnSetOpTensorDescriptor(mul_desc, CUDNN_OP_TENSOR_MUL,
                                            CUDNN_DATA_FLOAT,
                                            CUDNN_NOT_PROPAGATE_NAN));
      cudnnOpTensorDescriptor_t add_desc;
      CUDNN_CALL(cudnnCreateOpTensorDescriptor(&add_desc));
      CUDNN_CALL(cudnnSetOpTensorDescriptor(add_desc, CUDNN_OP_TENSOR_ADD,
                                            CUDNN_DATA_FLOAT,
                                            CUDNN_NOT_PROPAGATE_NAN));
#endif

      float axpy_value = 2.0f;
      void *alpha = static_cast<void *>(&axpy_value);
      std::vector<float> compare_output = input1;
      axpy_cpu(input0, compare_output, axpy_value);

      xhcl::handle handle;
      auto input0_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP32, xhcl::format_tag::DEFAULT);
      auto input1_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP32, xhcl::format_tag::DEFAULT);
      xhcl::memcpy_h2d(input0.data(), input0_tensor);
      xhcl::memcpy_h2d(input1.data(), input1_tensor);
      xhcl::ops::elementwise axpy(handle, xhcl::op_t::axpy, input0_tensor,
                                     input1_tensor, alpha);
      axpy.run();
      handle.sync();
      xhcl::memcpy_d2h(input1_tensor, input1.data());

      if (shape_idx == 0) {
        CHECK(test_base::ApproxEqual<float>(compare_output, input1, 1E-4));
      }
#ifdef BENCHMARK
      ankerl::nanobench::Bench b;
      std::string data_str = test_base::data_size_calc(size, sizeof(float));
      b.title("element num: " + std::to_string(size) + data_str)
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

#ifdef CUDNN
      b.run("axpy_cudnn_gpu_fp32", [&]() {
        CUDNN_CALL(cudnnOpTensor(cudnn_handle, mul_desc, &alpha1, input_desc,
                                 d_input0, &alpha2, axpy_value_desc, d_axpy,
                                 &beta, input_desc, d_input0));
        CUDNN_CALL(cudnnOpTensor(cudnn_handle, add_desc, &alpha1, input_desc,
                                 d_input1, &alpha2, input_desc, d_input0, &beta,
                                 input_desc, d_input1));
      });

      CUDNN_CALL(cudnnDestroyOpTensorDescriptor(mul_desc));
      CUDNN_CALL(cudnnDestroyOpTensorDescriptor(add_desc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(input_desc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(axpy_value_desc));
      CUDNN_CALL(cudnnDestroy(cudnn_handle));
      CUDA_CALL(cudaFree(d_input0));
      CUDA_CALL(cudaFree(d_input1));
      CUDA_CALL(cudaFree(d_axpy));
#endif
      b.run("axpy_sycl_gpu_fp32", [&]() {
        axpy.run();
        handle.sync();
      });

#endif
      handle.destroy();
    }
  }
}
#endif

#ifdef AXPY_FP16
TEST_CASE("testing axpy fp16") {
  for (int shape_idx = 0; shape_idx < testSizes.size(); shape_idx++) {
    auto asize = testSizes[shape_idx];
    auto size = asize / 2;
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      half alpha1 = 1.0f;
      half alpha2 = 1.0f;
      half beta = 0.0f;
      std::vector<half> input0(size, 0.0f);
      std::vector<half> input1(size, 0.0f);
      test_base::random_vector(input0);
      test_base::random_vector(input1);
#ifdef CUDNN
      std::vector<half> axpy_input(1, 1.5f);
      cudnnHandle_t cudnn_handle;
      CUDNN_CALL(cudnnCreate(&cudnn_handle));
      cudnnTensorDescriptor_t input_desc, axpy_value_desc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&input_desc));
      CUDNN_CALL(cudnnCreateTensorDescriptor(&axpy_value_desc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(input_desc, CUDNN_TENSOR_NCHW,
                                            CUDNN_DATA_FLOAT, 1, 1, 1, size));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(axpy_value_desc, CUDNN_TENSOR_NCHW,
                                            CUDNN_DATA_FLOAT, 1, 1, 1, 1));

      half *d_input0, *d_axpy, *d_input1;
      CUDA_CALL(cudaMalloc(&(d_input0), size * sizeof(half)));
      CUDA_CALL(cudaMemcpy(d_input0, input0.data(), size * sizeof(half),
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMalloc(&(d_axpy), 1 * sizeof(half)));
      CUDA_CALL(cudaMemcpy(d_axpy, axpy_input.data(), 1 * sizeof(half),
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMalloc(&(d_input1), size * sizeof(half)));
      CUDA_CALL(cudaMemcpy(d_input1, input1.data(), size * sizeof(half),
                           cudaMemcpyHostToDevice));

      cudnnOpTensorDescriptor_t mul_desc;
      CUDNN_CALL(cudnnCreateOpTensorDescriptor(&mul_desc));
      CUDNN_CALL(cudnnSetOpTensorDescriptor(mul_desc, CUDNN_OP_TENSOR_MUL,
                                            CUDNN_DATA_FLOAT,
                                            CUDNN_NOT_PROPAGATE_NAN));
      cudnnOpTensorDescriptor_t add_desc;
      CUDNN_CALL(cudnnCreateOpTensorDescriptor(&add_desc));
      CUDNN_CALL(cudnnSetOpTensorDescriptor(add_desc, CUDNN_OP_TENSOR_ADD,
                                            CUDNN_DATA_FLOAT,
                                            CUDNN_NOT_PROPAGATE_NAN));
#endif

      half axpy_value = 2.0f;
      void *alpha = static_cast<void *>(&axpy_value);
      std::vector<half> compare_output = input1;
      axpy_cpu(input0, compare_output, axpy_value);

      xhcl::handle handle;
      auto input0_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP16, xhcl::format_tag::DEFAULT);
      auto input1_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP16, xhcl::format_tag::DEFAULT);
      xhcl::memcpy_h2d(input0.data(), input0_tensor);
      xhcl::memcpy_h2d(input1.data(), input1_tensor);
      xhcl::ops::elementwise axpy(handle, xhcl::op_t::axpy, input0_tensor,
                                     input1_tensor, alpha);
      axpy.run();
      handle.sync();
      xhcl::memcpy_d2h(input1_tensor, input1.data());
      if (shape_idx == 0) {
        CHECK(test_base::ApproxEqual<half>(compare_output, input1, 1E-3));
      }
#ifdef BENCHMARK
      ankerl::nanobench::Bench b;
      std::string data_str = test_base::data_size_calc(size, sizeof(half));
      b.title("element num: " + std::to_string(size) + data_str)
          .unit("half")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

#ifdef CUDNN
      b.run("axpy_cudnn_gpu_fp16", [&]() {
        CUDNN_CALL(cudnnOpTensor(cudnn_handle, mul_desc, &alpha1, input_desc,
                                 d_input0, &alpha2, axpy_value_desc, d_axpy,
                                 &beta, input_desc, d_input0));
        CUDNN_CALL(cudnnOpTensor(cudnn_handle, add_desc, &alpha1, input_desc,
                                 d_input1, &alpha2, input_desc, d_input0, &beta,
                                 input_desc, d_input1));
      });

      CUDNN_CALL(cudnnDestroyOpTensorDescriptor(mul_desc));
      CUDNN_CALL(cudnnDestroyOpTensorDescriptor(add_desc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(input_desc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(axpy_value_desc));
      CUDNN_CALL(cudnnDestroy(cudnn_handle));
      CUDA_CALL(cudaFree(d_input0));
      CUDA_CALL(cudaFree(d_input1));
      CUDA_CALL(cudaFree(d_axpy));
#endif
      b.run("axpy_sycl_gpu_fp16", [&]() {
        axpy.run();
        handle.sync();
      });

#endif
      handle.destroy();
    }
  }
}
#endif
