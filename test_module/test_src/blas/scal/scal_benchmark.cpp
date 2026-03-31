
#include "doctest.h"
#include "nanobench.h"
#include "test_module_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int64_t> testSizes;

#define SCAL_FP32
#define SCAL_FP16

#ifdef SCAL_FP32
TEST_CASE("testing scal fp32") {
  for (int shape_idx = 0; shape_idx < testSizes.size(); shape_idx++) {
    auto asize = testSizes[shape_idx];
    auto size = asize / 2;
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      float alpha1 = 1.0f;  // 用于计算平均值
      float alpha2 = 1.0f;
      float beta = 0.0f;
      std::vector<float> input(size, 0.0f);
      test_base::random_vector(input, 10);
      std::vector<float> compare_output = input;
      float scal_value = 1.5f;

#ifdef CUDNN
      std::vector<float> scal_input(1, 1.5f);
      cudnnHandle_t cudnn_handle;
      CUDNN_CALL(cudnnCreate(&cudnn_handle));
      cudnnTensorDescriptor_t input_desc, scal_value_desc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&input_desc));
      CUDNN_CALL(cudnnCreateTensorDescriptor(&scal_value_desc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(input_desc, CUDNN_TENSOR_NCHW,
                                            CUDNN_DATA_FLOAT, 1, 1, 1, size));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(scal_value_desc, CUDNN_TENSOR_NCHW,
                                            CUDNN_DATA_FLOAT, 1, 1, 1, 1));
      float *d_input, *d_scal;
      CUDA_CALL(cudaMalloc(&(d_input), size * sizeof(float)));
      CUDA_CALL(cudaMemcpy(d_input, input.data(), size * sizeof(float),
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMalloc(&(d_scal), 1 * sizeof(float)));
      CUDA_CALL(cudaMemcpy(d_scal, scal_input.data(), 1 * sizeof(float),
                           cudaMemcpyHostToDevice));

      cudnnOpTensorDescriptor_t scal_desc;
      CUDNN_CALL(cudnnCreateOpTensorDescriptor(&scal_desc));
      CUDNN_CALL(cudnnSetOpTensorDescriptor(scal_desc, CUDNN_OP_TENSOR_MUL,
                                            CUDNN_DATA_FLOAT,
                                            CUDNN_NOT_PROPAGATE_NAN));
      CUDNN_CALL(cudnnOpTensor(cudnn_handle, scal_desc, &alpha1, input_desc,
                               d_input, &alpha2, scal_value_desc, d_scal, &beta,
                               input_desc, d_input));
      cudaDeviceSynchronize();

      CUDA_CALL(cudaMemcpy(compare_output.data(), d_input, size * sizeof(float),
                           cudaMemcpyDeviceToHost));
#endif

      xhcl::handle handle;
      void* alpha = static_cast<void*>(&scal_value);
      auto input_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP32, xhcl::format_tag::DEFAULT);
      xhcl::memcpy_h2d(input.data(), input_tensor);
      xhcl::ops::elementwise scal(handle, xhcl::op_t::scal, input_tensor,
                                     alpha);
      scal.run();
      handle.sync();
      xhcl::memcpy_d2h(input_tensor, input.data());

      if (shape_idx == 0) {
        CHECK(test_base::ApproxEqual<float>(compare_output, input, 1E-4));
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
      b.run("scal_cudnn_gpu_fp16", [&]() {
        CUDNN_CALL(cudnnOpTensor(cudnn_handle, scal_desc, &alpha1, input_desc,
                                 d_input, &alpha2, scal_value_desc, d_scal,
                                 &beta, input_desc, d_input));
        cudaDeviceSynchronize();
      });

      CUDNN_CALL(cudnnDestroyOpTensorDescriptor(scal_desc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(input_desc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(scal_value_desc));
      CUDNN_CALL(cudnnDestroy(cudnn_handle));
      CUDA_CALL(cudaFree(d_input));
      CUDA_CALL(cudaFree(d_scal));
#endif
      b.run("scal_sycl_gpu_fp16", [&]() {
        scal.run();
        handle.sync();
      });
#endif
      handle.destroy();
    }
  }
}
#endif

#ifdef SCAL_FP16
TEST_CASE("testing scal fp16") {
  for (int shape_idx = 0; shape_idx < testSizes.size(); shape_idx++) {
    auto asize = testSizes[shape_idx];
    auto size = asize / 2;
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      float alpha1 = 1.0f;  // 用于计算平均值
      float alpha2 = 1.0f;
      float beta = 0.0f;
      std::vector<half> input(size, 0.0f);
      test_base::random_vector(input, 10);
      std::vector<half> compare_output = input;
      half scal_value = 1.5f;

#ifdef CUDNN
      std::vector<half> scal_input(1, 1.5f);
      cudnnHandle_t cudnn_handle;
      CUDNN_CALL(cudnnCreate(&cudnn_handle));
      cudnnTensorDescriptor_t input_desc, scal_value_desc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&input_desc));
      CUDNN_CALL(cudnnCreateTensorDescriptor(&scal_value_desc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(input_desc, CUDNN_TENSOR_NCHW,
                                            CUDNN_DATA_HALF, 1, 1, 1, size));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(scal_value_desc, CUDNN_TENSOR_NCHW,
                                            CUDNN_DATA_HALF, 1, 1, 1, 1));
      half *d_input, *d_scal;
      CUDA_CALL(cudaMalloc(&(d_input), size * sizeof(half)));
      CUDA_CALL(cudaMemcpy(d_input, input.data(), size * sizeof(half),
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMalloc(&(d_scal), 1 * sizeof(half)));
      CUDA_CALL(cudaMemcpy(d_scal, scal_input.data(), 1 * sizeof(half),
                           cudaMemcpyHostToDevice));

      cudnnOpTensorDescriptor_t scal_desc;
      CUDNN_CALL(cudnnCreateOpTensorDescriptor(&scal_desc));
      CUDNN_CALL(cudnnSetOpTensorDescriptor(scal_desc, CUDNN_OP_TENSOR_MUL,
                                            CUDNN_DATA_FLOAT,
                                            CUDNN_NOT_PROPAGATE_NAN));
      CUDNN_CALL(cudnnOpTensor(cudnn_handle, scal_desc, &alpha1, input_desc,
                               d_input, &alpha2, scal_value_desc, d_scal, &beta,
                               input_desc, d_input));
      cudaDeviceSynchronize();

      CUDA_CALL(cudaMemcpy(compare_output.data(), d_input, size * sizeof(half),
                           cudaMemcpyDeviceToHost));
#endif

      xhcl::handle handle;
      void* alpha = static_cast<void*>(&scal_value);
      auto input_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP16, xhcl::format_tag::DEFAULT);
      xhcl::memcpy_h2d(input.data(), input_tensor);
      xhcl::ops::elementwise scal(handle, xhcl::op_t::scal, input_tensor,
                                     alpha);
      scal.run();
      handle.sync();
      xhcl::memcpy_d2h(input_tensor, input.data());

      if (shape_idx == 0) {
        CHECK(test_base::ApproxEqual<half>(compare_output, input, 1E-4));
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
      b.run("scal_cudnn_gpu_fp16", [&]() {
        CUDNN_CALL(cudnnOpTensor(cudnn_handle, scal_desc, &alpha1, input_desc,
                                 d_input, &alpha2, scal_value_desc, d_scal,
                                 &beta, input_desc, d_input));
        cudaDeviceSynchronize();
      });

      CUDNN_CALL(cudnnDestroyOpTensorDescriptor(scal_desc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(input_desc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(scal_value_desc));
      CUDNN_CALL(cudnnDestroy(cudnn_handle));
      CUDA_CALL(cudaFree(d_input));
      CUDA_CALL(cudaFree(d_scal));
#endif
      b.run("scal_sycl_gpu_fp16", [&]() {
        scal.run();
        handle.sync();
      });
#endif
      handle.destroy();
    }
  }
}
#endif
