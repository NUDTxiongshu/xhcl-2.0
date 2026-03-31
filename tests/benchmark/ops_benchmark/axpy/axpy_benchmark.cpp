#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

TEST_CASE("testing axpy fp32") {
  for (auto asize : testSizes) {
    auto size = asize / 2;
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(float));
      b.title("element num: " + std::to_string(size) + data_str)
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<float> x(size, 0.0f);
      std::vector<float> y(size, 0.0f);
      cpu_base::random_vector(x);
      cpu_base::random_vector(y);
      float axpy_value = 1.5f;
      void* alpha = static_cast<void*>(&axpy_value);
      int incx = 1;
      int incy = 1;

      auto x_tensor = xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                                   xhcl::type::FP32, xhcl::format_tag::DEFAULT);
      auto y_tensor = xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                                   xhcl::type::FP32, xhcl::format_tag::DEFAULT);
      xhcl::memcpy_h2d(x.data(), x_tensor);
      xhcl::memcpy_h2d(y.data(), y_tensor);
      xhcl::ops::axpy axpy(handle, xhcl::op_t::forward, size, alpha, x_tensor,
                           incx, y_tensor, incy);

      std::vector<float> compare_y(size, 0.0f);
#ifdef CUDNN_BENCHMARK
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

      float *d_x, *d_axpy, *d_y;
      CUDA_CALL(cudaMalloc(&(d_x), size * sizeof(float)));
      CUDA_CALL(cudaMemcpy(d_x, x.data(), size * sizeof(float),
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMalloc(&(d_axpy), 1 * sizeof(float)));
      CUDA_CALL(cudaMemcpy(d_axpy, axpy_input.data(), 1 * sizeof(float),
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMalloc(&(d_y), size * sizeof(float)));
      CUDA_CALL(cudaMemcpy(d_y, y.data(), size * sizeof(float),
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

      float alpha1 = 1.0f;  // 用于计算平均值
      float alpha2 = 1.0f;
      float beta = 0.0f;

      b.run("axpy_cudnn_gpu_fp32", [&]() {
        CUDNN_CALL(cudnnOpTensor(cudnn_handle, mul_desc, &alpha1, input_desc,
                                 d_x, &alpha2, axpy_value_desc, d_axpy, &beta,
                                 input_desc, d_x));
        CUDNN_CALL(cudnnOpTensor(cudnn_handle, add_desc, &alpha1, input_desc,
                                 d_y, &alpha2, input_desc, d_x, &beta,
                                 input_desc, d_y));
      });

      CUDNN_CALL(cudnnDestroyOpTensorDescriptor(mul_desc));
      CUDNN_CALL(cudnnDestroyOpTensorDescriptor(add_desc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(input_desc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(axpy_value_desc));
      CUDNN_CALL(cudnnDestroy(cudnn_handle));
      CUDA_CALL(cudaFree(d_x));
      CUDA_CALL(cudaFree(d_y));
      CUDA_CALL(cudaFree(d_axpy));
#endif
#ifdef CPU_BENCHMARK
      b.run("axpy_cpu_fp32",
            [&]() { cpu_base::axpy(axpy_value, x, incx, compare_y, incy); });
#endif
      b.run("axpy_sycl_gpu_fp32", [&]() { axpy.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
