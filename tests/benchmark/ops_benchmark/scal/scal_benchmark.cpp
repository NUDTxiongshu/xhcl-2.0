#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

#define SCAL_FP32

#ifdef SCAL_FP32
TEST_CASE("testing scal fp32") {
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
      cpu_base::random_vector(x, 10);
      float value = 1.5f;
      void* alpha = static_cast<void*>(&value);
      int incx = 1;
      auto x_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP32, xhcl::format_tag::DEFAULT);
      xhcl::memcpy_h2d(x.data(), x_tensor);
      xhcl::ops::scal scal(handle, xhcl::op_t::forward, size, alpha,
                              x_tensor, incx);

      std::vector<float> value_v(1, 1.5f);
#ifdef CUDNN_BENCHMARK
      cudnnHandle_t cudnn_handle;
      CUDNN_CALL(cudnnCreate(&cudnn_handle));
      cudnnTensorDescriptor_t x_desc, value_desc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&x_desc));
      CUDNN_CALL(cudnnCreateTensorDescriptor(&value_desc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(x_desc, CUDNN_TENSOR_NCHW,
                                            CUDNN_DATA_FLOAT, 1, 1, 1, size));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(value_desc, CUDNN_TENSOR_NCHW,
                                            CUDNN_DATA_FLOAT, 1, 1, 1, 1));
      float *d_x, *d_scal;
      CUDA_CALL(cudaMalloc(&(d_x), size * sizeof(float)));
      CUDA_CALL(cudaMemcpy(d_x, x.data(), size * sizeof(float),
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMalloc(&(d_scal), 1 * sizeof(float)));
      CUDA_CALL(cudaMemcpy(d_scal, value_v.data(), 1 * sizeof(float),
                           cudaMemcpyHostToDevice));

      cudnnOpTensorDescriptor_t scal_desc;
      CUDNN_CALL(cudnnCreateOpTensorDescriptor(&scal_desc));
      CUDNN_CALL(cudnnSetOpTensorDescriptor(scal_desc, CUDNN_OP_TENSOR_MUL,
                                            CUDNN_DATA_FLOAT,
                                            CUDNN_NOT_PROPAGATE_NAN));

      float alpha1 = 1.0f;  // 用于计算平均值
      float alpha2 = 1.0f;
      float beta = 0.0f;

      b.run("scal_cudnn_gpu_fp32", [&]() {
        CUDNN_CALL(cudnnOpTensor(cudnn_handle, scal_desc, &alpha1, x_desc, d_x,
                                 &alpha2, value_desc, d_scal, &beta, x_desc,
                                 d_x));
      });

      CUDNN_CALL(cudnnDestroyOpTensorDescriptor(scal_desc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(x_desc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(value_desc));
      CUDNN_CALL(cudnnDestroy(cudnn_handle));
      CUDA_CALL(cudaFree(d_x));
      CUDA_CALL(cudaFree(d_scal));
#else
      b.run("scal_cpu_fp32", [&]() { cpu_base::scal(value, x, incx); });
#endif
      b.run("scal_sycl_gpu_fp32", [&]() { scal.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif
