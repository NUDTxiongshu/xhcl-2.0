#include "benchmark_common.hpp"

#define MATMUL_FP32
extern int32_t warmup;
extern int32_t epochs;

/* for performance test */
std::vector<int32_t> testSizes_mm = {512,  768,  1024, 1280, 1536,
                                     1792, 2048, 2304, 2560, 2816,
                                     3072, 3328, 3584, 3840, 4096};

#ifdef MATMUL_FP32
TEST_CASE("testing MATMUL NCHW") {
  for (auto size : testSizes_mm) {
    int M = size;
    int N = size;
    int K = size;
    SUBCASE(("test_size is :" + std::to_string(M * N * 4 / 1024 / 1024) + "MB")
                .c_str()) {
      ankerl::nanobench::Bench b;

      b.title("MATMUL size :" + std::to_string(M * N * 4 / 1024 / 1024) + " MB")
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      xhcl::format_tag format = xhcl::format_tag::DEFAULT;
      std::vector<float> input0(M * K, 0.0f);
      std::vector<float> input1(K * N, 0.0f);
      cpu_base::random_vector(input0);
      cpu_base::random_vector(input1);

      std::vector<float> output(M * N, 0.0f);
      std::vector<float> compare_output(M * N, 0.0f);

      xhcl::tensor input0_tensor = xhcl::tensor(
          handle, input0.data(), {1, 1, size, size}, xhcl::type::FP32, format);
      xhcl::tensor input1_tensor = xhcl::tensor(
          handle, input1.data(), {1, 1, size, size}, xhcl::type::FP32, format);
      xhcl::tensor output_tensor = xhcl::tensor(
          handle, output.data(), {1, 1, size, size}, xhcl::type::FP32, format);

      xhcl::ops::matmul matmul(handle, input0_tensor, input1_tensor,
                               output_tensor);
#ifdef CUDNN_BENCHMARK
      cublasHandle_t cublasHandle;
      cublasCreate(&cublasHandle);

      auto cudnn_data_type = CUDNN_DATA_FLOAT;
      auto cuda_data_type = CUDA_R_32F;
      // Scaling factors
      float alpha = static_cast<float>(1.0);
      float beta = static_cast<float>(0.0);
      // Allocate device memory for A, B, and C
      size_t input1_size = M * K * sizeof(float);
      size_t input2_size = K * N * sizeof(float);
      size_t output_size = M * N * sizeof(float);

      float *d_input1, *d_input2, *d_output;
      cudaMalloc(&d_input1, input1_size);
      cudaMalloc(&d_input2, input2_size);
      cudaMalloc(&d_output, output_size);

      // Copy host memory to device memory
      cudaMemcpy(d_input1, input0.data(), input1_size, cudaMemcpyHostToDevice);
      cudaMemcpy(d_input2, input1.data(), input2_size, cudaMemcpyHostToDevice);

      // Call cuBLAS function for  matmul
      b.run("matmul_cudnn_gpu_fp32", [&]() {
        cublasSgemmEx(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                      d_input2, cuda_data_type, N, d_input1, cuda_data_type, K,
                      &beta, d_output, cuda_data_type, N);
        cudaDeviceSynchronize();
      });

      CUDA_CALL(cudaMemcpy(compare_output.data(), d_output, output_size,
                           cudaMemcpyDeviceToHost));

      // 清理资源
      CUDA_CALL(cudaFree(d_input1));
      CUDA_CALL(cudaFree(d_input2));
      CUDA_CALL(cudaFree(d_output));
      cublasDestroy(cublasHandle);
#endif

#ifdef AMD_PLATFORM
      rocblas_handle rocblas;
      rocblas_create_handle(&rocblas);

      auto rocblas_data_type = rocblas_datatype_f32_r;
      // Scaling factors
      float alpha = static_cast<float>(1.0);
      float beta = static_cast<float>(0.0);
      // Allocate device memory for A, B, and C
      size_t input1_size = M * K * sizeof(float);
      size_t input2_size = K * N * sizeof(float);
      size_t output_size = M * N * sizeof(float);

      float *d_input1, *d_input2, *d_output;
      hipMalloc(&d_input1, input1_size);
      hipMalloc(&d_input2, input2_size);
      hipMalloc(&d_output, output_size);

      // Copy host memory to device memory
      hipMemcpy(d_input1, input0.data(), input1_size, hipMemcpyHostToDevice);
      hipMemcpy(d_input2, input1.data(), input2_size, hipMemcpyHostToDevice);

      // Call miopen function for  matmul
      b.run("matmul_rocblas_gpu_fp32", [&]() {
        rocblas_gemm_ex(rocblas, rocblas_operation_none, rocblas_operation_none, N, M, K, &alpha,
                      d_input2, rocblas_data_type, N, d_input1, rocblas_data_type, K,
                      &beta, d_output, rocblas_data_type, N, d_output, rocblas_data_type, N,
                      rocblas_data_type, rocblas_gemm_algo_standard, 0, 0);
        hipDeviceSynchronize();
      });

      hipMemcpy(compare_output.data(), d_output, output_size, hipMemcpyDeviceToHost);

      // 清理资源
      hipFree(d_input1);
      hipFree(d_input2);
      hipFree(d_output);
      rocblas_destroy_handle(rocblas);
#endif

#ifdef INTEL_PLATFORM
      sycl::queue q(sycl::gpu_selector{});
      std::cout << "Using device: " << q.get_device().get_info<sycl::info::device::name>() << std::endl;

      dnnl::engine eng = dnnl::sycl_interop::make_engine(q.get_device(), q.get_context());
      dnnl::stream strm = dnnl::sycl_interop::make_stream(eng, q);
      
      auto oneapi_dtype = dnnl::memory::data_type::f32;

      sycl::buffer<float, 1> l_buffer(input0.data(), sycl::range<1>(M * K));
      sycl::buffer<float, 1> r_buffer(input1.data(), sycl::range<1>(K * N));
      sycl::buffer<float, 1> o_buffer(output.data(), sycl::range<1>(M * N));
      
      dnnl::memory::desc l_md({static_cast<int>(M), static_cast<long>(K)},
                              oneapi_dtype, dnnl::memory::format_tag::ab);
      dnnl::memory::desc r_md({static_cast<int>(K), static_cast<long>(N)},
                              oneapi_dtype, dnnl::memory::format_tag::ab);
      dnnl::memory::desc o_md({static_cast<int>(M), static_cast<long>(N)},
                              oneapi_dtype, dnnl::memory::format_tag::ab);

      dnnl::memory l_mem = dnnl::sycl_interop::make_memory(l_md, eng, l_buffer);
      dnnl::memory r_mem = dnnl::sycl_interop::make_memory(r_md, eng, r_buffer);
      dnnl::memory o_mem = dnnl::sycl_interop::make_memory(o_md, eng, o_buffer);

      dnnl::matmul::primitive_desc matmul_pd(eng, l_md, r_md, o_md);
      dnnl::matmul matmul_prim(matmul_pd);
      b.run("matmul_onednn_gpu_fp32", [&]() {
        matmul_prim.execute(strm,
                            {{DNNL_ARG_SRC, l_mem},
                            {DNNL_ARG_WEIGHTS, r_mem},
                            {DNNL_ARG_DST, o_mem}});
        strm.wait();
      });
#endif
      b.run("matmul_sycl_fp32", [&]() { matmul.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif