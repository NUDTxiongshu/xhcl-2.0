#include "benchmark_common.hpp"

#define GEMV_FP32
extern int32_t warmup;
extern int32_t epochs;

/* for performance test */
std::vector<int32_t> testSizes_mm = {8192};

#ifdef GEMV_FP32
TEST_CASE("testing gemv NCHW") {
  for (auto size : testSizes_mm) {
    int o_size = size;
    int i_size = size;

    SUBCASE(("test_size is :" + std::to_string(o_size * i_size * 1 * 4 / 1024 / 1024) + "MB")
                .c_str()) {
      ankerl::nanobench::Bench b;

      b.title("gemv size :" + std::to_string(o_size * i_size * 1 * 4 / 1024 / 1024) + " MB")
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

  xhcl::handle handle;

  std::vector<float> input0(o_size * i_size, 0.0f);
  std::vector<float> input1(i_size * 1, 0.0f);
  cpu_base::random_vector(input0);
  cpu_base::random_vector(input1);

  std::vector<float> output(o_size * 1, 0.0f);
  std::vector<float> compare_output(o_size * 1, 0.0f);

  auto i_tensor =
      xhcl::tensor(handle, input1.data(), {1, i_size, 1, 1}, xhcl::type::FP32,
                   xhcl::format_tag::NCHW);
  auto o_tensor =
      xhcl::tensor(handle, output.data(), {1, o_size, 1, 1}, xhcl::type::FP32,
                   xhcl::format_tag::NCHW);
  auto w_tensor =
      xhcl::tensor(handle, input0.data(), {1, o_size, i_size, 1}, xhcl::type::FP32,
                   xhcl::format_tag::NCHW);

  xhcl::ops::gemv gemv(handle, xhcl::op_t::forward, i_tensor, w_tensor,
                       o_tensor);
                       
#ifdef CUDNN_BENCHMARK
      cublasHandle_t cublasHandle;
      cublasCreate(&cublasHandle);

      auto cudnn_data_type = CUDNN_DATA_FLOAT;
      auto cuda_data_type = CUDA_R_32F;
      // Scaling factors
      float alpha = static_cast<float>(1.0);
      float beta = static_cast<float>(0.0);
      // Allocate device memory for A, B, and C
      size_t input1_size = o_size * i_size * sizeof(float);
      size_t input2_size = i_size * 1 * sizeof(float);
      size_t output_size = o_size * 1 * sizeof(float);

      float *d_input1, *d_input2, *d_output;
      cudaMalloc(&d_input1, input1_size);
      cudaMalloc(&d_input2, input2_size);
      cudaMalloc(&d_output, output_size);

      // Copy host memory to device memory
      cudaMemcpy(d_input1, input0.data(), input1_size, cudaMemcpyHostToDevice);
      cudaMemcpy(d_input2, input1.data(), input2_size, cudaMemcpyHostToDevice);

      // Call cuBLAS function for  matmul
      b.run("gemv_cudnn_gpu_fp32", [&]() {
        cublasSgemmEx(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, 1, o_size, i_size, &alpha,
                      d_input2, cuda_data_type, 1, d_input1, cuda_data_type, i_size,
                      &beta, d_output, cuda_data_type, 1);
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
      size_t input1_size = i_size * sizeof(float);
      size_t input2_size = o_size * i_size * 1 * sizeof(float);
      size_t output_size = o_size * 1 * sizeof(float);

      float *d_input1, *d_input2, *d_output;
      hipMalloc(&d_input1, input1_size);
      hipMalloc(&d_input2, input2_size);
      hipMalloc(&d_output, output_size);

      // Copy host memory to device memory
      hipMemcpy(d_input1, input0.data(), input1_size, hipMemcpyHostToDevice);
      hipMemcpy(d_input2, input1.data(), input2_size, hipMemcpyHostToDevice);

      // Call miopen function for  matmul
      b.run("gemm_rocblas_gpu_fp32", [&]() {
        rocblas_gemm_ex(rocblas, rocblas_operation_none, rocblas_operation_none, 1, o_size, i_size, &alpha,
                      d_input2, rocblas_data_type, 1, d_input1, rocblas_data_type, i_size,
                      &beta, d_output, rocblas_data_type, 1, d_output, rocblas_data_type, 1,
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

      sycl::buffer<float, 1> l_buffer(input0.data(), sycl::range<1>(o_size * i_size));
      sycl::buffer<float, 1> r_buffer(input1.data(), sycl::range<1>(i_size * 1));
      sycl::buffer<float, 1> o_buffer(output.data(), sycl::range<1>(o_size * 1));
      
      dnnl::memory::desc l_md({static_cast<int>(o_size), static_cast<long>(i_size)},
                              oneapi_dtype, dnnl::memory::format_tag::ab);
      dnnl::memory::desc r_md({static_cast<int>(i_size), static_cast<long>(1)},
                              oneapi_dtype, dnnl::memory::format_tag::ab);
      dnnl::memory::desc o_md({static_cast<int>(o_size), static_cast<long>(1)},
                              oneapi_dtype, dnnl::memory::format_tag::ab);

      dnnl::memory l_mem = dnnl::sycl_interop::make_memory(l_md, eng, l_buffer);
      dnnl::memory r_mem = dnnl::sycl_interop::make_memory(r_md, eng, r_buffer);
      dnnl::memory o_mem = dnnl::sycl_interop::make_memory(o_md, eng, o_buffer);

      dnnl::matmul::primitive_desc matmul_pd(eng, l_md, r_md, o_md);
      dnnl::matmul matmul_prim(matmul_pd);
      b.run("gemv_onednn_gpu_fp32", [&]() {
        matmul_prim.execute(strm,
                            {{DNNL_ARG_SRC, l_mem},
                            {DNNL_ARG_WEIGHTS, r_mem},
                            {DNNL_ARG_DST, o_mem}});
        strm.wait();
      });
#endif
      b.run("gemv_sycl_fp32", [&]() { gemv.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif