#include <iostream>
#include <cmath>
#include <fstream>
#include <sys/stat.h>
#include <iomanip>
#include <cstdarg>
#define ANKERL_NANOBENCH_IMPLEMENT
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "../../../../cuda_base/include/cuda_base.hpp"
#include "cnn_benchmark.hpp"
#include "cpu_common.hpp"
#include "cudnn_benchmark.hpp"
#include "doctest.h"
#include "nanobench.h"
#include "xhcl/xhcl.hpp"
#include "cuda/cuda_conv_backward_data_impl.hpp"

int32_t warmup = 10;
int32_t epochs = 100;

std::vector<float> data_sizes_mb = {
    0.10, 
    0.20, 0.39,
    0.78, 
    1.56,
     2.00, 4.00, 8.00,
    10.00, 20.00, 30.00, 40.00, 50.00, 60.00, 70.00, 80.00, 90.00, 100.00
};//测试数据大小，单位MB


std::string get_next_filename(const std::string& directory, const std::string& prefix) {
    int i = 1;
    char buffer[512];
    while (true) {
        snprintf(buffer, sizeof(buffer), "%s/%s_%03d.txt", directory.c_str(), prefix.c_str(), i);
        struct stat st;
        if (stat(buffer, &st) != 0) {
            return std::string(buffer);
        }
        i++;
    }
}

// Helper to avoid varargs issues
template<typename... Args>
void log_info(std::ofstream& out_file, const Args&... args) {
    std::stringstream ss;
    (ss << ... << args);
    std::string msg = ss.str();
    std::cout << msg;
    if (out_file.is_open()) {
        out_file << msg;
        out_file.flush();
    }
}

TEST_CASE("testing conv_backward_data fp32 NCHW vs CUDA") {
  // Setup output file
  // Use absolute path to ensure correct directory location regardless of execution path
  std::string file_path = get_next_filename("/data2/fangjianbin/xs/xhcl-2.0/result/Convolution", "convolution_nchw_opt");
  std::ofstream out_file(file_path);
  if (!out_file.is_open()) {
      std::cerr << "Failed to open output file: " << file_path << std::endl;
  } else {
      std::cout << "Saving results to: " << file_path << std::endl;
  }

  log_info(out_file, "Running Conv Backward Data Benchmark (FP32 NCHW)...\n");
  
  // Print Header using iomanip for safety
  std::stringstream header_ss;
  header_ss << "| " << std::left << std::setw(4) << "No" << " | "
            << std::setw(12) << "elem_num" << " | "
            << std::setw(10) << "data_size" << " | "
            << std::setw(15) << "XHCL time(ns)" << " | "
            << std::setw(15) << "XHCL(GB/s)" << " | "
            << std::setw(15) << "XHCL(GFLOPS)" << " | "
            << std::setw(15) << "CUDA time(ns)" << " | "
            << std::setw(15) << "CUDA(GB/s)" << " | "
            << std::setw(15) << "CUDA(GFLOPS)" << " | "
            << std::setw(10) << "Relative" << " |\n";
            
  std::string sep = std::string("|") + std::string(6, '-') + "|" + std::string(14, '-') + "|" + 
                    std::string(12, '-') + "|" + std::string(17, '-') + "|" + std::string(17, '-') + "|" + 
                    std::string(17, '-') + "|" + std::string(17, '-') + "|" + std::string(17, '-') + "|" + 
                    std::string(17, '-') + "|" + std::string(12, '-') + "|\n";
                    
  log_info(out_file, header_ss.str());
  log_info(out_file, sep);

  int no = 1;
  // Use a separate RNG for configuration to keep it deterministic across runs if needed
  ankerl::nanobench::Rng config_rng(100); 

  for (float size_mb : data_sizes_mb) {
    int N = 1;//批大小
    int Cin = 128;//输入通道数
    int Cout = 128;//输出通道数
    
    // 根据目标 MB 大小反推 H 和 W
    // 公式：Size (bytes) = N * H * W * Cin * 4 (float大小)
    long long total_bytes = static_cast<long long>(size_mb * 1024 * 1024);
    int H = std::sqrt(total_bytes / (N * Cin * sizeof(float)));
    int W = H;
     
     // 边界检查，防止 H/W 为 0
    if (H < 1) H = 1;
    if (W < 1) W = 1;

    // Random kernel size between 1 and 7
   // int kernel_size = (int)(config_rng.uniform01() * 7) + 1;
    int kernel_size = 3;//3 5 7 9   卷积数据类型使用fp16,fp32   fp16的输出是fp32   
    // ensure kernel_size is not larger than image + 2*pad approximately, though H is usually large enough here.
    
    // std::string tile_info = "NHWC | " + std::to_string(size_mb) + " MB | kernel: " + std::to_string(kernel_size);
    
    {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;//随机数生成器
      b.output(nullptr); // Suppress default output

      b.unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(10); // 减少每轮迭代次数以加快验证速度
      b.performanceCounters(false);

      int64_t Hk = kernel_size;//卷积核高
      int64_t Wk = Hk;//卷积核宽
      int stride = 1;//步长
      int pad = 1;//填充
       // 计算输出特征图的大小 (Hout, Wout)
      int64_t Hout = (H + 2 * pad - Hk) / stride + 1;
      int64_t Wout = (W + 2 * pad - Wk) / stride + 1;
      // 计算各张量的元素总数
      int64_t grad_out_size = N * Cout * Hout * Wout;
      int64_t filter_size = Cout * Cin * Hk * Wk;
      int64_t grad_in_size = N * Cin * H * W;

      xhcl::handle handle;
      std::vector<float> grad_output(grad_out_size);
      std::vector<float> filter(filter_size);
      std::vector<float> grad_input_sycl(grad_in_size, 0.0f);
      std::vector<float> grad_input_cuda(grad_in_size, 0.0f);
      // 随机初始化输入数据
      for(auto& v : grad_output) v = std::floor(rng.uniform01() * 10.0f);
      for(auto& v : filter) v = std::floor(rng.uniform01() * 10.0f);

      // 创建 GradOutput 张量并拷贝数据到设备 (NCHW: N, Cout, Hout, Wout)
      std::vector<int64_t> grad_output_dims = {N, Cout, Hout, Wout};
      auto grad_output_ts = xhcl::tensor(handle, grad_output_dims, xhcl::type::FP32, xhcl::format_tag::NCHW);
      xhcl::memcpy_h2d(grad_output.data(), grad_output_ts);
      // 创建 Filter 张量并拷贝数据到设备 (NCHW: Cout, Cin, Hk, Wk)
      std::vector<int64_t> filter_dims = {Cout, Cin, Hk, Wk};
      auto filter_ts = xhcl::tensor(handle, filter_dims, xhcl::type::FP32, xhcl::format_tag::NCHW);
      xhcl::memcpy_h2d(filter.data(), filter_ts);
      // 创建两个 GradInput 张量，分别用于 SYCL 和 CUDA (NCHW: N, Cin, H, W)             
      std::vector<int64_t> grad_input_dims = {N, Cin, H, W};
      auto grad_input_ts_sycl = xhcl::tensor(handle, grad_input_dims, xhcl::type::FP32, xhcl::format_tag::NCHW);
      xhcl::memcpy_h2d(grad_input_sycl.data(), grad_input_ts_sycl);

      auto grad_input_ts_cuda = xhcl::tensor(handle, grad_input_dims, xhcl::type::FP32, xhcl::format_tag::NCHW);
      xhcl::memcpy_h2d(grad_input_cuda.data(), grad_input_ts_cuda);
      
      handle.sync();// 确保拷贝完成

      auto conv_params = xhcl::cnn::conv_backward_data_params_calc(
          grad_output_ts, filter_ts, grad_input_ts_sycl, pad, pad, stride, stride);

      // --- Run CUDA (Ground Truth) ---
      xhcl::cnn::conv_bwd_data_cuda cuda_impl;
      cuda_impl.impl(handle, grad_output_ts, filter_ts, grad_input_ts_cuda, conv_params, nullptr, nullptr);
      handle.sync();
      xhcl::memcpy_d2h(grad_input_ts_cuda, grad_input_cuda.data());

      // --- Run SYCL (Target) ---
      xhcl::cnn::convolution_backward_data conv_bwd_ts(
          handle, grad_output_ts, filter_ts, grad_input_ts_sycl,
          xhcl::op_t::im2col_gemm, conv_params);
      
      conv_bwd_ts.run();
      handle.sync();
      xhcl::memcpy_d2h(grad_input_ts_sycl, grad_input_sycl.data());

      // --- Verify Correctness ---
      bool correct = true;
      float max_diff = 0.0f;
      for (size_t i = 0; i < grad_in_size; ++i) {
        //计算两者差值的绝对值
          float diff = std::abs(grad_input_sycl[i] - grad_input_cuda[i]);
          if (diff > 1e-3) { // Tolerance
              correct = false;
              max_diff = std::max(max_diff, diff);
              // 打印前10个错误点
               if (i < 10) std::cout << "Mismatch at " << i << ": SYCL=" << grad_input_sycl[i] << " CUDA=" << grad_input_cuda[i] << std::endl;
          }
      }
      
      if (!correct) {
           std::cout << "Verification FAILED for size " << size_mb << " MB. Max diff: " << max_diff << std::endl;
      }

      // --- Benchmark ---
      b.run("CUDA", [&]() {
        cuda_impl.impl(handle, grad_output_ts, filter_ts, grad_input_ts_cuda, conv_params, nullptr, nullptr);
        handle.sync();
      });

      b.run("SYCL", [&]() {
        conv_bwd_ts.run();
        handle.sync();
      });


      auto const& results = b.results();
      double cuda_time_ns = results[0].median(ankerl::nanobench::Result::Measure::elapsed) * 1e9;
      double sycl_time_ns = results[1].median(ankerl::nanobench::Result::Measure::elapsed) * 1e9;
      
      // Total IO bytes for Bandwidth calculation
      // Read: GradOutput + Filter
      // Write: GradInput
      // Note: This is a simplified bandwidth model.
      double total_io_bytes = (grad_out_size + filter_size + grad_in_size) * sizeof(float);
      double cuda_bw = total_io_bytes / cuda_time_ns; // GB/s
      double sycl_bw = total_io_bytes / sycl_time_ns; // GB/s
      
      double total_ops = 2.0 * grad_in_size * Cout * Hk * Wk;
      double cuda_gflops = total_ops / cuda_time_ns;
      double sycl_gflops = total_ops / sycl_time_ns;
      
      double ratio = sycl_bw / cuda_bw * 100.0;
      // Helper to avoid varargs issues
      auto log_info_local = [&](std::string msg) {
          std::cout << msg;
          if (out_file.is_open()) {
              out_file << msg;
              out_file.flush();
          }
      };

      std::stringstream result_ss;
      result_ss << "| " << std::left << std::setw(4) << no++ << " | "
                << std::setw(12) << (long long)grad_in_size << " | "
                << std::fixed << std::setprecision(2) << std::setw(10) << size_mb << " | "
                << std::setw(15) << sycl_time_ns << " | "
                << std::setw(15) << sycl_bw << " | "
                << std::setw(15) << sycl_gflops << " | "
                << std::setw(15) << cuda_time_ns << " | "
                << std::setw(15) << cuda_bw << " | "
                << std::setw(15) << cuda_gflops << " | "
                << std::setw(8) << ratio << "% |\n";
      
      log_info_local(result_ss.str());
    }
  }
}
