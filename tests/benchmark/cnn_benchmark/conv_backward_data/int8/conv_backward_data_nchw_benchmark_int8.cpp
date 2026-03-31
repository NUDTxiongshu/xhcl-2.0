#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <sys/stat.h>
#include <vector>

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
    0.10f,
    0.20f, 0.39f,
    0.78f,
    1.56f,
    2.00f, 4.00f, 8.00f,
    10.00f, 20.00f, 30.00f, 40.00f, 50.00f, 60.00f, 70.00f, 80.00f, 90.00f, 100.00f
};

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

TEST_CASE("testing conv_backward_data int8 NCHW vs CUDA") {
  std::string file_path = get_next_filename("/data2/fangjianbin/xs/xhcl-2.0/result/Convolution", "convolution_nchw_int8_opt");
  std::ofstream out_file(file_path);
  if (!out_file.is_open()) {
      std::cerr << "Failed to open output file: " << file_path << std::endl;
  } else {
      std::cout << "Saving results to: " << file_path << std::endl;
  }

  log_info(out_file, "Running Conv Backward Data Benchmark (INT8 NCHW)...\n");

  std::stringstream header_ss;
  header_ss << "| " << std::left << std::setw(4) << "No" << " | "
            << std::setw(12) << "elem_num" << " | "
            << std::setw(10) << "data_size" << " | "
            << std::setw(15) << "XHCL time(ns)" << " | "
            << std::setw(15) << "XHCL(GB/s)" << " | "
            << std::setw(15) << "XHCL(GOPS)" << " | "
            << std::setw(15) << "CUDA time(ns)" << " | "
            << std::setw(15) << "CUDA(GB/s)" << " | "
            << std::setw(15) << "CUDA(GOPS)" << " | "
            << std::setw(10) << "Relative" << " |\n";

  std::string sep = std::string("|") + std::string(6, '-') + "|" + std::string(14, '-') + "|" +
                    std::string(12, '-') + "|" + std::string(17, '-') + "|" + std::string(17, '-') + "|" +
                    std::string(17, '-') + "|" + std::string(17, '-') + "|" + std::string(17, '-') + "|" +
                    std::string(17, '-') + "|" + std::string(12, '-') + "|\n";

  log_info(out_file, header_ss.str());
  log_info(out_file, sep);

  int no = 1;

  for (float size_mb : data_sizes_mb) {
    int N = 1;
    int Cin = 128;
    int Cout = 128;

    long long total_bytes = static_cast<long long>(size_mb * 1024 * 1024);
    int H = std::sqrt(total_bytes / (N * Cin * sizeof(int8_t)));
    int W = H;

    if (H < 1) H = 1;
    if (W < 1) W = 1;

    int kernel_size = 5;

    {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;
      b.output(nullptr);

      b.unit("int8")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(10);
      b.performanceCounters(false);

      int64_t Hk = kernel_size;
      int64_t Wk = Hk;
      int stride = 1;
      int pad = 1;
      int64_t Hout = (H + 2 * pad - Hk) / stride + 1;
      int64_t Wout = (W + 2 * pad - Wk) / stride + 1;
      int64_t grad_out_size = N * Cout * Hout * Wout;
      int64_t filter_size = Cout * Cin * Hk * Wk;
      int64_t grad_in_size = N * Cin * H * W;

      xhcl::handle handle;
      std::vector<int8_t> grad_output(grad_out_size);
      std::vector<int8_t> filter(filter_size);
      std::vector<float> grad_output_cuda(grad_out_size);
      std::vector<float> filter_cuda(filter_size);
      std::vector<int32_t> grad_input_sycl(grad_in_size, 0);
      std::vector<float> grad_input_cuda(grad_in_size, 0.0f);

      for (size_t i = 0; i < grad_output.size(); ++i) {
          int v = static_cast<int>(rng.uniform01() * 17.0f) - 8;
          grad_output[i] = static_cast<int8_t>(v);
          grad_output_cuda[i] = static_cast<float>(v);
      }
      for (size_t i = 0; i < filter.size(); ++i) {
          int v = static_cast<int>(rng.uniform01() * 17.0f) - 8;
          filter[i] = static_cast<int8_t>(v);
          filter_cuda[i] = static_cast<float>(v);
      }

      std::vector<int64_t> grad_output_dims = {N, Cout, Hout, Wout};
      auto grad_output_ts = xhcl::tensor(handle, grad_output_dims, xhcl::type::INT8, xhcl::format_tag::NCHW);
      xhcl::memcpy_h2d(grad_output.data(), grad_output_ts);

      auto grad_output_ts_cuda = xhcl::tensor(handle, grad_output_dims, xhcl::type::FP32, xhcl::format_tag::NCHW);
      xhcl::memcpy_h2d(grad_output_cuda.data(), grad_output_ts_cuda);

      std::vector<int64_t> filter_dims = {Cout, Cin, Hk, Wk};
      auto filter_ts = xhcl::tensor(handle, filter_dims, xhcl::type::INT8, xhcl::format_tag::NCHW);
      xhcl::memcpy_h2d(filter.data(), filter_ts);

      auto filter_ts_cuda = xhcl::tensor(handle, filter_dims, xhcl::type::FP32, xhcl::format_tag::NCHW);
      xhcl::memcpy_h2d(filter_cuda.data(), filter_ts_cuda);

      std::vector<int64_t> grad_input_dims = {N, Cin, H, W};
      auto grad_input_ts_sycl = xhcl::tensor(handle, grad_input_dims, xhcl::type::INT32, xhcl::format_tag::NCHW);
      xhcl::memcpy_h2d(grad_input_sycl.data(), grad_input_ts_sycl);

      auto grad_input_ts_cuda = xhcl::tensor(handle, grad_input_dims, xhcl::type::FP32, xhcl::format_tag::NCHW);
      xhcl::memcpy_h2d(grad_input_cuda.data(), grad_input_ts_cuda);

      handle.sync();

      auto conv_params = xhcl::cnn::conv_backward_data_params_calc(
          grad_output_ts, filter_ts, grad_input_ts_sycl, pad, pad, stride, stride);

      xhcl::cnn::conv_bwd_data_cuda cuda_impl;
      cuda_impl.impl(handle, grad_output_ts_cuda, filter_ts_cuda, grad_input_ts_cuda, conv_params, nullptr, nullptr);
      handle.sync();
      xhcl::memcpy_d2h(grad_input_ts_cuda, grad_input_cuda.data());

      xhcl::cnn::convolution_backward_data conv_bwd_ts(
          handle, grad_output_ts, filter_ts, grad_input_ts_sycl,
          xhcl::op_t::im2col_gemm, conv_params);

      conv_bwd_ts.run();
      handle.sync();
      xhcl::memcpy_d2h(grad_input_ts_sycl, grad_input_sycl.data());

      bool correct = true;
      float max_diff = 0.0f;
      for (size_t i = 0; i < static_cast<size_t>(grad_in_size); ++i) {
          float sycl_val = static_cast<float>(grad_input_sycl[i]);
          float cuda_val = grad_input_cuda[i];
          float diff = std::abs(sycl_val - cuda_val);
          if (diff > 2.0f) {
              correct = false;
              max_diff = std::max(max_diff, diff);
              if (i < 10) {
                  std::cout << "Mismatch at " << i << ": SYCL=" << sycl_val << " CUDA=" << cuda_val << std::endl;
              }
          }
      }

      if (!correct) {
           std::cout << "Verification FAILED for size " << size_mb << " MB. Max diff: " << max_diff << std::endl;
      }

      b.run("CUDA", [&]() {
        cuda_impl.impl(handle, grad_output_ts_cuda, filter_ts_cuda, grad_input_ts_cuda, conv_params, nullptr, nullptr);
        handle.sync();
      });

      b.run("SYCL", [&]() {
        conv_bwd_ts.run();
        handle.sync();
      });

      auto const& results = b.results();
      double cuda_time_ns = results[0].median(ankerl::nanobench::Result::Measure::elapsed) * 1e9;
      double sycl_time_ns = results[1].median(ankerl::nanobench::Result::Measure::elapsed) * 1e9;

      double total_io_bytes = grad_out_size * sizeof(int8_t) +
                              filter_size * sizeof(int8_t) +
                              grad_in_size * sizeof(int32_t);
      double cuda_bw = total_io_bytes / cuda_time_ns;
      double sycl_bw = total_io_bytes / sycl_time_ns;

      double total_ops = 2.0 * grad_in_size * Cout * Hk * Wk;
      double cuda_gops = total_ops / cuda_time_ns;
      double sycl_gops = total_ops / sycl_time_ns;

      double ratio = sycl_bw / cuda_bw * 100.0;
      auto log_info_local = [&](const std::string& msg) {
          std::cout << msg;
          if (out_file.is_open()) {
              out_file << msg;
              out_file.flush();
          }
      };

      std::stringstream result_ss;
      result_ss << "| " << std::left << std::setw(4) << no++ << " | "
                << std::setw(12) << static_cast<long long>(grad_in_size) << " | "
                << std::fixed << std::setprecision(2) << std::setw(10) << size_mb << " | "
                << std::setw(15) << sycl_time_ns << " | "
                << std::setw(15) << sycl_bw << " | "
                << std::setw(15) << sycl_gops << " | "
                << std::setw(15) << cuda_time_ns << " | "
                << std::setw(15) << cuda_bw << " | "
                << std::setw(15) << cuda_gops << " | "
                << std::setw(8) << ratio << "% |\n";

      log_info_local(result_ss.str());
    }
  }
}
