#include "cudnn_benchmark.hpp"
#include "ops_benchmark.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<std::vector<int32_t>> testSizes;

#define FAST_SOFTMAX_FP32
// #define FAST_SOFTMAX_FP16

#ifdef FAST_SOFTMAX_FP32
TEST_CASE("testing fast softmax fp32") {
  for (int mode_loop = 0; mode_loop < 1; mode_loop++) {
    // int mode_loop = 1;
    for (int data_format_loop = 1; data_format_loop < 2; data_format_loop++) {
      // int data_format_loop = 1;
      int cnt = 0;
      for (auto tmp_vec : testSizes) {
        int32_t size = 1;
        for (int j = 0; j < tmp_vec.size(); j++) {
          size *= tmp_vec[j];
        }
        int64_t N = tmp_vec[0];
        int64_t C = tmp_vec[1];
        int64_t H = tmp_vec[2];
        int64_t W = tmp_vec[3];

        ankerl::nanobench::Bench b;
        xhcl::op_t runway = xhcl::op_t::softmax_fast;
        xhcl::SoftmaxMode_t mode = xhcl::SoftmaxMode_t::channel;
        xhcl::format_tag format = xhcl::format_tag::NCHW;
        cudnnSoftmaxAlgorithm_t algo = CUDNN_SOFTMAX_FAST;
        cudnnSoftmaxMode_t cudnn_mode = CUDNN_SOFTMAX_MODE_CHANNEL;
        cudnnTensorFormat_t cudnn_format = CUDNN_TENSOR_NCHW;
        std::string test_info;
        std::string t_algo = "Fast";
        std::string t_mode = "Channel";
        std::string t_format = "NCHW";
        /* Mode select */
        if (mode_loop == 1) {
          mode = xhcl::SoftmaxMode_t::instance;
          cudnnSoftmaxMode_t cudnn_mode = CUDNN_SOFTMAX_MODE_INSTANCE;
          t_mode = "Instance";
        }
        test_info = "[" + t_algo + "|" + t_mode + "|" + t_format + "]";
        std::string per_dims_size =
            "[" + std::to_string(N) + ", " + std::to_string(C) + ", " +
            std::to_string(H) + ", " + std::to_string(W) + "]";
        /* Format select */
        if (data_format_loop == 1) {
          format = xhcl::format_tag::NHWC;
          cudnn_format = CUDNN_TENSOR_NHWC;
          t_format = "NHWC";
          test_info = "[" + t_algo + "|" + t_mode + "|" + t_format + "]";
          per_dims_size = "[" + std::to_string(N) + ", " + std::to_string(H) +
                          ", " + std::to_string(W) + ", " + std::to_string(C) +
                          "]";
        }

        std::string size_str = "softmax size: ";
        if (size * 4 <= 1024) {
          size_str = size_str + std::to_string(size * 4.) + "B";
        }
        if (size * 4 > 1024 && size * 4 <= 1024 * 1024) {
          size_str = size_str + std::to_string(size * 4 / 1024.) + "KB";
        }
        if (size * 4 > 1024 * 1024) {
          size_str = size_str + std::to_string(size * 4 / 1024 / 1024.) + "MB";
        }

        b.title(test_info + per_dims_size + size_str)
            .unit("float")
            .warmup(warmup)
            .epochs(epochs)
            .relative(true)
            .epochIterations(200);
        b.performanceCounters(true);

        xhcl::handle handle;
        std::vector<float> input(size, 1.0f);
        cpu_base::random_vector(input, 2);

        std::vector<float> output(size, 0.0f);
        std::vector<float> compare_output(size, 0.0f);
        auto input_desc =
            xhcl::buffer::desc({N, C, H, W}, xhcl::type::FP32, format);
        auto output_desc =
            xhcl::buffer::desc({N, C, H, W}, xhcl::type::FP32, format);

        auto input_mem = xhcl::buffer(handle, input.data(), input_desc);
        auto output_mem = xhcl::buffer(handle, output.data(), output_desc);
        xhcl::ops::softmax::desc softmax_desc(handle, runway, input_desc,
                                                 output_desc);
        xhcl::ops::softmax softmax(softmax_desc);

        float alpha = 1.0f;
        float beta = 0.0f;

#ifdef CUDNN_BENCHMARK
        cudnn_benchmark::cudnn_common cudnn_common;
        cudnn_common.format = cudnn_format;
        cudnn_benchmark::cudnn_init(cudnn_common, N, C, H, W, input.data());

        b.run("softmax_cudnn_gpu_fp32", [&]() {
          cudnn_benchmark::softmax(cudnn_common, algo, cudnn_mode, &alpha,
                                   &beta);
        });

        cudnn_benchmark::cudnn_release(cudnn_common);
#else
        b.run("softmax_cpu_fp32", [&]() {
          cpu_base::softmax(input, compare_output, format, {N, C, H, W}, mode);
        });
#endif
        b.run("softmax_sycl_fp32", [&]() {
          softmax.run(handle.getStream(0), mode, input_mem, output_mem, &alpha,
                      &beta);
        });
        handle.sync();

        cnt++;
        if (cnt == testSizes.size()) {
          printf("\n");
          printf(
              "==================================================The "
              "End of "
              "%s"
              " Test=================================================="
              "\n",
              test_info.c_str());
        }

        softmax.destroy();
        input_mem.free();
        output_mem.free();
        handle.destroy();
      }
    }
  }
}
#endif

#ifdef FAST_SOFTMAX_FP16
TEST_CASE("testing fast softmax fp16") {
  for (int mode_loop = 0; mode_loop < 2; mode_loop++) {
    for (int data_format_loop = 0; data_format_loop < 2; data_format_loop++) {
      int cnt = 0;
      for (auto tmp_vec : testSizes) {
        int32_t size = 1;
        for (int j = 0; j < tmp_vec.size(); j++) {
          size *= tmp_vec[j];
        }
        int64_t N = tmp_vec[0];
        int64_t C = tmp_vec[1];
        int64_t H = tmp_vec[2];
        int64_t W = tmp_vec[3];

        ankerl::nanobench::Bench b;
        xhcl::op_t runway = xhcl::op_t::softmax_fast;
        xhcl::SoftmaxMode_t mode = xhcl::SoftmaxMode_t::channel;
        xhcl::format_tag format = xhcl::format_tag::NCHW;
        cudnnSoftmaxAlgorithm_t algo = CUDNN_SOFTMAX_FAST;
        cudnnSoftmaxMode_t cudnn_mode = CUDNN_SOFTMAX_MODE_CHANNEL;
        cudnnTensorFormat_t cudnn_format = CUDNN_TENSOR_NCHW;
        std::string test_info;
        std::string t_algo = "Fast";
        std::string t_mode = "Channel";
        std::string t_format = "NCHW";
        /* Mode select */
        if (mode_loop == 1) {
          mode = xhcl::SoftmaxMode_t::instance;
          cudnnSoftmaxMode_t cudnn_mode = CUDNN_SOFTMAX_MODE_INSTANCE;
          t_mode = "Instance";
        }
        /* Format select */
        if (data_format_loop == 1) {
          format = xhcl::format_tag::NHWC;
          cudnn_format = CUDNN_TENSOR_NHWC;
          t_format = "NHWC";
        }
        test_info = "[" + t_algo + "|" + t_mode + "|" + t_format + "]";
        std::string per_dims_size =
            "[" + std::to_string(N) + ", " + std::to_string(C) + ", " +
            std::to_string(H) + ", " + std::to_string(W) + "]";

        std::string data_str = data_size_calc(size, sizeof(half));
        b.title(test_info + per_dims_size +
                " softmax size :" + std::to_string(size) + data_str)
            .unit("half")
            .warmup(warmup)
            .epochs(epochs)
            .relative(true)
            .epochIterations(200);
        b.performanceCounters(true);

        xhcl::handle handle;
        std::vector<half> input(size, 1.0f);
        cpu_base::random_vector(input, 2);

        std::vector<half> output(size, 0.0f);
        std::vector<half> compare_output(size, 0.0f);
        auto input_desc =
            xhcl::buffer::desc({N, C, H, W}, xhcl::type::FP16, format);
        auto output_desc =
            xhcl::buffer::desc({N, C, H, W}, xhcl::type::FP16, format);

        auto input_mem = xhcl::buffer(handle, input.data(), input_desc);
        auto output_mem = xhcl::buffer(handle, output.data(), output_desc);
        xhcl::ops::softmax::desc softmax_desc(handle, runway, input_desc,
                                                 output_desc);
        xhcl::ops::softmax softmax(softmax_desc);

        float alpha = 1.0f;
        float beta = 0.0f;

#ifdef CUDNN_BENCHMARK
        cudnn_benchmark::cudnn_common cudnn_common;
        cudnn_common.format = cudnn_format;
        cudnn_benchmark::cudnn_init(cudnn_common, N, C, H, W, input.data());

        b.run("softmax_cudnn_gpu_fp16", [&]() {
          cudnn_benchmark::softmax(cudnn_common, algo, cudnn_mode, &alpha,
                                   &beta);
        });

        cudnn_benchmark::cudnn_release(cudnn_common);
#else
        b.run("softmax_cpu_fp16", [&]() {
          cpu_base::softmax(input, compare_output, format, {N, C, H, W}, mode);
        });
#endif
        b.run("softmax_sycl_fp16", [&]() {
          softmax.run(handle.getStream(0), mode, input_mem, output_mem, &alpha,
                      &beta);
        });
        handle.sync();

        cnt++;
        if (cnt == testSizes.size()) {
          printf("\n");
          printf(
              "==================================================The "
              "End of "
              "%s"
              " Test=================================================="
              "\n",
              test_info.c_str());
        }

        softmax.destroy();
        input_mem.free();
        output_mem.free();
        handle.destroy();
      }
    }
  }
}
#endif
