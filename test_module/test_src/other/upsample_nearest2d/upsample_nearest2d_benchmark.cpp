#include "doctest.h"
#include "nanobench.h"
#include "test_module_common.hpp"

extern int32_t warmup;
extern int32_t epochs;

extern std::vector<std::vector<int64_t>> data_shape;

template <typename T>
static std::vector<T> upsample_nearest2d_cpu(std::vector<T> &input,
                                             std::vector<int64_t> input_shape,
                                             float scal_factor_) {
  int scal_factor = static_cast<int>(scal_factor_);
  int b_out = input_shape[0] * input_shape[1];
  int h_out = input_shape[2] * scal_factor;
  int w_out = input_shape[3] * scal_factor;
  int h_in = input_shape[2];
  int w_in = input_shape[3];
  int output_size = b_out * h_out * w_out;
  std::vector<T> output(output_size, static_cast<T>(0.0f));

  for (int i = 0; i < output.size(); i++) {
    int b_idx_out = i / (h_out * w_out);
    int h_idx_out = (i / w_out) % h_out;
    int w_idx_out = i % w_out;
    int idx_in = b_idx_out * h_in * w_in + (h_idx_out / scal_factor) * w_in +
                 w_idx_out / scal_factor;
    output[i] = input[idx_in];
  }
  return output;
}

TEST_CASE("-----upsample_nearest_2d_scal_factor_function_test fp32") {
  printf("-----upsample_nearest_2d scal fp32 test-----\n");
  for (int i = 0; i < data_shape.size(); i++) {
    std::vector<int64_t> tmp_vec = data_shape[i];
    int64_t total_size = 1;
    printf("\tdata_shape = [");
    for (int j = 0; j < tmp_vec.size() - 1; j++) {
      printf("%zu, ", tmp_vec[j]);
      total_size *= tmp_vec[j];
    }
    printf("%zu]\n ", tmp_vec.back());
    total_size *= tmp_vec.back();

    std::vector<float> input(total_size, 0.0f);
    test_base::random_vector(input);

    float scal_factor = 2.0f;
    int scal_factor_i = static_cast<int>(scal_factor);
    std::vector<int64_t> input_shape = tmp_vec;
    std::vector<int64_t> output_shape = tmp_vec;
    output_shape[2] *= scal_factor_i;
    output_shape[3] *= scal_factor_i;
    size_t output_size = scal_factor_i * scal_factor_i * input.size();
    std::vector<float> output(output_size, 0.0f);

    xhcl::handle handle;

    auto input_tensor =
        xhcl::tensor(handle, input.data(), input_shape, xhcl::type::FP32,
                        xhcl::format_tag::NCHW);
    auto output_tensor = xhcl::tensor(
        handle, output_shape, xhcl::type::FP32, xhcl::format_tag::NCHW);

    xhcl::memcpy_h2d(input.data(), input_tensor);

    xhcl::upsample_nearest_2d(handle, input_tensor, output_tensor,
                                 scal_factor);

    xhcl::memcpy_d2h(output_tensor, output.data());

    std::vector<float> expected_result =
        upsample_nearest2d_cpu(input, tmp_vec, scal_factor);

    CHECK(test_base::ApproxEqual<float>(expected_result, output, 1E-6));

#ifdef BENCHMARK
    int64_t N = tmp_vec[0];
    int64_t C = tmp_vec[1];
    int64_t H = tmp_vec[2];
    int64_t W = tmp_vec[3];
    std::string test_info = "upsample_nearest2d TEST";
    std::string per_dims_size = "[" + std::to_string(N) + ", " +
                                std::to_string(C) + ", " + std::to_string(H) +
                                ", " + std::to_string(W) + "]";

    ankerl::nanobench::Bench b;
    b.title(test_info + per_dims_size)
        .unit("float")
        .warmup(warmup)
        .epochs(epochs)
        .relative(true)
        .epochIterations(200);
    b.performanceCounters(true);

    b.run("upsample_nearest2d_cpu_fp32", [&]() {
      std::vector<float> expected_result =
          upsample_nearest2d_cpu(input, tmp_vec, scal_factor);
    });

    b.run("upsample_nearest2d_sycl_fp32", [&]() {
      xhcl::upsample_nearest_2d(handle, input_tensor, output_tensor,
                                   scal_factor);
    });
#endif
  }
}
