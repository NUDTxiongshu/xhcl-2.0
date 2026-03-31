#include "doctest.h"
#include "nanobench.h"
#include "test_module_common.hpp"

extern int32_t warmup;
extern int32_t epochs;

extern std::vector<std::vector<int64_t>> data_shape;

template <typename T>
std::vector<T> index_select(std::vector<T> &input,
                            std::vector<int64_t> input_shape, size_t dim,
                            std::vector<int64_t> index) {
  std::vector<int64_t> output_shape = input_shape;
  output_shape[dim] = index.size();
  size_t output_size = 1;
  for (int i = 0; i < output_shape.size(); i++) {
    output_size *= output_shape[i];
  }
  std::vector<T> output(output_size, static_cast<T>(0.0f));
  int input_w = input_shape[3];
  int input_hw = input_w * input_shape[2];
  int input_chw = input_hw * input_shape[1];
  int output_c = output_shape[1];
  int output_h = output_shape[2];
  int output_w = output_shape[3];
  int output_hw = output_w * output_shape[2];
  int output_chw = output_hw * output_shape[1];
  for (int i = 0; i < output.size(); i++) {
    int n_idx_out = i / output_chw;
    int c_idx_out = (i / output_hw) % output_c;
    int h_idx_out = (i / output_w) % output_h;
    int w_idx_out = i % output_w;
    int n_idx_in = dim == 0 ? index[n_idx_out] : n_idx_out;
    int c_idx_in = dim == 1 ? index[c_idx_out] : c_idx_out;
    int h_idx_in = dim == 2 ? index[h_idx_out] : h_idx_out;
    int w_idx_in = dim == 3 ? index[w_idx_out] : w_idx_out;
    int idx_in = n_idx_in * input_chw + c_idx_in * input_hw +
                 h_idx_in * input_w + w_idx_in;
    output[i] = input[idx_in];
  }
  return output;
}

TEST_CASE("-----index_select_nearest_2d_scal_factor_function_test fp32") {
  printf("-----index_select_nearest_2d scal fp32 test-----\n");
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

    size_t dim = 1;
    std::vector<int64_t> index = {1, 2};

    auto input_dims = tmp_vec;
    auto output_dims = tmp_vec;
    output_dims[dim] = index.size();
    size_t output_size = 1;
    for (int j = 0; j < output_dims.size(); j++) {
      output_size *= output_dims[j];
    }
    std::vector<float> output(output_size, 0.0f);

    xhcl::handle handle;

    auto input_tensor = xhcl::tensor(handle, input_dims, xhcl::type::FP32,
                                        xhcl::format_tag::NCHW);
    auto output_tensor = xhcl::tensor(
        handle, output_dims, xhcl::type::FP32, xhcl::format_tag::NCHW);

    xhcl::memcpy_h2d(input.data(), input_tensor);

    xhcl::index_select(handle, input_tensor, output_tensor, dim, index);

    std::vector<float> expected_result =
        index_select(input, tmp_vec, dim, index);

    xhcl::memcpy_d2h(output_tensor, output.data());

    CHECK(test_base::ApproxEqual<float>(expected_result, output, 1E-6));
#ifdef BENCHMARK
    int64_t N = tmp_vec[0];
    int64_t C = tmp_vec[1];
    int64_t H = tmp_vec[2];
    int64_t W = tmp_vec[3];
    std::string test_info = "index_select_nearest2d TEST";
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

    b.run("index_select_cpu_fp32", [&]() {
      std::vector<float> expected_result =
          index_select(input, tmp_vec, dim, index);
    });

    b.run("index_select_sycl_fp32", [&]() {
      xhcl::index_select(handle, input_tensor, output_tensor, dim, index);
    });
#endif
  }
}
