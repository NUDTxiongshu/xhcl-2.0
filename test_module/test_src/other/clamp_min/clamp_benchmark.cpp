#include "doctest.h"
#include "nanobench.h"
#include "test_module_common.hpp"

extern int32_t warmup;
extern int32_t epochs;

extern std::vector<std::vector<int64_t>> data_shape;

template <typename T>
static void clamp_cpu(std::vector<T> &input, std::vector<T> &output,
                      float upper, float lower) {
  for (int i = 0; i < input.size(); i++) {
    if (input[i] < lower) {
      output[i] = lower;
    } else if (input[i] > upper) {
      output[i] = upper;
    } else if (lower > upper) {
      output[i] = lower;
    } else {
      output[i] = input[i];
    }
  }
}

TEST_CASE("-----clamp_nearest_2d_scal_factor_function_test fp32") {
  printf("-----clamp_nearest_2d scal fp32 test-----\n");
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

    std::vector<float> input0(total_size, 0.0f);
    test_base::random_vector(input0);

    std::vector<float> output(total_size, 0.0f);
    std::vector<float> expected_result(total_size, 0.0f);

    float upper = 50.0f;
    float lower = 10.0f;

    float alpha = 1.0f;
    float beta = 0.0f;
    clamp_cpu(input0, expected_result, upper, lower);

    xhcl::handle handle;
    auto input0_tensor =
        xhcl::tensor(handle, {total_size}, xhcl::type::FP32,
                        xhcl::format_tag::DEFAULT);
    xhcl::memcpy_h2d(input0.data(), input0_tensor);

    xhcl::ops::clamp clamp(handle, xhcl::op_t::forward, input0_tensor,
                              &lower, &upper);
    clamp.run();
    handle.sync();
    xhcl::memcpy_d2h(input0_tensor, output.data());

    CHECK(test_base::ApproxEqual<float>(expected_result, output, 1E-6));
#ifdef BENCHMARK
    int64_t N = tmp_vec[0];
    int64_t C = tmp_vec[1];
    int64_t H = tmp_vec[2];
    int64_t W = tmp_vec[3];
    std::string test_info = "clamp_nearest2d TEST";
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

#ifdef CUDNN
    std::vector<float> input_r(1, 0.0f);
    cudnnHandle_t cudnn_handle;
    CUDNN_CALL(cudnnCreate(&cudnn_handle));
    cudnnTensorDescriptor_t input_desc;
    CUDNN_CALL(cudnnCreateTensorDescriptor(&input_desc));
    CUDNN_CALL(cudnnSetTensor4dDescriptor(
        input_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, 1, 1, total_size));
    float *d_input, *d_input_r;
    CUDA_CALL(cudaMalloc(&(d_input), total_size * sizeof(float)));
    CUDA_CALL(cudaMemcpy(d_input, input0.data(), total_size * sizeof(float),
                         cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMalloc(&(d_input_r), 1 * sizeof(float)));
    CUDA_CALL(cudaMemcpy(d_input_r, input_r.data(), 1 * sizeof(float),
                         cudaMemcpyHostToDevice));

    cudnnOpTensorDescriptor_t op_desc;
    CUDNN_CALL(cudnnCreateOpTensorDescriptor(&op_desc));
    CUDNN_CALL(cudnnSetOpTensorDescriptor(op_desc, CUDNN_OP_TENSOR_SQRT,
                                          CUDNN_DATA_FLOAT,
                                          CUDNN_NOT_PROPAGATE_NAN));

    b.run("clamp_cpu_fp32", [&]() {
      CUDNN_CALL(cudnnOpTensor(cudnn_handle, op_desc, &alpha, input_desc,
                               d_input, &alpha, input_desc, d_input_r, &beta,
                               input_desc, d_input));
      cudaDeviceSynchronize();
    });
    CUDNN_CALL(cudnnDestroyOpTensorDescriptor(op_desc));
    CUDNN_CALL(cudnnDestroyTensorDescriptor(input_desc));
    CUDNN_CALL(cudnnDestroy(cudnn_handle));
    CUDA_CALL(cudaFree(d_input));
    CUDA_CALL(cudaFree(d_input_r));
#endif

    b.run("clamp_sycl_fp32", [&]() {
      clamp.run();
      handle.sync();
    });
#endif
  }
}
