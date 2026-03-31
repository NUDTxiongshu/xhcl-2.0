// #include "data_op_test.hpp"
// #include "doctest.h"
// #include "cpu_common.hpp"
// #include <cstdlib>
// #include <random>
// #include <vector>
// #include <iostream>
// #include <algorithm> // for std::shuffle
// #include <numeric>   // for std::iota

// // 开启测试宏
// #define SCATTER_FP32
// #define SCATTER_FP16
// #define SCATTER_INT32

// // =========================================================================
// // 1. 模板函数定义
// // =========================================================================
// template <typename T>
// void scatter_test(std::vector<T> &src, std::vector<int> &index,
//                   std::vector<T> &dst, 
//                   size_t size, // 只需要 size，不需要 shape 向量了
//                   bool is_int) {
//   xhcl::handle handle;

//   auto data_type = xhcl::type::FP32;
//   if (!is_int && sizeof(T) == 2) {
//     data_type = xhcl::type::FP16;
//   } else if (is_int) {
//     data_type = xhcl::type::INT32;
//   }

//   // 构造 1D 形状
//   std::vector<int64_t> shape = {static_cast<int64_t>(size)};

//   // 2. 创建 Device Tensor (使用 1D shape)
//   auto src_tensor = xhcl::tensor(handle, shape, data_type, xhcl::format_tag::DEFAULT);
//   auto index_tensor = xhcl::tensor(handle, shape, xhcl::type::INT32, xhcl::format_tag::DEFAULT);
//   auto dst_tensor = xhcl::tensor(handle, shape, data_type, xhcl::format_tag::DEFAULT);

//   // 3. 数据拷贝
//   xhcl::memcpy_h2d(src.data(), src_tensor);
//   xhcl::memcpy_h2d(index.data(), index_tensor);
//   xhcl::memcpy_h2d(dst.data(), dst_tensor);

//   // 4. 执行算子 (dim 传 0 即可，内部已忽略)
//   xhcl::scatter(handle, src_tensor, index_tensor, dst_tensor);
  
//   // 5. 取回结果
//   xhcl::memcpy_d2h(dst_tensor, dst.data());
// }

// // =========================================================================
// // 2. 显式实例化
// // =========================================================================
// template void scatter_test(std::vector<float> &src, std::vector<int> &index,
//                            std::vector<float> &dst, size_t size, bool is_int);
// template void scatter_test(std::vector<half> &src, std::vector<int> &index,
//                            std::vector<half> &dst, size_t size, bool is_int);
// template void scatter_test(std::vector<int> &src, std::vector<int> &index,
//                            std::vector<int> &dst, size_t size, bool is_int);

// // =========================================================================
// // 3. 通用测试逻辑宏
// // =========================================================================
// #define RUN_TEST_LOOP(TYPE_NAME, CPP_TYPE, IS_INT) \
//     const int NUM_TESTS = 10; \
//     /* 显存限制: 100MB (单元测试不需要太大) */ \
//     const size_t MAX_ELEMS = (100LL * 1024 * 1024) / sizeof(CPP_TYPE); \
//     \
//     static std::random_device rd; \
//     static std::mt19937 gen(rd()); \
//     /* 随机生成 1K 到 MAX 的大小 */ \
//     std::uniform_int_distribution<size_t> size_dist(1024, MAX_ELEMS); \
//     \
//     printf("-----scatter %s test (1D Flat, %d Random Cases)-----\n", #TYPE_NAME, NUM_TESTS); \
//     \
//     for (int i = 0; i < NUM_TESTS; i++) { \
//         /* 1. 随机生成 1D 大小 */ \
//         size_t size = size_dist(gen); \
//         printf("Case %d: size = %zu\n", i, size); \
//         \
//         /* 2. 准备数据 */ \
//         std::vector<CPP_TYPE> src(size); \
//         std::vector<int> index(size); \
//         std::vector<CPP_TYPE> dst_gpu(size, static_cast<CPP_TYPE>(0.0f)); \
//         std::vector<CPP_TYPE> dst_cpu(size, static_cast<CPP_TYPE>(0.0f)); \
//         \
//         cpu_base::random_vector(src); \
//         \
//         /* 3. 构造无冲突索引 (Shuffle) */ \
//         /* 生成 0, 1, 2 ... size-1 */ \
//         std::iota(index.begin(), index.end(), 0); \
//         /* 打乱顺序，模拟随机散布 */ \
//         std::shuffle(index.begin(), index.end(), gen); \
//         \
//         /* 4. 运行 GPU 测试 */ \
//         scatter_test(src, index, dst_gpu, size, IS_INT); \
//         \
//         /* 5. 运行 CPU Golden */ \
//         /* 注意：这里需要您确认 cpu_base::scatter 接口是否也改成了支持 1D */ \
//         /* 如果 data_op_cpu.cpp 还没改，您需要传入伪造的 1D shape */ \
//         std::vector<int64_t> shape_1d = {static_cast<int64_t>(size)}; \
//         cpu_base::scatter(src, index, dst_cpu); \
//         \
//         /* 6. 验证 */ \
//         CHECK(ApproxEqual<CPP_TYPE>(dst_cpu, dst_gpu)); \
//     }

// #ifdef SCATTER_FP32
// TEST_CASE("-----scatter fp32 test") {
//     RUN_TEST_LOOP(fp32, float, false);
// }
// #endif

// #ifdef SCATTER_FP16
// TEST_CASE("-----scatter fp16 test") {
//     RUN_TEST_LOOP(fp16, half, false);
// }
// #endif

// #ifdef SCATTER_INT32
// TEST_CASE("-----scatter int32 test") {
//     RUN_TEST_LOOP(int32, int, true);
// }
// #endif