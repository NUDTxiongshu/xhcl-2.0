#pragma once
#include <vector>
#include <cstdint>

namespace cuda_base {

template <typename T>
struct ThrustContext {
    void* d_input;
    void* d_index;
    void* d_output;
    size_t size; // 元素个数
};

// 1. 准备 
template <typename T>
ThrustContext<T>* scatter_prepare(
    const std::vector<T>& input, 
    const std::vector<int>& index, 
    const std::vector<T>& output
);

// 2. 运行
template <typename T>
void scatter_run(ThrustContext<T>* ctx);

// 3. 清理
template <typename T>
void scatter_teardown(ThrustContext<T>* ctx);

// 4. 取回结果
template <typename T>
void scatter_get_result(ThrustContext<T>* ctx, std::vector<T>& host_vec);

// 同步函数
void device_sync();
} // namespace cuda_base