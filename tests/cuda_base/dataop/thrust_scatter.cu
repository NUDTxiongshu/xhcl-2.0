#include <thrust/scatter.h>
#include <thrust/device_vector.h>
#include <cuda_bf16.h>
#include <vector>
#include "thrust_common.hpp"

namespace cuda_base {

//  Prepare 实现
template <typename T>
ThrustContext<T>* scatter_prepare(
    const std::vector<T>& input, 
    const std::vector<int>& index, 
    const std::vector<T>& output) 
{
    auto ctx = new ThrustContext<T>();
    ctx->size = input.size();

    // 分配并拷贝 
    ctx->d_input  = new thrust::device_vector<T>(input);
    ctx->d_index  = new thrust::device_vector<int>(index);
    ctx->d_output = new thrust::device_vector<T>(output);
    
    return ctx;
}

//  Run
template <typename T>
void scatter_run(ThrustContext<T>* ctx) {
    auto& d_input  = *static_cast<thrust::device_vector<T>*>(ctx->d_input);
    auto& d_index  = *static_cast<thrust::device_vector<int>*>(ctx->d_index);
    auto& d_output = *static_cast<thrust::device_vector<T>*>(ctx->d_output);

    thrust::scatter(d_input.begin(), d_input.end(), d_index.begin(), d_output.begin());
    
    cudaDeviceSynchronize(); 
}

//  Teardown 实现 
template <typename T>
void scatter_teardown(ThrustContext<T>* ctx) {
    delete static_cast<thrust::device_vector<T>*>(ctx->d_input);
    delete static_cast<thrust::device_vector<int>*>(ctx->d_index);
    delete static_cast<thrust::device_vector<T>*>(ctx->d_output);
    delete ctx;
}

//  Get Result 实现
template <typename T>
void scatter_get_result(ThrustContext<T>* ctx, std::vector<T>& host_vec) {
    auto& d_output = *static_cast<thrust::device_vector<T>*>(ctx->d_output);
    thrust::copy(d_output.begin(), d_output.end(), host_vec.begin());
}

// 同步
void device_sync() {
    cudaDeviceSynchronize();
}

// 显式实例化 
template ThrustContext<float>* scatter_prepare(const std::vector<float>&, const std::vector<int>&, const std::vector<float>&);
template void scatter_run<float>(ThrustContext<float>*);
template void scatter_teardown<float>(ThrustContext<float>*);
template void scatter_get_result<float>(ThrustContext<float>*, std::vector<float>&);

template ThrustContext<half>* scatter_prepare(const std::vector<half>&, const std::vector<int>&, const std::vector<half>&);
template void scatter_run<half>(ThrustContext<half>*);
template void scatter_teardown<half>(ThrustContext<half>*);
template void scatter_get_result<half>(ThrustContext<half>*, std::vector<half>&);

template ThrustContext<int>* scatter_prepare(const std::vector<int>&, const std::vector<int>&, const std::vector<int>&);
template void scatter_run<int>(ThrustContext<int>*);
template void scatter_teardown<int>(ThrustContext<int>*);
template void scatter_get_result<int>(ThrustContext<int>*, std::vector<int>&);

// 显式BF16 取回转换函数,由于thrust不支持bf16类型,所以这里用uint16_t来表示bf16数据，因为他们都是16位宽，scatter操作不涉及数据运算，只有数据的搬运，只要保证位数一样就行
template ThrustContext<uint16_t>* scatter_prepare(const std::vector<uint16_t>&, const std::vector<int>&, const std::vector<uint16_t>&);
template void scatter_run<uint16_t>(ThrustContext<uint16_t>*);
template void scatter_teardown<uint16_t>(ThrustContext<uint16_t>*);
template void scatter_get_result<uint16_t>(ThrustContext<uint16_t>*, std::vector<uint16_t>&);


} // namespace cuda_base