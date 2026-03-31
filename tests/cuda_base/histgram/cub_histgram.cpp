// #include "cuda_base.hpp"

// namespace cuda_base {
// template void histgram_test(float* input, int* output, int num_levels,
//               float lower_level, float upper_level);

// template <typename T>
// void histgram_test(T* input, int* output, int num_levels,
//               float lower_level, float upper_level, size_t num_samples);  {
//     float* d_samples;
//     int* d_histogram;
//     CUDA_CALL(cudaMalloc(&d_samples, num_samples * sizeof(T)));
//     CUDA_CALL(cudaMalloc(&d_histogram, (num_levels - 1) * sizeof(int)));

//     CUDA_CALL(cudaMemcpy(d_samples, input, num_samples * sizeof(T), cudaMemcpyHostToDevice));

//     void* d_temp_storage = nullptr;
//     size_t temp_storage_bytes = 0;
    
//     cub::DeviceHistogram::HistogramEven(
//         d_temp_storage, temp_storage_bytes,
//         d_samples, d_histogram,
//         num_levels,
//         lower_level, upper_level,
//         num_samples
//     );
//     printf("HQ temp_storage_bytes=%d\n", temp_storage_bytes);
//     // 2. 分配临时存储
//     CUDA_CALL(cudaMalloc(&d_temp_storage, temp_storage_bytes));

//     // 3. 执行直方图计算
//     cub::DeviceHistogram::HistogramEven(
//         d_temp_storage, temp_storage_bytes,
//         d_samples, d_histogram,
//         num_levels+1,
//         lower_level, upper_level,
//         num_samples
//     );

//     // 4. 复制结果到主机
//     CUDA_CALL(cudaMemcpy(output, d_histogram, num_levels * sizeof(int), cudaMemcpyDeviceToHost));
// }

// }  // namespace cuda_base
