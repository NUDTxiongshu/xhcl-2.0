// #ifndef __CUDA_HISTGRAM_IMPL_CPP__
// #define __CUDA_HISTGRAM_IMPL_CPP__

// #include "cuda_histgram_impl.hpp"
// #include "cub/cub.cuh"

// namespace xhcl {
// namespace ops {

// void histgram_cuda::impl(xhcl::handle &handle, xhcl::tensor &input,
//                         xhcl::tensor &output, int num_levels, float lower_level,
//                         float upper_level) {

//   const size_t inputSize = input.t_desc->size;
//   const size_t outputSize = output.t_desc->size;
//   auto dtype = input.t_desc->type;
  
//   void *d_input = (static_cast<tensor_data *>(input.ts_data)
//                        ->getTensorPtr(handle, CUDA_BACKEND));
//   void *d_output = (static_cast<tensor_data *>(output.ts_data)
//                         ->getTensorPtr(handle, CUDA_BACKEND));

//   void* d_temp_storage = nullptr;
//   size_t temp_storage_bytes = 0;
//       cub::DeviceHistogram::HistogramEven(
//       d_temp_storage, temp_storage_bytes,
//       d_input, d_output,
//       num_levels,
//       lower_level, upper_level,
//       num_samples
//   );
//   cudaMalloc(&d_temp_storage, temp_storage_bytes);

//   cub::DeviceHistogram::HistogramEven(
//       d_temp_storage, temp_storage_bytes,
//       d_input, d_output,
//       num_levels+1,
//       lower_level, upper_level,
//       num_samples
//   );
//   cudaFree(d_temp_storage);
// }

// }  // namespace ops
// }  // namespace xhcl

// #endif  // __CUDA_HISTGRAM_IMPL_CPP__
