#include "cuda_base.hpp"

namespace cuda_base {

template void fusion_bmm_test(float* A, float* B, float* C, int batchCount,
                              int M, int N, int K, bool is_int);

template void fusion_bmm_test(half* A, half* B, half* C, int batchCount, int M,
                              int N, int K, bool is_int);

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <iostream>
#include <type_traits>

// Helper function to get CUDA data type
template <typename T>
cublasDataType_t getCudaDataType();

template <>
cublasDataType_t getCudaDataType<float>() {
  return CUDA_R_32F;  // For float
}

template <>
cublasDataType_t getCudaDataType<double>() {
  return CUDA_R_64F;  // For double
}

template <>
cublasDataType_t getCudaDataType<__half>() {
  return CUDA_R_16F;  // For half-precision
}

// // BMM implementation using cublasGemmBatchedEx
// template <typename T>
// void bmm_test(T* A, T* B, T* C, int batchCount, int M, int N, int K, bool
// is_int) {
//     // Create cuBLAS handle
//     cublasHandle_t handle;
//     cublasCreate(&handle);

//     // Scaling factors
//     T alpha = static_cast<T>(1.0);
//     T beta = static_cast<T>(0.0);

//     // Pointers to device arrays (A, B, and C) for batched matrix
//     multiplication T** A_array = new T*[batchCount]; T** B_array = new
//     T*[batchCount]; T** C_array = new T*[batchCount];

//     for (int i = 0; i < batchCount; i++) {
//         A_array[i] = A + i * M * K;
//         B_array[i] = B + i * K * N;
//         C_array[i] = C + i * M * N;
//     }

//     // Allocate memory on device for pointers
//     T** d_A_array;
//     T** d_B_array;
//     T** d_C_array;
//     cudaMalloc(&d_A_array, batchCount * sizeof(T*));
//     cudaMalloc(&d_B_array, batchCount * sizeof(T*));
//     cudaMalloc(&d_C_array, batchCount * sizeof(T*));

//     // Copy pointers to device
//     cudaMemcpy(d_A_array, A_array, batchCount * sizeof(T*),
//     cudaMemcpyHostToDevice); cudaMemcpy(d_B_array, B_array, batchCount *
//     sizeof(T*), cudaMemcpyHostToDevice); cudaMemcpy(d_C_array, C_array,
//     batchCount * sizeof(T*), cudaMemcpyHostToDevice);

//     // Call cuBLAS function for batched GEMM
//     cublasGemmBatchedEx(handle,
//                         CUBLAS_OP_N, CUBLAS_OP_N,  // No transpose
//                         M, N, K,                   // Matrix dimensions
//                         &alpha,                    // Alpha
//                         (void**)d_A_array, getCudaDataType<T>(), M,  // A
//                         (void**)d_B_array, getCudaDataType<T>(), K,  // B
//                        &beta,                     // Beta
//                         (void**)d_C_array, getCudaDataType<T>(), M,  // C
//                         batchCount,                // Number of matrices in
//                         the batch getCudaDataType<T>(),      // Compute data
//                         type CUBLAS_GEMM_DEFAULT);      // Default algorithm

//     // Synchronize device
//     cudaDeviceSynchronize();

//     // Cleanup
//     cudaFree(d_A_array);
//     cudaFree(d_B_array);
//     cudaFree(d_C_array);
//     delete[] A_array;
//     delete[] B_array;
//     delete[] C_array;

//     // Destroy cuBLAS handle
//     cublasDestroy(handle);
// }

template <typename T>
void fusion_bmm_test(T* A, T* B, T* C, int batchCount, int M, int N, int K,
                     bool is_int) {
  // Create cuBLAS handle
  cublasHandle_t handle;
  cublasCreate(&handle);

  // Scaling factors
  T alpha = static_cast<T>(1.0);
  T beta = static_cast<T>(0.0);

  // Allocate device memory for A, B, and C
  T *d_A, *d_B, *d_C;
  size_t sizeA = batchCount * M * K * sizeof(T);
  size_t sizeB = batchCount * K * N * sizeof(T);
  size_t sizeC = batchCount * M * N * sizeof(T);

  cudaMalloc(&d_A, sizeA);
  cudaMalloc(&d_B, sizeB);
  cudaMalloc(&d_C, sizeC);

  // Copy host memory to device memory
  cudaMemcpy(d_A, A, sizeA, cudaMemcpyHostToDevice);
  cudaMemcpy(d_B, B, sizeB, cudaMemcpyHostToDevice);

  // Array of pointers for batched multiplication
  T** A_array = new T*[batchCount];
  T** B_array = new T*[batchCount];
  T** C_array = new T*[batchCount];

  for (int i = 0; i < batchCount; i++) {
    A_array[i] = d_A + i * M * K;
    B_array[i] = d_B + i * K * N;
    C_array[i] = d_C + i * M * N;
  }

  // Allocate memory for the device-side pointer arrays
  T** d_A_array;
  T** d_B_array;
  T** d_C_array;
  cudaMalloc(&d_A_array, batchCount * sizeof(T*));
  cudaMalloc(&d_B_array, batchCount * sizeof(T*));
  cudaMalloc(&d_C_array, batchCount * sizeof(T*));

  // Copy pointer arrays to the device
  cudaMemcpy(d_A_array, A_array, batchCount * sizeof(T*),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_B_array, B_array, batchCount * sizeof(T*),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_C_array, C_array, batchCount * sizeof(T*),
             cudaMemcpyHostToDevice);

  // Call cuBLAS function for batched GEMM
  cublasGemmBatchedEx(
      handle, CUBLAS_OP_N, CUBLAS_OP_N,  // No transpose
      N, M, K,                           // Matrix dimensions
      &alpha,                            // Alpha
      reinterpret_cast<void**>(d_B_array), getCudaDataType<T>(), N,  // A
      reinterpret_cast<void**>(d_A_array), getCudaDataType<T>(), K,  // B
      &beta,                                                         // Beta
      reinterpret_cast<void**>(d_C_array), getCudaDataType<T>(), N,  // C
      batchCount,            // Number of matrices in the batch
      getCudaDataType<T>(),  // Compute data type
      CUBLAS_GEMM_DEFAULT);  // Default algorithm

  // Copy result back to host
  cudaMemcpy(C, d_C, sizeC, cudaMemcpyDeviceToHost);

  // Synchronize device
  cudaDeviceSynchronize();

  // Cleanup
  cudaFree(d_A);
  cudaFree(d_B);
  cudaFree(d_C);
  cudaFree(d_A_array);
  cudaFree(d_B_array);
  cudaFree(d_C_array);
  delete[] A_array;
  delete[] B_array;
  delete[] C_array;

  // Destroy cuBLAS handle
  cublasDestroy(handle);
}

// template <typename T>
// void fusion_bmm_test(T* A, T* B, T* C, int batchCount, int M, int N, int K,
//                      bool is_int) {
//   // Create cuBLAS handle
//   cublasHandle_t handle;
//   cublasCreate(&handle);

//   float *d_A, *d_B, *d_C;
//   cudaMalloc(&d_A, batchCount * M * K * sizeof(float));
//   cudaMalloc(&d_B, batchCount * K * N * sizeof(float));
//   cudaMalloc(&d_C, batchCount * M * N * sizeof(float));

//   cudaMemcpy(d_A, A, batchCount * M * K * sizeof(float),
//              cudaMemcpyHostToDevice);
//   cudaMemcpy(d_B, B, batchCount * K * N * sizeof(float),
//              cudaMemcpyHostToDevice);
//   // Scaling factors for multiplication
//   float alpha = 1.0f;
//   float beta = 0.0f;

//   // Stride: the number of elements between consecutive matrices in A, B, and
//   C int strideA = M * K; int strideB = K * N; int strideC = M * N;

//   // Call cublasGemmStridedBatched for batch matrix multiplication
//   cublasSgemmBatched(
//       handle, CUBLAS_OP_N, CUBLAS_OP_N,  // No transpose
//       M, N, K,                           // Matrix dimensions
//       &alpha,                            // alpha
//       d_A, M,  // A matrix, leading dimension and stride
//       d_B, K,  // B matrix, leading dimension and stride
//       &beta,            // beta
//       d_C, M,  // C matrix, leading dimension and stride
//       batchCount);      // Batch size
//   // Copy result back to host
//   cudaMemcpy(C, d_C, batchCount * M * N * sizeof(float),
//   cudaMemcpyDeviceToHost);
//   // Free device memory
//   cudaFree(d_A);
//   cudaFree(d_B);
//   cudaFree(d_C);
//   // Destroy cuBLAS handle
//   cublasDestroy(handle);
// }

}  // namespace cuda_base
