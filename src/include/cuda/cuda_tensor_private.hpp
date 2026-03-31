#ifndef __CUDA_TENSOR_PRIVATE_HPP__
#define __CUDA_TENSOR_PRIVATE_HPP__

#include "cuda_common_impl.hpp"
#include "sycl_common_impl.hpp"
#include "tensor_private.hpp"

namespace xhcl {
class ts_data_cuda : virtual public ts_data_base {
 public:
  ts_data_cuda(void* h_data, int size, xhcl::type type)
      : ts_data_base(h_data, size, type) {
    DEBUG("ts_data_cuda construct1!\n");
  }
  ts_data_cuda(int size, xhcl::type type) : ts_data_base(size, type) {
    DEBUG("ts_data_cuda construct2!\n");
  }

  ~ts_data_cuda() {
    DEBUG("~ts_data_cuda enter!\n");
    auto tensor_base = dynamic_cast<xhcl::ts_data_base*>(this);
    auto type = tensor_base->getType();
    if (this->_cuda_ptr != nullptr) {
      auto cuda_ptr = static_cast<int8_t*>(this->_cuda_ptr);
      cudaFree(cuda_ptr);
    }
  }

  void initPtr() {
    DEBUG("ts_data_cuda initPtr()!\n");
    auto data_base = static_cast<ts_data_base*>(this);
    auto size = data_base->getSize();
    auto type = data_base->getType();
    auto bpe = size_of_data_type(type);
    cudaMalloc(&_cuda_ptr, sizeof(int8_t) * size * bpe);
    DEBUG("_cuda_ptr = %zu\n", _cuda_ptr);
  }

  void setDataPtr(void* new_ptr) {
    DEBUG("ts_data_cuda setDataPtr!\n");
    if (_cuda_ptr != nullptr) {
      auto delete_ptr = static_cast<int8_t*>(_cuda_ptr);
      cudaFree(delete_ptr);
    }
    _cuda_ptr = new_ptr;
  }

  void* getDataPtr() {
    DEBUG("tensor_cuda getDataPtr!\n");
    DEBUG("_cuda_ptr = %zu\n", _cuda_ptr);
    return _cuda_ptr;
  }

 private:
  void* _cuda_ptr = nullptr;
};

}  // namespace xhcl

#endif  // __CUDA_TENSOR_PRIVATE_HPP__
