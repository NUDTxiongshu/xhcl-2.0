#ifndef __ROCM_TENSOR_PRIVATE_HPP__
#define __ROCM_TENSOR_PRIVATE_HPP__

#include "rocm_common_impl.hpp"
#include "sycl_common_impl.hpp"
#include "tensor_private.hpp"

namespace xhcl {
class ts_data_rocm : virtual public ts_data_base {
 public:
  ts_data_rocm(void* h_data, int size, xhcl::type type)
      : ts_data_base(h_data, size, type) {
    DEBUG("ts_data_rocm construct1!\n");
  }
  ts_data_rocm(int size, xhcl::type type) : ts_data_base(size, type) {
    DEBUG("ts_data_rocm construct2!\n");
  }

  ~ts_data_rocm() {
    DEBUG("~ts_data_rocm enter!\n");
    auto tensor_base = dynamic_cast<xhcl::ts_data_base*>(this);
    auto type = tensor_base->getType();
    if (this->_rocm_ptr != nullptr) {
      auto rocm_ptr = static_cast<int8_t*>(this->_rocm_ptr);
      hipFree(rocm_ptr);
    }
  }

  void initPtr() {
    DEBUG("ts_data_rocm initPtr()!\n");
    auto data_base = static_cast<ts_data_base*>(this);
    auto size = data_base->getSize();
    auto type = data_base->getType();
    auto bpe = size_of_data_type(type);
    hipMalloc(&_rocm_ptr, sizeof(int8_t) * size * bpe);
    DEBUG("_rocm_ptr = %zu\n", _rocm_ptr);
  }

  void setDataPtr(void* new_ptr) {
    DEBUG("ts_data_rocm setDataPtr!\n");
    if (_rocm_ptr != nullptr) {
      auto delete_ptr = static_cast<int8_t*>(_rocm_ptr);
      hipFree(delete_ptr);
    }
    _rocm_ptr = new_ptr;
  }

  void* getDataPtr() {
    DEBUG("tensor_rocm getDataPtr!\n");
    DEBUG("_rocm_ptr = %zu\n", _rocm_ptr);
    return _rocm_ptr;
  }

 private:
  void* _rocm_ptr = nullptr;
};

}  // namespace xhcl

#endif  // __ROCM_TENSOR_PRIVATE_HPP__
