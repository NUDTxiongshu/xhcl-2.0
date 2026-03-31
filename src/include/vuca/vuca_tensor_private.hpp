#ifndef __VUCA_TENSOR_PRIVATE_HPP__
#define __VUCA_TENSOR_PRIVATE_HPP__

#include "vuca_common_impl.hpp"
#include "sycl_common_impl.hpp"
#include "tensor_private.hpp"

namespace xhcl {
class ts_data_vuca : virtual public ts_data_base {
 public:
  ts_data_vuca(void* h_data, int size, xhcl::type type)
      : ts_data_base(h_data, size, type) {
    DEBUG("ts_data_vuca construct1!\n");
  }
  ts_data_vuca(int size, xhcl::type type) : ts_data_base(size, type) {
    DEBUG("ts_data_vuca construct2!\n");
  }

  ~ts_data_vuca() {
    DEBUG("~ts_data_vuca enter!\n");
    auto tensor_base = dynamic_cast<xhcl::ts_data_base*>(this);
    auto type = tensor_base->getType();
    if (this->_vuca_ptr != nullptr) {
      auto vuca_ptr = static_cast<int8_t*>(this->_vuca_ptr);
      vaccrtFree(vuca_ptr);
    }
  }

  void initPtr() {
    DEBUG("ts_data_vuca initPtr()!\n");
    auto data_base = static_cast<ts_data_base*>(this);
    auto size = data_base->getSize();
    auto type = data_base->getType();
    auto bpe = size_of_data_type(type);
    vaccrtMalloc(0, sizeof(int8_t) * size * bpe, &_vuca_ptr);
    DEBUG("_vuca_ptr = %zu\n", _vuca_ptr);
  }

  void setDataPtr(void* new_ptr) {
    DEBUG("ts_data_vuca setDataPtr!\n");
    if (_vuca_ptr != nullptr) {
      auto delete_ptr = static_cast<int8_t*>(_vuca_ptr);
      vaccrtFree(delete_ptr);
    }
    _vuca_ptr = new_ptr;
  }

  void* getDataPtr() {
    DEBUG("tensor_vuca getDataPtr!\n");
    DEBUG("_vuca_ptr = %zu\n", _vuca_ptr);
    return _vuca_ptr;
  }

 private:
  void* _vuca_ptr = nullptr;
};

}  // namespace xhcl

#endif  // __VUCA_TENSOR_PRIVATE_HPP__
