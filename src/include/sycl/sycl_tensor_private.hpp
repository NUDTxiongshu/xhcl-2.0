#ifndef __SYCL_TENSOR_PRIVATE_HPP__
#define __SYCL_TENSOR_PRIVATE_HPP__

#include "sycl_common_impl.hpp"
#include "tensor_private.hpp"

namespace xhcl {
class ts_data_sycl : virtual public ts_data_base {
 public:
  ts_data_sycl(void* h_data, int size, xhcl::type type)
      : ts_data_base(h_data, size, type) {
    DEBUG("ts_data_sycl construct1!\n");
    auto bpe = size_of_data_type(type);
    int8_t* host_ptr = static_cast<int8_t*>(h_data);
    ::sycl::buffer<int8_t>* sycl_buffer =
        new ::sycl::buffer<int8_t>(host_ptr, ::sycl::range<1>(size * bpe));
    _sycl_buffer = static_cast<void*>(sycl_buffer);
    // TODO(liuhao): not support data_type error!.
    // throw type_error("xhcl", "tensor_data_sycl", "data type error!");
  }

  ts_data_sycl(int size, xhcl::type type) : ts_data_base(size, type) {
    DEBUG("ts_data_sycl construct2!\n");
    auto bpe = size_of_data_type(type);
    ::sycl::buffer<int8_t>* sycl_buffer =
        new ::sycl::buffer<int8_t>(::sycl::range<1>(size * bpe));
    _sycl_buffer = static_cast<void*>(sycl_buffer);
  }

  ~ts_data_sycl() {
    DEBUG("~ts_data_sycl enter!\n");
    auto tensor_base = dynamic_cast<xhcl::ts_data_base*>(this);
    auto type = tensor_base->getType();
    if (this->_sycl_buffer != nullptr) {
      auto sycl_buffer =
          static_cast<::sycl::buffer<int8_t>*>(this->_sycl_buffer);
      delete sycl_buffer;
    }
  }

  void setDataPtr(void* new_ptr) {
    DEBUG("ts_data_sycl setDataPtr!\n");
    if (_sycl_buffer != nullptr) {
      auto delete_ptr = static_cast<::sycl::buffer<int8_t>*>(_sycl_buffer);
      delete delete_ptr;
    }
    _sycl_buffer = new_ptr;
  }

  void* getDataPtr() {
    DEBUG("ts_data_sycl getDataPtr!\n");
    if (_sycl_buffer != nullptr) {
      return _sycl_buffer;
    } else {
      throw nullptr_error("xhcl", __func__);
    }
  }

 private:
  void* _sycl_buffer = nullptr;
};

}  // namespace xhcl

#endif  // __SYCL_TENSOR_PRIVATE_HPP__
