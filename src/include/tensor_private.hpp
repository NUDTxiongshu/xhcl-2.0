#ifndef __TENSOR_PRIVATE_HPP__
#define __TENSOR_PRIVATE_HPP__

#include "common_impl.hpp"
#include "xhcl/common.hpp"

typedef enum { sycl_mem, cuda_mem, other_mem, rocm_mem, oneapi_mem, vuca_mem} tensor_type_t; //, oneapi_mem

namespace xhcl {

class ts_data_base {
 public:
  ts_data_base(void* h_data, int size, xhcl::type type) {
    DEBUG("ts_data_base construct1!\n");
    _size = size;
    _type = type;
  }

  ts_data_base(int size, xhcl::type type) {
    DEBUG("ts_data_base construct2!\n");
    _size = size;
    _type = type;
  }

  int getSize() { return _size; }

  xhcl::type getType() { return _type; }

 private:
  int _size;
  xhcl::type _type;
};

/* other tensor template */
// class ts_data_other : virtual public ts_data_base {
//  public:
//   ts_data_other(void* h_data, int size, xhcl::type type)
//       : ts_data_base(h_data, size, type) {
//     DEBUG("ts_data_other construct1!\n");
//   }
//   ts_data_other(int size, xhcl::type type) : ts_data_base(size, type) {
//     DEBUG("ts_data_other construct2!\n");
//   }

//   void initPtr() {
//     DEBUG("ts_data_other initPtr()!\n");
//     auto data_base = static_cast<ts_data_base*>(this);
//     auto size = data_base->getSize();
//     auto type = data_base->getType();
//     if (type == xhcl::type::FP32) {
//       // TODO(liuhao): other mem support
//     } else if (type == xhcl::type::FP16) {
//       // TODO(liuhao): other mem support
//     } else if (type == xhcl::type::INT32) {
//       // TODO(liuhao): other mem support
//     }
//   }

//   void setDataPtr(void* new_ptr) {
//     DEBUG("ts_data_other setDataPtr!\n");
//     if (_other_ptr != nullptr) {
//       // TODO(liuhao): other mem support
//     }
//   }

//   void* getDataPtr() {
//     DEBUG("ts_data_other getDataPtr!\n");
//     DEBUG("_other_ptr = %zu\n", _other_ptr);
//     return _other_ptr;
//   }

//  private:
//   void* _other_ptr = nullptr;
// };

}  // namespace xhcl

#endif  // __TENSOR_PRIVATE_HPP__
