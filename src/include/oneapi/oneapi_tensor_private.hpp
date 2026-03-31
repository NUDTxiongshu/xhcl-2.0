// #ifndef __ONEAPI_TENSOR_PRIVATE_HPP__
// #define __ONEAPI_TENSOR_PRIVATE_HPP__

// #include "oneapi_common_impl.hpp"
// #include "sycl_common_impl.hpp"
// #include "tensor_private.hpp"

// namespace xhcl {
// class ts_data_oneapi : virtual public ts_data_base {
//  public:
//   ts_data_oneapi(void* h_data, int size, xhcl::type type)
//       : ts_data_base(h_data, size, type) {
//     DEBUG("ts_data_oneapi construct1!\n");
//   }
//   ts_data_oneapi(int size, xhcl::type type) : ts_data_base(size, type) {
//     DEBUG("ts_data_oneapi construct2!\n");
//   }

//   ~ts_data_oneapi() {
//     DEBUG("~ts_data_oneapi enter!\n");
//     auto tensor_base = dynamic_cast<xhcl::ts_data_base*>(this);
//     auto type = tensor_base->getType();
//     if (this->_oneapi_ptr != nullptr) {
//       auto oneapi_buffer =
//           static_cast<int8_t*>(this->_oneapi_ptr);
//       ::sycl::free(oneapi_buffer, *_sycl_queue);
//     }
//   }

//   void initPtr() {
//     DEBUG("ts_data_oneapi initPtr()!\n");
//     auto data_base = static_cast<ts_data_base*>(this);
//     auto size = data_base->getSize();
//     auto type = data_base->getType();
//     auto bpe = size_of_data_type(type);
//     int8_t* oneapi_buffer = ::sycl::malloc_device<int8_t>(size * bpe, *_sycl_queue);
//     _oneapi_ptr = static_cast<void*>(oneapi_buffer);
//     DEBUG("_oneapi_ptr = %zu\n", _oneapi_ptr);
//   }

//   void setDataPtr(void* new_ptr) {
//     DEBUG("ts_data_oneapi setDataPtr!\n");
//     if (_oneapi_ptr != nullptr) {
//       auto delete_ptr = static_cast<int8_t*>(_oneapi_ptr);
//       ::sycl::free(delete_ptr, *_sycl_queue);
//     }
//     _oneapi_ptr = new_ptr;
//   }

//   void* getDataPtr() {
//     DEBUG("tensor_oneapi getDataPtr!\n");
//     DEBUG("_oneapi_ptr = %zu\n", _oneapi_ptr);
//     return _oneapi_ptr;
//   }

//   ::sycl::queue * _sycl_queue = nullptr;
//  private:
//   void* _oneapi_ptr = nullptr;
// };

// }  // namespace xhcl

// #endif  // __ONEAPI_TENSOR_PRIVATE_HPP__
