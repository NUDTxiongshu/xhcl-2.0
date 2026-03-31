#ifndef _TENSOR_CPP_
#define _TENSOR_CPP_

#include "common_impl.hpp"
#include "sycl_common_impl.hpp"
#include "tensor_common.hpp"
#ifdef NVIDIA_PLATFORM
#include "cuda_common_impl.hpp"
#endif

#ifdef AMD_PLATFORM
#include "rocm_common_impl.hpp"
#endif

#ifdef INTEL_PLATFORM
#include "oneapi_common_impl.hpp"
#endif

#ifdef VAST_PLATFORM
#include "vuca_common_impl.hpp"
#endif

namespace xhcl {

tensor::tensor(xhcl::handle& handle, xhcl::dims t_dims, xhcl::type t_type,
               xhcl::format_tag t_ftag)
    : handle(handle) {
  size_t data_size = 1;
  for (int i = 0; i < t_dims.size(); i++) {
    data_size *= t_dims[i];
  }
  this->t_desc = new tensor_desc_t;
  this->t_desc->dims = t_dims;
  this->t_desc->type = t_type;
  this->t_desc->ftag = t_ftag;
  this->t_desc->size = data_size;
  int bpe = 4;
  if (t_type == xhcl::type::FP16) {
    bpe = 2;
  } else if (t_type == xhcl::type::BOOL) {
    bpe = 1;
  }
  /* USM Demo*/
  // auto queue =
  //     static_cast<::sycl::queue*>((this->handle.getStream().getSyclQueue())[0]);
  // this->t_data = ::sycl::malloc_device(data_size * sizeof(bpe), *queue);
  this->ts_data = static_cast<void*>(new tensor_data(data_size, t_type));
  _ref_cnt = new std::atomic_int(1);
}

tensor::tensor(xhcl::handle& handle, void* data, xhcl::dims t_dims,
               xhcl::type t_type, xhcl::format_tag t_ftag)
    : handle(handle) {
  size_t data_size = 1;
  for (int i = 0; i < t_dims.size(); i++) {
    data_size *= t_dims[i];
  }

  this->t_desc = new tensor_desc_t;
  this->t_desc->dims = t_dims;
  this->t_desc->type = t_type;
  this->t_desc->ftag = t_ftag;
  this->t_desc->size = data_size;
  int bpe = 4;
  if (t_type == xhcl::type::FP16) {
    bpe = 2;
  } else if (t_type == xhcl::type::BOOL) {
    bpe = 1;
  }
  /* USM Demo */
  // auto queue =
  //     static_cast<::sycl::queue*>((this->handle.getStream().getSyclQueue())[0]);
  // this->host_t_data = data;
  // this->t_data = ::sycl::malloc_device(data_size * sizeof(bpe), *queue);
  // queue->memcpy(t_data, data, data_size * sizeof(float)).wait();
  this->ts_data = static_cast<void*>(new tensor_data(data, data_size, t_type));
  _ref_cnt = new std::atomic_int(1);
}

tensor::~tensor() {
  DEBUG("~tensor enter!\n");
  (*_ref_cnt)--;
  auto ref_cnt = _ref_cnt->load();
  if (ref_cnt == 0) {
    auto queue = static_cast<::sycl::queue*>(
        (this->handle.getStream().getSyclQueue())[0]);
    /* USM Demo */
    // if (this->t_data != nullptr) {
    //   if (this->t_desc->type == xhcl::type::FP32) {
    //     auto delete_ptr = static_cast<float*>(this->t_data);
    //     ::sycl::free(delete_ptr, *queue);
    //   } else if (this->t_desc->type == xhcl::type::INT32) {
    //     auto delete_ptr = static_cast<int*>(this->t_data);
    //     ::sycl::free(delete_ptr, *queue);
    //   } else if (this->t_desc->type == xhcl::type::BOOL) {
    //     auto delete_ptr = static_cast<bool*>(this->t_data);
    //     ::sycl::free(delete_ptr, *queue);
    //   }
    //   this->t_data = nullptr;
    // }

    if (this->ts_data != nullptr) {
      auto ts_data = static_cast<xhcl::tensor_data*>(this->ts_data);
      delete ts_data;
    }
    if (this->t_desc != nullptr) {
      delete t_desc;
      this->t_desc = nullptr;
    }
    delete _ref_cnt;
  }
}

// template <typename T>
// T* tensor::data() {
//   if (std::is_same<T, float>::value || std::is_same<T, int>::value ||
//       std::is_same<T, bool>::value) {
//     if (this->t_data != nullptr) {
//       return static_cast<T*>(this->t_data);
//     } else {
//       throw invalid_argument("xhcl", "tensor.data()", "no data can be
//       got!");
//     }
//   } else {
//     throw type_error("xhcl", "tensor.data()", "not support data type!");
//   }
// }

}  // namespace xhcl

#endif  // _TENSOR_CPP_
