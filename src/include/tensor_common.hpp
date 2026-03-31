#ifndef __TENSOR_COMMON_HPP__
#define __TENSOR_COMMON_HPP__

#ifdef NVIDIA_PLATFORM
#include "cuda_tensor_private.hpp"
#endif

#ifdef AMD_PLATFORM
#include "rocm_tensor_private.hpp"
#endif

// #ifdef INTEL_PLATFORM
// #include "oneapi/oneapi_tensor_private.hpp"
// #endif

#ifdef VAST_PLATFORM
#include "vuca_tensor_private.hpp"
#endif

#include "sycl_tensor_private.hpp"
#include "xhcl/tensor.hpp"

#define SYCL_BACKEND "sycl"
#define CUDA_BACKEND "cuda"
#define ROCM_BACKEND "rocm"
// #define ONEAPI_BACKEND "oneapi"
#define VUCA_BACKEND "vuca"
namespace xhcl {

#ifndef NVIDIA_PLATFORM
class ts_data_cuda : virtual public ts_data_base {
 public:
  ts_data_cuda(void* h_data, int size, xhcl::type type)
      : ts_data_base(h_data, size, type) {
    DEBUG("ts_data_cuda construct1!\n");
  }
  ts_data_cuda(int size, xhcl::type type) : ts_data_base(size, type) {
    DEBUG("ts_data_cuda construct2!\n");
  }

  ~ts_data_cuda() {}

 private:
  void* _cuda_ptr = nullptr;
};
#endif

#ifndef AMD_PLATFORM
class ts_data_rocm : virtual public ts_data_base {
 public:
  ts_data_rocm(void* h_data, int size, xhcl::type type)
      : ts_data_base(h_data, size, type) {
    DEBUG("ts_data_rocm construct1!\n");
  }
  ts_data_rocm(int size, xhcl::type type) : ts_data_base(size, type) {
    DEBUG("ts_data_rocm construct2!\n");
  }

  ~ts_data_rocm() {}

 private:
  void* _rocm_ptr = nullptr;
};
#endif

// #ifndef INTEL_PLATFORM
// class ts_data_oneapi : virtual public ts_data_base {
//  public:
//   ts_data_oneapi(void* h_data, int size, xhcl::type type)
//       : ts_data_base(h_data, size, type) {
//     DEBUG("ts_data_oneapi construct1!\n");
//   }
//   ts_data_oneapi(int size, xhcl::type type) : ts_data_base(size, type) {
//     DEBUG("ts_data_oneapi construct2!\n");
//   }

//   ~ts_data_oneapi() {}

//  private:
//   void* _oneapi_ptr = nullptr;
// };
// #endif

#ifndef VAST_PLATFORM
class ts_data_vuca : virtual public ts_data_base {
 public:
  ts_data_vuca(void* h_data, int size, xhcl::type type)
      : ts_data_base(h_data, size, type) {
    DEBUG("ts_data_vuca construct1!\n");
  }
  ts_data_vuca(int size, xhcl::type type) : ts_data_base(size, type) {
    DEBUG("ts_data_vuca construct2!\n");
  }

  ~ts_data_vuca() {}

 private:
  void* _vuca_ptr = nullptr;
};
#endif

class tensor_data : public ts_data_cuda, public ts_data_sycl, public ts_data_rocm, public ts_data_vuca{ //, public ts_data_oneapi
 public:
  tensor_data(void* h_data, int size, xhcl::type type)
      : ts_data_sycl(h_data, size, type),
        ts_data_cuda(h_data, size, type),
        ts_data_rocm(h_data, size, type),
        // ts_data_oneapi(h_data, size, type),
        ts_data_vuca(h_data, size, type),
        ts_data_base(h_data, size, type) {
    DEBUG("tensor_data construct1!\n");
    _h_data = h_data;
  }

  tensor_data(int size, xhcl::type type)
      : ts_data_base(size, type),
        ts_data_cuda(size, type),
        ts_data_rocm(size, type),
        // ts_data_oneapi(size, type),
        ts_data_vuca(size, type),
        ts_data_sycl(size, type) {
    DEBUG("tensor_data construct2!\n");
  }

  ~tensor_data() {}

  int getMemType() { return _mem_type; }

  void* getHostPtr() { return _h_data; }

  void* getTensorPtr() {
    if (_mem_type == tensor_type_t::cuda_mem) {
#ifdef NVIDIA_PLATFORM
      DEBUG("getTensor CUDA\n");
      ts_data_cuda* ts_cuda = static_cast<ts_data_cuda*>(this);
      void* cuda_data_ptr = ts_cuda->getDataPtr();
      return cuda_data_ptr;
#else
      throw unsupported_device("xhcl", __func__);
#endif
    } else if (_mem_type == tensor_type_t::rocm_mem) {
#ifdef AMD_PLATFORM
      DEBUG("getTensor ROCM\n");
      ts_data_rocm* ts_rocm = static_cast<ts_data_rocm*>(this);
      void* rocm_data_ptr = ts_rocm->getDataPtr();
      return rocm_data_ptr;
#else
      throw unsupported_device("xhcl", __func__);
#endif
//     } else if (_mem_type == tensor_type_t::oneapi_mem) {
// #ifdef INTEL_PLATFORM
//       DEBUG("getTensor ONEAPI\n");
//       ts_data_oneapi* ts_oneapi = static_cast<ts_data_oneapi*>(this);
//       void* oneapi_data_ptr = ts_oneapi->getDataPtr();
//       return oneapi_data_ptr;
// #else
//       throw unsupported_device("xhcl", __func__);
// #endif
    } else if (_mem_type == tensor_type_t::vuca_mem) {
#ifdef VAST_PLATFORM
      DEBUG("getTensor VUCA\n");
      ts_data_vuca* ts_vuca = static_cast<ts_data_vuca*>(this);
      void* vuca_data_ptr = ts_vuca->getDataPtr();
      return vuca_data_ptr;
#else
      throw unsupported_device("xhcl", __func__);
#endif
    } else {
      DEBUG("getTensor SYCL\n");
      ts_data_sycl* ts_sycl = static_cast<ts_data_sycl*>(this);
      void* sycl_data_ptr = ts_sycl->getDataPtr();
      return sycl_data_ptr;
    }
  }

  void* getTensorPtr(xhcl::handle& handle, std::string backend) {
    DEBUG("getTensorPtr new enter!\n");
#ifdef NVIDIA_PLATFORM
    if (backend == "cuda") {
      auto ts_data_i = this;
      if (ts_data_i->getMemType() == tensor_type_t::sycl_mem) {
        DEBUG("swapCudaPtr!\n");
        ts_data_i->swapCudaPtr(handle);
      }
    } else if (backend == "sycl") {
      auto ts_data_i = this;
      if (ts_data_i->getMemType() == tensor_type_t::cuda_mem) {
        DEBUG("swapSyclPtr!\n");
        ts_data_i->swapSyclPtr(handle);
      }
    }
#endif

#ifdef AMD_PLATFORM
    if (backend == "rocm") {
      auto ts_data_i = this;
      if (ts_data_i->getMemType() == tensor_type_t::sycl_mem) {
        DEBUG("swapRocmPtr!\n");
        ts_data_i->swapRocmPtr(handle);
      }
    } else if (backend == "sycl") {
      auto ts_data_i = this;
      if (ts_data_i->getMemType() == tensor_type_t::rocm_mem) {
        DEBUG("swapSyclPtr!\n");
        ts_data_i->swapSyclPtr(handle);
      }
    }
#endif

// #ifdef INTEL_PLATFORM
//     if (backend == "oneapi") {
//       auto ts_data_i = this;
//       if (ts_data_i->getMemType() == tensor_type_t::sycl_mem) {
//         printf("HQ backend == oneapi\n");
//         DEBUG("swapOneapiPtr!\n");
//         ts_data_i->swapOneapiPtr(handle);
//       }
//     } else if (backend == "sycl") {
//       auto ts_data_i = this;
//       if (ts_data_i->getMemType() == tensor_type_t::oneapi_mem) {
//         DEBUG("swapSyclPtr!\n");
//         ts_data_i->swapSyclPtr(handle);
//       }
//     }
// #endif

#ifdef VAST_PLATFORM
    if (backend == "vuca") {
      auto ts_data_i = this;
      if (ts_data_i->getMemType() == tensor_type_t::sycl_mem) {
        DEBUG("swapVucaPtr!\n");
        ts_data_i->swapVucaPtr(handle);
      }
    } else if (backend == "sycl") {
      auto ts_data_i = this;
      if (ts_data_i->getMemType() == tensor_type_t::vuca_mem) {
        DEBUG("swapSyclPtr!\n");
        ts_data_i->swapSyclPtr(handle);
      }
    }
#endif

    // ptr_get
    if (_mem_type == tensor_type_t::cuda_mem) {
#ifdef NVIDIA_PLATFORM
      DEBUG("getTensor CUDA\n");
      ts_data_cuda* ts_cuda = static_cast<ts_data_cuda*>(this);
      void* cuda_data_ptr = ts_cuda->getDataPtr();
      return cuda_data_ptr;
#else
      throw unsupported_device("xhcl", __func__);
#endif
    } else if (_mem_type == tensor_type_t::rocm_mem) {
#ifdef AMD_PLATFORM
      DEBUG("getTensor ROCM\n");
      ts_data_rocm* ts_rocm = static_cast<ts_data_rocm*>(this);
      void* rocm_data_ptr = ts_rocm->getDataPtr();
      return rocm_data_ptr;
#else
      throw unsupported_device("xhcl", __func__);
#endif
//     }else if (_mem_type == tensor_type_t::oneapi_mem) {
// #ifdef INTEL_PLATFORM
//       DEBUG("getTensor INTEL\n");
//       ts_data_oneapi* ts_oneapi = static_cast<ts_data_oneapi*>(this);
//       void* oneapi_data_ptr = ts_oneapi->getDataPtr();
//       return oneapi_data_ptr;
// #else
//       throw unsupported_device("xhcl", __func__);
// #endif
    } else if (_mem_type == tensor_type_t::vuca_mem) {
#ifdef VAST_PLATFORM
      DEBUG("getTensor VAST\n");
      ts_data_vuca* ts_vuca = static_cast<ts_data_vuca*>(this);
      void* vuca_data_ptr = ts_vuca->getDataPtr();
      return vuca_data_ptr;
#else
      throw unsupported_device("xhcl", __func__);
#endif
    } else {
      DEBUG("getTensor SYCL\n");
      ts_data_sycl* ts_sycl = static_cast<ts_data_sycl*>(this);
      void* sycl_data_ptr = ts_sycl->getDataPtr();
      return sycl_data_ptr;
    }
  }

  // only Cuda Rocm Oneapi Vast Now
  // d2h + h2d
#ifdef NVIDIA_PLATFORM
  void swapCudaPtr(xhcl::handle& handle) {
    _mem_type = tensor_type_t::cuda_mem;
    DEBUG("tensor_data swapCudaPtr()!\n");
    ::sycl::queue* sycl_queue =
        static_cast<::sycl::queue*>((handle.getStream().getSyclQueue())[0]);
    ts_data_base* ts_base = static_cast<ts_data_base*>(this);
    ts_data_cuda* ts_cuda = static_cast<ts_data_cuda*>(this);
    ts_data_sycl* ts_sycl = static_cast<ts_data_sycl*>(this);
    int size = ts_base->getSize();
    xhcl::type type = ts_base->getType();
    auto bpe = size_of_data_type(type);
    auto real_size = size * bpe;
    if (ts_sycl->getDataPtr() != nullptr) {
      if (ts_cuda->getDataPtr() == nullptr) {
        ts_cuda->initPtr();
      }
      int8_t* cur_h_data = ::sycl::malloc_host<int8_t>(real_size, *sycl_queue);
      ::sycl::buffer<int8_t>* sycl_buffer =
          static_cast<::sycl::buffer<int8_t>*>(ts_sycl->getDataPtr());
      sycl_queue
          ->submit([&](::sycl::handler& cgh) {
            auto data_out =
                sycl_buffer->template get_access<::sycl::access::mode::read>(
                    cgh);
            cgh.copy(data_out, cur_h_data);
          })
          .wait();
      cudaMemcpy(ts_cuda->getDataPtr(), cur_h_data, sizeof(int8_t) * real_size,
                 cudaMemcpyHostToDevice);
      ts_sycl->setDataPtr(nullptr);
      ::sycl::free(cur_h_data, *sycl_queue);
    }
  }

  void swapSyclPtr(xhcl::handle& handle) {
    DEBUG("tensor_data swapSyclPtr()!\n");
    _mem_type = tensor_type_t::sycl_mem;
    ::sycl::queue* sycl_queue =
        static_cast<::sycl::queue*>((handle.getStream().getSyclQueue())[0]);
    ts_data_base* ts_base = static_cast<ts_data_base*>(this);
    ts_data_cuda* ts_cuda = static_cast<ts_data_cuda*>(this);
    ts_data_sycl* ts_sycl = static_cast<ts_data_sycl*>(this);
    int size = ts_base->getSize();
    xhcl::type type = ts_base->getType();
    auto bpe = size_of_data_type(type);
    auto real_size = size * bpe;
    if (ts_cuda->getDataPtr() != nullptr) {
      int8_t* cur_d_data = static_cast<int8_t*>(ts_cuda->getDataPtr());
      int8_t* cur_h_data = ::sycl::malloc_host<int8_t>(real_size, *sycl_queue);
      cudaMemcpy(cur_h_data, cur_d_data, sizeof(int8_t) * real_size,
                 cudaMemcpyDeviceToHost);
      auto sycl_buffer = new ::sycl::buffer<int8_t>(real_size);
      sycl_queue
          ->submit([&](::sycl::handler& cgh) {
            auto data_out =
                sycl_buffer->template get_access<::sycl::access::mode::write>(
                    cgh);
            cgh.copy(cur_h_data, data_out);
          })
          .wait();
      ts_sycl->setDataPtr(sycl_buffer);
      ts_cuda->setDataPtr(nullptr);
      ::sycl::free(cur_h_data, *sycl_queue);
    }
  }
#endif

#ifdef AMD_PLATFORM
  void swapRocmPtr(xhcl::handle& handle) {
    _mem_type = tensor_type_t::rocm_mem;
    DEBUG("tensor_data swapRocmPtr()!\n");
    ::sycl::queue* sycl_queue =
        static_cast<::sycl::queue*>((handle.getStream().getSyclQueue())[0]);
    ts_data_base* ts_base = static_cast<ts_data_base*>(this);
    ts_data_rocm* ts_rocm = static_cast<ts_data_rocm*>(this);
    ts_data_sycl* ts_sycl = static_cast<ts_data_sycl*>(this);
    int size = ts_base->getSize();
    xhcl::type type = ts_base->getType();
    auto bpe = size_of_data_type(type);
    auto real_size = size * bpe;
    if (ts_sycl->getDataPtr() != nullptr) {
      if (ts_rocm->getDataPtr() == nullptr) {
        ts_rocm->initPtr();
      }
      std::vector<int8_t> cur_h_data(real_size, 0);
      ::sycl::buffer<int8_t>* sycl_buffer =
          static_cast<::sycl::buffer<int8_t>*>(ts_sycl->getDataPtr());
      sycl_queue
          ->submit([&](::sycl::handler& cgh) {
            auto data_out =
                sycl_buffer->template get_access<::sycl::access::mode::read>(
                    cgh);
            cgh.copy(data_out, cur_h_data.data());
          })
          .wait();
      hipMemcpy(ts_rocm->getDataPtr(), cur_h_data.data(), sizeof(int8_t) * real_size,
                 hipMemcpyHostToDevice);
      ts_sycl->setDataPtr(nullptr);
    }
  }

  void swapSyclPtr(xhcl::handle& handle) {
    DEBUG("tensor_data swapSyclPtr()!\n");
    _mem_type = tensor_type_t::sycl_mem;
    ::sycl::queue* sycl_queue =
        static_cast<::sycl::queue*>((handle.getStream().getSyclQueue())[0]);
    ts_data_base* ts_base = static_cast<ts_data_base*>(this);
    ts_data_rocm* ts_rocm = static_cast<ts_data_rocm*>(this);
    ts_data_sycl* ts_sycl = static_cast<ts_data_sycl*>(this);
    int size = ts_base->getSize();
    xhcl::type type = ts_base->getType();
    auto bpe = size_of_data_type(type);
    auto real_size = size * bpe;
    if (ts_rocm->getDataPtr() != nullptr) {
      int8_t* cur_d_data = static_cast<int8_t*>(ts_rocm->getDataPtr());
      std::vector<int8_t> cur_h_data(real_size, 0);

      hipMemcpy(cur_h_data.data(), cur_d_data, sizeof(int8_t) * real_size,
                 hipMemcpyDeviceToHost);
      auto sycl_buffer = new ::sycl::buffer<int8_t>(real_size);
      sycl_queue
          ->submit([&](::sycl::handler& cgh) {
            auto data_out =
                sycl_buffer->template get_access<::sycl::access::mode::write>(
                    cgh);
            cgh.copy(cur_h_data.data(), data_out);
          })
          .wait();
      ts_sycl->setDataPtr(sycl_buffer);
      ts_rocm->setDataPtr(nullptr);
    }
  }
#endif

// #ifdef INTEL_PLATFORM
//   void swapOneapiPtr(xhcl::handle& handle) {
//     _mem_type = tensor_type_t::oneapi_mem;
//     DEBUG("tensor_data swapOneapiPtr()!\n");
//     ::sycl::queue* sycl_queue =
//         static_cast<::sycl::queue*>((handle.getStream().getSyclQueue())[0]);
//     ts_data_base* ts_base = static_cast<ts_data_base*>(this);
//     ts_data_oneapi* ts_oneapi = static_cast<ts_data_oneapi*>(this);
//     ts_data_sycl* ts_sycl = static_cast<ts_data_sycl*>(this);
//     ts_oneapi->_sycl_queue = sycl_queue;
//     int size = ts_base->getSize();
//     xhcl::type type = ts_base->getType();
//     auto bpe = size_of_data_type(type);
//     auto real_size = size * bpe;
//     if (ts_sycl->getDataPtr() != nullptr) {
//       if (ts_oneapi->getDataPtr() == nullptr) {
//         ts_oneapi->initPtr();
//       }

            
//       ::sycl::buffer<float>* sycl_buffer =
//           static_cast<::sycl::buffer<float>*>(ts_sycl->getDataPtr());

//       auto acc = sycl_buffer->get_access<cl::sycl::access::mode::read>();
//       sycl_queue
//         ->submit([&](::sycl::handler& cgh) {
//         auto dev_data =
//             sub_buf.template get_access<::sycl::access::mode::write>(cgh);
//         cgh.copy(src_ptr + data_offset, dev_data);
//       })
//       .wait();

//       // sycl_queue->memcpy(ts_oneapi->getDataPtr(), ts_sycl->getDataPtr(), sizeof(int8_t) * real_size).wait();
//       ts_sycl->setDataPtr(nullptr);
//     }
//   }

//   void swapSyclPtr(xhcl::handle& handle) {
//     DEBUG("tensor_data swapSyclPtr()!\n");
//     _mem_type = tensor_type_t::sycl_mem;
//     ::sycl::queue* sycl_queue =
//         static_cast<::sycl::queue*>((handle.getStream().getSyclQueue())[0]);
//     ts_data_base* ts_base = static_cast<ts_data_base*>(this);
//     ts_data_oneapi* ts_oneapi = static_cast<ts_data_oneapi*>(this);
//     ts_data_sycl* ts_sycl = static_cast<ts_data_sycl*>(this);
//     int size = ts_base->getSize();
//     xhcl::type type = ts_base->getType();
//     auto bpe = size_of_data_type(type);
//     auto real_size = size * bpe;
//     if (ts_oneapi->getDataPtr() != nullptr) {
//       int8_t* cur_d_data = static_cast<int8_t*>(ts_oneapi->getDataPtr());
//       int8_t* cur_h_data = ::sycl::malloc_host<int8_t>(real_size, *sycl_queue);
//       sycl_queue->memcpy(cur_h_data, cur_d_data, real_size * sizeof(int8_t)).wait();
//       auto sycl_buffer = new ::sycl::buffer<int8_t>(real_size);
//       sycl_queue
//           ->submit([&](::sycl::handler& cgh) {
//             auto data_out =
//                 sycl_buffer->template get_access<::sycl::access::mode::write>(
//                     cgh);
//             cgh.copy(cur_h_data, data_out);
//           })
//           .wait();
//       ts_sycl->setDataPtr(sycl_buffer);
//       ts_oneapi->setDataPtr(nullptr);
//       ::sycl::free(cur_h_data, *sycl_queue);
//     }
//   }
// #endif

#ifdef VAST_PLATFORM
  void swapVucaPtr(xhcl::handle& handle) {
    _mem_type = tensor_type_t::vuca_mem;
    DEBUG("tensor_data swapVucaPtr()!\n");
    ::sycl::queue* sycl_queue =
        static_cast<::sycl::queue*>((handle.getStream().getSyclQueue())[0]);
    ts_data_base* ts_base = static_cast<ts_data_base*>(this);
    ts_data_vuca* ts_vuca = static_cast<ts_data_vuca*>(this);
    ts_data_sycl* ts_sycl = static_cast<ts_data_sycl*>(this);
    int size = ts_base->getSize();
    xhcl::type type = ts_base->getType();
    auto bpe = size_of_data_type(type);
    auto real_size = size * bpe;
    if (ts_sycl->getDataPtr() != nullptr) {
      if (ts_vuca->getDataPtr() == nullptr) {
        ts_vuca->initPtr();
      }
      int8_t* cur_h_data = ::sycl::malloc_host<int8_t>(real_size, *sycl_queue);
      ::sycl::buffer<int8_t>* sycl_buffer =
          static_cast<::sycl::buffer<int8_t>*>(ts_sycl->getDataPtr());
      sycl_queue
          ->submit([&](::sycl::handler& cgh) {
            auto data_out =
                sycl_buffer->template get_access<::sycl::access::mode::read>(
                    cgh);
            cgh.copy(data_out, cur_h_data);
          })
          .wait();
      vaccrtMemcpy(cur_h_data, sizeof(int8_t) * real_size, ts_vuca->getDataPtr(),
                 kHost2Ddr);
      ts_sycl->setDataPtr(nullptr);
      ::sycl::free(cur_h_data, *sycl_queue);
    }
  }

  void swapSyclPtr(xhcl::handle& handle) {
    DEBUG("tensor_data swapSyclPtr()!\n");
    _mem_type = tensor_type_t::sycl_mem;
    ::sycl::queue* sycl_queue =
        static_cast<::sycl::queue*>((handle.getStream().getSyclQueue())[0]);
    ts_data_base* ts_base = static_cast<ts_data_base*>(this);
    ts_data_vuca* ts_vuca = static_cast<ts_data_vuca*>(this);
    ts_data_sycl* ts_sycl = static_cast<ts_data_sycl*>(this);
    int size = ts_base->getSize();
    xhcl::type type = ts_base->getType();
    auto bpe = size_of_data_type(type);
    auto real_size = size * bpe;
    if (ts_vuca->getDataPtr() != nullptr) {
      int8_t* cur_d_data = static_cast<int8_t*>(ts_vuca->getDataPtr());
      int8_t* cur_h_data = ::sycl::malloc_host<int8_t>(real_size, *sycl_queue);
      vaccrtMemcpy(cur_h_data, sizeof(int8_t) * real_size, cur_d_data,
                 kDdr2Host);
      auto sycl_buffer = new ::sycl::buffer<int8_t>(real_size);
      sycl_queue
          ->submit([&](::sycl::handler& cgh) {
            auto data_out =
                sycl_buffer->template get_access<::sycl::access::mode::write>(
                    cgh);
            cgh.copy(cur_h_data, data_out);
          })
          .wait();
      ts_sycl->setDataPtr(sycl_buffer);
      ts_vuca->setDataPtr(nullptr);
      ::sycl::free(cur_h_data, *sycl_queue);
    }
  }
#endif

 private:
  void* _h_data = nullptr;
  tensor_type_t _mem_type = tensor_type_t::sycl_mem;
};

template <typename T>
::sycl::buffer<T> sycl_buffer_reinterpret(xhcl::handle& handle,
                                          xhcl::tensor_data* input_tensor) {
  auto input_data_tmp = static_cast<::sycl::buffer<int8_t>*>(
      input_tensor->getTensorPtr(handle, SYCL_BACKEND));
  auto input_data_size = input_data_tmp->size();
  return std::move(input_data_tmp->reinterpret<T>(
      ::sycl::range<1>(input_data_size / sizeof(T))));
}

}  // namespace xhcl

#endif  // __TENSOR_COMMON_HPP__
