#ifndef _BUFFER_CPP_
#define _BUFFER_CPP_
#include "buffer.hpp"

#include <cuda_runtime.h>
#include <cudnn.h>

#include <iostream>

#include "common_impl.hpp"
#include "cuda_common_impl.hpp"
#include "debug.hpp"
#include "sycl_common_impl.hpp"

#define checkCudnnErrors(func)                                                \
  {                                                                           \
    cudnnStatus_t e = (func);                                                 \
    if (e != CUDNN_STATUS_SUCCESS)                                            \
      printf("%s %d CUDA: %s\n", __FILE__, __LINE__, cudnnGetErrorString(e)); \
  }

namespace xhcl {

static void* cudnn_desc_create(xhcl::buffer::desc& desc) {
  auto adims = desc.getDims();
  auto atype = desc.getType();
  auto f_tag = desc.getFormat();
  size_t size = 1;
  auto cudnn_desc = new cudnnTensorDescriptor_t;
  cudnnCreateTensorDescriptor(cudnn_desc);
  int dim_size = adims.size();
  int tmp_n = 1;
  int tmp_c = 1;
  int tmp_h = 1;
  int tmp_w = 1;
  switch (dim_size) {
    case 4:
      tmp_n = adims[0];
      tmp_c = adims[1];
      tmp_h = adims[2];
      tmp_w = adims[3];
      break;
    case 3:
      tmp_c = adims[0];
      tmp_h = adims[1];
      tmp_w = adims[2];
      break;
    case 2:
      tmp_h = adims[0];
      tmp_w = adims[1];
      break;
    case 1:
      tmp_w = adims[0];
      break;
  }
  auto cudnn_data_type = CUDNN_DATA_FLOAT;
  if (atype == xhcl::type::FP16) {
    cudnn_data_type = CUDNN_DATA_HALF;
  }
  const int N = tmp_n;
  const int C = tmp_c;
  const int H = tmp_h;
  const int W = tmp_w;
  if (f_tag == xhcl::format_tag::NHWC) {
    cudnnSetTensor4dDescriptor(*cudnn_desc, CUDNN_TENSOR_NHWC, cudnn_data_type,
                               N, C, H, W);
  } else {
    cudnnSetTensor4dDescriptor(*cudnn_desc, CUDNN_TENSOR_NCHW, cudnn_data_type,
                               N, C, H, W);
  }
  return static_cast<void*>(cudnn_desc);
}

buffer::desc::desc(xhcl::dims adims, xhcl::type atype,
                   xhcl::format_tag f_tag)
    : _dims(adims), _type(atype), _format(f_tag) {
  size_t size = 1;
  for (int i = 0; i < adims.size(); i++) {
    size *= adims[i];
  }
  _size = size;
}

buffer::desc::~desc() {}

buffer::buffer(handle& handle, buffer::desc& desc)
    : _handle(handle), _desc(desc) {
  size_t data_size = desc.getSize();
  type data_type = desc.getType();
  auto queue =
      static_cast<::sycl::queue*>((handle.getStream().getSyclQueue())[0]);
  if (data_type == type::FP32) {
    float* sycl_buffer = ::sycl::malloc_device<float>(data_size, *queue);
    _buffer = static_cast<void*>(sycl_buffer);
    //  数据对齐的内存申请
    // ::sycl::buffer<float>* sycl_buffer =
    //     new ::sycl::buffer<float>(::sycl::range<1>(data_size));
    // _buffer = static_cast<void*>(sycl_buffer);
    // if (_handle.getDevice() == device::cpu) {
    //   ::sycl::buffer<float, 1, default_aligned_allocator<float,
    //   cpu_alignment>>*
    //       sycl_buffer = new ::sycl::buffer<
    //           float, 1, default_aligned_allocator<float, cpu_alignment>>(
    //           ::sycl::range<1>(data_size),
    //           default_aligned_allocator<float, cpu_alignment>());
    //   _buffer = static_cast<void*>(sycl_buffer);
    // } else if (_handle.getDevice() == device::cuda_gpu) {
    //   ::sycl::buffer<float, 1,
    //                default_aligned_allocator<float, nvidia_alignment>>*
    //       sycl_buffer = new ::sycl::buffer<
    //           float, 1, default_aligned_allocator<float,
    //           nvidia_alignment>>( ::sycl::range<1>(data_size),
    //           default_aligned_allocator<float, nvidia_alignment>());
    //   _buffer = static_cast<void*>(sycl_buffer);
    // } else {
    //   ::sycl::buffer<float, 1,
    //                default_aligned_allocator<float, default_alignment>>*
    //       sycl_buffer = new ::sycl::buffer<
    //           float, 1, default_aligned_allocator<float,
    //           default_alignment>>( ::sycl::range<1>(data_size),
    //           default_aligned_allocator<float, default_alignment>());
    //   _buffer = static_cast<void*>(sycl_buffer);
    // }
  } else if (data_type == type::FP16) {
    ::sycl::half* sycl_buffer =
        ::sycl::malloc_device<::sycl::half>(data_size, *queue);
    _buffer = static_cast<void*>(sycl_buffer);
  } else if (data_type == type::INT32) {
    int32_t* sycl_buffer = ::sycl::malloc_device<int>(data_size, *queue);
    _buffer = static_cast<void*>(sycl_buffer);
    // Test version
    // ::sycl::buffer<int32_t>* sycl_buffer =
    //     new ::sycl::buffer<int32_t>(::sycl::range<1>(data_size));
    // _buffer = static_cast<void*>(sycl_buffer);
  } else if (data_type == type::BOOL) {
    bool* sycl_buffer = ::sycl::malloc_device<bool>(data_size, *queue);
    _buffer = static_cast<void*>(sycl_buffer);
  }
  _cudnn_desc = cudnn_desc_create(desc);
  _ref_cnt = new int(1);
}

buffer::buffer(handle& handle, void* hostPtr, buffer::desc& desc)
    : _handle(handle), _desc(desc) {
  size_t data_size = desc.getSize();
  type data_type = desc.getType();
  auto queue =
      static_cast<::sycl::queue*>((handle.getStream().getSyclQueue())[0]);
  if (data_type == type::FP32) {
    float* host_data = static_cast<float*>(hostPtr);
    float* sycl_buffer = ::sycl::malloc_device<float>(data_size, *queue);
    queue->memcpy(sycl_buffer, host_data, data_size * sizeof(float)).wait();
    _buffer = static_cast<void*>(sycl_buffer);
    //  数据对齐的内存申请
    // if (_handle.getDevice() == device::cpu) {
    //   // ::sycl::buffer<float, 1, default_aligned_allocator<float,
    //   // cpu_alignment>>*
    //   //     sycl_buffer = new ::sycl::buffer<
    //   //         float, 1, default_aligned_allocator<float,
    //   cpu_alignment>>(
    //   //         host_data, ::sycl::range<1>(data_size),
    //   //         default_aligned_allocator<float, cpu_alignment>());
    //   // _buffer = static_cast<void*>(sycl_buffer);

    //   // auto sycl_ptr =
    //   //     ::sycl::malloc_device(data_size * sizeof(float),
    //   //     handle.getSyclQueue()->_sycl_queue_);
    //   // _buffer_test = static_cast<void*>(sycl_ptr);
    // } else if (_handle.getDevice() == device::cuda_gpu) {
    //   ::sycl::buffer<float, 1,
    //                default_aligned_allocator<float, nvidia_alignment>>*
    //       sycl_buffer = new ::sycl::buffer<
    //           float, 1, default_aligned_allocator<float,
    //           nvidia_alignment>>( host_data, ::sycl::range<1>(data_size),
    //           default_aligned_allocator<float, nvidia_alignment>());
    //   _buffer = static_cast<void*>(sycl_buffer);
    // } else {
    //   ::sycl::buffer<float, 1,
    //                default_aligned_allocator<float, default_alignment>>*
    //       sycl_buffer = new ::sycl::buffer<
    //           float, 1, default_aligned_allocator<float,
    //           default_alignment>>( host_data, ::sycl::range<1>(data_size),
    //           default_aligned_allocator<float, default_alignment>());
    //   _buffer = static_cast<void*>(sycl_buffer);
    // }
  } else if (data_type == type::FP16) {
    ::sycl::half* host_data = static_cast<::sycl::half*>(hostPtr);
    ::sycl::half* sycl_buffer =
        ::sycl::malloc_device<::sycl::half>(data_size, *queue);
    queue->memcpy(sycl_buffer, host_data, data_size * sizeof(::sycl::half))
        .wait();
    _buffer = static_cast<void*>(sycl_buffer);
  } else if (data_type == type::INT32) {
    int32_t* host_data = static_cast<int32_t*>(hostPtr);
    int32_t* sycl_buffer = ::sycl::malloc_device<int>(data_size, *queue);
    queue->memcpy(sycl_buffer, host_data, data_size * sizeof(int32_t)).wait();
    _buffer = static_cast<void*>(sycl_buffer);
  } else if (data_type == type::BOOL) {
    bool* host_data = static_cast<bool*>(hostPtr);
    bool* sycl_buffer = ::sycl::malloc_device<bool>(data_size, *queue);
    queue->memcpy(sycl_buffer, host_data, data_size * sizeof(bool)).wait();
    _buffer = static_cast<void*>(sycl_buffer);
    // Test version
    // ::sycl::buffer<bool>* sycl_buffer =
    //     new ::sycl::buffer<bool>(host_data, ::sycl::range<1>(data_size));
    // _buffer = static_cast<void*>(sycl_buffer);
  }
  _cudnn_desc = cudnn_desc_create(desc);
  _ref_cnt = new int(1);
}

buffer::~buffer() {
  (*_ref_cnt)--;
  auto ref_cnt = *_ref_cnt;
  if (ref_cnt == 0) {
    if (this->_buffer != nullptr) {
      auto queue =
          static_cast<::sycl::queue*>((_handle.getStream().getSyclQueue())[0]);
      if (this->_desc.getType() == type::FP32) {
        auto delete_ptr = static_cast<float*>(_buffer);
        ::sycl::free(delete_ptr, *queue);
        // Test version
        // auto delete_ptr = static_cast<::sycl::buffer<float>*>(_buffer);
        // delete delete_ptr;
      } else if (this->_desc.getType() == type::FP16) {
        auto delete_ptr = static_cast<::sycl::half*>(_buffer);
        ::sycl::free(delete_ptr, *queue);
        _buffer = nullptr;
      } else if (this->_desc.getType() == type::INT32) {
        auto delete_ptr = static_cast<int32_t*>(_buffer);
        ::sycl::free(delete_ptr, *queue);
      } else if (this->_desc.getType() == type::BOOL) {
        auto delete_ptr = static_cast<bool*>(_buffer);
        ::sycl::free(delete_ptr, *queue);
      }
    }
    if (this->_cudnn_desc != nullptr) {
      auto cudnn_desc = static_cast<cudnnTensorDescriptor_t*>(_cudnn_desc);
      cudnnDestroyTensorDescriptor(*cudnn_desc);
      _cudnn_desc = nullptr;
    }
  }
}

void buffer::free() {
  (*_ref_cnt)--;
  auto ref_cnt = *_ref_cnt;
  if (ref_cnt == 0) {
    if (this->_buffer != nullptr) {
      auto queue =
          static_cast<::sycl::queue*>((_handle.getStream().getSyclQueue())[0]);
      if (this->_desc.getType() == type::FP32) {
        auto delete_ptr = static_cast<float*>(_buffer);
        ::sycl::free(delete_ptr, *queue);
        _buffer = nullptr;
        // Test version
        // auto delete_ptr = static_cast<::sycl::buffer<float>*>(_buffer);
        // delete delete_ptr;
      } else if (this->_desc.getType() == type::FP16) {
        auto delete_ptr = static_cast<::sycl::half*>(_buffer);
        ::sycl::free(delete_ptr, *queue);
        _buffer = nullptr;
      } else if (this->_desc.getType() == type::INT32) {
        auto delete_ptr = static_cast<int32_t*>(_buffer);
        ::sycl::free(delete_ptr, *queue);
        _buffer = nullptr;
      } else if (this->_desc.getType() == type::BOOL) {
        auto delete_ptr = static_cast<bool*>(_buffer);
        ::sycl::free(delete_ptr, *queue);
        _buffer = nullptr;
      }
    }
    if (this->_cudnn_desc != nullptr) {
      auto cudnn_desc = static_cast<cudnnTensorDescriptor_t*>(_cudnn_desc);
      cudnnDestroyTensorDescriptor(*cudnn_desc);
      _cudnn_desc = nullptr;
    }
  }
}

void buffer::dataTransfer(const handle::stream& stream, float* dstPtr,
                          trans_direct en) const {
  size_t data_size = this->_desc.getSize();
  auto src_buffer = static_cast<float*>(_buffer);
  auto sycl_queue = static_cast<::sycl::queue*>((stream.getSyclQueue())[0]);
  if (en == trans_direct::D2H) {
    DEBUG("D2H Enter!\n");
    sycl_queue->memcpy(dstPtr, src_buffer, data_size * sizeof(float));
    // Test version
    // sycl_queue
    //     ->submit([&](::sycl::handler& cgh) {
    //       auto data_out =
    //           src_buffer->template
    //           get_access<::sycl::access::mode::read>(cgh);
    //       cgh.copy(data_out, dstPtr);
    //     })
    //     .wait();
  } else if (en == trans_direct::H2D) {
    DEBUG("H2D Enter!\n");
    sycl_queue->memcpy(src_buffer, dstPtr, data_size * sizeof(float));
  } else if (en == trans_direct::D2D) {
    DEBUG("D2D Enter!\n");
  }
}

void buffer::dataTransfer(const handle::stream& stream, int* dstPtr,
                          trans_direct en) const {
  size_t data_size = this->_desc.getSize();
  auto src_buffer = static_cast<float*>(_buffer);
  auto sycl_queue = static_cast<::sycl::queue*>((stream.getSyclQueue())[0]);
  if (en == trans_direct::D2H) {
    DEBUG("D2H Enter!\n");
    sycl_queue->memcpy(dstPtr, src_buffer, data_size * sizeof(int));
    // Test version
    // sycl_queue
    //     ->submit([&](::sycl::handler& cgh) {
    //       auto data_out =
    //           src_buffer->template
    //           get_access<::sycl::access::mode::read>(cgh);
    //       cgh.copy(data_out, dstPtr);
    //     })
    //     .wait();
  } else if (en == trans_direct::H2D) {
    DEBUG("H2D Enter!\n");
    sycl_queue->memcpy(src_buffer, dstPtr, data_size * sizeof(int));
    // Test version
    // sycl_queue
    //     ->submit([&](::sycl::handler& cgh) {
    //       auto data_out =
    //           src_buffer->template
    //           get_access<::sycl::access::mode::write>(cgh);
    //       cgh.copy(dstPtr, data_out);
    //     })
    //     .wait();
  } else if (en == trans_direct::D2D) {
    DEBUG("D2D Enter!\n");
  }
}

void buffer::dataTransfer(const handle::stream& stream, bool* dstPtr,
                          trans_direct en) const {
  size_t data_size = this->_desc.getSize();
  auto src_buffer = static_cast<::sycl::buffer<bool>*>(this->_buffer);
  auto sycl_queue = static_cast<::sycl::queue*>((stream.getSyclQueue())[0]);
  if (en == trans_direct::D2H) {
    DEBUG("D2H Enter!\n");
    sycl_queue->memcpy(dstPtr, src_buffer, data_size * sizeof(bool));
  } else if (en == trans_direct::H2D) {
    DEBUG("H2D Enter!\n");
    sycl_queue->memcpy(src_buffer, dstPtr, data_size * sizeof(bool));
  } else if (en == trans_direct::D2D) {
    DEBUG("D2D Enter!\n");
  }
}

}  // namespace xhcl

#endif  // _BUFFER_CPP_
