#ifndef _COMMON_OPS_CPP_
#define _COMMON_OPS_CPP_

#include <cuda_runtime.h>

#include <iostream>

#include "buffer.hpp"
#include "common_impl.hpp"
#include "cuda_common_impl.hpp"
#include "sycl_common_impl.hpp"

namespace xhcl {

void memcpy_d2h(xhcl::buffer& device_buffer, void* host_ptr, size_t size,
                size_t offset) {
  DEBUG("D2H Enter\n!");
  size_t data_offset = 0;
  size_t data_size = device_buffer.getBufferDesc().getSize();
  if (offset + size > data_size) {
    throw index_out_of_bounds("xhcl", "memcpy_d2h", "index_out_of_bounds!");
  }
  if (size != 0) {
    data_offset = offset;
    data_size = size;
  }
  xhcl::type data_type = device_buffer.getBufferDesc().getType();
  xhcl::handle::stream stream(device_buffer.getHandle().getStream());
  ::sycl::queue* sycl_queue =
      static_cast<::sycl::queue*>((stream.getSyclQueue())[0]);
  if (data_type == xhcl::type::FP32) {
    float* host_data = reinterpret_cast<float*>(host_ptr);
    auto device_data = static_cast<float*>(device_buffer.getBuffer());
    sycl_queue
        ->memcpy(host_data, device_data + data_offset,
                 data_size * sizeof(float))
        .wait();
    // Test version
    // auto sycl_buffer =
    //     static_cast<::sycl::buffer<int>*>(device_buffer.getBuffer());
    // ::sycl::buffer<int> sub_buffer(*sycl_buffer, data_offset, data_size);
    // sycl_queue
    //     ->submit([&](::sycl::handler& cgh) {
    //       auto device_data =
    //           sub_buffer.template
    //           get_access<::sycl::access::mode::read>(cgh);
    //       cgh.copy(device_data, host_data);
    //     })
    //     .wait();
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half* host_data = reinterpret_cast<::sycl::half*>(host_ptr);
    auto device_data = static_cast<::sycl::half*>(device_buffer.getBuffer());
    sycl_queue
        ->memcpy(host_data, device_data + data_offset,
                 data_size * sizeof(::sycl::half))
        .wait();
  } else if (data_type == xhcl::type::INT32) {
    int* host_data = reinterpret_cast<int*>(host_ptr);
    auto device_data = static_cast<int*>(device_buffer.getBuffer());
    sycl_queue
        ->memcpy(host_data, device_data + data_offset, data_size * sizeof(int))
        .wait();
  } else if (data_type == xhcl::type::BOOL) {
    bool* host_data = reinterpret_cast<bool*>(host_ptr);
    auto device_data = static_cast<bool*>(device_buffer.getBuffer());
    sycl_queue
        ->memcpy(host_data, device_data + data_offset, data_size * sizeof(bool))
        .wait();
  }
}

void memcpy_h2d(void* host_ptr, xhcl::buffer& device_buffer, size_t size,
                size_t offset) {
  DEBUG("H2D Enter!\n");
  size_t data_offset = 0;
  size_t data_size = device_buffer.getBufferDesc().getSize();
  if (offset + size > data_size) {
    throw index_out_of_bounds("xhcl", "memcpy_h2d", "index_out_of_bounds!");
  }
  if (size != 0) {
    data_offset = offset;
    data_size = size;
  }
  xhcl::type data_type = device_buffer.getBufferDesc().getType();
  xhcl::handle::stream stream(device_buffer.getHandle().getStream());
  auto sycl_queue = static_cast<::sycl::queue*>((stream.getSyclQueue())[0]);
  if (data_type == xhcl::type::FP32) {
    float* host_data = reinterpret_cast<float*>(host_ptr);
    auto device_data = static_cast<float*>(device_buffer.getBuffer());
    sycl_queue
        ->memcpy(device_data + data_offset, host_data,
                 data_size * sizeof(float))
        .wait();
    // Test version
    // float* host_data = static_cast<float*>(host_ptr);
    // auto sycl_buffer =
    //     static_cast<::sycl::buffer<float>*>(device_buffer.getBuffer());
    // ::sycl::buffer<float> sub_buffer(*sycl_buffer, data_offset, data_size);
    // sycl_queue
    //     ->submit([&](::sycl::handler& cgh) {
    //       auto device_data =
    //           sub_buffer.template
    //           get_access<::sycl::access::mode::write>(cgh);
    //       cgh.copy(host_data, device_data);
    //     })
    //     .wait();
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half* host_data = reinterpret_cast<::sycl::half*>(host_ptr);
    auto device_data = static_cast<::sycl::half*>(device_buffer.getBuffer());
    sycl_queue
        ->memcpy(device_data + data_offset, host_data,
                 data_size * sizeof(::sycl::half))
        .wait();
  } else if (data_type == xhcl::type::INT32) {
    int* host_data = reinterpret_cast<int*>(host_ptr);
    auto device_data = static_cast<int*>(device_buffer.getBuffer());
    sycl_queue
        ->memcpy(device_data + data_offset, host_data, data_size * sizeof(int))
        .wait();
  } else if (data_type == xhcl::type::BOOL) {
    bool* host_data = reinterpret_cast<bool*>(host_ptr);
    auto device_data = static_cast<bool*>(device_buffer.getBuffer());
    sycl_queue
        ->memcpy(device_data + data_offset, host_data, data_size * sizeof(bool))
        .wait();
  }
}

void fill(xhcl::buffer& buffer, void* value, size_t count) {
  size_t data_size = buffer.getBufferDesc().getSize();
  if (count != 0 && data_size > count) {
    data_size = count;
  }
  xhcl::type data_type = buffer.getBufferDesc().getType();
  xhcl::handle::stream stream(buffer.getHandle().getStream());
  auto sycl_queue = static_cast<::sycl::queue*>((stream.getSyclQueue())[0]);
  if (data_type == xhcl::type::FP32) {
    float* value_t = static_cast<float*>(value);
    auto sycl_data = static_cast<float*>(buffer.getBuffer());
    sycl_queue->fill(sycl_data, *value_t, data_size).wait();
    // Test version
    // auto sycl_buffer =
    // static_cast<::sycl::buffer<float>*>(buffer.getBuffer()); sycl_queue
    //     ->submit([&](::sycl::handler& cgh) {
    //       auto dst_data =
    //           sycl_buffer->template
    //           get_access<::sycl::access::mode::write>(cgh);
    //       cgh.fill(dst_data, value);
    //     })
    //     .wait();
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half* value_t = static_cast<::sycl::half*>(value);
    auto sycl_data = static_cast<::sycl::half*>(buffer.getBuffer());
    sycl_queue->fill(sycl_data, *value_t, data_size).wait();
  } else if (data_type == xhcl::type::INT32) {
    int* value_t = static_cast<int*>(value);
    auto sycl_data = static_cast<int*>(buffer.getBuffer());
    sycl_queue->fill(sycl_data, *value_t, data_size).wait();
  } else if (data_type == xhcl::type::BOOL) {
    bool* value_t = static_cast<bool*>(value);
    auto sycl_data = static_cast<bool*>(buffer.getBuffer());
    sycl_queue->fill(sycl_data, *value_t, data_size).wait();
  } else {
    throw unimplemented("xhcl", "fill", "not support data_type!");
  }
}

void zeros(xhcl::buffer& buffer) {
  xhcl::type data_type = buffer.getBufferDesc().getType();
  if (data_type == xhcl::type::FP32) {
    float value = 0.0f;
    void* value_t = static_cast<void*>(&value);
    xhcl::fill(buffer, value_t);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half value = 0.0f;
    void* value_t = static_cast<void*>(&value);
    xhcl::fill(buffer, value_t);
  } else if (data_type == xhcl::type::INT32) {
    int value = 0;
    void* value_t = static_cast<void*>(&value);
    xhcl::fill(buffer, value_t);
  } else if (data_type == xhcl::type::BOOL) {
    bool value = false;
    void* value_t = static_cast<void*>(&value);
    xhcl::fill(buffer, value_t);
  } else {
    throw unimplemented("xhcl", "zeros", "not support data_type!");
  }
}

void ones(xhcl::buffer& buffer) {
  xhcl::type data_type = buffer.getBufferDesc().getType();
  if (data_type == xhcl::type::FP32) {
    float value = 1.0f;
    void* value_t = static_cast<void*>(&value);
    xhcl::fill(buffer, value_t);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half value = 1.0f;
    void* value_t = static_cast<void*>(&value);
    xhcl::fill(buffer, value_t);
  } else if (data_type == xhcl::type::INT32) {
    int value = 1;
    void* value_t = static_cast<void*>(&value);
    xhcl::fill(buffer, value_t);
  } else if (data_type == xhcl::type::BOOL) {
    bool value = true;
    void* value_t = static_cast<void*>(&value);
    xhcl::fill(buffer, value_t);
  } else {
    throw unimplemented("xhcl", "ones", "not support data_type!");
  }
}

void copy(xhcl::buffer& src_buffer, xhcl::buffer& dst_buffer) {
  DEBUG("copy Enter!\n");
  size_t src_size = src_buffer.getBufferDesc().getSize();
  size_t dst_size = dst_buffer.getBufferDesc().getSize();
  if (src_size != dst_size || src_size == 0 || dst_size == 0) {
    throw size_error("xhcl", "copy", "input or output size error!");
  }

  xhcl::type src_type = src_buffer.getBufferDesc().getType();
  xhcl::type dst_type = dst_buffer.getBufferDesc().getType();

  xhcl::handle::stream stream(src_buffer.getHandle().getStream());
  auto sycl_queue = static_cast<::sycl::queue*>((stream.getSyclQueue())[0]);
  if (src_type == dst_type) {
    if (src_type == xhcl::type::FP32) {
      auto src_sycl_buffer = static_cast<float*>(src_buffer.getBuffer());
      auto dst_sycl_buffer = static_cast<float*>(dst_buffer.getBuffer());
      sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                         src_size * sizeof(float));
      // Test version
      // sycl_queue
      //     ->submit([&](::sycl::handler& cgh) {
      //       cgh.copy(src_data, dst_data);
      //     })
      //     .wait();
    } else if (src_type == xhcl::type::FP16) {
      auto src_sycl_buffer = static_cast<::sycl::half*>(src_buffer.getBuffer());
      auto dst_sycl_buffer = static_cast<::sycl::half*>(dst_buffer.getBuffer());
      sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                         src_size * sizeof(::sycl::half));
    } else if (src_type == xhcl::type::INT32) {
      auto src_sycl_buffer = static_cast<int*>(src_buffer.getBuffer());
      auto dst_sycl_buffer = static_cast<int*>(dst_buffer.getBuffer());
      sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                         src_size * sizeof(int));
    } else if (src_type == xhcl::type::BOOL) {
      auto src_sycl_buffer = static_cast<bool*>(src_buffer.getBuffer());
      auto dst_sycl_buffer = static_cast<bool*>(dst_buffer.getBuffer());
      sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                         src_size * sizeof(bool));
      // Test version
      // auto src_sycl_buffer =
      //     static_cast<::sycl::buffer<bool>*>(src_buffer.getBuffer());
      // auto dst_sycl_buffer =
      //     static_cast<::sycl::buffer<bool>*>(dst_buffer.getBuffer());
      // sycl_queue
      //     ->submit([&](::sycl::handler& cgh) {
      //       auto src_data =
      //           src_sycl_buffer->template
      //           get_access<::sycl::access::mode::read>(
      //               cgh);
      //       auto dst_data =
      //           dst_sycl_buffer->template
      //           get_access<::sycl::access::mode::write>(
      //               cgh);
      //       cgh.copy(src_data, dst_data);
      //     })
      //     .wait();
    } else {
      throw unimplemented("xhcl", "copy", "not support data_type!");
    }
  } else {
    throw type_error("xhcl", "copy", "input or output type error!");
  }
}

xhcl::buffer full(xhcl::handle& handle, xhcl::buffer::desc& desc,
                     void* value) {
  xhcl::buffer tmp_buffer(handle, desc);
  xhcl::fill(tmp_buffer, value);
  return tmp_buffer;
}

void full(xhcl::buffer& buffer, void* value) {
  xhcl::fill(buffer, value);
}

xhcl::buffer concat(xhcl::handle& handle,
                       xhcl::buffer* src_buffer_ptr[], size_t tensor_num,
                       dim d) {
  xhcl::type data_type = src_buffer_ptr[0]->getBufferDesc().getType();
  xhcl::format_tag data_format =
      src_buffer_ptr[0]->getBufferDesc().getFormat();
  xhcl::dims dst_shape = src_buffer_ptr[0]->getBufferDesc().getDims();

  size_t branch_choose;
  if (d == 0) {
    branch_choose = 0;
  } else if (d == 1 || d == 2 ||
             (d == 3 && data_format == xhcl::format_tag::NHWC)) {
    branch_choose = 1;
  } else if (d == 3 && data_format == xhcl::format_tag::NCHW) {
    branch_choose = 2;
  }

  for (int i = 1; i < tensor_num; i++) {
    for (int j = 0; j < 4; j++) {
      if (j != d && src_buffer_ptr[0]->getBufferDesc().getDims()[j] !=
                        src_buffer_ptr[i]->getBufferDesc().getDims()[j]) {
        throw size_error("xhcl", "concat", "input or output size error!");
      }
    }
    dst_shape[d] += src_buffer_ptr[i]->getBufferDesc().getDims()[d];
    if (src_buffer_ptr[0]->getBufferDesc().getType() !=
        src_buffer_ptr[i]->getBufferDesc().getType()) {
      throw type_error("xhcl", "concat", "input or output type error!");
    }
    if (src_buffer_ptr[0]->getBufferDesc().getFormat() !=
        src_buffer_ptr[i]->getBufferDesc().getFormat()) {
      throw type_error("xhcl", "concat", "input or output format error!");
    }
  }

  xhcl::buffer::desc dst_desc(dst_shape, data_type, data_format);
  xhcl::buffer dst_buffer(handle, dst_desc);

  xhcl::handle::stream stream(src_buffer_ptr[0]->getHandle().getStream());
  auto sycl_queue = static_cast<::sycl::queue*>((stream.getSyclQueue())[0]);
  if (branch_choose == 0) {
    if (data_type == xhcl::type::FP32) {
      size_t src_size = 0;
      for (int i = 0; i < tensor_num; i++) {
        auto src_sycl_buffer =
            static_cast<float*>(src_buffer_ptr[i]->getBuffer());
        auto dst_sycl_buffer =
            static_cast<float*>(dst_buffer.getBuffer()) + src_size;
        size_t size_cur = src_buffer_ptr[i]->getBufferDesc().getSize();
        sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                           size_cur * sizeof(float));
        src_size += size_cur;
      }
    } else if (data_type == xhcl::type::FP16) {
      size_t src_size = 0;
      for (int i = 0; i < tensor_num; i++) {
        auto src_sycl_buffer =
            static_cast<::sycl::half*>(src_buffer_ptr[i]->getBuffer());
        auto dst_sycl_buffer =
            static_cast<::sycl::half*>(dst_buffer.getBuffer()) + src_size;
        size_t size_cur = src_buffer_ptr[i]->getBufferDesc().getSize();
        sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                           size_cur * sizeof(::sycl::half));
        src_size += size_cur;
      }
    } else if (data_type == xhcl::type::INT32) {
      size_t src_size = 0;
      for (int i = 0; i < tensor_num; i++) {
        auto src_sycl_buffer =
            static_cast<int*>(src_buffer_ptr[i]->getBuffer());
        auto dst_sycl_buffer =
            static_cast<int*>(dst_buffer.getBuffer()) + src_size;
        size_t size_cur = src_buffer_ptr[i]->getBufferDesc().getSize();
        sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                           size_cur * sizeof(int));
        src_size += size_cur;
      }
    } else if (data_type == xhcl::type::BOOL) {
      size_t src_size = 0;
      for (int i = 0; i < tensor_num; i++) {
        auto src_sycl_buffer =
            static_cast<bool*>(src_buffer_ptr[i]->getBuffer());
        auto dst_sycl_buffer =
            static_cast<bool*>(dst_buffer.getBuffer()) + src_size;
        size_t size_cur = src_buffer_ptr[i]->getBufferDesc().getSize();
        sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                           size_cur * sizeof(bool));
        src_size += size_cur;
      }
    } else {
      throw unimplemented("xhcl", "copy", "not support data_type!");
    }
  } else if (branch_choose == 1) {
    if (data_type == xhcl::type::FP32) {
      size_t dst_ptr = 0;
      xhcl::dims src_shape = src_buffer_ptr[0]->getBufferDesc().getDims();
      size_t n_loop = src_shape[0];
      if (data_format == xhcl::format_tag::NCHW && d == 2) {
        n_loop *= src_shape[1];
      } else if (data_format == xhcl::format_tag::NHWC && d == 3) {
        n_loop *= (src_shape[2] * src_shape[3]);
      } else if (data_format == xhcl::format_tag::NHWC && d == 2) {
        n_loop *= src_shape[2];
      }
      for (int loop0 = 0; loop0 < n_loop; loop0++) {
        for (int loop1 = 0; loop1 < tensor_num; loop1++) {
          size_t buffer_size_cur =
              src_buffer_ptr[loop1]->getBufferDesc().getSize();
          size_t part_size_cur = buffer_size_cur / n_loop;
          size_t src_ptr = part_size_cur * loop0;
          auto src_sycl_buffer =
              static_cast<float*>(src_buffer_ptr[loop1]->getBuffer()) + src_ptr;
          auto dst_sycl_buffer =
              static_cast<float*>(dst_buffer.getBuffer()) + dst_ptr;
          sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                             part_size_cur * sizeof(float));
          dst_ptr += part_size_cur;
        }
      }
    } else if (data_type == xhcl::type::FP16) {
      size_t dst_ptr = 0;
      xhcl::dims src_shape = src_buffer_ptr[0]->getBufferDesc().getDims();
      size_t n_loop = src_shape[0];
      if (data_format == xhcl::format_tag::NCHW && d == 2) {
        n_loop *= src_shape[1];
      } else if (data_format == xhcl::format_tag::NHWC && d == 3) {
        n_loop *= (src_shape[2] * src_shape[3]);
      } else if (data_format == xhcl::format_tag::NHWC && d == 2) {
        n_loop *= src_shape[2];
      }
      for (int loop0 = 0; loop0 < n_loop; loop0++) {
        for (int loop1 = 0; loop1 < tensor_num; loop1++) {
          size_t buffer_size_cur =
              src_buffer_ptr[loop1]->getBufferDesc().getSize();
          size_t part_size_cur = buffer_size_cur / n_loop;
          size_t src_ptr = part_size_cur * loop0;
          auto src_sycl_buffer =
              static_cast<::sycl::half*>(src_buffer_ptr[loop1]->getBuffer()) +
              src_ptr;
          auto dst_sycl_buffer =
              static_cast<::sycl::half*>(dst_buffer.getBuffer()) + dst_ptr;
          sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                             part_size_cur * sizeof(::sycl::half));
          dst_ptr += part_size_cur;
        }
      }
    } else if (data_type == xhcl::type::INT32) {
      size_t dst_ptr = 0;
      xhcl::dims src_shape = src_buffer_ptr[0]->getBufferDesc().getDims();
      size_t n_loop = src_shape[0];
      if (data_format == xhcl::format_tag::NCHW && d == 2) {
        n_loop *= src_shape[1];
      } else if (data_format == xhcl::format_tag::NHWC && d == 3) {
        n_loop *= (src_shape[2] * src_shape[3]);
      } else if (data_format == xhcl::format_tag::NHWC && d == 2) {
        n_loop *= src_shape[2];
      }
      for (int loop0 = 0; loop0 < n_loop; loop0++) {
        for (int loop1 = 0; loop1 < tensor_num; loop1++) {
          size_t buffer_size_cur =
              src_buffer_ptr[loop1]->getBufferDesc().getSize();
          size_t part_size_cur = buffer_size_cur / n_loop;
          size_t src_ptr = part_size_cur * loop0;
          auto src_sycl_buffer =
              static_cast<int*>(src_buffer_ptr[loop1]->getBuffer()) + src_ptr;
          auto dst_sycl_buffer =
              static_cast<int*>(dst_buffer.getBuffer()) + dst_ptr;
          sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                             part_size_cur * sizeof(int));
          dst_ptr += part_size_cur;
        }
      }
    } else if (data_type == xhcl::type::BOOL) {
      size_t dst_ptr = 0;
      xhcl::dims src_shape = src_buffer_ptr[0]->getBufferDesc().getDims();
      size_t n_loop = src_shape[0];
      if (data_format == xhcl::format_tag::NCHW && d == 2) {
        n_loop *= src_shape[1];
      } else if (data_format == xhcl::format_tag::NHWC && d == 3) {
        n_loop *= (src_shape[2] * src_shape[3]);
      } else if (data_format == xhcl::format_tag::NHWC && d == 2) {
        n_loop *= src_shape[2];
      }
      for (int loop0 = 0; loop0 < n_loop; loop0++) {
        for (int loop1 = 0; loop1 < tensor_num; loop1++) {
          size_t buffer_size_cur =
              src_buffer_ptr[loop1]->getBufferDesc().getSize();
          size_t part_size_cur = buffer_size_cur / n_loop;
          size_t src_ptr = part_size_cur * loop0;
          auto src_sycl_buffer =
              static_cast<bool*>(src_buffer_ptr[loop1]->getBuffer()) + src_ptr;
          auto dst_sycl_buffer =
              static_cast<bool*>(dst_buffer.getBuffer()) + dst_ptr;
          sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                             part_size_cur * sizeof(bool));
          dst_ptr += part_size_cur;
        }
      }
    } else {
      throw unimplemented("xhcl", "copy", "not support data_type!");
    }
  } else if (branch_choose == 2) {
    if (data_type == xhcl::type::FP32) {
      size_t dst_ptr = 0;
      xhcl::dims src_shape = src_buffer_ptr[0]->getBufferDesc().getDims();
      size_t n_loop = src_shape[0] * src_shape[1];
      for (int loop0 = 0; loop0 < n_loop; loop0++) {
        for (int loop1 = 0; loop1 < src_shape[2]; loop1++) {
          for (int loop2 = 0; loop2 < tensor_num; loop2++) {
            size_t buffer_size_cur =
                src_buffer_ptr[loop2]->getBufferDesc().getSize();
            size_t part_size_cur = buffer_size_cur / (n_loop * src_shape[2]);
            size_t src_ptr =
                loop0 * buffer_size_cur / n_loop + part_size_cur * loop1;
            auto src_sycl_buffer =
                static_cast<float*>(src_buffer_ptr[loop2]->getBuffer()) +
                src_ptr;
            auto dst_sycl_buffer =
                static_cast<float*>(dst_buffer.getBuffer()) + dst_ptr;
            sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                               part_size_cur * sizeof(float));
            dst_ptr += part_size_cur;
          }
        }
      }
    } else if (data_type == xhcl::type::FP16) {
      size_t dst_ptr = 0;
      xhcl::dims src_shape = src_buffer_ptr[0]->getBufferDesc().getDims();
      size_t n_loop = src_shape[0] * src_shape[1];
      for (int loop0 = 0; loop0 < n_loop; loop0++) {
        for (int loop1 = 0; loop1 < src_shape[2]; loop1++) {
          for (int loop2 = 0; loop2 < tensor_num; loop2++) {
            size_t buffer_size_cur =
                src_buffer_ptr[loop2]->getBufferDesc().getSize();
            size_t part_size_cur = buffer_size_cur / (n_loop * src_shape[2]);
            size_t src_ptr =
                loop0 * buffer_size_cur / n_loop + part_size_cur * loop1;
            auto src_sycl_buffer =
                static_cast<::sycl::half*>(src_buffer_ptr[loop2]->getBuffer()) +
                src_ptr;
            auto dst_sycl_buffer =
                static_cast<::sycl::half*>(dst_buffer.getBuffer()) + dst_ptr;
            sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                               part_size_cur * sizeof(::sycl::half));
            dst_ptr += part_size_cur;
          }
        }
      }
    } else if (data_type == xhcl::type::INT32) {
      size_t dst_ptr = 0;
      xhcl::dims src_shape = src_buffer_ptr[0]->getBufferDesc().getDims();
      size_t n_loop = src_shape[0] * src_shape[1];
      for (int loop0 = 0; loop0 < n_loop; loop0++) {
        for (int loop1 = 0; loop1 < src_shape[2]; loop1++) {
          for (int loop2 = 0; loop2 < tensor_num; loop2++) {
            size_t buffer_size_cur =
                src_buffer_ptr[loop2]->getBufferDesc().getSize();
            size_t part_size_cur = buffer_size_cur / (n_loop * src_shape[2]);
            size_t src_ptr =
                loop0 * buffer_size_cur / n_loop + part_size_cur * loop1;
            auto src_sycl_buffer =
                static_cast<int*>(src_buffer_ptr[loop2]->getBuffer()) + src_ptr;
            auto dst_sycl_buffer =
                static_cast<int*>(dst_buffer.getBuffer()) + dst_ptr;
            sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                               part_size_cur * sizeof(int));
            dst_ptr += part_size_cur;
          }
        }
      }
    } else if (data_type == xhcl::type::BOOL) {
      size_t dst_ptr = 0;
      xhcl::dims src_shape = src_buffer_ptr[0]->getBufferDesc().getDims();
      size_t n_loop = src_shape[0] * src_shape[1];
      for (int loop0 = 0; loop0 < n_loop; loop0++) {
        for (int loop1 = 0; loop1 < src_shape[2]; loop1++) {
          for (int loop2 = 0; loop2 < tensor_num; loop2++) {
            size_t buffer_size_cur =
                src_buffer_ptr[loop2]->getBufferDesc().getSize();
            size_t part_size_cur = buffer_size_cur / (n_loop * src_shape[2]);
            size_t src_ptr =
                loop0 * buffer_size_cur / n_loop + part_size_cur * loop1;
            auto src_sycl_buffer =
                static_cast<bool*>(src_buffer_ptr[loop2]->getBuffer()) +
                src_ptr;
            auto dst_sycl_buffer =
                static_cast<bool*>(dst_buffer.getBuffer()) + dst_ptr;
            sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                               part_size_cur * sizeof(bool));
            dst_ptr += part_size_cur;
          }
        }
      }
    }
  } else {
    throw unimplemented("xhcl", "copy", "not support data_type!");
  }

  return std::move(dst_buffer);
}

void concat(xhcl::handle& handle, xhcl::buffer* src_buffer_ptr[],
            size_t tensor_num, xhcl::buffer& dst_buffer, dim d) {
  xhcl::type data_type = src_buffer_ptr[0]->getBufferDesc().getType();
  xhcl::format_tag data_format =
      src_buffer_ptr[0]->getBufferDesc().getFormat();

  size_t branch_choose;
  if (d == 0) {
    branch_choose = 0;
  } else if (d == 1 || d == 2 ||
             (d == 3 && data_format == xhcl::format_tag::NHWC)) {
    branch_choose = 1;
  } else if (d == 3 && data_format == xhcl::format_tag::NCHW) {
    branch_choose = 2;
  }

  xhcl::dims dst_shape_sd = src_buffer_ptr[0]->getBufferDesc().getDims();
  dst_shape_sd[d] = 0;
  for (int i = 0; i < tensor_num; i++) {
    for (int j = 0; j < 4; j++) {
      if (j != d && dst_buffer.getBufferDesc().getDims()[j] !=
                        src_buffer_ptr[i]->getBufferDesc().getDims()[j]) {
        throw size_error("xhcl", "concat", "input or output size error!");
      }
    }
    dst_shape_sd[d] += src_buffer_ptr[i]->getBufferDesc().getDims()[d];
    if (dst_buffer.getBufferDesc().getType() !=
        src_buffer_ptr[i]->getBufferDesc().getType()) {
      throw type_error("xhcl", "concat", "input or output type error!");
    }
    if (dst_buffer.getBufferDesc().getFormat() !=
        src_buffer_ptr[i]->getBufferDesc().getFormat()) {
      throw type_error("xhcl", "concat", "input or output format error!");
    }
  }
  if (dst_shape_sd[d] != dst_buffer.getBufferDesc().getDims()[d]) {
    throw size_error("xhcl", "concat", "input or output size error!");
  }

  xhcl::handle::stream stream(src_buffer_ptr[0]->getHandle().getStream());
  auto sycl_queue = static_cast<::sycl::queue*>((stream.getSyclQueue())[0]);
  if (branch_choose == 0) {
    if (data_type == xhcl::type::FP32) {
      size_t src_size = 0;
      for (int i = 0; i < tensor_num; i++) {
        auto src_sycl_buffer =
            static_cast<float*>(src_buffer_ptr[i]->getBuffer());
        auto dst_sycl_buffer =
            static_cast<float*>(dst_buffer.getBuffer()) + src_size;
        size_t size_cur = src_buffer_ptr[i]->getBufferDesc().getSize();
        sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                           size_cur * sizeof(float));
        src_size += size_cur;
      }
    } else if (data_type == xhcl::type::FP16) {
      size_t src_size = 0;
      for (int i = 0; i < tensor_num; i++) {
        auto src_sycl_buffer =
            static_cast<::sycl::half*>(src_buffer_ptr[i]->getBuffer());
        auto dst_sycl_buffer =
            static_cast<::sycl::half*>(dst_buffer.getBuffer()) + src_size;
        size_t size_cur = src_buffer_ptr[i]->getBufferDesc().getSize();
        sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                           size_cur * sizeof(::sycl::half));
        src_size += size_cur;
      }
    } else if (data_type == xhcl::type::INT32) {
      size_t src_size = 0;
      for (int i = 0; i < tensor_num; i++) {
        auto src_sycl_buffer =
            static_cast<int*>(src_buffer_ptr[i]->getBuffer());
        auto dst_sycl_buffer =
            static_cast<int*>(dst_buffer.getBuffer()) + src_size;
        size_t size_cur = src_buffer_ptr[i]->getBufferDesc().getSize();
        sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                           size_cur * sizeof(int));
        src_size += size_cur;
      }
    } else if (data_type == xhcl::type::BOOL) {
      size_t src_size = 0;
      for (int i = 0; i < tensor_num; i++) {
        auto src_sycl_buffer =
            static_cast<bool*>(src_buffer_ptr[i]->getBuffer());
        auto dst_sycl_buffer =
            static_cast<bool*>(dst_buffer.getBuffer()) + src_size;
        size_t size_cur = src_buffer_ptr[i]->getBufferDesc().getSize();
        sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                           size_cur * sizeof(bool));
        src_size += size_cur;
      }
    } else {
      throw unimplemented("xhcl", "copy", "not support data_type!");
    }
  } else if (branch_choose == 1) {
    if (data_type == xhcl::type::FP32) {
      size_t dst_ptr = 0;
      xhcl::dims src_shape = src_buffer_ptr[0]->getBufferDesc().getDims();
      size_t n_loop = src_shape[0];
      if (data_format == xhcl::format_tag::NCHW && d == 2) {
        n_loop *= src_shape[1];
      } else if (data_format == xhcl::format_tag::NHWC && d == 3) {
        n_loop *= (src_shape[2] * src_shape[3]);
      } else if (data_format == xhcl::format_tag::NHWC && d == 2) {
        n_loop *= src_shape[2];
      }
      for (int loop0 = 0; loop0 < n_loop; loop0++) {
        for (int loop1 = 0; loop1 < tensor_num; loop1++) {
          size_t buffer_size_cur =
              src_buffer_ptr[loop1]->getBufferDesc().getSize();
          size_t part_size_cur = buffer_size_cur / n_loop;
          size_t src_ptr = part_size_cur * loop0;
          auto src_sycl_buffer =
              static_cast<float*>(src_buffer_ptr[loop1]->getBuffer()) + src_ptr;
          auto dst_sycl_buffer =
              static_cast<float*>(dst_buffer.getBuffer()) + dst_ptr;
          sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                             part_size_cur * sizeof(float));
          dst_ptr += part_size_cur;
        }
      }
    } else if (data_type == xhcl::type::FP16) {
      size_t dst_ptr = 0;
      xhcl::dims src_shape = src_buffer_ptr[0]->getBufferDesc().getDims();
      size_t n_loop = src_shape[0];
      if (data_format == xhcl::format_tag::NCHW && d == 2) {
        n_loop *= src_shape[1];
      } else if (data_format == xhcl::format_tag::NHWC && d == 3) {
        n_loop *= (src_shape[2] * src_shape[3]);
      } else if (data_format == xhcl::format_tag::NHWC && d == 2) {
        n_loop *= src_shape[2];
      }
      for (int loop0 = 0; loop0 < n_loop; loop0++) {
        for (int loop1 = 0; loop1 < tensor_num; loop1++) {
          size_t buffer_size_cur =
              src_buffer_ptr[loop1]->getBufferDesc().getSize();
          size_t part_size_cur = buffer_size_cur / n_loop;
          size_t src_ptr = part_size_cur * loop0;
          auto src_sycl_buffer =
              static_cast<::sycl::half*>(src_buffer_ptr[loop1]->getBuffer()) +
              src_ptr;
          auto dst_sycl_buffer =
              static_cast<::sycl::half*>(dst_buffer.getBuffer()) + dst_ptr;
          sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                             part_size_cur * sizeof(::sycl::half));
          dst_ptr += part_size_cur;
        }
      }
    } else if (data_type == xhcl::type::INT32) {
      size_t dst_ptr = 0;
      xhcl::dims src_shape = src_buffer_ptr[0]->getBufferDesc().getDims();
      size_t n_loop = src_shape[0];
      if (data_format == xhcl::format_tag::NCHW && d == 2) {
        n_loop *= src_shape[1];
      } else if (data_format == xhcl::format_tag::NHWC && d == 3) {
        n_loop *= (src_shape[2] * src_shape[3]);
      } else if (data_format == xhcl::format_tag::NHWC && d == 2) {
        n_loop *= src_shape[2];
      }
      for (int loop0 = 0; loop0 < n_loop; loop0++) {
        for (int loop1 = 0; loop1 < tensor_num; loop1++) {
          size_t buffer_size_cur =
              src_buffer_ptr[loop1]->getBufferDesc().getSize();
          size_t part_size_cur = buffer_size_cur / n_loop;
          size_t src_ptr = part_size_cur * loop0;
          auto src_sycl_buffer =
              static_cast<int*>(src_buffer_ptr[loop1]->getBuffer()) + src_ptr;
          auto dst_sycl_buffer =
              static_cast<int*>(dst_buffer.getBuffer()) + dst_ptr;
          sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                             part_size_cur * sizeof(int));
          dst_ptr += part_size_cur;
        }
      }
    } else if (data_type == xhcl::type::BOOL) {
      size_t dst_ptr = 0;
      xhcl::dims src_shape = src_buffer_ptr[0]->getBufferDesc().getDims();
      size_t n_loop = src_shape[0];
      if (data_format == xhcl::format_tag::NCHW && d == 2) {
        n_loop *= src_shape[1];
      } else if (data_format == xhcl::format_tag::NHWC && d == 3) {
        n_loop *= (src_shape[2] * src_shape[3]);
      } else if (data_format == xhcl::format_tag::NHWC && d == 2) {
        n_loop *= src_shape[2];
      }
      for (int loop0 = 0; loop0 < n_loop; loop0++) {
        for (int loop1 = 0; loop1 < tensor_num; loop1++) {
          size_t buffer_size_cur =
              src_buffer_ptr[loop1]->getBufferDesc().getSize();
          size_t part_size_cur = buffer_size_cur / n_loop;
          size_t src_ptr = part_size_cur * loop0;
          auto src_sycl_buffer =
              static_cast<bool*>(src_buffer_ptr[loop1]->getBuffer()) + src_ptr;
          auto dst_sycl_buffer =
              static_cast<bool*>(dst_buffer.getBuffer()) + dst_ptr;
          sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                             part_size_cur * sizeof(bool));
          dst_ptr += part_size_cur;
        }
      }
    } else {
      throw unimplemented("xhcl", "copy", "not support data_type!");
    }
  } else if (branch_choose == 2) {
    if (data_type == xhcl::type::FP32) {
      size_t dst_ptr = 0;
      xhcl::dims src_shape = src_buffer_ptr[0]->getBufferDesc().getDims();
      size_t n_loop = src_shape[0] * src_shape[1];
      for (int loop0 = 0; loop0 < n_loop; loop0++) {
        for (int loop1 = 0; loop1 < src_shape[2]; loop1++) {
          for (int loop2 = 0; loop2 < tensor_num; loop2++) {
            size_t buffer_size_cur =
                src_buffer_ptr[loop2]->getBufferDesc().getSize();
            size_t part_size_cur = buffer_size_cur / (n_loop * src_shape[2]);
            size_t src_ptr =
                loop0 * buffer_size_cur / n_loop + part_size_cur * loop1;
            auto src_sycl_buffer =
                static_cast<float*>(src_buffer_ptr[loop2]->getBuffer()) +
                src_ptr;
            auto dst_sycl_buffer =
                static_cast<float*>(dst_buffer.getBuffer()) + dst_ptr;
            sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                               part_size_cur * sizeof(float));
            dst_ptr += part_size_cur;
          }
        }
      }
    } else if (data_type == xhcl::type::FP16) {
      size_t dst_ptr = 0;
      xhcl::dims src_shape = src_buffer_ptr[0]->getBufferDesc().getDims();
      size_t n_loop = src_shape[0] * src_shape[1];
      for (int loop0 = 0; loop0 < n_loop; loop0++) {
        for (int loop1 = 0; loop1 < src_shape[2]; loop1++) {
          for (int loop2 = 0; loop2 < tensor_num; loop2++) {
            size_t buffer_size_cur =
                src_buffer_ptr[loop2]->getBufferDesc().getSize();
            size_t part_size_cur = buffer_size_cur / (n_loop * src_shape[2]);
            size_t src_ptr =
                loop0 * buffer_size_cur / n_loop + part_size_cur * loop1;
            auto src_sycl_buffer =
                static_cast<::sycl::half*>(src_buffer_ptr[loop2]->getBuffer()) +
                src_ptr;
            auto dst_sycl_buffer =
                static_cast<::sycl::half*>(dst_buffer.getBuffer()) + dst_ptr;
            sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                               part_size_cur * sizeof(::sycl::half));
            dst_ptr += part_size_cur;
          }
        }
      }
    } else if (data_type == xhcl::type::INT32) {
      size_t dst_ptr = 0;
      xhcl::dims src_shape = src_buffer_ptr[0]->getBufferDesc().getDims();
      size_t n_loop = src_shape[0] * src_shape[1];
      for (int loop0 = 0; loop0 < n_loop; loop0++) {
        for (int loop1 = 0; loop1 < src_shape[2]; loop1++) {
          for (int loop2 = 0; loop2 < tensor_num; loop2++) {
            size_t buffer_size_cur =
                src_buffer_ptr[loop2]->getBufferDesc().getSize();
            size_t part_size_cur = buffer_size_cur / (n_loop * src_shape[2]);
            size_t src_ptr =
                loop0 * buffer_size_cur / n_loop + part_size_cur * loop1;
            auto src_sycl_buffer =
                static_cast<int*>(src_buffer_ptr[loop2]->getBuffer()) + src_ptr;
            auto dst_sycl_buffer =
                static_cast<int*>(dst_buffer.getBuffer()) + dst_ptr;
            sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                               part_size_cur * sizeof(int));
            dst_ptr += part_size_cur;
          }
        }
      }
    } else if (data_type == xhcl::type::BOOL) {
      size_t dst_ptr = 0;
      xhcl::dims src_shape = src_buffer_ptr[0]->getBufferDesc().getDims();
      size_t n_loop = src_shape[0] * src_shape[1];
      for (int loop0 = 0; loop0 < n_loop; loop0++) {
        for (int loop1 = 0; loop1 < src_shape[2]; loop1++) {
          for (int loop2 = 0; loop2 < tensor_num; loop2++) {
            size_t buffer_size_cur =
                src_buffer_ptr[loop2]->getBufferDesc().getSize();
            size_t part_size_cur = buffer_size_cur / (n_loop * src_shape[2]);
            size_t src_ptr =
                loop0 * buffer_size_cur / n_loop + part_size_cur * loop1;
            auto src_sycl_buffer =
                static_cast<bool*>(src_buffer_ptr[loop2]->getBuffer()) +
                src_ptr;
            auto dst_sycl_buffer =
                static_cast<bool*>(dst_buffer.getBuffer()) + dst_ptr;
            sycl_queue->memcpy(dst_sycl_buffer, src_sycl_buffer,
                               part_size_cur * sizeof(bool));
            dst_ptr += part_size_cur;
          }
        }
      }
    }
  } else {
    throw unimplemented("xhcl", "copy", "not support data_type!");
  }
}

// for usm time use test
void remainder(xhcl::handle& handle, xhcl::buffer& input0_buffer,
               xhcl::buffer& input1_buffer, xhcl::buffer& output_buffer) {
  DEBUG("sycl remainder impl use tensor!\n");
  const size_t total_size = output_buffer.getBufferDesc().getSize();
  const size_t value_size = input1_buffer.getBufferDesc().getSize();

  auto input0_data = static_cast<float*>(input0_buffer.getBuffer());
  auto input1_data = static_cast<float*>(input1_buffer.getBuffer());
  auto output_data = static_cast<float*>(output_buffer.getBuffer());

  auto sycl_queue =
      static_cast<::sycl::queue*>((handle.getStream().getSyclQueue())[0]);
  DEBUG("remainder usm enter\n");
  int group_size = 256;
  int thread_size = ((total_size + group_size - 1) / group_size) * group_size;
  sycl_queue->submit([&](::sycl::handler& cgh) {
    cgh.parallel_for<class remainder_usm>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          const int global_id = item.get_global_id(0);
        });
  });
}

}  // namespace xhcl

#endif  // _COMMON_OPS_CPP_
