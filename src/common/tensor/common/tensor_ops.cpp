#ifndef _TENSOR_OPS_CPP_
#define _TENSOR_OPS_CPP_

#include "common_impl.hpp"
#ifdef NVIDIA_PLATFORM
#include "cuda_common_impl.hpp"
#endif

#ifdef AMD_PLATFORM
#include "rocm_common_impl.hpp"
#endif

// #ifdef INTEL_PLATFORM
// #include "oneapi_common_impl.hpp"
// #endif

#ifdef VAST_PLATFORM
#include "vuca_common_impl.hpp"
#endif

#include "sycl_common_impl.hpp"
#include "tensor_common.hpp"

extern std::unordered_set<std::string> cudnn_func_table;

namespace xhcl {

static void d2h_copy_sycl(::sycl::queue* sycl_queue, void* src, void* dst,
                          size_t data_offset, size_t data_size) {
  /* USM demo*/
  // auto device_data = static_cast<T*>(device_tensor.t_data);
  // sycl_queue
  //     ->memcpy(host_data, device_data + data_offset,
  //              data_size * sizeof(T))
  //     .wait();
  auto dev_buf = static_cast<::sycl::buffer<int8_t>*>(src);
  ::sycl::buffer<int8_t> sub_buf(*dev_buf, data_offset, data_size);
  sycl_queue
      ->submit([&](::sycl::handler& cgh) {
        auto dev_data =
            sub_buf.template get_access<::sycl::access::mode::read>(cgh);
        cgh.copy(dev_data, dst);
      })
      .wait();
}

static void h2d_copy_sycl(::sycl::queue* sycl_queue, void* src, void* dst,
                          size_t data_offset, size_t data_size) {
  /* USM demo*/
  // auto device_data = static_cast<T*>(device_tensor.t_data);
  // sycl_queue
  //     ->memcpy(host_data, device_data + data_offset,
  //              data_size * sizeof(T))
  //     .wait();
  int8_t* src_ptr = static_cast<int8_t*>(src);
  auto dev_buf = static_cast<::sycl::buffer<int8_t>*>(dst);
  ::sycl::buffer<int8_t> sub_buf(*dev_buf, 0, data_size);
  sycl_queue
      ->submit([&](::sycl::handler& cgh) {
        auto dev_data =
            sub_buf.template get_access<::sycl::access::mode::write>(cgh);
        cgh.copy(src_ptr + data_offset, dev_data);
      })
      .wait();
}

static void d2h_copy_cuda(void* src, void* dst, size_t data_offset,
                          size_t data_size) {
#ifdef NVIDIA_PLATFORM
  auto cuda_buf = static_cast<int8_t*>(src);
  cudaMemcpy(dst, cuda_buf + data_offset, sizeof(int8_t) * data_size,
             cudaMemcpyDeviceToHost);
#else
  throw unsupported_device("xhcl", __func__);
#endif
}

static void d2h_copy_rocm(void* src, void* dst, size_t data_offset,
                          size_t data_size) {
#ifdef AMD_PLATFORM
  auto rocm_buf = static_cast<int8_t*>(src);
  hipMemcpy(dst, rocm_buf + data_offset, sizeof(int8_t) * data_size,
             hipMemcpyHostToDevice);
#else
  throw unsupported_device("xhcl", __func__);
#endif
}

// static void d2h_copy_oneapi(::sycl::queue* sycl_queue, void* src, void* dst, size_t data_offset,
//                           size_t data_size) {
// #ifdef INTEL_PLATFORM
//   auto oneapi_buf = static_cast<int8_t*>(src);
//   sycl_queue->memcpy(dst, oneapi_buf + data_offset, sizeof(int8_t) * data_size).wait();
// #else
//   throw unsupported_device("xhcl", __func__);
// #endif
// }

static void d2h_copy_vuca(void* src, void* dst, size_t data_offset,
                          size_t data_size) {
#ifdef VAST_PLATFORM
  auto vuca_buf = static_cast<int8_t*>(src);
  vaccrtMemcpy(vuca_buf + data_offset, sizeof(int8_t) * data_size, dst, 
             kDdr2Host);
#else
  throw unsupported_device("xhcl", __func__);
#endif
}

// template <typename T>
// static void h2d_copy_cuda(void* src, void* dst, size_t data_offset,
//                           size_t data_size) {
// #ifdef NVIDIA_PLATFORM
//   auto cuda_buf = static_cast<T*>(src);
//   cudaMemcpy(dst, cuda_buf + data_offset, sizeof(T) * data_size,
//              cudaMemcpyHostToDevice);
// #else
//   throw unsupported_device("xhcl", __func__);
// #endif
// }

static void d2d_copy_sycl(::sycl::queue* sycl_queue, void* src, void* dst,
                          size_t data_offset, size_t data_size) {
  /* USM demo*/
  // auto device_data = static_cast<T*>(device_tensor.t_data);
  // sycl_queue
  //     ->memcpy(host_data, device_data + data_offset,
  //              data_size * sizeof(T))
  //     .wait();
  auto dev_src_buf = static_cast<::sycl::buffer<int8_t>*>(src);
  ::sycl::buffer<int8_t> src_sub_buf(*dev_src_buf, data_offset, data_size);
  auto dev_dst_buf = static_cast<::sycl::buffer<int8_t>*>(dst);
  ::sycl::buffer<int8_t> dst_sub_buf(*dev_dst_buf, 0, data_size);
  sycl_queue
      ->submit([&](::sycl::handler& cgh) {
        auto src_data =
            src_sub_buf.template get_access<::sycl::access::mode::read>(cgh);
        auto dst_data =
            dst_sub_buf.template get_access<::sycl::access::mode::write>(cgh);
        cgh.copy(src_data, dst_data);
      })
      .wait();
}

/* device_size > host_size need fix */
void memcpy_d2h(xhcl::tensor& device_tensor, void* host_ptr, size_t size,
                size_t offset) {
  DEBUG("D2H Enter\n!");
  size_t data_offset = 0;
  size_t data_size = device_tensor.t_desc->size;

  if (offset + size > data_size) {
    throw index_out_of_bounds("xhcl", "memcpy_d2h", "index_out_of_bounds!");
  }
  if (size != 0) {
    data_offset = offset;
    data_size = size;
  }
  xhcl::type data_type = device_tensor.t_desc->type;
  xhcl::handle::stream stream(device_tensor.handle.getStream());
  ::sycl::queue* sycl_queue =
      static_cast<::sycl::queue*>((stream.getSyclQueue())[0]);
  auto ts_data = static_cast<tensor_data*>(device_tensor.ts_data);
  void* tensor_data_ptr = ts_data->getTensorPtr();
  auto mem_type = ts_data->getMemType();
  auto bpe = xhcl::size_of_data_type(data_type);
  auto real_data_size = data_size * bpe;

  if (mem_type == tensor_type_t::sycl_mem) {
    d2h_copy_sycl(sycl_queue, tensor_data_ptr, host_ptr, data_offset,
                  real_data_size);
  } else if (mem_type == tensor_type_t::cuda_mem) {
    d2h_copy_cuda(tensor_data_ptr, host_ptr, data_offset, real_data_size);
  } else if (mem_type == tensor_type_t::rocm_mem) {
    d2h_copy_rocm(tensor_data_ptr, host_ptr, data_offset, real_data_size);
  // } else if (mem_type == tensor_type_t::oneapi_mem) { 
  //   d2h_copy_oneapi(sycl_queue, tensor_data_ptr, host_ptr, data_offset,
  //                 real_data_size);
  } else if (mem_type == tensor_type_t::vuca_mem) {
    d2h_copy_vuca(tensor_data_ptr, host_ptr, data_offset, real_data_size);
  } else {
    throw type_error("xhcl", __func__, "not support MemType\n");
  }
}

void memcpy_h2d(void* host_ptr, xhcl::tensor& device_tensor, size_t size,
                size_t offset) {
  DEBUG("H2D Enter\n!");
  size_t data_offset = 0;
  size_t data_size = device_tensor.t_desc->size;
  if (offset + size > data_size) {
    throw index_out_of_bounds("xhcl", "memcpy_d2h", "index_out_of_bounds!");
  }
  if (size != 0) {
    data_offset = offset;
    data_size = size;
  }
  xhcl::type data_type = device_tensor.t_desc->type;
  xhcl::handle::stream stream(device_tensor.handle.getStream());
  ::sycl::queue* sycl_queue =
      static_cast<::sycl::queue*>((stream.getSyclQueue())[0]);

  auto ts_data = static_cast<tensor_data*>(device_tensor.ts_data);
  void* tensor_data_ptr = ts_data->getTensorPtr();
  DEBUG("h2d_tensor_data_ptr get!\n");
  auto mem_type = ts_data->getMemType();
  auto bpe = xhcl::size_of_data_type(data_type);
  auto real_data_size = data_size * bpe;

  h2d_copy_sycl(sycl_queue, host_ptr, tensor_data_ptr, data_offset,
                real_data_size);
}

void memcpy_d2d(xhcl::tensor& src_device_tensor,
                xhcl::tensor& dst_device_tensor, size_t size, size_t offset) {
  DEBUG("D2D Enter\n!");
  size_t data_offset = 0;
  size_t data_size = src_device_tensor.t_desc->size;

  if (offset + size > data_size) {
    throw index_out_of_bounds("xhcl", "memcpy_d2h", "index_out_of_bounds!");
  }
  if (size != 0) {
    data_offset = offset;
    data_size = size;
  }

  xhcl::type data_type = src_device_tensor.t_desc->type;
  xhcl::handle::stream stream(src_device_tensor.handle.getStream());
  ::sycl::queue* sycl_queue =
      static_cast<::sycl::queue*>((stream.getSyclQueue())[0]);
  auto ts_src_data = static_cast<tensor_data*>(src_device_tensor.ts_data);
  auto ts_dst_data = static_cast<tensor_data*>(dst_device_tensor.ts_data);
  void* tensor_src_data_ptr = ts_src_data->getTensorPtr();
  void* tensor_dst_data_ptr = ts_dst_data->getTensorPtr();
  auto mem_type = ts_src_data->getMemType();
  auto bpe = xhcl::size_of_data_type(data_type);
  auto real_data_size = data_size * bpe;

  d2d_copy_sycl(sycl_queue, tensor_src_data_ptr, tensor_dst_data_ptr,
                data_offset, real_data_size);
}

void* item(xhcl::tensor& input_tensor) {
  if (input_tensor.t_desc->size != 1) {
    throw size_error("xhcl", "item", "input size error!");
  }
  auto data_type = input_tensor.t_desc->type;
  void* output;
  if (data_type == xhcl::type::FP32) {
    float tmp;
    xhcl::memcpy_d2h(input_tensor, &tmp);
    output = static_cast<void*>(&tmp);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half tmp;
    xhcl::memcpy_d2h(input_tensor, &tmp);
    output = static_cast<void*>(&tmp);
  } else if (data_type == xhcl::type::INT32) {
    int tmp;
    xhcl::memcpy_d2h(input_tensor, &tmp);
    output = static_cast<void*>(&tmp);
  } else if (data_type == xhcl::type::BOOL) {
    bool tmp;
    xhcl::memcpy_d2h(input_tensor, &tmp);
    output = static_cast<void*>(&tmp);
  } else {
    throw type_error("xhcl", "item", "unsupported type!");
  }
  return output;
}

/* only support 4-dim tensor now */
xhcl::tensor index(xhcl::handle& handle, xhcl::tensor& input_tensor,
                   const std::initializer_list<std::vector<int>>& vectors) {
  std::vector<int> param;
  xhcl::dims dims = input_tensor.t_desc->dims;
  size_t size = input_tensor.t_desc->size;
  xhcl::format_tag format_tag = input_tensor.t_desc->ftag;
  xhcl::type data_type = input_tensor.t_desc->type;
  if (dims.size() != vectors.size()) {
    throw size_error("xhcl", "index", "input size error!");
  }

  size_t output_size = 1;
  for (int i = 0; i < dims.size(); i++) {
    param.push_back(static_cast<int>(dims[i]));
    size_t vec_size = vectors.begin()[i].size();
    if (vec_size != 0) {
      output_size *= vec_size;
      dims[i] = vec_size;
    }
    param.push_back(static_cast<int>(dims[i]));
  }
  int param_base = param.size();
  for (int i = 0; i < dims.size(); i++) {
    size_t vec_size = vectors.begin()[i].size();
    param.insert(param.end(), vectors.begin()[i].begin(),
                 vectors.begin()[i].end());
  }
  auto param_tensor =
      xhcl::tensor(handle, param.data(), {static_cast<xhcl::dim>(param.size())},
                   xhcl::type::INT32, xhcl::format_tag::DEFAULT);
  auto param_ts_data = static_cast<tensor_data*>(param_tensor.ts_data);
  auto param_buffer = sycl_buffer_reinterpret<int>(handle, param_ts_data);

  auto output_tensor = xhcl::tensor(handle, dims, data_type, format_tag);
  auto output_ts_data = static_cast<tensor_data*>(output_tensor.ts_data);
  auto input_ts_data = static_cast<tensor_data*>(input_tensor.ts_data);

  auto sycl_queue =
      static_cast<::sycl::queue*>((handle.getStream().getSyclQueue())[0]);

  int group_size = MAX_GROUP_SIZE;
  int align_thread_size = ALIGNUP(output_size, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  if (data_type == xhcl::type::FP32) {
    auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      auto param_data =
          param_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      cgh.parallel_for<class index_kernel_f32>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int input_n = param_data[0];
            int input_c = param_data[2];
            int input_h = param_data[4];
            int input_w = param_data[6];
            int output_n = param_data[1];
            int output_c = param_data[3];
            int output_h = param_data[5];
            int output_w = param_data[7];
            int output_chw = output_c * output_h * output_w;
            int output_hw = output_h * output_w;
            int input_chw = input_c * input_h * input_w;
            int input_hw = input_h * input_w;
            int param_base_ = param_base;
            int n_idx_base = param_base_;
            int c_idx_base = n_idx_base + output_n;
            int h_idx_base = c_idx_base + output_c;
            int w_idx_base = h_idx_base + output_h;
            for (int i = 0; i < per_group_loop; i++) {
              int idx_out =
                  i * max_thread_size + group_id * group_size + local_id;
              if (idx_out < output_size) {
                int n_idx_out = idx_out / output_chw;
                int c_idx_out = (idx_out / output_hw) % output_c;
                int h_idx_out = (idx_out / output_w) % output_h;
                int w_idx_out = idx_out % output_w;
                int idx_in = param_data[n_idx_base + n_idx_out] * input_chw +
                             param_data[c_idx_base + c_idx_out] * input_hw +
                             param_data[h_idx_base + h_idx_out] * input_w +
                             param_data[w_idx_base + w_idx_out];
                output_data[idx_out] = input_data[idx_in];
              }
            }
            item.barrier();
          });
    });
  } else if (data_type == xhcl::type::FP16) {
    auto input_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      auto param_data =
          param_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      cgh.parallel_for<class index_kernel_f16>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int input_n = param_data[0];
            int input_c = param_data[2];
            int input_h = param_data[4];
            int input_w = param_data[6];
            int output_n = param_data[1];
            int output_c = param_data[3];
            int output_h = param_data[5];
            int output_w = param_data[7];
            int output_chw = output_c * output_h * output_w;
            int output_hw = output_h * output_w;
            int input_chw = input_c * input_h * input_w;
            int input_hw = input_h * input_w;
            int param_base_ = param_base;
            int n_idx_base = param_base_;
            int c_idx_base = n_idx_base + output_n;
            int h_idx_base = c_idx_base + output_c;
            int w_idx_base = h_idx_base + output_h;
            for (int i = 0; i < per_group_loop; i++) {
              int idx_out =
                  i * max_thread_size + group_id * group_size + local_id;
              if (idx_out < output_size) {
                int n_idx_out = idx_out / output_chw;
                int c_idx_out = (idx_out / output_hw) % output_c;
                int h_idx_out = (idx_out / output_w) % output_h;
                int w_idx_out = idx_out % output_w;
                int idx_in = param_data[n_idx_base + n_idx_out] * input_chw +
                             param_data[c_idx_base + c_idx_out] * input_hw +
                             param_data[h_idx_base + h_idx_out] * input_w +
                             param_data[w_idx_base + w_idx_out];
                output_data[idx_out] = input_data[idx_in];
              }
            }
            item.barrier();
          });
    });
  } else if (data_type == xhcl::type::INT32) {
    auto input_buffer = sycl_buffer_reinterpret<int>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<int>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      auto param_data =
          param_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      cgh.parallel_for<class index_kernel_int>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int input_n = param_data[0];
            int input_c = param_data[2];
            int input_h = param_data[4];
            int input_w = param_data[6];
            int output_n = param_data[1];
            int output_c = param_data[3];
            int output_h = param_data[5];
            int output_w = param_data[7];
            int output_chw = output_c * output_h * output_w;
            int output_hw = output_h * output_w;
            int input_chw = input_c * input_h * input_w;
            int input_hw = input_h * input_w;
            int param_base_ = param_base;
            int n_idx_base = param_base_;
            int c_idx_base = n_idx_base + output_n;
            int h_idx_base = c_idx_base + output_c;
            int w_idx_base = h_idx_base + output_h;
            for (int i = 0; i < per_group_loop; i++) {
              int idx_out =
                  i * max_thread_size + group_id * group_size + local_id;
              if (idx_out < output_size) {
                int n_idx_out = idx_out / output_chw;
                int c_idx_out = (idx_out / output_hw) % output_c;
                int h_idx_out = (idx_out / output_w) % output_h;
                int w_idx_out = idx_out % output_w;
                int idx_in = param_data[n_idx_base + n_idx_out] * input_chw +
                             param_data[c_idx_base + c_idx_out] * input_hw +
                             param_data[h_idx_base + h_idx_out] * input_w +
                             param_data[w_idx_base + w_idx_out];
                output_data[idx_out] = input_data[idx_in];
              }
            }
            item.barrier();
          });
    });
  } else if (data_type == xhcl::type::BOOL) {
    auto input_buffer = sycl_buffer_reinterpret<bool>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<bool>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      auto param_data =
          param_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      cgh.parallel_for<class index_kernel_bool>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int input_n = param_data[0];
            int input_c = param_data[2];
            int input_h = param_data[4];
            int input_w = param_data[6];
            int output_n = param_data[1];
            int output_c = param_data[3];
            int output_h = param_data[5];
            int output_w = param_data[7];
            int output_chw = output_c * output_h * output_w;
            int output_hw = output_h * output_w;
            int input_chw = input_c * input_h * input_w;
            int input_hw = input_h * input_w;
            int param_base_ = param_base;
            int n_idx_base = param_base_;
            int c_idx_base = n_idx_base + output_n;
            int h_idx_base = c_idx_base + output_c;
            int w_idx_base = h_idx_base + output_h;
            for (int i = 0; i < per_group_loop; i++) {
              int idx_out =
                  i * max_thread_size + group_id * group_size + local_id;
              if (idx_out < output_size) {
                int n_idx_out = idx_out / output_chw;
                int c_idx_out = (idx_out / output_hw) % output_c;
                int h_idx_out = (idx_out / output_w) % output_h;
                int w_idx_out = idx_out % output_w;
                int idx_in = param_data[n_idx_base + n_idx_out] * input_chw +
                             param_data[c_idx_base + c_idx_out] * input_hw +
                             param_data[h_idx_base + h_idx_out] * input_w +
                             param_data[w_idx_base + w_idx_out];
                output_data[idx_out] = input_data[idx_in];
              }
            }
            item.barrier();
          });
    });
  }
  return output_tensor;
}

xhcl::tensor clone(xhcl::handle& handle, xhcl::tensor& input_tensor) {
  auto output_tensor =
      xhcl::tensor(handle, input_tensor.t_desc->dims, input_tensor.t_desc->type,
                   input_tensor.t_desc->ftag);
  auto input_ts_data = static_cast<tensor_data*>(input_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data*>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue*>((handle.getStream().getSyclQueue())[0]);
  auto data_type = input_tensor.t_desc->type;
  if (data_type == xhcl::type::FP32) {
    auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    sycl_queue
        ->submit([&](::sycl::handler& cgh) {
          auto input_data =
              input_buffer.template get_access<::sycl::access::mode::read>(cgh);
          auto output_data =
              output_buffer.template get_access<::sycl::access::mode::write>(
                  cgh);
          cgh.copy(input_data, output_data);
        })
        .wait();
  } else if (data_type == xhcl::type::FP16) {
    auto input_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    sycl_queue
        ->submit([&](::sycl::handler& cgh) {
          auto input_data =
              input_buffer.template get_access<::sycl::access::mode::read>(cgh);
          auto output_data =
              output_buffer.template get_access<::sycl::access::mode::write>(
                  cgh);
          cgh.copy(input_data, output_data);
        })
        .wait();
  } else if (data_type == xhcl::type::INT32) {
    auto input_buffer = sycl_buffer_reinterpret<int>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<int>(handle, output_ts_data);
    sycl_queue
        ->submit([&](::sycl::handler& cgh) {
          auto input_data =
              input_buffer.template get_access<::sycl::access::mode::read>(cgh);
          auto output_data =
              output_buffer.template get_access<::sycl::access::mode::write>(
                  cgh);
          cgh.copy(input_data, output_data);
        })
        .wait();
  } else if (data_type == xhcl::type::BOOL) {
    auto input_buffer = sycl_buffer_reinterpret<bool>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<bool>(handle, output_ts_data);
    sycl_queue
        ->submit([&](::sycl::handler& cgh) {
          auto input_data =
              input_buffer.template get_access<::sycl::access::mode::read>(cgh);
          auto output_data =
              output_buffer.template get_access<::sycl::access::mode::write>(
                  cgh);
          cgh.copy(input_data, output_data);
        })
        .wait();
  } else {
    throw type_error("xhcl", "clone", "unsupported type!");
  }
  return output_tensor;
}

void index_put(xhcl::handle& handle, xhcl::tensor& input_tensor,
               const std::initializer_list<std::vector<int>>& indices,
               xhcl::tensor& value_tensor, bool accumulate) {
  auto dims = input_tensor.t_desc->dims;
  auto size = value_tensor.t_desc->size;
  auto data_type = input_tensor.t_desc->type;
  std::vector<int> param;
  if (dims.size() != indices.size()) {
    throw size_error("xhcl", "index_put", "indices dims size error!");
  }
  for (int i = 0; i < indices.size(); i++) {
    if (indices.begin()[i].size() != size) {
      throw size_error("xhcl", "index_put", "indices or value size error!");
    }
    param.insert(param.end(), indices.begin()[i].begin(),
                 indices.begin()[i].end());
  }
  std::unordered_map<int, int> seen;
  int flag = 0;
  for (; flag < indices.begin()[0].size(); flag++) {
    if (seen.find(indices.begin()[0][flag]) != seen.end()) {
      // 找到第一个重复元素及其位置
      break;
    }
    seen[indices.begin()[0][flag]] = flag;  // 将元素和它的索引存入哈希表
  }
  if (accumulate == false && flag < indices.begin()[0].size()) {
    int common_tag = 1;
    for (int i = 1; i < indices.size(); i++) {
      if (indices.begin()[i][seen[indices.begin()[0][flag]]] ==
          indices.begin()[i][flag]) {
        common_tag++;
      }
      if (i == indices.size() - 1 && common_tag == indices.size()) {
        throw invalid_argument("xhcl", "index_put");
      }
    }
  }

  int input_w = dims[3];
  int input_hw = dims[2] * dims[3];
  int input_chw = dims[1] * dims[2] * dims[3];
  auto param_tensor =
      xhcl::tensor(handle, param.data(), {static_cast<xhcl::dim>(param.size())},
                   xhcl::type::INT32, xhcl::format_tag::DEFAULT);
  auto param_ts_data = static_cast<tensor_data*>(param_tensor.ts_data);
  auto param_buffer = sycl_buffer_reinterpret<int>(handle, param_ts_data);

  auto input_ts_data = static_cast<tensor_data*>(input_tensor.ts_data);
  auto value_ts_data = static_cast<tensor_data*>(value_tensor.ts_data);

  auto sycl_queue =
      static_cast<::sycl::queue*>((handle.getStream().getSyclQueue())[0]);

  int group_size = MAX_GROUP_SIZE;
  int align_thread_size = ALIGNUP(size, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  if (data_type == xhcl::type::FP32) {
    auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_ts_data);
    auto value_buffer = sycl_buffer_reinterpret<float>(handle, value_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      auto value_data =
          value_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto param_data =
          param_buffer.template get_access<::sycl::access::mode::read>(cgh);
      cgh.parallel_for<class index_put_kernel_f32>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int input_w_ = input_w;
            int input_hw_ = input_hw;
            int input_chw_ = input_chw;
            int size_ = size;
            bool accumulate_ = accumulate;
            for (int i = 0; i < per_group_loop; i++) {
              int idx = i * max_thread_size + group_id * group_size + local_id;
              if (idx < size_) {
                int n_idx = param_data[idx];
                int c_idx = param_data[size_ + idx];
                int h_idx = param_data[size_ * 2 + idx];
                int w_idx = param_data[size_ * 3 + idx];
                int idx_in = n_idx * input_chw_ + c_idx * input_hw_ +
                             h_idx * input_w_ + w_idx;
                input_data[idx_in] = accumulate_ == false
                                         ? value_data[idx]
                                         : value_data[idx] + input_data[idx_in];
              }
            }
          });
    });
  } else if (data_type == xhcl::type::FP16) {
    auto input_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input_ts_data);
    auto value_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, value_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      auto value_data =
          value_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto param_data =
          param_buffer.template get_access<::sycl::access::mode::read>(cgh);
      cgh.parallel_for<class index_put_kernel_f16>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int input_w_ = input_w;
            int input_hw_ = input_hw;
            int input_chw_ = input_chw;
            int size_ = size;
            bool accumulate_ = accumulate;
            for (int i = 0; i < per_group_loop; i++) {
              int idx = i * max_thread_size + group_id * group_size + local_id;
              if (idx < size_) {
                int n_idx = param_data[idx];
                int c_idx = param_data[size_ + idx];
                int h_idx = param_data[size_ * 2 + idx];
                int w_idx = param_data[size_ * 3 + idx];
                int idx_in = n_idx * input_chw_ + c_idx * input_hw_ +
                             h_idx * input_w_ + w_idx;
                input_data[idx_in] = accumulate_ == false
                                         ? value_data[idx]
                                         : value_data[idx] + input_data[idx_in];
              }
            }
          });
    });
  } else if (data_type == xhcl::type::INT32) {
    auto input_buffer = sycl_buffer_reinterpret<int>(handle, input_ts_data);
    auto value_buffer = sycl_buffer_reinterpret<int>(handle, value_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      auto value_data =
          value_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto param_data =
          param_buffer.template get_access<::sycl::access::mode::read>(cgh);
      cgh.parallel_for<class index_put_kernel_int32>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int input_w_ = input_w;
            int input_hw_ = input_hw;
            int input_chw_ = input_chw;
            int size_ = size;
            bool accumulate_ = accumulate;
            for (int i = 0; i < per_group_loop; i++) {
              int idx = i * max_thread_size + group_id * group_size + local_id;
              if (idx < size_) {
                int n_idx = param_data[idx];
                int c_idx = param_data[size_ + idx];
                int h_idx = param_data[size_ * 2 + idx];
                int w_idx = param_data[size_ * 3 + idx];
                int idx_in = n_idx * input_chw_ + c_idx * input_hw_ +
                             h_idx * input_w_ + w_idx;
                input_data[idx_in] = accumulate_ == false
                                         ? value_data[idx]
                                         : value_data[idx] + input_data[idx_in];
              }
            }
          });
    });
  } else if (data_type == xhcl::type::BOOL) {
    auto input_buffer = sycl_buffer_reinterpret<bool>(handle, input_ts_data);
    auto value_buffer = sycl_buffer_reinterpret<bool>(handle, value_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      auto value_data =
          value_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto param_data =
          param_buffer.template get_access<::sycl::access::mode::read>(cgh);
      cgh.parallel_for<class index_put_kernel_bool>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int input_w_ = input_w;
            int input_hw_ = input_hw;
            int input_chw_ = input_chw;
            int size_ = size;
            bool accumulate_ = accumulate;
            for (int i = 0; i < per_group_loop; i++) {
              int idx = i * max_thread_size + group_id * group_size + local_id;
              if (idx < size_) {
                int n_idx = param_data[idx];
                int c_idx = param_data[size_ + idx];
                int h_idx = param_data[size_ * 2 + idx];
                int w_idx = param_data[size_ * 3 + idx];
                int idx_in = n_idx * input_chw_ + c_idx * input_hw_ +
                             h_idx * input_w_ + w_idx;
                input_data[idx_in] = accumulate_ == false
                                         ? value_data[idx]
                                         : value_data[idx] + input_data[idx_in];
              }
            }
          });
    });
  } else {
    throw type_error("xhcl", "index_put", "unsupported type!");
  }
}

void index_select(xhcl::handle& handle, xhcl::tensor& input_tensor,
                  xhcl::tensor& output_tensor, size_t dim,
                  std::vector<int64_t> index) {
  auto input_type = input_tensor.t_desc->type;
  auto input_format = input_tensor.t_desc->ftag;
  auto input_dims = input_tensor.t_desc->dims;
  auto output_type = output_tensor.t_desc->type;
  auto output_format = output_tensor.t_desc->ftag;
  auto output_dims = output_tensor.t_desc->dims;
  if (input_type != output_type) {
    throw invalid_argument("xhcl", "index_select", ": data type unmatched!");
  }
  if (input_format != output_format) {
    throw invalid_argument("xhcl", "index_select", ": data format unmatched!");
  }
  if (dim < 0 || dim >= input_dims.size()) {
    throw invalid_argument("xhcl", "index_select", ": input dim error!");
  }
  if (output_dims[dim] != index.size()) {
    throw invalid_argument("xhcl", "index_select", ": index error!");
  }
  for (int i = 0; i < index.size(); i++) {
    if (index[i] < 0 || index[i] >= input_dims[dim]) {
      throw invalid_argument("xhcl", "index_select", ": index error!");
    }
  }

  auto input_ts_data = static_cast<tensor_data*>(input_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data*>(output_tensor.ts_data);

  std::vector<int> selcet_index(index.size(), 0);
  for (int i = 0; i < selcet_index.size(); i++) {
    selcet_index[i] = static_cast<int>(index[i]);
  }
  auto index_tensor =
      xhcl::tensor(handle, selcet_index.data(),
                   {static_cast<xhcl::dim>(selcet_index.size())},
                   xhcl::type::INT32, xhcl::format_tag::DEFAULT);
  auto index_ts_data = static_cast<tensor_data*>(index_tensor.ts_data);
  auto index_buffer = sycl_buffer_reinterpret<int>(handle, index_ts_data);

  int output_c = output_dims[1];
  int output_h = output_dims[2];
  int output_w = output_dims[3];
  int output_chw = output_c * output_h * output_w;
  int output_hw = output_h * output_w;
  int input_chw = input_dims[1] * input_dims[2] * input_dims[3];
  int input_hw = input_dims[2] * input_dims[3];
  int input_w = input_dims[3];

  auto sycl_queue =
      static_cast<::sycl::queue*>((handle.getStream().getSyclQueue())[0]);

  int size = output_tensor.t_desc->size;
  int group_size = MAX_GROUP_SIZE;
  int align_thread_size = ALIGNUP(size, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  if (input_type == xhcl::type::FP32) {
    auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto index_data =
          index_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::write>(cgh);
      cgh.parallel_for<class index_select_kernel_f32>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int input_w_ = input_w;
            int input_hw_ = input_hw;
            int input_chw_ = input_chw;
            int output_c_ = output_c;
            int output_h_ = output_h;
            int output_w_ = output_w;
            int output_hw_ = output_hw;
            int output_chw_ = output_chw;
            int size_ = size;
            int chosen_dim = dim;
            for (int i = 0; i < per_group_loop; i++) {
              int idx_out =
                  i * max_thread_size + group_id * group_size + local_id;
              if (idx_out < size_) {
                int n_idx_out = idx_out / output_chw_;
                int c_idx_out = (idx_out / output_hw_) % output_c_;
                int h_idx_out = (idx_out / output_w_) % output_h_;
                int w_idx_out = idx_out % output_w_;
                int n_idx_in =
                    chosen_dim == 0 ? index_data[n_idx_out] : n_idx_out;
                int c_idx_in =
                    chosen_dim == 1 ? index_data[c_idx_out] : c_idx_out;
                int h_idx_in =
                    chosen_dim == 2 ? index_data[h_idx_out] : h_idx_out;
                int w_idx_in =
                    chosen_dim == 3 ? index_data[w_idx_out] : w_idx_out;
                int idx_in = n_idx_in * input_chw_ + c_idx_in * input_hw_ +
                             h_idx_in * input_w_ + w_idx_in;
                output_data[idx_out] = input_data[idx_in];
              }
            }
          });
    });
  } else if (input_type == xhcl::type::FP16) {
    auto input_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto index_data =
          index_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::write>(cgh);
      cgh.parallel_for<class index_select_kernel_f16>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int input_w_ = input_w;
            int input_hw_ = input_hw;
            int input_chw_ = input_chw;
            int output_c_ = output_c;
            int output_h_ = output_h;
            int output_w_ = output_w;
            int output_hw_ = output_hw;
            int output_chw_ = output_chw;
            int size_ = size;
            int chosen_dim = dim;
            for (int i = 0; i < per_group_loop; i++) {
              int idx_out =
                  i * max_thread_size + group_id * group_size + local_id;
              if (idx_out < size_) {
                int n_idx_out = idx_out / output_chw_;
                int c_idx_out = (idx_out / output_hw_) % output_c_;
                int h_idx_out = (idx_out / output_w_) % output_h_;
                int w_idx_out = idx_out % output_w_;
                int n_idx_in =
                    chosen_dim == 0 ? index_data[n_idx_out] : n_idx_out;
                int c_idx_in =
                    chosen_dim == 1 ? index_data[c_idx_out] : c_idx_out;
                int h_idx_in =
                    chosen_dim == 2 ? index_data[h_idx_out] : h_idx_out;
                int w_idx_in =
                    chosen_dim == 3 ? index_data[w_idx_out] : w_idx_out;
                int idx_in = n_idx_in * input_chw_ + c_idx_in * input_hw_ +
                             h_idx_in * input_w_ + w_idx_in;
                output_data[idx_out] = input_data[idx_in];
              }
            }
          });
    });
  } else if (input_type == xhcl::type::INT32) {
    auto input_buffer = sycl_buffer_reinterpret<int>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<int>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto index_data =
          index_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::write>(cgh);
      cgh.parallel_for<class index_select_kernel_int32>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int input_w_ = input_w;
            int input_hw_ = input_hw;
            int input_chw_ = input_chw;
            int output_c_ = output_c;
            int output_h_ = output_h;
            int output_w_ = output_w;
            int output_hw_ = output_hw;
            int output_chw_ = output_chw;
            int size_ = size;
            int chosen_dim = dim;
            for (int i = 0; i < per_group_loop; i++) {
              int idx_out =
                  i * max_thread_size + group_id * group_size + local_id;
              if (idx_out < size_) {
                int n_idx_out = idx_out / output_chw_;
                int c_idx_out = (idx_out / output_hw_) % output_c_;
                int h_idx_out = (idx_out / output_w_) % output_h_;
                int w_idx_out = idx_out % output_w_;
                int n_idx_in =
                    chosen_dim == 0 ? index_data[n_idx_out] : n_idx_out;
                int c_idx_in =
                    chosen_dim == 1 ? index_data[c_idx_out] : c_idx_out;
                int h_idx_in =
                    chosen_dim == 2 ? index_data[h_idx_out] : h_idx_out;
                int w_idx_in =
                    chosen_dim == 3 ? index_data[w_idx_out] : w_idx_out;
                int idx_in = n_idx_in * input_chw_ + c_idx_in * input_hw_ +
                             h_idx_in * input_w_ + w_idx_in;
                output_data[idx_out] = input_data[idx_in];
              }
            }
          });
    });
  } else if (input_type == xhcl::type::BOOL) {
    auto input_buffer = sycl_buffer_reinterpret<bool>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<bool>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto index_data =
          index_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::write>(cgh);
      cgh.parallel_for<class index_select_kernel_bool>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int input_w_ = input_w;
            int input_hw_ = input_hw;
            int input_chw_ = input_chw;
            int output_c_ = output_c;
            int output_h_ = output_h;
            int output_w_ = output_w;
            int output_hw_ = output_hw;
            int output_chw_ = output_chw;
            int size_ = size;
            int chosen_dim = dim;
            for (int i = 0; i < per_group_loop; i++) {
              int idx_out =
                  i * max_thread_size + group_id * group_size + local_id;
              if (idx_out < size_) {
                int n_idx_out = idx_out / output_chw_;
                int c_idx_out = (idx_out / output_hw_) % output_c_;
                int h_idx_out = (idx_out / output_w_) % output_h_;
                int w_idx_out = idx_out % output_w_;
                int n_idx_in =
                    chosen_dim == 0 ? index_data[n_idx_out] : n_idx_out;
                int c_idx_in =
                    chosen_dim == 1 ? index_data[c_idx_out] : c_idx_out;
                int h_idx_in =
                    chosen_dim == 2 ? index_data[h_idx_out] : h_idx_out;
                int w_idx_in =
                    chosen_dim == 3 ? index_data[w_idx_out] : w_idx_out;
                int idx_in = n_idx_in * input_chw_ + c_idx_in * input_hw_ +
                             h_idx_in * input_w_ + w_idx_in;
                output_data[idx_out] = input_data[idx_in];
              }
            }
          });
    });
  } else {
    throw type_error("xhcl", "index_put", ": unsupported type!");
  }
}


void scatter(xhcl::handle& handle, xhcl::tensor& src_tensor,
             xhcl::tensor& index_tensor, xhcl::tensor& dst_tensor ) {
  auto src_ts_data = static_cast<tensor_data*>(src_tensor.ts_data);
  auto index_ts_data = static_cast<tensor_data*>(index_tensor.ts_data);
  auto dst_ts_data = static_cast<tensor_data*>(dst_tensor.ts_data);

  // 元素个数
  size_t size = src_tensor.t_desc->size;
  // 输出的总元素个数 
  size_t dst_limit = dst_tensor.t_desc->size;

  int group_size = MAX_GROUP_SIZE;//线程块数量MAX_GROUP_SIZE=1024 
  int align_thread_size = ALIGNUP(size, group_size);//将size补齐为group_size的整倍数，也就是我需要的线程数量
  int max_thread_size = 4096 * group_size;//允许启动的最大线程数量 MAX_GROUP_NUM=256
  int thread_size = align_thread_size > max_thread_size ? max_thread_size : align_thread_size;//实际要启动的线程数量
  int per_group_loop = align_thread_size > max_thread_size
                           ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
                           : 1;//每个线程要循环处理多少个元素

  auto sycl_queue = static_cast<::sycl::queue*>((handle.getStream().getSyclQueue())[0]);
  auto data_type = src_tensor.t_desc->type;


  // 核心 Kernel

  #define SCATTER_KERNEL(CPP_TYPE, TYPE_NAME) \
    auto src_buffer = sycl_buffer_reinterpret<CPP_TYPE>(handle, src_ts_data); \
    auto dst_buffer = sycl_buffer_reinterpret<CPP_TYPE>(handle, dst_ts_data); \
    auto index_buffer = sycl_buffer_reinterpret<int>(handle, index_ts_data); \
    sycl_queue->submit([&](::sycl::handler& cgh) { \
      auto src_data = src_buffer.template get_access<::sycl::access::mode::read>(cgh); \
      auto index_data = index_buffer.template get_access<::sycl::access::mode::read>(cgh); \
      auto dst_data = dst_buffer.template get_access<::sycl::access::mode::read_write>(cgh); \
      cgh.parallel_for<class scatter_flat_##TYPE_NAME>( \
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size), ::sycl::range<1>(group_size)), \
          [=](::sycl::nd_item<1> item) { \
            size_t global_id = item.get_global_id(0); \
            /* 当前线程的ID*/\
            size_t global_range = item.get_global_range(0); \
            /* 总线程数量*/\
            size_t size_ = size; \
            size_t limit_ = dst_limit; \
            \
            for (size_t id = global_id; id < size_; id += global_range) { \
              /* 1. 读取目标地址 */ \
              int target_idx = index_data[id]; \
              /* 2. 简单越界检查 */ \
              if (target_idx >= 0 && target_idx < limit_) { \
                  dst_data[target_idx] = src_data[id]; \
              } \
            } \
          }); \
    });

  if (data_type == xhcl::type::FP32) { SCATTER_KERNEL(float, f32) }
  else if (data_type == xhcl::type::FP16) { SCATTER_KERNEL(::sycl::half, f16) }
  else if (data_type == xhcl::type::INT32) { SCATTER_KERNEL(int, int32) }
#ifdef BF16_SUP
  else if (data_type == xhcl::type::BF16) { SCATTER_KERNEL(xhcl::bfloat16, bf16) }
#endif
  else { throw type_error("xhcl", "scatter", ": unsupported type!"); }
  #undef SCATTER_KERNEL
}
xhcl::tensor contiguous(xhcl::handle& handle, xhcl::tensor& input_tensor,
                        xhcl::format_tag format) {
  auto data_type = input_tensor.t_desc->type;
  auto size = input_tensor.t_desc->size;
  auto input_format = input_tensor.t_desc->ftag;
  auto input_dims = input_tensor.t_desc->dims;
  auto output_dims = input_dims;
  bool trans = false;
  int b = input_dims[0];
  int h = 0;
  int w = 0;
  if (input_format != format) {
    trans = true;
    if (format == xhcl::format_tag::NCHW &&
        input_format == xhcl::format_tag::NHWC) {
      output_dims[1] = input_dims[2];
      output_dims[2] = input_dims[3];
      output_dims[3] = input_dims[1];
      h = input_dims[1] * input_dims[2];
      w = input_dims[3];
    } else if (format == xhcl::format_tag::NHWC &&
               input_format == xhcl::format_tag::NCHW) {
      output_dims[1] = input_dims[3];
      output_dims[2] = input_dims[1];
      output_dims[3] = input_dims[2];
      h = input_dims[1];
      w = input_dims[2] * input_dims[3];
    } else {
      throw type_error("xhcl", "contiguous", "unsupported type!");
    }
  }
  if (trans) {
    int input_hw = h * w;
    int group_size = MAX_GROUP_SIZE;
    int align_thread_size = ALIGNUP(size, group_size);
    int max_thread_size = MAX_GROUP_NUM * group_size;
    int thread_size = align_thread_size > max_thread_size ? max_thread_size
                                                          : align_thread_size;
    int per_group_loop =
        align_thread_size > max_thread_size
            ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
            : 1;
    auto output_tensor = xhcl::tensor(handle, output_dims, data_type, format);
    auto input_ts_data = static_cast<tensor_data*>(input_tensor.ts_data);
    auto output_ts_data = static_cast<tensor_data*>(output_tensor.ts_data);
    auto sycl_queue =
        static_cast<::sycl::queue*>((handle.getStream().getSyclQueue())[0]);
    if (data_type == xhcl::type::FP32) {
      auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_ts_data);
      auto output_buffer =
          sycl_buffer_reinterpret<float>(handle, output_ts_data);
      sycl_queue->submit([&](::sycl::handler& cgh) {
        auto input_data =
            input_buffer.template get_access<::sycl::access::mode::read>(cgh);
        auto output_data =
            output_buffer.template get_access<::sycl::access::mode::write>(cgh);
        cgh.parallel_for<class contiguous_kernel_f32>(
            ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                                ::sycl::range<1>(group_size)),
            [=](::sycl::nd_item<1> item) {
              int local_id = item.get_local_id(0); /* local_thread */
              int group_id = item.get_group(0);    /* group_id */
              int input_hw_ = input_hw;
              int h_ = h;
              int w_ = w;
              int size_ = size;
              for (int i = 0; i < per_group_loop; i++) {
                int idx_in =
                    i * max_thread_size + group_id * group_size + local_id;
                if (idx_in < size_) {
                  int b_idx = idx_in / input_hw_;
                  int h_idx = (idx_in / w_) % h_;
                  int w_idx = idx_in % w_;
                  int idx_out = b_idx * input_hw_ + w_idx * h_ + h_idx;
                  output_data[idx_out] = input_data[idx_in];
                }
              }
            });
      });
    } else if (data_type == xhcl::type::FP16) {
      auto input_buffer =
          sycl_buffer_reinterpret<::sycl::half>(handle, input_ts_data);
      auto output_buffer =
          sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
      sycl_queue->submit([&](::sycl::handler& cgh) {
        auto input_data =
            input_buffer.template get_access<::sycl::access::mode::read>(cgh);
        auto output_data =
            output_buffer.template get_access<::sycl::access::mode::write>(cgh);
        cgh.parallel_for<class contiguous_kernel_f16>(
            ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                                ::sycl::range<1>(group_size)),
            [=](::sycl::nd_item<1> item) {
              int local_id = item.get_local_id(0); /* local_thread */
              int group_id = item.get_group(0);    /* group_id */
              int input_hw_ = input_hw;
              int h_ = h;
              int w_ = w;
              int size_ = size;
              for (int i = 0; i < per_group_loop; i++) {
                int idx_in =
                    i * max_thread_size + group_id * group_size + local_id;
                if (idx_in < size_) {
                  int b_idx = idx_in / input_hw_;
                  int h_idx = (idx_in / w_) % h_;
                  int w_idx = idx_in % w_;
                  int idx_out = b_idx * input_hw_ + w_idx * h_ + h_idx;
                  output_data[idx_out] = input_data[idx_in];
                }
              }
            });
      });
    } else if (data_type == xhcl::type::INT32) {
      auto input_buffer = sycl_buffer_reinterpret<int>(handle, input_ts_data);
      auto output_buffer = sycl_buffer_reinterpret<int>(handle, output_ts_data);
      sycl_queue->submit([&](::sycl::handler& cgh) {
        auto input_data =
            input_buffer.template get_access<::sycl::access::mode::read>(cgh);
        auto output_data =
            output_buffer.template get_access<::sycl::access::mode::write>(cgh);
        cgh.parallel_for<class contiguous_kernel_int32>(
            ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                                ::sycl::range<1>(group_size)),
            [=](::sycl::nd_item<1> item) {
              int local_id = item.get_local_id(0); /* local_thread */
              int group_id = item.get_group(0);    /* group_id */
              int input_hw_ = input_hw;
              int h_ = h;
              int w_ = w;
              int size_ = size;
              for (int i = 0; i < per_group_loop; i++) {
                int idx_in =
                    i * max_thread_size + group_id * group_size + local_id;
                if (idx_in < size_) {
                  int b_idx = idx_in / input_hw_;
                  int h_idx = (idx_in / w_) % h_;
                  int w_idx = idx_in % w_;
                  int idx_out = b_idx * input_hw_ + w_idx * h_ + h_idx;
                  output_data[idx_out] = input_data[idx_in];
                }
              }
            });
      });
    } else if (data_type == xhcl::type::BOOL) {
      auto input_buffer = sycl_buffer_reinterpret<bool>(handle, input_ts_data);
      auto output_buffer =
          sycl_buffer_reinterpret<bool>(handle, output_ts_data);
      sycl_queue->submit([&](::sycl::handler& cgh) {
        auto input_data =
            input_buffer.template get_access<::sycl::access::mode::read>(cgh);
        auto output_data =
            output_buffer.template get_access<::sycl::access::mode::write>(cgh);
        cgh.parallel_for<class contiguous_kernel_bool>(
            ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                                ::sycl::range<1>(group_size)),
            [=](::sycl::nd_item<1> item) {
              int local_id = item.get_local_id(0); /* local_thread */
              int group_id = item.get_group(0);    /* group_id */
              int input_hw_ = input_hw;
              int h_ = h;
              int w_ = w;
              int size_ = size;
              for (int i = 0; i < per_group_loop; i++) {
                int idx_in =
                    i * max_thread_size + group_id * group_size + local_id;
                if (idx_in < size_) {
                  int b_idx = idx_in / input_hw_;
                  int h_idx = (idx_in / w_) % h_;
                  int w_idx = idx_in % w_;
                  int idx_out = b_idx * input_hw_ + w_idx * h_ + h_idx;
                  output_data[idx_out] = input_data[idx_in];
                }
              }
            });
      });
    } else {
      throw type_error("xhcl", "index_put", "unsupported type!");
    }
    return output_tensor;
  } else {
    auto output_tensor = xhcl::clone(handle, input_tensor);
    return output_tensor;
  }
}

/* only support 4-dim NCHW data */
void upsample_nearest_2d(xhcl::handle& handle, xhcl::tensor& input_tensor,
                         xhcl::tensor& output_tensor, float scal_factor) {
  auto input_type = input_tensor.t_desc->type;
  auto input_format = input_tensor.t_desc->ftag;
  auto input_dims = input_tensor.t_desc->dims;
  auto output_type = output_tensor.t_desc->type;
  auto output_format = output_tensor.t_desc->ftag;
  auto output_dims = output_tensor.t_desc->dims;
  if (input_type != output_type) {
    throw invalid_argument("xhcl", "upsample_nearest_2d",
                           ": data type unmatched!");
  }
  if (input_format != output_format) {
    throw invalid_argument("xhcl", "upsample_nearest_2d",
                           ": data format unmatched!");
  }
  if (input_format != xhcl::format_tag::NCHW) {
    throw invalid_argument("xhcl", "upsample_nearest_2d",
                           ": unsupported format!");
  }
  if (output_dims.size() != 4 || input_dims.size() != 4) {
    throw invalid_argument("xhcl", "upsample_nearest_2d", ": shape error!");
  }
  if (output_dims[0] != input_dims[0] || output_dims[1] != input_dims[1] ||
      output_dims[2] != input_dims[2] * scal_factor ||
      output_dims[3] != input_dims[3] * scal_factor) {
    throw invalid_argument("xhcl", "upsample_nearest_2d", ": shape unmatched!");
  }

  auto input_ts_data = static_cast<tensor_data*>(input_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data*>(output_tensor.ts_data);

  int output_h = output_dims[2];
  int output_w = output_dims[3];
  int output_hw = output_w * output_h;
  int input_w = input_dims[3];
  int input_hw = input_dims[2] * input_dims[3];

  auto sycl_queue =
      static_cast<::sycl::queue*>((handle.getStream().getSyclQueue())[0]);

  int size = output_tensor.t_desc->size;
  int group_size = MAX_GROUP_SIZE;
  int align_thread_size = ALIGNUP(size, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  if (input_type == xhcl::type::FP32) {
    auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::write>(cgh);
      cgh.parallel_for<class upsample_nearest_2d_1_kernel_f32>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int scal_factor_ = static_cast<int>(scal_factor);
            int output_h_ = output_h;
            int output_w_ = output_w;
            int output_hw_ = output_hw;
            int input_w_ = input_w;
            int input_hw_ = input_hw;
            for (int i = 0; i < per_group_loop; i++) {
              int idx_out =
                  i * max_thread_size + group_id * group_size + local_id;
              if (idx_out < size) {
                int b_idx_out = idx_out / output_hw_;
                int h_idx_out = (idx_out / output_w_) % output_h_;
                int w_idx_out = idx_out % output_w_;
                int idx_in = b_idx_out * input_hw_ +
                             (h_idx_out / scal_factor_) * input_w_ +
                             w_idx_out / scal_factor_;
                output_data[idx_out] = input_data[idx_in];
              }
            }
          });
    });
  } else if (input_type == xhcl::type::FP16) {
    auto input_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::write>(cgh);
      cgh.parallel_for<class upsample_nearest_2d_1_kernel_f16>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int scal_factor_ = static_cast<int>(scal_factor);
            int output_h_ = output_h;
            int output_w_ = output_w;
            int output_hw_ = output_hw;
            int input_w_ = input_w;
            int input_hw_ = input_hw;
            for (int i = 0; i < per_group_loop; i++) {
              int idx_out =
                  i * max_thread_size + group_id * group_size + local_id;
              if (idx_out < size) {
                int b_idx_out = idx_out / output_hw_;
                int h_idx_out = (idx_out / output_w_) % output_h_;
                int w_idx_out = idx_out % output_w_;
                int idx_in = b_idx_out * input_hw_ +
                             (h_idx_out / scal_factor_) * input_w_ +
                             w_idx_out / scal_factor_;
                output_data[idx_out] = input_data[idx_in];
              }
            }
          });
    });
  } else if (input_type == xhcl::type::INT32) {
    auto input_buffer = sycl_buffer_reinterpret<int>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<int>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::write>(cgh);
      cgh.parallel_for<class upsample_nearest_2d_1_kernel_int32>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int scal_factor_ = static_cast<int>(scal_factor);
            int output_h_ = output_h;
            int output_w_ = output_w;
            int output_hw_ = output_hw;
            int input_w_ = input_w;
            int input_hw_ = input_hw;
            for (int i = 0; i < per_group_loop; i++) {
              int idx_out =
                  i * max_thread_size + group_id * group_size + local_id;
              if (idx_out < size) {
                int b_idx_out = idx_out / output_hw_;
                int h_idx_out = (idx_out / output_w_) % output_h_;
                int w_idx_out = idx_out % output_w_;
                int idx_in = b_idx_out * input_hw_ +
                             (h_idx_out / scal_factor_) * input_w_ +
                             w_idx_out / scal_factor_;
                output_data[idx_out] = input_data[idx_in];
              }
            }
          });
    });
  } else if (input_type == xhcl::type::BOOL) {
    auto input_buffer = sycl_buffer_reinterpret<bool>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<bool>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::write>(cgh);
      cgh.parallel_for<class upsample_nearest_2d_1_kernel_bool>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int scal_factor_ = static_cast<int>(scal_factor);
            int output_h_ = output_h;
            int output_w_ = output_w;
            int output_hw_ = output_hw;
            int input_w_ = input_w;
            int input_hw_ = input_hw;
            for (int i = 0; i < per_group_loop; i++) {
              int idx_out =
                  i * max_thread_size + group_id * group_size + local_id;
              if (idx_out < size) {
                int b_idx_out = idx_out / output_hw_;
                int h_idx_out = (idx_out / output_w_) % output_h_;
                int w_idx_out = idx_out % output_w_;
                int idx_in = b_idx_out * input_hw_ +
                             (h_idx_out / scal_factor_) * input_w_ +
                             w_idx_out / scal_factor_;
                output_data[idx_out] = input_data[idx_in];
              }
            }
          });
    });
  } else {
    throw type_error("xhcl", "upsample_nearest_2d", ": unsupported type!");
  }
}

/* only support 4-dim NCHW data */
void upsample_nearest_2d(xhcl::handle& handle, xhcl::tensor& input_tensor,
                         xhcl::tensor& output_tensor,
                         std::vector<int64_t> aim_HW) {
  auto input_type = input_tensor.t_desc->type;
  auto input_format = input_tensor.t_desc->ftag;
  auto input_dims = input_tensor.t_desc->dims;
  auto output_type = output_tensor.t_desc->type;
  auto output_format = output_tensor.t_desc->ftag;
  auto output_dims = output_tensor.t_desc->dims;
  if (input_type != output_type) {
    throw invalid_argument("xhcl", "upsample_nearest_2d",
                           ": data type unmatched!");
  }
  if (input_format != output_format) {
    throw invalid_argument("xhcl", "upsample_nearest_2d",
                           ": data format unmatched!");
  }
  if (input_format != xhcl::format_tag::NCHW) {
    throw invalid_argument("xhcl", "upsample_nearest_2d",
                           ": unsupported format!");
  }
  if (output_dims.size() != 4 || input_dims.size() != 4) {
    throw invalid_argument("xhcl", "upsample_nearest_2d", ": shape error!");
  }
  if (output_dims[0] != input_dims[0] || output_dims[1] != input_dims[1] ||
      output_dims[2] != aim_HW[0] || output_dims[3] != aim_HW[1]) {
    throw invalid_argument("xhcl", "upsample_nearest_2d", ": shape unmatched!");
  }

  int scal_factor_h = static_cast<int>(output_dims[2] / input_dims[2]);
  int scal_factor_w = static_cast<int>(output_dims[3] / input_dims[3]);

  auto input_ts_data = static_cast<tensor_data*>(input_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data*>(output_tensor.ts_data);

  int output_h = output_dims[2];
  int output_w = output_dims[3];
  int output_hw = output_w * output_h;
  int input_w = input_dims[3];
  int input_hw = input_dims[2] * input_dims[3];

  auto sycl_queue =
      static_cast<::sycl::queue*>((handle.getStream().getSyclQueue())[0]);

  int output_size = output_tensor.t_desc->size;
  int group_size = MAX_GROUP_SIZE;
  int align_thread_size = ALIGNUP(output_size, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  if (input_type == xhcl::type::FP32) {
    auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::write>(cgh);
      cgh.parallel_for<class upsample_nearest_2d_2_kernel_f32>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int scal_factor_h_ = scal_factor_h;
            int scal_factor_w_ = scal_factor_w;
            int output_h_ = output_h;
            int output_w_ = output_w;
            int output_hw_ = output_hw;
            int input_w_ = input_w;
            int input_hw_ = input_hw;
            int output_size_ = output_size;
            for (int i = 0; i < per_group_loop; i++) {
              int idx_out =
                  i * max_thread_size + group_id * group_size + local_id;
              if (idx_out < output_size_) {
                int b_idx_out = idx_out / output_hw_;
                int h_idx_out = (idx_out / output_w_) % output_h_;
                int w_idx_out = idx_out % output_w_;
                int idx_in = b_idx_out * input_hw_ +
                             (h_idx_out / scal_factor_h_) * input_w_ +
                             w_idx_out / scal_factor_w_;
                output_data[idx_out] = input_data[idx_in];
              }
            }
          });
    });
  } else if (input_type == xhcl::type::FP16) {
    auto input_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::write>(cgh);
      cgh.parallel_for<class upsample_nearest_2d_2_kernel_f16>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int scal_factor_h_ = scal_factor_h;
            int scal_factor_w_ = scal_factor_w;
            int output_h_ = output_h;
            int output_w_ = output_w;
            int output_hw_ = output_hw;
            int input_w_ = input_w;
            int input_hw_ = input_hw;
            int output_size_ = output_size;
            for (int i = 0; i < per_group_loop; i++) {
              int idx_out =
                  i * max_thread_size + group_id * group_size + local_id;
              if (idx_out < output_size) {
                int b_idx_out = idx_out / output_hw_;
                int h_idx_out = (idx_out / output_w_) % output_h_;
                int w_idx_out = idx_out % output_w_;
                int idx_in = b_idx_out * input_hw_ +
                             (h_idx_out / scal_factor_h_) * input_w_ +
                             w_idx_out / scal_factor_w_;
                output_data[idx_out] = input_data[idx_in];
              }
            }
          });
    });
  } else if (input_type == xhcl::type::INT32) {
    auto input_buffer = sycl_buffer_reinterpret<int>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<int>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::write>(cgh);
      cgh.parallel_for<class upsample_nearest_2d_2_kernel_int32>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int scal_factor_h_ = scal_factor_h;
            int scal_factor_w_ = scal_factor_w;
            int output_h_ = output_h;
            int output_w_ = output_w;
            int output_hw_ = output_hw;
            int input_w_ = input_w;
            int input_hw_ = input_hw;
            int output_size_ = output_size;
            for (int i = 0; i < per_group_loop; i++) {
              int idx_out =
                  i * max_thread_size + group_id * group_size + local_id;
              if (idx_out < output_size) {
                int b_idx_out = idx_out / output_hw_;
                int h_idx_out = (idx_out / output_w_) % output_h_;
                int w_idx_out = idx_out % output_w_;
                int idx_in = b_idx_out * input_hw_ +
                             (h_idx_out / scal_factor_h_) * input_w_ +
                             w_idx_out / scal_factor_w_;
                output_data[idx_out] = input_data[idx_in];
              }
            }
          });
    });
  } else if (input_type == xhcl::type::BOOL) {
    auto input_buffer = sycl_buffer_reinterpret<bool>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<bool>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::write>(cgh);
      cgh.parallel_for<class upsample_nearest_2d_2_kernel_bool>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int scal_factor_h_ = scal_factor_h;
            int scal_factor_w_ = scal_factor_w;
            int output_h_ = output_h;
            int output_w_ = output_w;
            int output_hw_ = output_hw;
            int input_w_ = input_w;
            int input_hw_ = input_hw;
            int output_size_ = output_size;
            for (int i = 0; i < per_group_loop; i++) {
              int idx_out =
                  i * max_thread_size + group_id * group_size + local_id;
              if (idx_out < output_size) {
                int b_idx_out = idx_out / output_hw_;
                int h_idx_out = (idx_out / output_w_) % output_h_;
                int w_idx_out = idx_out % output_w_;
                int idx_in = b_idx_out * input_hw_ +
                             (h_idx_out / scal_factor_h_) * input_w_ +
                             w_idx_out / scal_factor_w_;
                output_data[idx_out] = input_data[idx_in];
              }
            }
          });
    });
  } else {
    throw type_error("xhcl", "upsample_nearest_2d", ": unsupported type!");
  }
}

/* only support 4-dim NCHW data */
void upsample_nearest_2d(xhcl::handle& handle, xhcl::tensor& input_tensor,
                         xhcl::tensor& output_tensor, float h_scal,
                         float w_scal) {
  auto input_type = input_tensor.t_desc->type;
  auto input_format = input_tensor.t_desc->ftag;
  auto input_dims = input_tensor.t_desc->dims;
  auto output_type = output_tensor.t_desc->type;
  auto output_format = output_tensor.t_desc->ftag;
  auto output_dims = output_tensor.t_desc->dims;
  if (input_type != output_type) {
    throw invalid_argument("xhcl", "upsample_nearest_2d",
                           ": data type unmatched!");
  }
  if (input_format != output_format) {
    throw invalid_argument("xhcl", "upsample_nearest_2d",
                           ": data format unmatched!");
  }
  if (input_format != xhcl::format_tag::NCHW) {
    throw invalid_argument("xhcl", "upsample_nearest_2d",
                           ": unsupported format!");
  }
  if (output_dims.size() != 4 || input_dims.size() != 4) {
    throw invalid_argument("xhcl", "upsample_nearest_2d", ": shape error!");
  }
  if (output_dims[0] != input_dims[0] || output_dims[1] != input_dims[1] ||
      output_dims[2] != input_dims[2] * h_scal ||
      output_dims[3] != input_dims[3] * w_scal) {
    throw invalid_argument("xhcl", "upsample_nearest_2d", ": shape unmatched!");
  }

  auto input_ts_data = static_cast<tensor_data*>(input_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data*>(output_tensor.ts_data);

  int output_h = output_dims[2];
  int output_w = output_dims[3];
  int output_hw = output_w * output_h;
  int input_w = input_dims[3];
  int input_hw = input_dims[2] * input_dims[3];

  auto sycl_queue =
      static_cast<::sycl::queue*>((handle.getStream().getSyclQueue())[0]);

  int output_size = output_tensor.t_desc->size;
  int group_size = MAX_GROUP_SIZE;
  int align_thread_size = ALIGNUP(output_size, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  if (input_type == xhcl::type::FP32) {
    auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::write>(cgh);
      cgh.parallel_for<class upsample_nearest_2d_3_kernel_f32>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int h_scal_ = h_scal;
            int w_scal_ = w_scal;
            int output_h_ = output_h;
            int output_w_ = output_w;
            int output_hw_ = output_hw;
            int input_w_ = input_w;
            int input_hw_ = input_hw;
            int output_size_ = output_size;
            for (int i = 0; i < per_group_loop; i++) {
              int idx_out =
                  i * max_thread_size + group_id * group_size + local_id;
              if (idx_out < output_size_) {
                int b_idx_out = idx_out / output_hw_;
                int h_idx_out = (idx_out / output_w_) % output_h_;
                int w_idx_out = idx_out % output_w_;
                int idx_in = b_idx_out * input_hw_ +
                             (h_idx_out / h_scal_) * input_w_ +
                             w_idx_out / w_scal_;
                output_data[idx_out] = input_data[idx_in];
              }
            }
          });
    });
  } else if (input_type == xhcl::type::FP16) {
    auto input_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::write>(cgh);
      cgh.parallel_for<class upsample_nearest_2d_3_kernel_f16>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int h_scal_ = h_scal;
            int w_scal_ = w_scal;
            int output_h_ = output_h;
            int output_w_ = output_w;
            int output_hw_ = output_hw;
            int input_w_ = input_w;
            int input_hw_ = input_hw;
            int output_size_ = output_size;
            for (int i = 0; i < per_group_loop; i++) {
              int idx_out =
                  i * max_thread_size + group_id * group_size + local_id;
              if (idx_out < output_size) {
                int b_idx_out = idx_out / output_hw_;
                int h_idx_out = (idx_out / output_w_) % output_h_;
                int w_idx_out = idx_out % output_w_;
                int idx_in = b_idx_out * input_hw_ +
                             (h_idx_out / h_scal_) * input_w_ +
                             w_idx_out / w_scal_;
                output_data[idx_out] = input_data[idx_in];
              }
            }
          });
    });
  } else if (input_type == xhcl::type::INT32) {
    auto input_buffer = sycl_buffer_reinterpret<int>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<int>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::write>(cgh);
      cgh.parallel_for<class upsample_nearest_2d_3_kernel_int32>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int h_scal_ = h_scal;
            int w_scal_ = w_scal;
            int output_h_ = output_h;
            int output_w_ = output_w;
            int output_hw_ = output_hw;
            int input_w_ = input_w;
            int input_hw_ = input_hw;
            int output_size_ = output_size;
            for (int i = 0; i < per_group_loop; i++) {
              int idx_out =
                  i * max_thread_size + group_id * group_size + local_id;
              if (idx_out < output_size) {
                int b_idx_out = idx_out / output_hw_;
                int h_idx_out = (idx_out / output_w_) % output_h_;
                int w_idx_out = idx_out % output_w_;
                int idx_in = b_idx_out * input_hw_ +
                             (h_idx_out / h_scal_) * input_w_ +
                             w_idx_out / w_scal_;
                output_data[idx_out] = input_data[idx_in];
              }
            }
          });
    });
  } else if (input_type == xhcl::type::BOOL) {
    auto input_buffer = sycl_buffer_reinterpret<bool>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<bool>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::write>(cgh);
      cgh.parallel_for<class upsample_nearest_2d_3_kernel_bool>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int h_scal_ = h_scal;
            int w_scal_ = w_scal;
            int output_h_ = output_h;
            int output_w_ = output_w;
            int output_hw_ = output_hw;
            int input_w_ = input_w;
            int input_hw_ = input_hw;
            int output_size_ = output_size;
            for (int i = 0; i < per_group_loop; i++) {
              int idx_out =
                  i * max_thread_size + group_id * group_size + local_id;
              if (idx_out < output_size) {
                int b_idx_out = idx_out / output_hw_;
                int h_idx_out = (idx_out / output_w_) % output_h_;
                int w_idx_out = idx_out % output_w_;
                int idx_in = b_idx_out * input_hw_ +
                             (h_idx_out / h_scal_) * input_w_ +
                             w_idx_out / w_scal_;
                output_data[idx_out] = input_data[idx_in];
              }
            }
          });
    });
  } else {
    throw type_error("xhcl", "upsample_nearest_2d", ": unsupported type!");
  }
}

xhcl::tensor repeat(xhcl::handle& handle, xhcl::tensor& input_tensor,
                    std::vector<int> repeats) {
  auto input_dims = input_tensor.t_desc->dims;
  if (repeats.size() != input_dims.size()) {
    throw invalid_argument("xhcl", "repeat", ": repeats error!");
  }

  auto data_type = input_tensor.t_desc->type;
  auto data_format = input_tensor.t_desc->ftag;
  auto output_dims = input_dims;
  for (int i = 0; i < input_dims.size(); i++) {
    output_dims[i] = repeats[i] * input_dims[i];
  }
  xhcl::tensor output_tensor =
      xhcl::tensor(handle, output_dims, data_type, data_format);
  auto output_ts_data = static_cast<tensor_data*>(output_tensor.ts_data);
  auto input_ts_data = static_cast<tensor_data*>(input_tensor.ts_data);

  int input_n = input_dims[0];
  int input_c = input_dims[1];
  int input_h = input_dims[2];
  int input_w = input_dims[3];
  int input_hw = input_h * input_w;
  int input_chw = input_c * input_hw;
  int output_c = output_dims[1];
  int output_h = output_dims[2];
  int output_w = output_dims[3];
  int output_hw = output_h * output_w;
  int output_chw = output_c * output_hw;

  auto sycl_queue =
      static_cast<::sycl::queue*>((handle.getStream().getSyclQueue())[0]);

  int size = output_tensor.t_desc->size;
  int group_size = MAX_GROUP_SIZE;
  int align_thread_size = ALIGNUP(size, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  if (data_type == xhcl::type::FP32) {
    auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::write>(cgh);
      cgh.parallel_for<class repeat_kernel_f32>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int size_ = size;
            int input_n_ = input_n;
            int input_c_ = input_c;
            int input_h_ = input_h;
            int input_w_ = input_w;
            int input_hw_ = input_hw;
            int input_chw_ = input_chw;
            int output_c_ = output_c;
            int output_h_ = output_h;
            int output_w_ = output_w;
            int output_hw_ = output_hw;
            int output_chw_ = output_chw;
            for (int i = 0; i < per_group_loop; i++) {
              int idx_out =
                  i * max_thread_size + group_id * group_size + local_id;
              if (idx_out < size_) {
                int n_idx_out = idx_out / output_chw_;
                int c_idx_out = (idx_out / output_hw_) % output_c_;
                int h_idx_out = (idx_out / output_w_) % output_h_;
                int w_idx_out = idx_out % output_w_;
                int n_idx_in = n_idx_out % input_n_;
                int c_idx_in = c_idx_out % input_c_;
                int h_idx_in = h_idx_out % input_h_;
                int w_idx_in = w_idx_out % input_w_;
                int idx_in = n_idx_in * input_chw_ + c_idx_in * input_hw_ +
                             h_idx_in * input_w_ + w_idx_in;
                output_data[idx_out] = input_data[idx_in];
              }
            }
          });
    });
  } else if (data_type == xhcl::type::FP16) {
    auto input_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::write>(cgh);
      cgh.parallel_for<class repeat_kernel_f16>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int size_ = size;
            int input_n_ = input_n;
            int input_c_ = input_c;
            int input_h_ = input_h;
            int input_w_ = input_w;
            int input_hw_ = input_hw;
            int input_chw_ = input_chw;
            int output_c_ = output_c;
            int output_h_ = output_h;
            int output_w_ = output_w;
            int output_hw_ = output_hw;
            int output_chw_ = output_chw;
            for (int i = 0; i < per_group_loop; i++) {
              int idx_out =
                  i * max_thread_size + group_id * group_size + local_id;
              if (idx_out < size_) {
                int n_idx_out = idx_out / output_chw_;
                int c_idx_out = (idx_out / output_hw_) % output_c_;
                int h_idx_out = (idx_out / output_w_) % output_h_;
                int w_idx_out = idx_out % output_w_;
                int n_idx_in = n_idx_out % input_n_;
                int c_idx_in = c_idx_out % input_c_;
                int h_idx_in = h_idx_out % input_h_;
                int w_idx_in = w_idx_out % input_w_;
                int idx_in = n_idx_in * input_chw_ + c_idx_in * input_hw_ +
                             h_idx_in * input_w_ + w_idx_in;
                output_data[idx_out] = input_data[idx_in];
              }
            }
          });
    });
  } else if (data_type == xhcl::type::INT32) {
    auto input_buffer = sycl_buffer_reinterpret<int>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<int>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::write>(cgh);
      cgh.parallel_for<class repeat_kernel_int32>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int size_ = size;
            int input_n_ = input_n;
            int input_c_ = input_c;
            int input_h_ = input_h;
            int input_w_ = input_w;
            int input_hw_ = input_hw;
            int input_chw_ = input_chw;
            int output_c_ = output_c;
            int output_h_ = output_h;
            int output_w_ = output_w;
            int output_hw_ = output_hw;
            int output_chw_ = output_chw;
            for (int i = 0; i < per_group_loop; i++) {
              int idx_out =
                  i * max_thread_size + group_id * group_size + local_id;
              if (idx_out < size_) {
                int n_idx_out = idx_out / output_chw_;
                int c_idx_out = (idx_out / output_hw_) % output_c_;
                int h_idx_out = (idx_out / output_w_) % output_h_;
                int w_idx_out = idx_out % output_w_;
                int n_idx_in = n_idx_out % input_n_;
                int c_idx_in = c_idx_out % input_c_;
                int h_idx_in = h_idx_out % input_h_;
                int w_idx_in = w_idx_out % input_w_;
                int idx_in = n_idx_in * input_chw_ + c_idx_in * input_hw_ +
                             h_idx_in * input_w_ + w_idx_in;
                output_data[idx_out] = input_data[idx_in];
              }
            }
          });
    });
  } else if (data_type == xhcl::type::BOOL) {
    auto input_buffer = sycl_buffer_reinterpret<bool>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<bool>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler& cgh) {
      auto input_data =
          input_buffer.template get_access<::sycl::access::mode::read>(cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::write>(cgh);
      cgh.parallel_for<class repeat_kernel_bool>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0); /* local_thread */
            int group_id = item.get_group(0);    /* group_id */
            int size_ = size;
            int input_n_ = input_n;
            int input_c_ = input_c;
            int input_h_ = input_h;
            int input_w_ = input_w;
            int input_hw_ = input_hw;
            int input_chw_ = input_chw;
            int output_c_ = output_c;
            int output_h_ = output_h;
            int output_w_ = output_w;
            int output_hw_ = output_hw;
            int output_chw_ = output_chw;
            for (int i = 0; i < per_group_loop; i++) {
              int idx_out =
                  i * max_thread_size + group_id * group_size + local_id;
              if (idx_out < size_) {
                int n_idx_out = idx_out / output_chw_;
                int c_idx_out = (idx_out / output_hw_) % output_c_;
                int h_idx_out = (idx_out / output_w_) % output_h_;
                int w_idx_out = idx_out % output_w_;
                int n_idx_in = n_idx_out % input_n_;
                int c_idx_in = c_idx_out % input_c_;
                int h_idx_in = h_idx_out % input_h_;
                int w_idx_in = w_idx_out % input_w_;
                int idx_in = n_idx_in * input_chw_ + c_idx_in * input_hw_ +
                             h_idx_in * input_w_ + w_idx_in;
                output_data[idx_out] = input_data[idx_in];
              }
            }
          });
    });
  } else {
    throw type_error("xhcl", "repeat", ": unsupported type!");
  }
  return output_tensor;
}

xhcl::tensor stack(xhcl::handle& handle, xhcl::tensor& input0_tensor,
                   xhcl::tensor& input1_tensor, int dim) {
  int tensor_num = 2;
  auto input0_dims = input0_tensor.t_desc->dims;
  auto input1_dims = input1_tensor.t_desc->dims;
  auto input0_type = input0_tensor.t_desc->type;
  auto input1_type = input1_tensor.t_desc->type;
  auto input0_format = input0_tensor.t_desc->ftag;
  auto input1_format = input1_tensor.t_desc->ftag;
  if (input0_format != xhcl::format_tag::CHW ||
      input1_format != xhcl::format_tag::CHW) {
    throw invalid_argument("xhcl", "stack", ": input format error!");
  }
  for (int i = 0; i < input0_dims.size(); i++) {
    if (input0_dims[i] != input1_dims[i]) {
      throw invalid_argument("xhcl", "stack", ": input dims unmatched!");
    }
  }
  if (input0_type != input1_type) {
    throw type_error("xhcl", "stack", ": input type unmatched!");
  }
  xhcl::dims output_dims(input0_dims.size() + 1, 0);
  int dims_id_in = 0;
  for (int i = 0; i < output_dims.size(); i++) {
    if (i == dim) {
      output_dims[i] = tensor_num;
    } else {
      output_dims[i] = input0_dims[dims_id_in];
      dims_id_in++;
    }
  }
  xhcl::tensor output_tensor =
      xhcl::tensor(handle, output_dims, input0_type, xhcl::format_tag::NCHW);
  auto output_ts_data = static_cast<tensor_data*>(output_tensor.ts_data);
  auto input0_ts_data = static_cast<tensor_data*>(input0_tensor.ts_data);
  auto input1_ts_data = static_cast<tensor_data*>(input1_tensor.ts_data);

  auto sycl_queue =
      static_cast<::sycl::queue*>((handle.getStream().getSyclQueue())[0]);

  if (dim == 0) {
    auto input0_size = input1_tensor.t_desc->size;
    if (input0_type == xhcl::type::FP32) {
      auto input0_buffer =
          sycl_buffer_reinterpret<float>(handle, input0_ts_data);
      auto input1_buffer =
          sycl_buffer_reinterpret<float>(handle, input1_ts_data);
      auto output_buffer =
          sycl_buffer_reinterpret<float>(handle, output_ts_data);
      ::sycl::buffer<float> sub_buffer0(output_buffer, 0, input0_size);
      ::sycl::buffer<float> sub_buffer1(output_buffer, input0_size,
                                        input0_size);
      sycl_queue
          ->submit([&](::sycl::handler& cgh) {
            auto input0_data =
                input0_buffer.template get_access<::sycl::access::mode::read>(
                    cgh);
            auto sub_data0 =
                sub_buffer0.template get_access<::sycl::access::mode::write>(
                    cgh);
            cgh.copy(input0_data, sub_data0);
          })
          .wait();
      sycl_queue
          ->submit([&](::sycl::handler& cgh) {
            auto input1_data =
                input1_buffer.template get_access<::sycl::access::mode::read>(
                    cgh);
            auto sub_data1 =
                sub_buffer1.template get_access<::sycl::access::mode::write>(
                    cgh);
            cgh.copy(input1_data, sub_data1);
          })
          .wait();
    } else if (input0_type == xhcl::type::FP16) {
      auto input0_buffer =
          sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
      auto input1_buffer =
          sycl_buffer_reinterpret<::sycl::half>(handle, input1_ts_data);
      auto output_buffer =
          sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
      ::sycl::buffer<::sycl::half> sub_buffer0(output_buffer, 0, input0_size);
      ::sycl::buffer<::sycl::half> sub_buffer1(output_buffer, input0_size,
                                               input0_size);
      sycl_queue
          ->submit([&](::sycl::handler& cgh) {
            auto input0_data =
                input0_buffer.template get_access<::sycl::access::mode::read>(
                    cgh);
            auto sub_data0 =
                sub_buffer0.template get_access<::sycl::access::mode::write>(
                    cgh);
            cgh.copy(input0_data, sub_data0);
          })
          .wait();
      sycl_queue
          ->submit([&](::sycl::handler& cgh) {
            auto input1_data =
                input1_buffer.template get_access<::sycl::access::mode::read>(
                    cgh);
            auto sub_data1 =
                sub_buffer1.template get_access<::sycl::access::mode::write>(
                    cgh);
            cgh.copy(input1_data, sub_data1);
          })
          .wait();
    } else if (input0_type == xhcl::type::INT32) {
      auto input0_buffer = sycl_buffer_reinterpret<int>(handle, input0_ts_data);
      auto input1_buffer = sycl_buffer_reinterpret<int>(handle, input1_ts_data);
      auto output_buffer = sycl_buffer_reinterpret<int>(handle, output_ts_data);
      ::sycl::buffer<int> sub_buffer0(output_buffer, 0, input0_size);
      ::sycl::buffer<int> sub_buffer1(output_buffer, input0_size, input0_size);
      sycl_queue
          ->submit([&](::sycl::handler& cgh) {
            auto input0_data =
                input0_buffer.template get_access<::sycl::access::mode::read>(
                    cgh);
            auto sub_data0 =
                sub_buffer0.template get_access<::sycl::access::mode::write>(
                    cgh);
            cgh.copy(input0_data, sub_data0);
          })
          .wait();
      sycl_queue
          ->submit([&](::sycl::handler& cgh) {
            auto input1_data =
                input1_buffer.template get_access<::sycl::access::mode::read>(
                    cgh);
            auto sub_data1 =
                sub_buffer1.template get_access<::sycl::access::mode::write>(
                    cgh);
            cgh.copy(input1_data, sub_data1);
          })
          .wait();
    } else if (input0_type == xhcl::type::BOOL) {
      auto input0_buffer =
          sycl_buffer_reinterpret<bool>(handle, input0_ts_data);
      auto input1_buffer =
          sycl_buffer_reinterpret<bool>(handle, input1_ts_data);
      auto output_buffer =
          sycl_buffer_reinterpret<bool>(handle, output_ts_data);
      ::sycl::buffer<bool> sub_buffer0(output_buffer, 0, input0_size);
      ::sycl::buffer<bool> sub_buffer1(output_buffer, input0_size, input0_size);
      sycl_queue
          ->submit([&](::sycl::handler& cgh) {
            auto input0_data =
                input0_buffer.template get_access<::sycl::access::mode::read>(
                    cgh);
            auto sub_data0 =
                sub_buffer0.template get_access<::sycl::access::mode::write>(
                    cgh);
            cgh.copy(input0_data, sub_data0);
          })
          .wait();
      sycl_queue
          ->submit([&](::sycl::handler& cgh) {
            auto input1_data =
                input1_buffer.template get_access<::sycl::access::mode::read>(
                    cgh);
            auto sub_data1 =
                sub_buffer1.template get_access<::sycl::access::mode::write>(
                    cgh);
            cgh.copy(input1_data, sub_data1);
          })
          .wait();
    } else {
      throw type_error("xhcl", "stack", ": unsupported type!");
    }
  } else {
    int cal_base0 = 1;
    switch (dim) {
      case 1:
        cal_base0 = input0_dims[1] * input0_dims[2];
        break;
      case 2:
        cal_base0 = input0_dims[2];
        break;
      case 3:
        cal_base0 = 1;
        break;
    }
    int cal_base1 = tensor_num * cal_base0;
    int size = output_tensor.t_desc->size;
    int group_size = MAX_GROUP_SIZE;
    int align_thread_size = ALIGNUP(size, group_size);
    int max_thread_size = MAX_GROUP_NUM * group_size;
    int thread_size = align_thread_size > max_thread_size ? max_thread_size
                                                          : align_thread_size;
    int per_group_loop =
        align_thread_size > max_thread_size
            ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
            : 1;
    if (input0_type == xhcl::type::FP32) {
      auto input0_buffer =
          sycl_buffer_reinterpret<float>(handle, input0_ts_data);
      auto input1_buffer =
          sycl_buffer_reinterpret<float>(handle, input1_ts_data);
      auto output_buffer =
          sycl_buffer_reinterpret<float>(handle, output_ts_data);
      sycl_queue->submit([&](::sycl::handler& cgh) {
        auto input0_data =
            input0_buffer.template get_access<::sycl::access::mode::read>(cgh);
        auto input1_data =
            input1_buffer.template get_access<::sycl::access::mode::read>(cgh);
        auto output_data =
            output_buffer.template get_access<::sycl::access::mode::write>(cgh);
        cgh.parallel_for<class stack_kernel_f32>(
            ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                                ::sycl::range<1>(group_size)),
            [=](::sycl::nd_item<1> item) {
              int local_id = item.get_local_id(0); /* local_thread */
              int group_id = item.get_group(0);    /* group_id */
              int size_ = size;
              int tensor_num_ = tensor_num;
              int cal_base0_ = cal_base0;
              int cal_base1_ = cal_base1;
              for (int i = 0; i < per_group_loop; i++) {
                int idx_out =
                    i * max_thread_size + group_id * group_size + local_id;
                if (idx_out < size_) {
                  int idx_in =
                      static_cast<int>(idx_out / cal_base1_) * cal_base0_ +
                      idx_out % cal_base0_;
                  output_data[idx_out] =
                      (idx_out / cal_base0_) % tensor_num_ == 0
                          ? input0_data[idx_in]
                          : input1_data[idx_in];
                }
              }
            });
      });
    } else if (input0_type == xhcl::type::FP16) {
      auto input0_buffer =
          sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
      auto input1_buffer =
          sycl_buffer_reinterpret<::sycl::half>(handle, input1_ts_data);
      auto output_buffer =
          sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
      sycl_queue->submit([&](::sycl::handler& cgh) {
        auto input0_data =
            input0_buffer.template get_access<::sycl::access::mode::read>(cgh);
        auto input1_data =
            input1_buffer.template get_access<::sycl::access::mode::read>(cgh);
        auto output_data =
            output_buffer.template get_access<::sycl::access::mode::write>(cgh);
        cgh.parallel_for<class stack_kernel_f16>(
            ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                                ::sycl::range<1>(group_size)),
            [=](::sycl::nd_item<1> item) {
              int local_id = item.get_local_id(0); /* local_thread */
              int group_id = item.get_group(0);    /* group_id */
              int size_ = size;
              int tensor_num_ = tensor_num;
              int cal_base0_ = cal_base0;
              int cal_base1_ = cal_base1;
              for (int i = 0; i < per_group_loop; i++) {
                int idx_out =
                    i * max_thread_size + group_id * group_size + local_id;
                if (idx_out < size_) {
                  int idx_in =
                      static_cast<int>(idx_out / cal_base1_) * cal_base0_ +
                      idx_out % cal_base0_;
                  output_data[idx_out] =
                      (idx_out / cal_base0_) % tensor_num_ == 0
                          ? input0_data[idx_in]
                          : input1_data[idx_in];
                }
              }
            });
      });
    } else if (input0_type == xhcl::type::INT32) {
      auto input0_buffer = sycl_buffer_reinterpret<int>(handle, input0_ts_data);
      auto input1_buffer = sycl_buffer_reinterpret<int>(handle, input1_ts_data);
      auto output_buffer = sycl_buffer_reinterpret<int>(handle, output_ts_data);
      sycl_queue->submit([&](::sycl::handler& cgh) {
        auto input0_data =
            input0_buffer.template get_access<::sycl::access::mode::read>(cgh);
        auto input1_data =
            input1_buffer.template get_access<::sycl::access::mode::read>(cgh);
        auto output_data =
            output_buffer.template get_access<::sycl::access::mode::write>(cgh);
        cgh.parallel_for<class stack_kernel_int32>(
            ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                                ::sycl::range<1>(group_size)),
            [=](::sycl::nd_item<1> item) {
              int local_id = item.get_local_id(0); /* local_thread */
              int group_id = item.get_group(0);    /* group_id */
              int size_ = size;
              int tensor_num_ = tensor_num;
              int cal_base0_ = cal_base0;
              int cal_base1_ = cal_base1;
              for (int i = 0; i < per_group_loop; i++) {
                int idx_out =
                    i * max_thread_size + group_id * group_size + local_id;
                if (idx_out < size_) {
                  int idx_in =
                      static_cast<int>(idx_out / cal_base1_) * cal_base0_ +
                      idx_out % cal_base0_;
                  output_data[idx_out] =
                      (idx_out / cal_base0_) % tensor_num_ == 0
                          ? input0_data[idx_in]
                          : input1_data[idx_in];
                }
              }
            });
      });
    } else if (input0_type == xhcl::type::BOOL) {
      auto input0_buffer =
          sycl_buffer_reinterpret<bool>(handle, input0_ts_data);
      auto input1_buffer =
          sycl_buffer_reinterpret<bool>(handle, input1_ts_data);
      auto output_buffer =
          sycl_buffer_reinterpret<bool>(handle, output_ts_data);
      sycl_queue->submit([&](::sycl::handler& cgh) {
        auto input0_data =
            input0_buffer.template get_access<::sycl::access::mode::read>(cgh);
        auto input1_data =
            input1_buffer.template get_access<::sycl::access::mode::read>(cgh);
        auto output_data =
            output_buffer.template get_access<::sycl::access::mode::write>(cgh);
        cgh.parallel_for<class stack_kernel_bool>(
            ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                                ::sycl::range<1>(group_size)),
            [=](::sycl::nd_item<1> item) {
              int local_id = item.get_local_id(0); /* local_thread */
              int group_id = item.get_group(0);    /* group_id */
              int size_ = size;
              int tensor_num_ = tensor_num;
              int cal_base0_ = cal_base0;
              int cal_base1_ = cal_base1;
              for (int i = 0; i < per_group_loop; i++) {
                int idx_out =
                    i * max_thread_size + group_id * group_size + local_id;
                if (idx_out < size_) {
                  int idx_in =
                      static_cast<int>(idx_out / cal_base1_) * cal_base0_ +
                      idx_out % cal_base0_;
                  output_data[idx_out] =
                      (idx_out / cal_base0_) % tensor_num_ == 0
                          ? input0_data[idx_in]
                          : input1_data[idx_in];
                }
              }
            });
      });
    } else {
      throw type_error("xhcl", "stack", ": unsupported type!");
    }
  }
  return output_tensor;
}

void concat(xhcl::handle& handle, std::vector<xhcl::tensor*> src_tensor_ptr,
            xhcl::tensor& dst_tensor, xhcl::dim d) {
  xhcl::type data_type = src_tensor_ptr[0]->t_desc->type;
  xhcl::format_tag data_format = src_tensor_ptr[0]->t_desc->ftag;
  size_t tensor_num = src_tensor_ptr.size();
  auto tensor_dims = src_tensor_ptr[0]->t_desc->dims.size();

  if (d < 0 || d >= tensor_dims) {
    throw invalid_argument("xhcl", "concat", ": dim error!");
  }

  size_t branch_choose;
  if (d == 0) {
    branch_choose = 0;
  } else if (d == 1 || d == 2 ||
             (d == 3 && data_format == xhcl::format_tag::NHWC)) {
    branch_choose = 1;
  } else if (d == 3 && data_format == xhcl::format_tag::NCHW) {
    branch_choose = 2;
  }

  xhcl::dims dst_shape_sd = src_tensor_ptr[0]->t_desc->dims;
  dst_shape_sd[d] = 0;
  for (int i = 0; i < tensor_num; i++) {
    for (int j = 0; j < src_tensor_ptr[i]->t_desc->dims.size(); j++) {
      if (j != d &&
          dst_tensor.t_desc->dims[j] != src_tensor_ptr[i]->t_desc->dims[j]) {
        throw size_error("xhcl", "concat", ": input or output size error!");
      }
    }
    dst_shape_sd[d] += src_tensor_ptr[i]->t_desc->dims[d];
    if (dst_tensor.t_desc->type != src_tensor_ptr[i]->t_desc->type) {
      throw type_error("xhcl", "concat", ": input or output type error!");
    }
    if (dst_tensor.t_desc->ftag != src_tensor_ptr[i]->t_desc->ftag) {
      throw type_error("xhcl", "concat", ": input or output format error!");
    }
  }
  if (dst_shape_sd[d] != dst_tensor.t_desc->dims[d]) {
    throw size_error("xhcl", "concat", ": output size error!");
  }

  auto sycl_queue =
      static_cast<::sycl::queue*>((handle.getStream().getSyclQueue())[0]);

  if (branch_choose == 0) {
    if (data_type == xhcl::type::FP32) {
      size_t src_size = 0;
      auto dst_ts_data = static_cast<tensor_data*>(dst_tensor.ts_data);
      auto dst_buffer = sycl_buffer_reinterpret<float>(handle, dst_ts_data);
      for (int i = 0; i < tensor_num; i++) {
        size_t size_cur = src_tensor_ptr[i]->t_desc->size;
        auto src_ts_data =
            static_cast<tensor_data*>(src_tensor_ptr[i]->ts_data);
        auto src_buffer = sycl_buffer_reinterpret<float>(handle, src_ts_data);
        ::sycl::buffer<float> src_sub_buffer(src_buffer, 0, size_cur);
        ::sycl::buffer<float> dst_sub_buffer(dst_buffer, src_size, size_cur);
        sycl_queue
            ->submit([&](::sycl::handler& cgh) {
              auto src_data =
                  src_sub_buffer
                      .template get_access<::sycl::access::mode::read>(cgh);
              auto sub_data =
                  dst_sub_buffer
                      .template get_access<::sycl::access::mode::write>(cgh);
              cgh.copy(src_data, sub_data);
            })
            .wait();
        src_size += size_cur;
      }
    } else if (data_type == xhcl::type::FP16) {
      size_t src_size = 0;
      auto dst_ts_data = static_cast<tensor_data*>(dst_tensor.ts_data);
      auto dst_buffer =
          sycl_buffer_reinterpret<::sycl::half>(handle, dst_ts_data);
      for (int i = 0; i < tensor_num; i++) {
        size_t size_cur = src_tensor_ptr[i]->t_desc->size;
        auto src_ts_data =
            static_cast<tensor_data*>(src_tensor_ptr[i]->ts_data);
        auto src_buffer =
            sycl_buffer_reinterpret<::sycl::half>(handle, src_ts_data);
        ::sycl::buffer<::sycl::half> src_sub_buffer(src_buffer, 0, size_cur);
        ::sycl::buffer<::sycl::half> dst_sub_buffer(dst_buffer, src_size,
                                                    size_cur);
        sycl_queue
            ->submit([&](::sycl::handler& cgh) {
              auto src_data =
                  src_sub_buffer
                      .template get_access<::sycl::access::mode::read>(cgh);
              auto sub_data =
                  dst_sub_buffer
                      .template get_access<::sycl::access::mode::write>(cgh);
              cgh.copy(src_data, sub_data);
            })
            .wait();
        src_size += size_cur;
      }
    } else if (data_type == xhcl::type::INT32) {
      size_t src_size = 0;
      auto dst_ts_data = static_cast<tensor_data*>(dst_tensor.ts_data);
      auto dst_buffer = sycl_buffer_reinterpret<int>(handle, dst_ts_data);
      for (int i = 0; i < tensor_num; i++) {
        size_t size_cur = src_tensor_ptr[i]->t_desc->size;
        auto src_ts_data =
            static_cast<tensor_data*>(src_tensor_ptr[i]->ts_data);
        auto src_buffer = sycl_buffer_reinterpret<int>(handle, src_ts_data);
        ::sycl::buffer<int> src_sub_buffer(src_buffer, 0, size_cur);
        ::sycl::buffer<int> dst_sub_buffer(dst_buffer, src_size, size_cur);
        sycl_queue
            ->submit([&](::sycl::handler& cgh) {
              auto src_data =
                  src_sub_buffer
                      .template get_access<::sycl::access::mode::read>(cgh);
              auto sub_data =
                  dst_sub_buffer
                      .template get_access<::sycl::access::mode::write>(cgh);
              cgh.copy(src_data, sub_data);
            })
            .wait();
        src_size += size_cur;
      }
    } else if (data_type == xhcl::type::BOOL) {
      size_t src_size = 0;
      auto dst_ts_data = static_cast<tensor_data*>(dst_tensor.ts_data);
      auto dst_buffer = sycl_buffer_reinterpret<bool>(handle, dst_ts_data);
      for (int i = 0; i < tensor_num; i++) {
        size_t size_cur = src_tensor_ptr[i]->t_desc->size;
        auto src_ts_data =
            static_cast<tensor_data*>(src_tensor_ptr[i]->ts_data);
        auto src_buffer = sycl_buffer_reinterpret<bool>(handle, src_ts_data);
        ::sycl::buffer<bool> src_sub_buffer(src_buffer, 0, size_cur);
        ::sycl::buffer<bool> dst_sub_buffer(dst_buffer, src_size, size_cur);
        sycl_queue
            ->submit([&](::sycl::handler& cgh) {
              auto src_data =
                  src_sub_buffer
                      .template get_access<::sycl::access::mode::read>(cgh);
              auto sub_data =
                  dst_sub_buffer
                      .template get_access<::sycl::access::mode::write>(cgh);
              cgh.copy(src_data, sub_data);
            })
            .wait();
        src_size += size_cur;
      }
    } else {
      throw unimplemented("xhcl", "concat", ": not support data_type!");
    }
  } else if (branch_choose == 1) {
    if (data_type == xhcl::type::FP32) {
      size_t dst_ptr = 0;
      xhcl::dims src_shape = src_tensor_ptr[0]->t_desc->dims;
      size_t n_loop = src_shape[0];
      if (data_format == xhcl::format_tag::NCHW && d == 2) {
        n_loop *= src_shape[1];
      } else if (data_format == xhcl::format_tag::NHWC && d == 3) {
        n_loop *= (src_shape[2] * src_shape[3]);
      } else if (data_format == xhcl::format_tag::NHWC && d == 2) {
        n_loop *= src_shape[2];
      }
      auto dst_ts_data = static_cast<tensor_data*>(dst_tensor.ts_data);
      auto dst_buffer = sycl_buffer_reinterpret<float>(handle, dst_ts_data);
      for (int loop0 = 0; loop0 < n_loop; loop0++) {
        for (int loop1 = 0; loop1 < tensor_num; loop1++) {
          size_t buffer_size_cur = src_tensor_ptr[loop1]->t_desc->size;
          size_t part_size_cur = buffer_size_cur / n_loop;
          size_t src_ptr = part_size_cur * loop0;
          auto src_ts_data =
              static_cast<tensor_data*>(src_tensor_ptr[loop1]->ts_data);
          auto src_buffer = sycl_buffer_reinterpret<float>(handle, src_ts_data);
          ::sycl::buffer<float> sub_buffer0(src_buffer, src_ptr, part_size_cur);
          ::sycl::buffer<float> sub_buffer1(dst_buffer, dst_ptr, part_size_cur);
          sycl_queue
              ->submit([&](::sycl::handler& cgh) {
                auto sub_data0 =
                    sub_buffer0.template get_access<::sycl::access::mode::read>(
                        cgh);
                auto sub_data1 =
                    sub_buffer1
                        .template get_access<::sycl::access::mode::write>(cgh);
                cgh.copy(sub_data0, sub_data1);
              })
              .wait();
          dst_ptr += part_size_cur;
        }
      }
    } else if (data_type == xhcl::type::FP16) {
      size_t dst_ptr = 0;
      xhcl::dims src_shape = src_tensor_ptr[0]->t_desc->dims;
      size_t n_loop = src_shape[0];
      if (data_format == xhcl::format_tag::NCHW && d == 2) {
        n_loop *= src_shape[1];
      } else if (data_format == xhcl::format_tag::NHWC && d == 3) {
        n_loop *= (src_shape[2] * src_shape[3]);
      } else if (data_format == xhcl::format_tag::NHWC && d == 2) {
        n_loop *= src_shape[2];
      }
      auto dst_ts_data = static_cast<tensor_data*>(dst_tensor.ts_data);
      auto dst_buffer =
          sycl_buffer_reinterpret<::sycl::half>(handle, dst_ts_data);
      for (int loop0 = 0; loop0 < n_loop; loop0++) {
        for (int loop1 = 0; loop1 < tensor_num; loop1++) {
          size_t buffer_size_cur = src_tensor_ptr[loop1]->t_desc->size;
          size_t part_size_cur = buffer_size_cur / n_loop;
          size_t src_ptr = part_size_cur * loop0;
          auto src_ts_data =
              static_cast<tensor_data*>(src_tensor_ptr[loop1]->ts_data);
          auto src_buffer =
              sycl_buffer_reinterpret<::sycl::half>(handle, src_ts_data);
          ::sycl::buffer<::sycl::half> sub_buffer0(src_buffer, src_ptr,
                                                   part_size_cur);
          ::sycl::buffer<::sycl::half> sub_buffer1(dst_buffer, dst_ptr,
                                                   part_size_cur);
          sycl_queue
              ->submit([&](::sycl::handler& cgh) {
                auto sub_data0 =
                    sub_buffer0.template get_access<::sycl::access::mode::read>(
                        cgh);
                auto sub_data1 =
                    sub_buffer1
                        .template get_access<::sycl::access::mode::write>(cgh);
                cgh.copy(sub_data0, sub_data1);
              })
              .wait();
          dst_ptr += part_size_cur;
        }
      }
    } else if (data_type == xhcl::type::INT32) {
      size_t dst_ptr = 0;
      xhcl::dims src_shape = src_tensor_ptr[0]->t_desc->dims;
      size_t n_loop = src_shape[0];
      if (data_format == xhcl::format_tag::NCHW && d == 2) {
        n_loop *= src_shape[1];
      } else if (data_format == xhcl::format_tag::NHWC && d == 3) {
        n_loop *= (src_shape[2] * src_shape[3]);
      } else if (data_format == xhcl::format_tag::NHWC && d == 2) {
        n_loop *= src_shape[2];
      }
      auto dst_ts_data = static_cast<tensor_data*>(dst_tensor.ts_data);
      auto dst_buffer = sycl_buffer_reinterpret<int>(handle, dst_ts_data);
      for (int loop0 = 0; loop0 < n_loop; loop0++) {
        for (int loop1 = 0; loop1 < tensor_num; loop1++) {
          size_t buffer_size_cur = src_tensor_ptr[loop1]->t_desc->size;
          size_t part_size_cur = buffer_size_cur / n_loop;
          size_t src_ptr = part_size_cur * loop0;
          auto src_ts_data =
              static_cast<tensor_data*>(src_tensor_ptr[loop1]->ts_data);
          auto src_buffer = sycl_buffer_reinterpret<int>(handle, src_ts_data);
          ::sycl::buffer<int> sub_buffer0(src_buffer, src_ptr, part_size_cur);
          ::sycl::buffer<int> sub_buffer1(dst_buffer, dst_ptr, part_size_cur);
          sycl_queue
              ->submit([&](::sycl::handler& cgh) {
                auto sub_data0 =
                    sub_buffer0.template get_access<::sycl::access::mode::read>(
                        cgh);
                auto sub_data1 =
                    sub_buffer1
                        .template get_access<::sycl::access::mode::write>(cgh);
                cgh.copy(sub_data0, sub_data1);
              })
              .wait();
          dst_ptr += part_size_cur;
        }
      }
    } else if (data_type == xhcl::type::BOOL) {
      size_t dst_ptr = 0;
      xhcl::dims src_shape = src_tensor_ptr[0]->t_desc->dims;
      size_t n_loop = src_shape[0];
      if (data_format == xhcl::format_tag::NCHW && d == 2) {
        n_loop *= src_shape[1];
      } else if (data_format == xhcl::format_tag::NHWC && d == 3) {
        n_loop *= (src_shape[2] * src_shape[3]);
      } else if (data_format == xhcl::format_tag::NHWC && d == 2) {
        n_loop *= src_shape[2];
      }
      auto dst_ts_data = static_cast<tensor_data*>(dst_tensor.ts_data);
      auto dst_buffer = sycl_buffer_reinterpret<bool>(handle, dst_ts_data);
      for (int loop0 = 0; loop0 < n_loop; loop0++) {
        for (int loop1 = 0; loop1 < tensor_num; loop1++) {
          size_t buffer_size_cur = src_tensor_ptr[loop1]->t_desc->size;
          size_t part_size_cur = buffer_size_cur / n_loop;
          size_t src_ptr = part_size_cur * loop0;
          auto src_ts_data =
              static_cast<tensor_data*>(src_tensor_ptr[loop1]->ts_data);
          auto src_buffer = sycl_buffer_reinterpret<bool>(handle, src_ts_data);
          ::sycl::buffer<bool> sub_buffer0(src_buffer, src_ptr, part_size_cur);
          ::sycl::buffer<bool> sub_buffer1(dst_buffer, dst_ptr, part_size_cur);
          sycl_queue
              ->submit([&](::sycl::handler& cgh) {
                auto sub_data0 =
                    sub_buffer0.template get_access<::sycl::access::mode::read>(
                        cgh);
                auto sub_data1 =
                    sub_buffer1
                        .template get_access<::sycl::access::mode::write>(cgh);
                cgh.copy(sub_data0, sub_data1);
              })
              .wait();
          dst_ptr += part_size_cur;
        }
      }
    } else {
      throw unimplemented("xhcl", "concat", ": not support data_type!");
    }
  } else if (branch_choose == 2) {
    if (data_type == xhcl::type::FP32) {
      size_t dst_ptr = 0;
      xhcl::dims src_shape = src_tensor_ptr[0]->t_desc->dims;
      size_t n_loop = src_shape[0] * src_shape[1];
      auto dst_ts_data = static_cast<tensor_data*>(dst_tensor.ts_data);
      auto dst_buffer = sycl_buffer_reinterpret<float>(handle, dst_ts_data);
      for (int loop0 = 0; loop0 < n_loop; loop0++) {
        for (int loop1 = 0; loop1 < src_shape[2]; loop1++) {
          for (int loop2 = 0; loop2 < tensor_num; loop2++) {
            xhcl::dims src_shape_cur = src_tensor_ptr[loop2]->t_desc->dims;
            size_t part_size_cur = src_shape_cur[3];
            size_t src_ptr = loop0 * src_shape_cur[2] * src_shape_cur[3] +
                             part_size_cur * loop1;
            auto src_ts_data =
                static_cast<tensor_data*>(src_tensor_ptr[loop2]->ts_data);
            auto src_buffer =
                sycl_buffer_reinterpret<float>(handle, src_ts_data);
            ::sycl::buffer<float> sub_buffer0(src_buffer, src_ptr,
                                              part_size_cur);
            ::sycl::buffer<float> sub_buffer1(dst_buffer, dst_ptr,
                                              part_size_cur);
            sycl_queue
                ->submit([&](::sycl::handler& cgh) {
                  auto sub_data0 =
                      sub_buffer0
                          .template get_access<::sycl::access::mode::read>(cgh);
                  auto sub_data1 =
                      sub_buffer1
                          .template get_access<::sycl::access::mode::write>(
                              cgh);
                  cgh.copy(sub_data0, sub_data1);
                })
                .wait();
            dst_ptr += part_size_cur;
          }
        }
      }
    } else if (data_type == xhcl::type::FP16) {
      size_t dst_ptr = 0;
      xhcl::dims src_shape = src_tensor_ptr[0]->t_desc->dims;
      size_t n_loop = src_shape[0] * src_shape[1];
      auto dst_ts_data = static_cast<tensor_data*>(dst_tensor.ts_data);
      auto dst_buffer =
          sycl_buffer_reinterpret<::sycl::half>(handle, dst_ts_data);
      for (int loop0 = 0; loop0 < n_loop; loop0++) {
        for (int loop1 = 0; loop1 < src_shape[2]; loop1++) {
          for (int loop2 = 0; loop2 < tensor_num; loop2++) {
            xhcl::dims src_shape_cur = src_tensor_ptr[loop2]->t_desc->dims;
            size_t part_size_cur = src_shape_cur[3];
            size_t src_ptr = loop0 * src_shape_cur[2] * src_shape_cur[3] +
                             part_size_cur * loop1;
            auto src_ts_data =
                static_cast<tensor_data*>(src_tensor_ptr[loop2]->ts_data);
            auto src_buffer =
                sycl_buffer_reinterpret<::sycl::half>(handle, src_ts_data);
            ::sycl::buffer<::sycl::half> sub_buffer0(src_buffer, src_ptr,
                                                     part_size_cur);
            ::sycl::buffer<::sycl::half> sub_buffer1(dst_buffer, dst_ptr,
                                                     part_size_cur);
            sycl_queue
                ->submit([&](::sycl::handler& cgh) {
                  auto sub_data0 =
                      sub_buffer0
                          .template get_access<::sycl::access::mode::read>(cgh);
                  auto sub_data1 =
                      sub_buffer1
                          .template get_access<::sycl::access::mode::write>(
                              cgh);
                  cgh.copy(sub_data0, sub_data1);
                })
                .wait();
            dst_ptr += part_size_cur;
          }
        }
      }
    } else if (data_type == xhcl::type::INT32) {
      size_t dst_ptr = 0;
      xhcl::dims src_shape = src_tensor_ptr[0]->t_desc->dims;
      size_t n_loop = src_shape[0] * src_shape[1];
      auto dst_ts_data = static_cast<tensor_data*>(dst_tensor.ts_data);
      auto dst_buffer = sycl_buffer_reinterpret<int>(handle, dst_ts_data);
      for (int loop0 = 0; loop0 < n_loop; loop0++) {
        for (int loop1 = 0; loop1 < src_shape[2]; loop1++) {
          for (int loop2 = 0; loop2 < tensor_num; loop2++) {
            xhcl::dims src_shape_cur = src_tensor_ptr[loop2]->t_desc->dims;
            size_t part_size_cur = src_shape_cur[3];
            size_t src_ptr = loop0 * src_shape_cur[2] * src_shape_cur[3] +
                             part_size_cur * loop1;
            auto src_ts_data =
                static_cast<tensor_data*>(src_tensor_ptr[loop2]->ts_data);
            auto src_buffer = sycl_buffer_reinterpret<int>(handle, src_ts_data);
            ::sycl::buffer<int> sub_buffer0(src_buffer, src_ptr, part_size_cur);
            ::sycl::buffer<int> sub_buffer1(dst_buffer, dst_ptr, part_size_cur);
            sycl_queue
                ->submit([&](::sycl::handler& cgh) {
                  auto sub_data0 =
                      sub_buffer0
                          .template get_access<::sycl::access::mode::read>(cgh);
                  auto sub_data1 =
                      sub_buffer1
                          .template get_access<::sycl::access::mode::write>(
                              cgh);
                  cgh.copy(sub_data0, sub_data1);
                })
                .wait();
            dst_ptr += part_size_cur;
          }
        }
      }
    } else if (data_type == xhcl::type::BOOL) {
      size_t dst_ptr = 0;
      xhcl::dims src_shape = src_tensor_ptr[0]->t_desc->dims;
      size_t n_loop = src_shape[0] * src_shape[1];
      auto dst_ts_data = static_cast<tensor_data*>(dst_tensor.ts_data);
      auto dst_buffer = sycl_buffer_reinterpret<bool>(handle, dst_ts_data);
      for (int loop0 = 0; loop0 < n_loop; loop0++) {
        for (int loop1 = 0; loop1 < src_shape[2]; loop1++) {
          for (int loop2 = 0; loop2 < tensor_num; loop2++) {
            xhcl::dims src_shape_cur = src_tensor_ptr[loop2]->t_desc->dims;
            size_t part_size_cur = src_shape_cur[3];
            size_t src_ptr = loop0 * src_shape_cur[2] * src_shape_cur[3] +
                             part_size_cur * loop1;
            auto src_ts_data =
                static_cast<tensor_data*>(src_tensor_ptr[loop2]->ts_data);
            auto src_buffer =
                sycl_buffer_reinterpret<bool>(handle, src_ts_data);
            ::sycl::buffer<bool> sub_buffer0(src_buffer, src_ptr,
                                             part_size_cur);
            ::sycl::buffer<bool> sub_buffer1(dst_buffer, dst_ptr,
                                             part_size_cur);
            sycl_queue
                ->submit([&](::sycl::handler& cgh) {
                  auto sub_data0 =
                      sub_buffer0
                          .template get_access<::sycl::access::mode::read>(cgh);
                  auto sub_data1 =
                      sub_buffer1
                          .template get_access<::sycl::access::mode::write>(
                              cgh);
                  cgh.copy(sub_data0, sub_data1);
                })
                .wait();
            dst_ptr += part_size_cur;
          }
        }
      }
    } else {
      throw unimplemented("xhcl", "concat", ": not support data_type!");
    }
  }
}

void copy(xhcl::handle& handle, xhcl::tensor& input_tensor,
          xhcl::tensor& output_tensor) {
  DEBUG("sycl copy impl use tensor!\n");
  size_t input_size = input_tensor.t_desc->size;
  size_t output_size = output_tensor.t_desc->size;
  auto input_type = input_tensor.t_desc->type;
  auto output_type = output_tensor.t_desc->type;
  if (input_size != output_size || input_size == 0 || output_size == 0) {
    throw size_error("xhcl", "copy", "input or output size error!");
  }

  auto input_ts_data = static_cast<tensor_data*>(input_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data*>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue*>((handle.getStream().getSyclQueue())[0]);
  if (input_type == output_type) {
    if (input_type == xhcl::type::FP32) {
      auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_ts_data);
      auto output_buffer =
          sycl_buffer_reinterpret<float>(handle, output_ts_data);
      sycl_queue
          ->submit([&](::sycl::handler& cgh) {
            auto input_data =
                input_buffer.template get_access<::sycl::access::mode::read>(
                    cgh);
            auto output_data =
                output_buffer.template get_access<::sycl::access::mode::write>(
                    cgh);
            cgh.copy(input_data, output_data);
          })
          .wait();
    } else if (input_type == xhcl::type::FP16) {
      auto input_buffer =
          sycl_buffer_reinterpret<::sycl::half>(handle, input_ts_data);
      auto output_buffer =
          sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
      sycl_queue
          ->submit([&](::sycl::handler& cgh) {
            auto input_data =
                input_buffer.template get_access<::sycl::access::mode::read>(
                    cgh);
            auto output_data =
                output_buffer.template get_access<::sycl::access::mode::write>(
                    cgh);
            cgh.copy(input_data, output_data);
          })
          .wait();
    } else if (input_type == xhcl::type::INT32) {
      auto input_buffer = sycl_buffer_reinterpret<int>(handle, input_ts_data);
      auto output_buffer = sycl_buffer_reinterpret<int>(handle, output_ts_data);
      sycl_queue
          ->submit([&](::sycl::handler& cgh) {
            auto input_data =
                input_buffer.template get_access<::sycl::access::mode::read>(
                    cgh);
            auto output_data =
                output_buffer.template get_access<::sycl::access::mode::write>(
                    cgh);
            cgh.copy(input_data, output_data);
          })
          .wait();
    } else if (input_type == xhcl::type::BOOL) {
      auto input_buffer = sycl_buffer_reinterpret<bool>(handle, input_ts_data);
      auto output_buffer =
          sycl_buffer_reinterpret<bool>(handle, output_ts_data);
      sycl_queue
          ->submit([&](::sycl::handler& cgh) {
            auto input_data =
                input_buffer.template get_access<::sycl::access::mode::read>(
                    cgh);
            auto output_data =
                output_buffer.template get_access<::sycl::access::mode::write>(
                    cgh);
            cgh.copy(input_data, output_data);
          })
          .wait();
    } else {
      throw type_error("xhcl", "copy", "not support data_type!");
    }
  } else {
    throw type_error("xhcl", "copy", "input or output type error!");
  }
}

void fill(xhcl::handle& handle, xhcl::tensor& input_tensor, void* value) {
  DEBUG("sycl fill impl use tensor!\n");
  size_t input_size = input_tensor.t_desc->size;
  auto input_type = input_tensor.t_desc->type;

  auto input_ts_data = static_cast<tensor_data*>(input_tensor.ts_data);

  auto sycl_queue =
      static_cast<::sycl::queue*>((handle.getStream().getSyclQueue())[0]);
  if (input_type == xhcl::type::FP32) {
    float value_t = *static_cast<float*>(value);
    auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_ts_data);
    sycl_queue
        ->submit([&](::sycl::handler& cgh) {
          auto input_data =
              input_buffer.template get_access<::sycl::access::mode::write>(
                  cgh);
          cgh.fill(input_data, value_t);
        })
        .wait();
  } else if (input_type == xhcl::type::FP16) {
    ::sycl::half value_t = *static_cast<::sycl::half*>(value);
    auto input_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input_ts_data);
    sycl_queue
        ->submit([&](::sycl::handler& cgh) {
          auto input_data =
              input_buffer.template get_access<::sycl::access::mode::write>(
                  cgh);
          cgh.fill(input_data, value_t);
        })
        .wait();
  } else if (input_type == xhcl::type::INT32) {
    int value_t = *static_cast<int*>(value);
    auto input_buffer = sycl_buffer_reinterpret<int>(handle, input_ts_data);
    sycl_queue
        ->submit([&](::sycl::handler& cgh) {
          auto input_data =
              input_buffer.template get_access<::sycl::access::mode::write>(
                  cgh);
          cgh.fill(input_data, value_t);
        })
        .wait();
  } else if (input_type == xhcl::type::BOOL) {
    bool value_t = *static_cast<bool*>(value);
    auto input_buffer = sycl_buffer_reinterpret<bool>(handle, input_ts_data);
    sycl_queue
        ->submit([&](::sycl::handler& cgh) {
          auto input_data =
              input_buffer.template get_access<::sycl::access::mode::write>(
                  cgh);
          cgh.fill(input_data, value_t);
        })
        .wait();
  } else {
    throw type_error("xhcl", "fill", "not support data_type!");
  }
}

void zeros(xhcl::handle& handle, xhcl::tensor& input) {
  xhcl::type data_type = input.t_desc->type;
  if (data_type == xhcl::type::FP32) {
    float value = 0.0f;
    void* value_t = static_cast<void*>(&value);
    xhcl::fill(handle, input, value_t);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half value = 0.0f;
    void* value_t = static_cast<void*>(&value);
    xhcl::fill(handle, input, value_t);
  } else if (data_type == xhcl::type::INT32) {
    int value = 0;
    void* value_t = static_cast<void*>(&value);
    xhcl::fill(handle, input, value_t);
  } else if (data_type == xhcl::type::BOOL) {
    bool value = false;
    void* value_t = static_cast<void*>(&value);
    xhcl::fill(handle, input, value_t);
  } else {
    throw unimplemented("xhcl", "zeros", "not support data_type!");
  }
}

void ones(xhcl::handle& handle, xhcl::tensor& input) {
  xhcl::type data_type = input.t_desc->type;
  if (data_type == xhcl::type::FP32) {
    float value = 1.0f;
    void* value_t = static_cast<void*>(&value);
    xhcl::fill(handle, input, value_t);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half value = 1.0f;
    void* value_t = static_cast<void*>(&value);
    xhcl::fill(handle, input, value_t);
  } else if (data_type == xhcl::type::INT32) {
    int value = 1;
    void* value_t = static_cast<void*>(&value);
    xhcl::fill(handle, input, value_t);
  } else if (data_type == xhcl::type::BOOL) {
    bool value = true;
    void* value_t = static_cast<void*>(&value);
    xhcl::fill(handle, input, value_t);
  } else {
    throw unimplemented("xhcl", "zeros", "not support data_type!");
  }
}

xhcl::tensor full(xhcl::handle& handle, xhcl::dims dims, xhcl::type type,
                  xhcl::format_tag format, void* value) {
  auto tensor = xhcl::tensor(handle, dims, type, format);
  xhcl::fill(handle, tensor, value);
  return tensor;
}

void full(xhcl::handle& handle, xhcl::tensor& input, void* value) {
  xhcl::fill(handle, input, value);
}

}  // namespace xhcl

#endif  // _TENSOR_OPS_CPP_
