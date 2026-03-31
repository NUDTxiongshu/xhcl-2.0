
#ifndef __SYCL_MEAN_FP32_IMPL_CPP__
#define __SYCL_MEAN_FP32_IMPL_CPP__

#include "sycl_mean_impl.hpp"

namespace xhcl {
namespace ops {
namespace mean_base {

void mean_alldims_row_fp32(::sycl::queue *sycl_queue,
                           ::sycl::buffer<float> *input,
                           ::sycl::buffer<float> *output, mean_params &params) {
  int64_t row_dims_size = params.row_dims_size;
  int64_t col_dims_size = params.col_dims_size;
  size_t group_size = params.group_size;
  size_t thread_size = params.thread_size;
  size_t col_loop_times = params.loop_times;
  size_t no_align_size = params.no_align_size;

  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input_data =
        input->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_data =
        output->template get_access<::sycl::access::mode::write>(cgh);

    ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size)),
                                            cgh);
    cgh.parallel_for<class mean_alldims_row_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int global_id = item.get_global_id(0);  // global_thread
          int local_id = item.get_local_id(0);    // local_thread
          int group_id = item.get_group(0);       // group_id
          float input_tmp[PINGPONG][VEC_SIZE] = {0.0f};
          float input_calc[VEC_SIZE] = {0.0f};
          float zero[VEC_SIZE] = {0.0f};
          size_t row_off = group_id;

          for (size_t col_loop = 0; col_loop < col_loop_times; col_loop++) {
            size_t col_off = (local_id + col_loop * group_size) * VEC_SIZE;
            size_t col_off_next =
                (local_id + (col_loop + 1) * group_size) * VEC_SIZE;
            size_t offset = row_off * col_dims_size + col_off;
            size_t offset_next = row_off * col_dims_size + col_off_next;
            int cur_flag = col_loop % PINGPONG;
            int next_flag = (col_loop + 1) % PINGPONG;
            size_t cur_offset = cur_flag == 0 ? offset_next : offset;

            if (col_loop == 0) {
              if (col_off < col_dims_size - no_align_size) {
                FETCH_FLOAT4(input_tmp[0][0]) =
                    FETCH_FLOAT4(input_data[offset]);
              } else if (col_off < col_dims_size) {
                int i = 0;
                for (; i < no_align_size; i++) {
                  input_tmp[0][i] = input_data[offset + i];
                }
                for (; i < VEC_SIZE; i++) {
                  input_tmp[0][i] = 0.0f;
                }
              } else {
                FETCH_FLOAT4(input_tmp[0][0]) = FETCH_FLOAT4(zero);
              }
            }
            if (col_loop < col_loop_times - 1) {
              if (col_off_next < col_dims_size - no_align_size) {
                FETCH_FLOAT4(input_tmp[next_flag][0]) =
                    FETCH_FLOAT4(input_data[cur_offset]);
              } else if (col_off_next < col_dims_size) {
                // cout << "test2\n";
                int i = 0;
                for (; i < no_align_size; i++) {
                  input_tmp[next_flag][i] = input_data[cur_offset + i];
                }
                for (; i < VEC_SIZE; i++) {
                  input_tmp[next_flag][i] = 0.0f;
                }
              } else {
                FETCH_FLOAT4(input_tmp[next_flag][0]) = FETCH_FLOAT4(zero);
              }
            }
            FETCH_FLOAT4(input_calc[0]) += FETCH_FLOAT4(input_tmp[cur_flag][0]);
          }
          input_calc[0] += input_calc[1];
          input_calc[2] += input_calc[3];
          input_calc[0] += input_calc[2];
          local_mem[local_id] = input_calc[0];
          item.barrier();

          for (int i = 128; i > 0; i /= 2) {
            if (local_id < i) {
              local_mem[local_id] += local_mem[local_id + i];
            }
            item.barrier();
          } 
         
          if (local_id == 0) {
            output_data[row_off] = local_mem[0] / col_dims_size;
          }
        });
  });
}

void mean_alldims_col_fp32(::sycl::queue *sycl_queue,
                           ::sycl::buffer<float> *input,
                           ::sycl::buffer<float> *output, mean_params &params) {
  int64_t row_dims_size = params.row_dims_size;
  int64_t col_dims_size = params.col_dims_size;
  size_t group_size = params.group_size;
  size_t thread_size = params.thread_size;
  size_t row_loop_times = params.loop_times;
  size_t no_align_size = params.no_align_size;

  sycl_queue->submit([&](::sycl::handler &cgh) {
    ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size)),
                                            cgh);
    auto input_data =
        input->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_data =
        output->template get_access<::sycl::access::mode::write>(cgh);
    cgh.parallel_for<class mean_alldims_col_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int global_id = item.get_global_id(0);  // global_thread
          int local_id = item.get_local_id(0);    // local_thread
          int group_id = item.get_group(0);       // group_id
          float input_tmp = 0.0f;
          size_t col_off = group_id;

          for (size_t row_loop = 0; row_loop < row_loop_times; row_loop++) {
            size_t row_off = local_id + row_loop * group_size;
            //  Load data into local memory with add
            input_tmp += row_off < row_dims_size
                             ? input_data[row_off * col_dims_size + col_off]
                             : 0.0f;
          }

          local_mem[local_id] = input_tmp;
          item.barrier();

          for (int i = 128; i > 0; i /= 2) {
            if (local_id < i) {
              local_mem[local_id] += local_mem[local_id + i];
            }
            item.barrier();
          } 
          if (local_id == 0) {
            output_data[col_off] = local_mem[0] / row_dims_size;
          }
        });
  });
}

#ifdef NVIDIA_PLATFORM
void mean_singledim_row_fp32(::sycl::queue *sycl_queue,
                             ::sycl::buffer<float> *input,
                             ::sycl::buffer<float> *output,
                             mean_params &params) {
  int64_t row_dims_size = params.row_dims_size;
  int64_t col_dims_size = params.col_dims_size;
  size_t group_size = params.group_size;
  size_t thread_size = params.thread_size;
  bool is_odd = params.is_odd;
  size_t for_start = params.start_index;
  size_t per_thread_size = params.per_thread_size;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size)),
                                            cgh);
    auto input_data =
        input->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_data =
        output->template get_access<::sycl::access::mode::write>(cgh);
    cgh.parallel_for<class mean_singledim_row_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int global_id = item.get_global_id(0);
          int local_id = item.get_local_id(0);
          int group_id = item.get_group(0);
          float input_tmp = 0.0f;

          // Load data into local memory
          for (int i = 0; i < per_thread_size; i++) {
            size_t offset = for_start +
                            group_id * group_size * per_thread_size +
                            i * group_size + local_id;
            input_tmp +=
                offset - for_start < col_dims_size ? input_data[offset] : 0.0f;
          }

          local_mem[local_id] = input_tmp;

          item.barrier();

          for (int i = 128; i > 0; i /= 2) {
            if (local_id < i) {
              local_mem[local_id] += local_mem[local_id + i];
            }
            item.barrier();
          } 

          if (local_id == 0) {
            ::sycl::atomic_ref<float, ::sycl::memory_order::relaxed,
                               ::sycl::memory_scope::device,
                               ::sycl::access::address_space::global_space>
                atomicAdd(output_data[0]);
            atomicAdd.fetch_add(local_mem[0] / col_dims_size);
          }
        });
  });
}

void mean_singledim_col_fp32(::sycl::queue *sycl_queue,
                             ::sycl::buffer<float> *input,
                             ::sycl::buffer<float> *output,
                             mean_params &params) {
  int64_t row_dims_size = params.row_dims_size;
  int64_t col_dims_size = params.col_dims_size;
  size_t group_size = params.group_size;
  size_t thread_size = params.thread_size;
  bool is_odd = params.is_odd;
  size_t for_start = params.start_index;
  size_t per_thread_size = params.per_thread_size;

  sycl_queue->submit([&](::sycl::handler &cgh) {
    ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size)),
                                            cgh);
    auto input_data =
        input->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_data =
        output->template get_access<::sycl::access::mode::write>(cgh);
    cgh.parallel_for<class mean_singledim_col_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int global_id = item.get_global_id(0);
          int local_id = item.get_local_id(0);
          int group_id = item.get_group(0);
          float input_tmp = 0.0f;
          // float a = 0.0f;

          // Load data into local memory
          for (int i = 0; i < per_thread_size; i++) {
            size_t offset =
                for_start +
                ((group_id * group_size + local_id) * per_thread_size + i) *
                    col_dims_size;
            input_tmp += (offset - for_start) / col_dims_size < row_dims_size
                             ? input_data[offset]
                             : 0.0f;
          }

          local_mem[local_id] = input_tmp;
          item.barrier();

          for (int i = 128; i > 0; i /= 2) {
            if (local_id < i) {
              local_mem[local_id] += local_mem[local_id + i];
            }
            item.barrier();
          } 

          if (local_id == 0) {
            ::sycl::atomic_ref<float, ::sycl::memory_order::relaxed,
                               ::sycl::memory_scope::device,
                               ::sycl::access::address_space::global_space>
                atomicAdd(output_data[0]);
            atomicAdd.fetch_add(local_mem[0] / row_dims_size);
          }
        });
  });
}
#else
void mean_singledim_row_fp32(::sycl::queue *sycl_queue,
                             ::sycl::buffer<float> *input,
                             ::sycl::buffer<float> *output,
                             mean_params &params) {
  int64_t row_dims_size = params.row_dims_size;
  int64_t col_dims_size = params.col_dims_size;
  size_t group_size = params.group_size;
  size_t thread_size = params.thread_size;
  bool is_odd = params.is_odd;
  size_t for_start = params.start_index;
  size_t per_thread_size = params.per_thread_size;
  float *tmp_data = ::sycl::malloc_device<float>(1, *sycl_queue);
  sycl_queue
      ->submit([&](::sycl::handler &cgh) {
        cgh.parallel_for<class tmp_init_row>(
            ::sycl::range<1>{1},
            [=](::sycl::item<1> item) { tmp_data[item] = 0.0f; });
      })
      .wait();

  sycl_queue
      ->submit([&](::sycl::handler &cgh) {
        ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size)),
                                                cgh);
        auto input_data =
            input->template get_access<::sycl::access::mode::read_write>(cgh);
        cgh.parallel_for<class mean_singledim_row>(
            ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                                ::sycl::range<1>(group_size)),
            [=](::sycl::nd_item<1> item) {
              int global_id = item.get_global_id(0);
              int local_id = item.get_local_id(0);
              int group_id = item.get_group(0);
              float input_tmp = 0.0f;

      // Load data into local memory
// #pragma unroll
              for (int i = 0; i < per_thread_size; i++) {
                size_t offset = for_start +
                                group_id * group_size * per_thread_size +
                                i * group_size + local_id;
                input_tmp += offset - for_start < col_dims_size
                                 ? static_cast<float>(input_data[offset])
                                 : 0.0f;
              }

              local_mem[local_id] = input_tmp;

              item.barrier();

              for (int i = 128; i > 0; i /= 2) {
                if (local_id < i) {
                  local_mem[local_id] += local_mem[local_id + i];
                }
                item.barrier();
              } 

              if (local_id == 0) {
                ::sycl::atomic_ref<float, ::sycl::memory_order::relaxed,
                                   ::sycl::memory_scope::device,
                                   ::sycl::access::address_space::global_space>
                    atomicAdd(tmp_data[0]);
                atomicAdd.fetch_add((local_mem[0] / col_dims_size));
              }
            });
      })
      .wait();
  // atomic op not support ::sycl::half
  sycl_queue
      ->submit([&](::sycl::handler &cgh) {
        auto output_data =
            output->template get_access<::sycl::access::mode::write>(cgh);
        cgh.parallel_for<class row_fp32>(
            ::sycl::range<1>{1}, [=](::sycl::item<1> item) {
              output_data[item] = (tmp_data[item]);
            });
      })
      .wait();
  ::sycl::free(tmp_data, *sycl_queue);
}

void mean_singledim_col_fp32(::sycl::queue *sycl_queue,
                             ::sycl::buffer<float> *input,
                             ::sycl::buffer<float> *output,
                             mean_params &params) {
  int64_t row_dims_size = params.row_dims_size;
  int64_t col_dims_size = params.col_dims_size;
  size_t group_size = params.group_size;
  size_t thread_size = params.thread_size;
  bool is_odd = params.is_odd;
  size_t for_start = params.start_index;
  size_t per_thread_size = params.per_thread_size;

  float *tmp_data = ::sycl::malloc_device<float>(1, *sycl_queue);
  sycl_queue
      ->submit([&](::sycl::handler &cgh) {
        cgh.parallel_for<class tmp_init_col>(
            ::sycl::range<1>{1},
            [=](::sycl::item<1> item) { tmp_data[item] = 0.0f; });
      })
      .wait();

  sycl_queue
      ->submit([&](::sycl::handler &cgh) {
        ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size)),
                                                cgh);
        auto input_data =
            input->template get_access<::sycl::access::mode::read_write>(cgh);
        cgh.parallel_for<class mean_singledim_col>(
            ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                                ::sycl::range<1>(group_size)),
            [=](::sycl::nd_item<1> item) {
              int global_id = item.get_global_id(0);
              int local_id = item.get_local_id(0);
              int group_id = item.get_group(0);
              float input_tmp = 0.0f;

      // Load data into local memory
// #pragma unroll
              for (int i = 0; i < per_thread_size; i++) {
                size_t offset =
                    for_start +
                    ((group_id * group_size + local_id) * per_thread_size + i) *
                        col_dims_size;
                input_tmp +=
                    (offset - for_start) / col_dims_size < row_dims_size
                        ? static_cast<float>(input_data[offset])
                        : 0.0f;
              }

              local_mem[local_id] = input_tmp;
              item.barrier();

              for (int i = 128; i > 0; i /= 2) {
                if (local_id < i) {
                  local_mem[local_id] += local_mem[local_id + i];
                }
                item.barrier();
              }               

              if (local_id == 0) {
                ::sycl::atomic_ref<float, ::sycl::memory_order::relaxed,
                                   ::sycl::memory_scope::device,
                                   ::sycl::access::address_space::global_space>
                    atomicAdd(tmp_data[0]);
                atomicAdd.fetch_add((local_mem[0] / row_dims_size));
              }
            });
      })
      .wait();
  sycl_queue
      ->submit([&](::sycl::handler &cgh) {
        auto output_data =
            output->template get_access<::sycl::access::mode::write>(cgh);
        cgh.parallel_for<class col_fp32>(
            ::sycl::range<1>{1}, [=](::sycl::item<1> item) {
              output_data[item] = (tmp_data[item]);
            });
      })
      .wait();

  ::sycl::free(tmp_data, *sycl_queue);
}
#endif

}  // namespace mean_base
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_MEAN_FP32_IMPL_CPP__
