
#ifndef __SYCL_ATEN_LINEAR_FP32_IMPL_CPP__
#define __SYCL_ATEN_LINEAR_FP32_IMPL_CPP__

#include "sycl_linear_impl.hpp"
#define ATEN_LINEAR_GROUP_SIZE 256

namespace xhcl {
namespace ops {
namespace linear_base {

void aten_linear_forward_fp32(xhcl::handle &handle,
                              ::sycl::buffer<float> *input,
                              ::sycl::buffer<float> *output,
                              ::sycl::buffer<float> *weight,
                              ::sycl::buffer<float> *bias, int input_size,
                              int output_size, int batch_size) {
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  bool vec_mode = input_size > 64 && input_size <= 128 ? true : false;
  size_t vec_size = vec_mode ? 4 : 1;
  size_t group_size = ATEN_LINEAR_GROUP_SIZE;
  size_t small_loop_times =
      vec_mode ? (input_size + ATEN_LINEAR_GROUP_SIZE * 4 - 1) /
                     (ATEN_LINEAR_GROUP_SIZE * 4)
               : (input_size + group_size - 1) / group_size;
  size_t medium_loop_times = output_size;
  size_t large_loop_times =
      batch_size <= MAX_GROUP_NUM
          ? 1
          : (batch_size + (MAX_GROUP_NUM - 1)) / MAX_GROUP_NUM;
  size_t a_group_clac_line = 0;
  size_t group_num = 0;

  // merge①(input_size <= 32)
  if (input_size <= 32) {
    a_group_clac_line = 8;
    size_t weight_group_num =
        ((output_size + a_group_clac_line - 1) / a_group_clac_line);
    group_num = weight_group_num * batch_size;
    size_t thread_size = group_num * group_size;
    sycl_queue->submit([&](::sycl::handler &cgh) {
      auto input_data =
          input->template get_access<::sycl::access::mode::read>(cgh);
      auto output_data =
          output->template get_access<::sycl::access::mode::write>(cgh);
      auto weight_data =
          weight->template get_access<::sycl::access::mode::read>(cgh);
      auto bias_data =
          bias->template get_access<::sycl::access::mode::read>(cgh);

      ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size)),
                                              cgh);
      // ::sycl::local_accessor<float>
      // result_temp((::sycl::range<1>(group_size)),
      //                                           cgh);
      cgh.parallel_for<class aten_linear_isless32_fp32>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int global_id = item.get_global_id(0);  // global_thread
            int local_id = item.get_local_id(0);    // local_thread
            int group_id = item.get_group(0);       // group_id
            int local_col_offset = local_id % 32;
            int local_row_offset = local_id / 32;
            float w_d = 0.0f, i_d = 0.0f;
            int group_weight_offset = group_id % weight_group_num;
            int group_batch_offset = group_id / weight_group_num;

            int weight_data_row_offset =
                group_weight_offset * a_group_clac_line + local_row_offset;
            int weight_data_col_offset = local_col_offset;
            int output_row_offset = 0;
            int output_col_offset = 0;
            if (weight_data_row_offset < output_size &&
                weight_data_col_offset < input_size) {
              w_d = weight_data[weight_data_row_offset * input_size +
                                weight_data_col_offset];
              i_d = input_data[group_batch_offset * input_size +
                               weight_data_col_offset];
            } else {
              w_d = 0.0f;
              i_d = 0.0f;
            }

            local_mem[local_col_offset * 8 + local_row_offset] = w_d * i_d;
            item.barrier();
            // thread reduce
            if (local_id < 128) {
              local_mem[local_id] += local_mem[local_id + 128];
            }
            item.barrier();
            if (local_id < 64) {
              local_mem[local_id] += local_mem[local_id + 64];
            }
            item.barrier();
            // min warp 32; no need sync

            if (local_id < 32) {
              local_mem[local_id] += local_mem[local_id + 32];
            }
            item.barrier();
            if (local_id < 16) {
              local_mem[local_id] += local_mem[local_id + 16];
            }
            item.barrier();
            if (local_id < 8) {
              local_mem[local_id] += local_mem[local_id + 8];
            }
            item.barrier();

            if (local_id < 8) {
              output_row_offset = group_batch_offset;
              output_col_offset =
                  group_weight_offset * a_group_clac_line + local_id;
              if (output_col_offset < output_size) {
                output_data[output_row_offset * output_size +
                            output_col_offset] =
                    local_mem[local_id] + bias_data[output_col_offset];
              }
            }
          });
    });
  } else if (input_size > 32 && input_size <= 64) {
    a_group_clac_line = 4;
    size_t weight_group_num =
        ((output_size + a_group_clac_line - 1) / a_group_clac_line);
    group_num = weight_group_num * batch_size;
    size_t thread_size = group_num * group_size;
    sycl_queue->submit([&](::sycl::handler &cgh) {
      auto input_data =
          input->template get_access<::sycl::access::mode::read>(cgh);
      auto output_data =
          output->template get_access<::sycl::access::mode::write>(cgh);
      auto weight_data =
          weight->template get_access<::sycl::access::mode::read>(cgh);
      auto bias_data =
          bias->template get_access<::sycl::access::mode::read>(cgh);

      ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size)),
                                              cgh);
      // ::sycl::local_accessor<float>
      // result_temp((::sycl::range<1>(group_size)),
      //                                           cgh);
      cgh.parallel_for<class aten_linear_isless64_fp32>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int global_id = item.get_global_id(0);  // global_thread
            int local_id = item.get_local_id(0);    // local_thread
            int group_id = item.get_group(0);       // group_id
            int local_col_offset = local_id % 64;
            int local_row_offset = local_id / 64;
            float w_d = 0.0f, i_d = 0.0f;
            int group_weight_offset = group_id % weight_group_num;
            int group_batch_offset = group_id / weight_group_num;

            int weight_data_row_offset =
                group_weight_offset * a_group_clac_line + local_row_offset;
            int weight_data_col_offset = local_col_offset;
            int output_row_offset = 0;
            int output_col_offset = 0;
            if (weight_data_row_offset < output_size &&
                weight_data_col_offset < input_size) {
              w_d = weight_data[weight_data_row_offset * input_size +
                                weight_data_col_offset];
              i_d = input_data[group_batch_offset * input_size +
                               weight_data_col_offset];
            } else {
              w_d = 0.0f;
              i_d = 0.0f;
            }

            local_mem[local_col_offset * a_group_clac_line + local_row_offset] =
                w_d * i_d;
            item.barrier();
            // thread reduce
            if (local_id < 128) {
              local_mem[local_id] += local_mem[local_id + 128];
            }
            item.barrier();
            if (local_id < 64) {
              local_mem[local_id] += local_mem[local_id + 64];
            }
            item.barrier();
            // min warp 32; no need sync

            if (local_id < 32) {
              local_mem[local_id] += local_mem[local_id + 32];
            }
            item.barrier();
            if (local_id < 16) {
              local_mem[local_id] += local_mem[local_id + 16];
            }
            item.barrier();
            if (local_id < 8) {
              local_mem[local_id] += local_mem[local_id + 8];
            }
            item.barrier();
            if (local_id < 4) {
              local_mem[local_id] += local_mem[local_id + 4];
            }
            item.barrier();
            if (local_id < 4) {
              output_row_offset = group_batch_offset;
              output_col_offset =
                  group_weight_offset * a_group_clac_line + local_id;
              if (output_col_offset < output_size) {
                output_data[output_row_offset * output_size +
                            output_col_offset] =
                    local_mem[local_id] +
                    bias_data[output_row_offset * output_size +
                              output_col_offset];
              }
            }
          });
    });
#ifdef is128to512
  } else if (input_size > 128 && input_size < 512) {
    DEBUG("this is fourth branch\n");
    a_group_clac_line = 8;
    size_t weight_group_num =
        ((output_size + a_group_clac_line - 1) / a_group_clac_line);
    group_num = weight_group_num * batch_size;
    size_t thread_size = group_num * group_size;
    sycl_queue->submit([&](::sycl::handler &cgh) {
      auto input_data =
          input->template get_access<::sycl::access::mode::read>(cgh);
      auto output_data =
          output->template get_access<::sycl::access::mode::write>(cgh);
      auto weight_data =
          weight->template get_access<::sycl::access::mode::read>(cgh);
      auto bias_data =
          bias->template get_access<::sycl::access::mode::read>(cgh);

      ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size)),
                                              cgh);
      // ::sycl::local_accessor<float>
      // result_temp((::sycl::range<1>(group_size)),
      //                                           cgh);
      cgh.parallel_for<class aten_linear_ismore128_fp32>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int global_id = item.get_global_id(0);  // global_thread
            int local_id = item.get_local_id(0);    // local_thread
            int group_id = item.get_group(0);       // group_id
            int local_col_offset = local_id % 32;
            int local_row_offset = local_id / 32;
            // float w_d = 0.0f, i_d = 0.0f;
            ::sycl::float4 zero_v = {0.0f, 0.0f, 0.0f, 0.0f};
            ::sycl::float4 w_v = {0.0f, 0.0f, 0.0f, 0.0f};
            ::sycl::float4 i_v = {0.0f, 0.0f, 0.0f, 0.0f};
            ::sycl::float4 result_v = {0.0f, 0.0f, 0.0f, 0.0f};
            float result_d = 0.0f;
            int i_loop = (input_size + 127) / 128;
            int group_weight_offset = group_id % weight_group_num;
            int group_batch_offset = group_id / weight_group_num;
            // offset define
            int weight_data_row_offset = 0;
            int weight_data_col_offset = 0;
            int output_row_offset = 0;
            int output_col_offset = 0;
            weight_data_row_offset =
                group_weight_offset * a_group_clac_line + local_row_offset;
            for (int l = 0; l < i_loop; ++l) {
              weight_data_col_offset = l * 128 + local_col_offset * 4;
              if (weight_data_row_offset < output_size &&
                  weight_data_col_offset < input_size) {
                if (weight_data_col_offset < (input_size - 3)) {
                  FETCH_FLOAT4(w_v) = FETCH_FLOAT4(
                      weight_data[weight_data_row_offset * input_size +
                                  weight_data_col_offset]);
                  FETCH_FLOAT4(i_v) =
                      FETCH_FLOAT4(input_data[group_batch_offset * input_size +
                                              weight_data_col_offset]);
                } else {
                  int vec_noalign = input_size % 4;
                  for (int i = 0; i < vec_noalign; ++i) {
                    w_v[i] = weight_data[weight_data_row_offset * input_size +
                                         weight_data_col_offset + i];
                    i_v[i] = input_data[group_batch_offset * input_size +
                                        weight_data_col_offset + i];
                  }
                  for (int i = vec_noalign; i < 4; ++i) {
                    w_v[i] = 0.0f;
                    i_v[i] = 0.0f;
                  }
                }
              } else {
                FETCH_FLOAT4(w_v) = zero_v;
                FETCH_FLOAT4(i_v) = zero_v;
              }
              result_v = result_v + (w_v * i_v);
            }
            result_d = result_v[0] + result_v[1] + result_v[2] + result_v[3];
            local_mem[local_col_offset * 8 + local_row_offset] = result_d;
            item.barrier();
            // thread reduce
            if (local_id < 128) {
              local_mem[local_id] += local_mem[local_id + 128];
            }
            item.barrier();
            if (local_id < 64) {
              local_mem[local_id] += local_mem[local_id + 64];
            }
            item.barrier();
            // min warp 32; no need sync
            if (local_id < 32) {
              local_mem[local_id] += local_mem[local_id + 32];
            }
            if (local_id < 16) {
              local_mem[local_id] += local_mem[local_id + 16];
            }
            if (local_id < 8) {
              local_mem[local_id] += local_mem[local_id + 8];
            }
            if (local_id < 8) {
              output_row_offset = group_batch_offset;
              output_col_offset =
                  group_weight_offset * a_group_clac_line + local_id;
              if (output_col_offset < output_size) {
                output_data[output_row_offset * output_size +
                            output_col_offset] =
                    local_mem[local_id] + bias_data[output_col_offset];
              }
            }
          });
    });
#endif
  } else {
    a_group_clac_line = 8;
    size_t weight_group_num =
        ((output_size + a_group_clac_line - 1) / a_group_clac_line);
    group_num = weight_group_num * batch_size;
    // group_num = 256;
    // size_t group_loop = (weight_group_num * batch_size + 255) / 256;
    size_t thread_size = group_num * group_size;
    // ::sycl::float4 zero_v = {0.0f, 0.0f, 0.0f, 0.0f};
    sycl_queue->submit([&](::sycl::handler &cgh) {
      auto input_data =
          input->template get_access<::sycl::access::mode::read>(cgh);
      auto output_data =
          output->template get_access<::sycl::access::mode::write>(cgh);
      auto weight_data =
          weight->template get_access<::sycl::access::mode::read>(cgh);
      auto bias_data =
          bias->template get_access<::sycl::access::mode::read>(cgh);

      ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size)),
                                              cgh);
      // ::sycl::stream out(1024, 256, cgh);
      // ::sycl::local_accessor<float>
      // result_temp((::sycl::range<1>(group_size)),
      //                                           cgh);
      cgh.parallel_for<class aten_linear_double_buffer_fp32>(
          ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0);  // local_thread
            int group_id = item.get_group(0);     // group_id
            int local_col_offset = local_id % 32;
            int local_row_offset = local_id / 32;
            // float w_d = 0.0f, i_d = 0.0f;
            // for (int gl = 0; gl < group_loop; ++gl) {
            float w_v[2] = {0.0f, 0.0f};
            float i_v[2] = {0.0f, 0.0f};
            float result_v = 0.0f;
            float result_d = 0.0f;
            int i_loop = (input_size + 32) / 32;
            int group_weight_offset = group_id % weight_group_num;
            int group_batch_offset = group_id / weight_group_num;
            // offset define
            int weight_data_row_offset = 0;
            int weight_data_col_offset = 0;
            int output_row_offset = 0;
            int output_col_offset = 0;
            weight_data_row_offset =
                group_weight_offset * a_group_clac_line + local_row_offset;
            // double buffer
            int prior_ts = 0, cur_ts = 1;
            // weight_data_col_offset = local_col_offset * 4;
            weight_data_col_offset = local_col_offset;
            if (weight_data_row_offset < output_size &&
                weight_data_col_offset < input_size) {
              // if (weight_data_col_offset < (input_size - 3)) {
              (w_v[0]) = (weight_data[weight_data_row_offset * input_size +
                                      weight_data_col_offset]);
              (i_v[0]) = (input_data[group_batch_offset * input_size +
                                     weight_data_col_offset]);
              // } else {
              // int vec_noalign = input_size % 4;
              // for (int i = 0; i < vec_noalign; ++i) {
              //   w_v[0][i] = weight_data[weight_data_row_offset * input_size
              //   +
              //                           weight_data_col_offset + i];
              //   i_v[0][i] = input_data[group_batch_offset * input_size +
              //                          weight_data_col_offset + i];
              // }
              // for (int i = vec_noalign; i < 4; ++i) {
              //   w_v[0][i] = 0.0f;
              //   i_v[0][i] = 0.0f;
              // }
              // }
            } else {
              (w_v[0]) = 0.0f;
              (i_v[0]) = 0.0f;
            }
            for (int l = 1; l < i_loop; ++l) {
              cur_ts = (l) & 1;
              prior_ts = (cur_ts + 1) & 1;

              weight_data_col_offset = l * 32 + local_col_offset;
              if (weight_data_row_offset < output_size &&
                  weight_data_col_offset < input_size) {
                // if (weight_data_col_offset < (input_size - 3)) {
                (w_v[cur_ts]) =
                    (weight_data[weight_data_row_offset * input_size +
                                 weight_data_col_offset]);
                (i_v[cur_ts]) = (input_data[group_batch_offset * input_size +
                                            weight_data_col_offset]);
                // } else {
                // int vec_noalign = input_size % 4;
                // for (int i = 0; i < vec_noalign; ++i) {
                //   w_v[cur_ts][i] =
                //       weight_data[weight_data_row_offset * input_size +
                //                   weight_data_col_offset + i];
                //   i_v[cur_ts][i] =
                //       input_data[group_batch_offset * input_size +
                //                  weight_data_col_offset + i];
                // }
                // for (int i = vec_noalign; i < 4; ++i) {
                //   w_v[cur_ts][i] = 0.0f;
                //   i_v[cur_ts][i] = 0.0f;
                // }
                // }
              } else {
                (w_v[cur_ts]) = 0.0f;
                (i_v[cur_ts]) = 0.0f;
              }
              // result_v = result_v + (w_v[prior_ts] * i_v[prior_ts]);
              result_v += w_v[prior_ts] * i_v[prior_ts];
            }
            result_v += w_v[cur_ts] * i_v[cur_ts];
            // if(local_id < 32)
            // out << "local_id = " << local_id << "   result = " << result_v <<
            // ::sycl::endl; result_d = result_v[0] + result_v[1] + result_v[2]
            // + result_v[3];
            local_mem[local_col_offset * 8 + local_row_offset] = result_v;
            item.barrier();
            // thread reduce
            if (local_id < 128) {
              local_mem[local_id] += local_mem[local_id + 128];
            }
            item.barrier();
            if (local_id < 64) {
              local_mem[local_id] += local_mem[local_id + 64];
            }
            item.barrier();
            // min warp 32; no need sync

            if (local_id < 32) {
              local_mem[local_id] += local_mem[local_id + 32];
            }
            item.barrier();
            if (local_id < 16) {
              local_mem[local_id] += local_mem[local_id + 16];
            }
            item.barrier();
            if (local_id < 8) {
              local_mem[local_id] += local_mem[local_id + 8];
            }
            item.barrier();
            if (local_id < 8) {
              output_row_offset = group_batch_offset;
              output_col_offset =
                  group_weight_offset * a_group_clac_line + local_id;
              if (output_col_offset < output_size) {
                output_data[output_row_offset * output_size +
                            output_col_offset] =
                    local_mem[local_id] + bias_data[output_col_offset];
              }
            }
          });
    });
#ifdef TEST_LARGE_SCALE
  }
  else if (output_size > 1024) {
    a_group_clac_line = 8;
    size_t weight_group_num =
        ((output_size + a_group_clac_line - 1) / a_group_clac_line);
    // group_num = weight_group_num * batch_size;
    group_num = 256;
    size_t group_loop = (weight_group_num + 255) / 256;
    size_t batch_loop = batch_size;
    size_t thread_size = group_num * group_size;
    ::sycl::float4 zero_v = {0.0f, 0.0f, 0.0f, 0.0f};
    sycl_queue->submit([&](::sycl::handler &cgh) {
      auto input_data =
          input->template get_access<::sycl::access::mode::read>(cgh);
      auto output_data =
          output->template get_access<::sycl::access::mode::write>(cgh);
      auto weight_data =
          weight->template get_access<::sycl::access::mode::read>(cgh);
      auto bias_data =
          bias->template get_access<::sycl::access::mode::read>(cgh);

      // ::sycl::local_accessor<float>
        local_mem((::sycl::range<1>(group_size)),
        //                                         cgh);

        cgh.parallel_for<class aten_linear_double_buffer_omore1024_fp32>(
            ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                                ::sycl::range<1>(group_size)),
            [=](::sycl::nd_item<1> item) {
        int local_id = item.get_local_id(0);  // local_thread
        int group_id = item.get_group(0);     // group_id
        int local_col_offset = local_id % 32;
        int local_row_offset = local_id / 32;
        // float w_d = 0.0f, i_d = 0.0f;
        for (int bl = 0; bl < batch_loop; ++bl) {
          for (int gl = 0; gl < group_loop; ++gl) {
            ::sycl::float4 w_v[2] = {{0.0f, 0.0f, 0.0f, 0.0f},
                                     {0.0f, 0.0f, 0.0f, 0.0f}};
            ::sycl::float4 i_v[2] = {{0.0f, 0.0f, 0.0f, 0.0f},
                                     {0.0f, 0.0f, 0.0f, 0.0f}};
            ::sycl::float4 result_v = {0.0f, 0.0f, 0.0f, 0.0f};
            float result_d = 0.0f;
            int i_loop = (input_size + 127) / 128;
            // int group_weight_offset = group_id % weight_group_num;
            // int group_batch_offset = group_id / weight_group_num;
            int group_weight_offset = (gl * 256 + group_id);
            int group_batch_offset = bl;
            // offset define
            int weight_data_row_offset = 0;
            int weight_data_col_offset = 0;
            int output_row_offset = 0;
            int output_col_offset = 0;
            weight_data_row_offset =
                (gl * 256 + group_id) * a_group_clac_line + local_row_offset;
            // double buffer
            int prior_ts = 0, cur_ts = 1;
            weight_data_col_offset = local_col_offset * 4;
            if (weight_data_row_offset < output_size &&
                weight_data_col_offset < input_size) {
              if (weight_data_col_offset < (input_size - 3)) {
                FETCH_FLOAT4(w_v[0]) = FETCH_FLOAT4(
                    weight_data[weight_data_row_offset * input_size +
                                weight_data_col_offset]);
                FETCH_FLOAT4(i_v[0]) =
                    FETCH_FLOAT4(input_data[group_batch_offset * input_size +
                                            weight_data_col_offset]);
              } else {
                int vec_noalign = input_size % 4;
                for (int i = 0; i < vec_noalign; ++i) {
                  w_v[0][i] = weight_data[weight_data_row_offset * input_size +
                                          weight_data_col_offset + i];
                  i_v[0][i] = input_data[group_batch_offset * input_size +
                                         weight_data_col_offset + i];
                }
                for (int i = vec_noalign; i < 4; ++i) {
                  w_v[0][i] = 0.0f;
                  i_v[0][i] = 0.0f;
                }
              }
            } else {
              FETCH_FLOAT4(w_v[0]) = zero_v;
              FETCH_FLOAT4(i_v[0]) = zero_v;
            }
            for (int l = 1; l < i_loop; ++l) {
              cur_ts = (l) & 1;
              prior_ts = (cur_ts + 1) & 1;

              weight_data_col_offset = l * 128 + local_col_offset * 4;
              if (weight_data_row_offset < output_size &&
                  weight_data_col_offset < input_size) {
                if (weight_data_col_offset < (input_size - 3)) {
                  FETCH_FLOAT4(w_v[cur_ts]) = FETCH_FLOAT4(
                      weight_data[weight_data_row_offset * input_size +
                                  weight_data_col_offset]);
                  FETCH_FLOAT4(i_v[cur_ts]) =
                      FETCH_FLOAT4(input_data[group_batch_offset * input_size +
                                              weight_data_col_offset]);
                } else {
                  int vec_noalign = input_size % 4;
                  for (int i = 0; i < vec_noalign; ++i) {
                    w_v[cur_ts][i] =
                        weight_data[weight_data_row_offset * input_size +
                                    weight_data_col_offset + i];
                    i_v[cur_ts][i] =
                        input_data[group_batch_offset * input_size +
                                   weight_data_col_offset + i];
                  }
                  for (int i = vec_noalign; i < 4; ++i) {
                    w_v[cur_ts][i] = 0.0f;
                    i_v[cur_ts][i] = 0.0f;
                  }
                }
              } else {
                FETCH_FLOAT4(w_v[cur_ts]) = zero_v;
                FETCH_FLOAT4(i_v[cur_ts]) = zero_v;
              }
              result_v = result_v + (w_v[prior_ts] * i_v[prior_ts]);
            }
            result_v = result_v + (w_v[cur_ts] * i_v[cur_ts]);
            result_d = result_v[0] + result_v[1] + result_v[2] + result_v[3];
            // local_mem[local_col_offset * 8 + local_row_offset] =
            result_d;
            item.barrier();
            // thread reduce
          }
        }
            });
    });
#endif
  }
}

}  // namespace linear_base
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_ATEN_LINEAR_FP32_IMPL_CPP__
