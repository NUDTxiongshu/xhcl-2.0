// #include "ops.hpp"
#include "xhcl/common.hpp"
#include "common_impl.hpp"
#include "sycl_softmax_impl.hpp"

#define SOFTMAX_MAX_THREAD_SIZE 1024 * 256
#define LOWEST_DIM_ELEM_LIMIT_L 256 * 256
#define LOWEST_DIM_ELEM_LIMIT_BASE 64
#define GROUP_SIZE_BASE 256
#define GROUP_LIMIT_BASE 512
#define N_LIMIT 4
#define BLOCK_GROUP_L 64
#define BLOCK_GROUP_S 32
#define IDEAL_NUM 512
#define WARP_NUM_L 64
#define WARP_NUM_S 32
#define DATA_ALIGN_BASE 2

namespace xhcl {
namespace ops {
// softmax row
void softmax_para_cal_fast(xhcl::SoftmaxMode_t mode, xhcl::tensor &input,
                           xhcl::ops::softmax_params *softmax_params) {
  auto format = input.t_desc->ftag;
  int64_t N = 1;
  int64_t C = 0;
  int64_t H = 0;
  int64_t W = 0;
  if (format == xhcl::format_tag::NHWC) {
    N = (input.t_desc->dims)[0];
    C = (input.t_desc->dims)[3];
    H = (input.t_desc->dims)[1];
    W = (input.t_desc->dims)[2];
  } else {
    if (format != xhcl::format_tag::CHW) {
      N = (input.t_desc->dims)[0];
    }
    C = (input.t_desc->dims)[1];
    H = (input.t_desc->dims)[2];
    W = (input.t_desc->dims)[3];
  }
  // printf("N * C * H * W = %ld * %ld * %ld * %ld\n", N, C, H, W);

  if (mode == xhcl::SoftmaxMode_t::instance) {  // INSTANCE/softmax_row
    softmax_params->adims[0] = 1;
    softmax_params->adims[1] = N;
    softmax_params->adims[2] = C * H * W;
    if (softmax_params->adims[2] >= LOWEST_DIM_ELEM_LIMIT_L) {
        softmax_params->group_size = GROUP_SIZE_BASE;
        softmax_params->group_limit = GROUP_LIMIT_BASE;
        size_t group_num_per_row =
            (softmax_params->adims[2] + softmax_params->group_size - 1) /
                        softmax_params->group_size >
                    softmax_params->group_limit
                ? softmax_params->group_limit
                : (softmax_params->adims[2] + softmax_params->group_size - 1) /
                      softmax_params->group_size;
        if (softmax_params->group_limit / group_num_per_row > 1) {
          softmax_params->group_num =
              (softmax_params->group_limit / group_num_per_row) *
              group_num_per_row;
        } else {
          softmax_params->group_num = group_num_per_row;
        }
        softmax_params->thread_size =
            softmax_params->group_num * softmax_params->group_size;
        if (group_num_per_row == softmax_params->group_limit) {
          softmax_params->row_loop_times =
              (softmax_params->adims[2] +
               softmax_params->group_limit * softmax_params->group_size - 1) /
              (softmax_params->group_limit * softmax_params->group_size);
        } else {
          softmax_params->row_loop_times = 1;
        }
        softmax_params->group_loop_times =
            ((softmax_params->adims[1] * group_num_per_row) +
             softmax_params->group_num - 1) /
            softmax_params->group_num;
      
    } else {
      softmax_params->group_size = GROUP_SIZE_BASE;
      softmax_params->thread_size =
          softmax_params->adims[1] * softmax_params->group_size;
      softmax_params->row_loop_times =
          (softmax_params->adims[2] + softmax_params->group_size - 1) /
          (softmax_params->group_size);
    }
  } else if (mode == xhcl::SoftmaxMode_t::channel) {
    if (format == xhcl::format_tag::NCHW ||
        format == xhcl::format_tag::CHW) {  // NCHW CHANNEL/softmax_col
      softmax_params->adims[0] = N;
      softmax_params->adims[1] = C;
      softmax_params->adims[2] = H * W;
      softmax_params->group_size = GROUP_SIZE_BASE;
      softmax_params->thread_size =
          ((softmax_params->adims[2] + softmax_params->group_size - 1) /
           softmax_params->group_size) *
          softmax_params->group_size * softmax_params->adims[0];
    } else if (format == xhcl::format_tag::NHWC) {
      softmax_params->adims[0] = 1;
      softmax_params->adims[1] = N * H * W;
      softmax_params->adims[2] = C;
      if (softmax_params->adims[2] <=
          LOWEST_DIM_ELEM_LIMIT_BASE) {  // NHWC CHANNEL/softmax_row_mini
        softmax_params->group_size = GROUP_SIZE_BASE / 4;
        const int ROW = N * H * W >= 128 ? softmax_params->group_size : 1;
        int groups = (N * H * W + ROW - 1) / ROW;
        softmax_params->thread_size = softmax_params->group_size * groups;
        softmax_params->group_loop_times =
            (C * ROW + softmax_params->group_size - 1) /
            softmax_params->group_size;
      } else {  // NHWC CHANNEL/softmax_row
        int warp =
            C >= LOWEST_DIM_ELEM_LIMIT_BASE * 32 ? WARP_NUM_L : WARP_NUM_S;
        int ideal = IDEAL_NUM;
        int ideal_group_size =
            C <= ideal ? warp : (C + ideal - 1) / ideal * warp;
        softmax_params->group_size =
            std::min(GROUP_SIZE_BASE * 4, ideal_group_size);
        softmax_params->thread_size = softmax_params->group_size * N * H * W;
        softmax_params->group_loop_times =
            (C + softmax_params->group_size - 1) / softmax_params->group_size;
      }
    }
  }
}

void softmax_para_cal(xhcl::SoftmaxMode_t mode, xhcl::tensor &input,
                      xhcl::ops::softmax_params *softmax_params) {
  auto format = input.t_desc->ftag;
  int64_t N = 1;
  int64_t C = 0;
  int64_t H = 0;
  int64_t W = 0;
  if (format == xhcl::format_tag::NHWC) {
    N = (input.t_desc->dims)[0];
    C = (input.t_desc->dims)[3];
    H = (input.t_desc->dims)[1];
    W = (input.t_desc->dims)[2];
  } else {
    if (format != xhcl::format_tag::CHW) {
      N = (input.t_desc->dims)[0];
    }
    C = (input.t_desc->dims)[1];
    H = (input.t_desc->dims)[2];
    W = (input.t_desc->dims)[3];
  }
  // printf("N * C * H * W = %ld * %ld * %ld * %ld\n", N, C, H, W);

  if (mode == xhcl::SoftmaxMode_t::instance) {  // INSTANCE/softmax_row
    softmax_params->adims[0] = 1;
    softmax_params->adims[1] = N;
    softmax_params->adims[2] = C * H * W;
    if (softmax_params->adims[2] >= LOWEST_DIM_ELEM_LIMIT_L) {
      softmax_params->group_size = GROUP_SIZE_BASE;
      softmax_params->group_limit = GROUP_LIMIT_BASE;
      size_t group_num_per_row =
          (softmax_params->adims[2] + softmax_params->group_size - 1) /
                      softmax_params->group_size >
                  softmax_params->group_limit
              ? softmax_params->group_limit
              : (softmax_params->adims[2] + softmax_params->group_size - 1) /
                    softmax_params->group_size;
      if (softmax_params->group_limit / group_num_per_row > 1) {
        softmax_params->group_num =
            (softmax_params->group_limit / group_num_per_row) *
            group_num_per_row;
      } else {
        softmax_params->group_num = group_num_per_row;
      }
      softmax_params->thread_size =
          softmax_params->group_num * softmax_params->group_size;
      if (group_num_per_row == softmax_params->group_limit) {
        softmax_params->row_loop_times =
            (softmax_params->adims[2] +
             softmax_params->group_limit * softmax_params->group_size - 1) /
            (softmax_params->group_limit * softmax_params->group_size);
      } else {
        softmax_params->row_loop_times = 1;
      }
      softmax_params->group_loop_times =
          ((softmax_params->adims[1] * group_num_per_row) +
           softmax_params->group_num - 1) /
          softmax_params->group_num;
    } else {
      softmax_params->group_size = GROUP_SIZE_BASE;
      softmax_params->thread_size =
          softmax_params->adims[1] * softmax_params->group_size;
      softmax_params->row_loop_times =
          (softmax_params->adims[2] + softmax_params->group_size - 1) /
          (softmax_params->group_size);
    }
  } else if (mode == xhcl::SoftmaxMode_t::channel) {
    if (format == xhcl::format_tag::NCHW ||
        format == xhcl::format_tag::CHW) {  // NCHW CHANNEL/softmax_col
      softmax_params->adims[0] = N;
      softmax_params->adims[1] = C;
      softmax_params->adims[2] = H * W;
      softmax_params->group_size = GROUP_SIZE_BASE;
      softmax_params->thread_size =
          ((softmax_params->adims[2] + softmax_params->group_size - 1) /
           softmax_params->group_size) *
          softmax_params->group_size * softmax_params->adims[0];
    } else if (format == xhcl::format_tag::NHWC) {
      softmax_params->adims[0] = 1;
      softmax_params->adims[1] = N * H * W;
      softmax_params->adims[2] = C;
      if (softmax_params->adims[2] <=
          LOWEST_DIM_ELEM_LIMIT_BASE) {  // NHWC CHANNEL/softmax_row_mini
        softmax_params->group_size = GROUP_SIZE_BASE * 4;
        softmax_params->group_limit = GROUP_LIMIT_BASE / 2;
        softmax_params->col_dims_pad = 0;
        if (softmax_params->adims[2] <= DATA_ALIGN_BASE) {
          softmax_params->col_dims_pad = DATA_ALIGN_BASE;
        } else if (softmax_params->adims[2] <= DATA_ALIGN_BASE * 2) {
          softmax_params->col_dims_pad = DATA_ALIGN_BASE * 2;
        } else if (softmax_params->adims[2] <= DATA_ALIGN_BASE * 4) {
          softmax_params->col_dims_pad = DATA_ALIGN_BASE * 4;
        } else if (softmax_params->adims[2] <= DATA_ALIGN_BASE * 8) {
          softmax_params->col_dims_pad = DATA_ALIGN_BASE * 8;
        } else if (softmax_params->adims[2] <= DATA_ALIGN_BASE * 16) {
          softmax_params->col_dims_pad = DATA_ALIGN_BASE * 16;
        } else if (softmax_params->adims[2] <= DATA_ALIGN_BASE * 32) {
          softmax_params->col_dims_pad = DATA_ALIGN_BASE * 32;
        }
        softmax_params->row_num =
            softmax_params->group_size / softmax_params->col_dims_pad;
        softmax_params->group_num =
            ((softmax_params->adims[1] + 2 * softmax_params->row_num - 1) /
             (2 * softmax_params->row_num)) > softmax_params->group_limit
                ? softmax_params->group_limit
                : ((softmax_params->adims[1] + 2 * softmax_params->row_num -
                    1) /
                   (2 * softmax_params->row_num));
        softmax_params->thread_size =
                   softmax_params->group_num * softmax_params->group_size;
        softmax_params->group_loop_times =
            ((softmax_params->adims[1] +
              softmax_params->group_num * softmax_params->row_num * 2 - 1) /
             (softmax_params->group_num * softmax_params->row_num * 2));
      } else {  // NHWC CHANNEL/softmax_row
        int data_size = N * H * W * C;
        int max_thread_size = data_size < SOFTMAX_MAX_THREAD_SIZE ? data_size : SOFTMAX_MAX_THREAD_SIZE;
        softmax_params->group_size = C <= LOWEST_DIM_ELEM_LIMIT_BASE * 2
                                         ? LOWEST_DIM_ELEM_LIMIT_BASE * 2
                                     : C <= LOWEST_DIM_ELEM_LIMIT_BASE * 4
                                         ? LOWEST_DIM_ELEM_LIMIT_BASE * 4
                                     : C <= LOWEST_DIM_ELEM_LIMIT_BASE * 8
                                         ? LOWEST_DIM_ELEM_LIMIT_BASE * 8
                                         : LOWEST_DIM_ELEM_LIMIT_BASE * 16;
        int tmp_group_num = max_thread_size / softmax_params->group_size;
        // used for perf branch
        int tmp_data_size =
            ALIGNUP(N * H * W, tmp_group_num) * softmax_params->group_size;
        int tmp_thread_size =
            ALIGNUP(tmp_data_size, softmax_params->group_size);
        softmax_params->thread_size = tmp_thread_size > max_thread_size
                                          ? max_thread_size
                                          : tmp_thread_size;
        softmax_params->group_loop_times =
            (tmp_thread_size / softmax_params->thread_size + 1) / 2 > 1
                ? (tmp_thread_size / softmax_params->thread_size + 1) / 2
                : 1;
        // printf("group_loop_times = %d\n", softmax_params->group_loop_times);
      }
    }
  }
}

}  // namespace ops
}  // namespace xhcl
