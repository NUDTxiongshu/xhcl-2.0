#ifndef __SYCL_IMPLICIT_GEMM_BF16_IMPL_CPP__
#define __SYCL_IMPLICIT_GEMM_BF16_IMPL_CPP__

#include "sycl_conv_impl.hpp"

namespace xhcl {
namespace cnn {
namespace cnn_base {

void implicit_gemm_bf16(xhcl::handle &handle,
                        ::sycl::buffer<xhcl::bfloat16> *input_buf,
                        ::sycl::buffer<xhcl::bfloat16> *filter_buf,
                        ::sycl::buffer<xhcl::bfloat16> *out_buf,
                        xhcl::cnn::conv_params &params, void *alpha,
                        void *beta) {
  DEBUG("sycl direct_conv_fp32 use tensor!\n");
  const int N = params.n;
  const int inC = params.c_in;
  const int inH = params.in_h;
  const int inW = params.in_w;
  const int outC = params.c_out;
  const int kernelH = params.k_h;
  const int kernelW = params.k_w;
  const int outH = params.out_h;
  const int outW = params.out_w;
  const int padH = params.h_pad;
  const int padW = params.w_pad;
  const int strideH = params.h_stride;
  const int strideW = params.w_stride;

  int outH_W_align_128 = (outH * outW + 127) / 128;
  int outC_align_128 = (outC + 127) / 128;

  int blockx = outH_W_align_128;
  int blocky = outC_align_128;
  int blockz = N;

  ::sycl::range<2> thread_size(256, 1);
  ::sycl::range<2> global_size(blockx * 256, blocky * blockz);

  auto queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  queue->submit([&](sycl::handler &cgh) {
    auto in =
        input_buf->template get_access<::sycl::access::mode::read_write>(cgh);
    auto kernel =
        filter_buf->template get_access<::sycl::access::mode::read_write>(cgh);
    auto out =
        out_buf->template get_access<::sycl::access::mode::read_write>(cgh);

    ::sycl::local_accessor<float, 1> smem_base((::sycl::range<1>(32 * 256)),
                                               cgh);

    cgh.parallel_for<class implicit_gemm_bf16>(
        ::sycl::nd_range<2>((global_size), (thread_size)),
        [=](::sycl::nd_item<2> item) {
          auto smem =
              smem_base.get_multi_ptr<::sycl::access::decorated::no>().get();
          float *smemweight = smem;
          float *smeminput = smem + 16 * 256;

          int tx = item.get_local_id(0);
          int bx = item.get_group(0);
          int by = item.get_group(1) % blocky;

          // Warp tile
          const int lane_id = tx % 32;
          const int warp_id = tx / 32;
          const int mma_tid_x = (lane_id / 2) % 8;
          const int mma_tid_y = (lane_id / 16) * 2 + (lane_id % 2);
          // lds addr
          int weight_lds_addr = (warp_id / 2) * 32 + mma_tid_y * 4;
          int input_lds_addr = (warp_id % 2) * 64 + mma_tid_x * 4;

          int x = bx * 128 + input_lds_addr;
          int y = by * 128 + weight_lds_addr;
          int z = item.get_group(1) / blocky;

          xhcl::bfloat16 weight_ldg_reg[4];
          xhcl::bfloat16 input_ldg_reg[4];
          // 当前线程处理的数据点在oh、ow上的坐标
          int posh_ori[4];
          int posw_ori[4];
          // #pragma unroll
          for (int i = 0; i < 4; ++i) {
            posh_ori[i] =
                ((bx * 128 + tx % 32 + i * 32) / outW) * strideH - padH;
            posw_ori[i] =
                ((bx * 128 + tx % 32 + i * 32) % outW) * strideW - padW;
          }

          int inOffset = z * inC * inH * inW;
          int weiOffset = (by * 128 + tx / 8 * 4) * inC * kernelH * kernelW;
          int inChannelOffset = inH * inW;
          int weightChannelOffset = kernelH * kernelW;
          int weightKOffset = inC * kernelH * kernelW;

          // sts addr
          int weight_sts_addr = (tx % 8) * 132 + (tx / 8) * 4;
          int input_sts_addr = (tx / 32) * 128 + (tx % 32);

          int write_flag = 1;
          float weight_frag[2][8];
          float input_frag[2][8];
          float output_frag[8][8];
          // #pragma unroll
          for (int i = 0; i < 8; ++i) {
            // #pragma unroll
            for (int j = 0; j < 8; ++j) {
              output_frag[i][j] = 0;
            }
          }
          // ldg
          // #pragma unroll
          for (int i = 0; i < 4; ++i) {
            if (tx % 8 < weightKOffset && by * 128 + tx / 8 * 4 + i < outC) {
              weight_ldg_reg[i] =
                  kernel[weiOffset + tx % 8 + i * weightKOffset];
            } else {
              weight_ldg_reg[i] = 0.0;
            }
          }
          int curC = (tx / 32) / (kernelH * kernelW); /* channeloffset */
          int curR =
              ((tx / 32) % (kernelH * kernelW)) / kernelW; /* kernel r offset */
          int curS =
              ((tx / 32) % (kernelH * kernelW)) % kernelW; /* kernel s offset */
                                                           // #pragma unroll
          for (int i = 0; i < 4; ++i) {
            int curH = posh_ori[i] + curR; /* input h */
            int curW = posw_ori[i] + curS; /* input w */
            int inOffsetTmp = curC * inChannelOffset + curH * inW + curW;
            if (curH >= 0 && curW >= 0 && curW < inW && curH < inH &&
                curC < inC) {
              input_ldg_reg[i] = in[inOffset + inOffsetTmp];
            } else {
              input_ldg_reg[i] = 0.0;
            }
          }
          // sts
          for (int i = 0; i < 4; ++i) {
            smemweight[weight_sts_addr + i] = weight_ldg_reg[i];
          }
          for (int i = 0; i < 4; ++i) {
            smeminput[input_sts_addr + i * 32] = input_ldg_reg[i];
          }

          item.barrier();
          // lds
          // #pragma unroll
          for (int i = 0; i < 4; ++i) {
            weight_frag[0][i] = smemweight[weight_lds_addr + i];
            weight_frag[0][i + 4] = smemweight[weight_lds_addr + i + 16];
          }
          // #pragma unroll
          for (int i = 0; i < 4; ++i) {
            input_frag[0][i] = smeminput[input_lds_addr + i];
            input_frag[0][i + 4] = smeminput[input_lds_addr + i + 32];
          }
          for (int crs = 0; crs < kernelH * kernelW * inC; crs += 8) {
            // ldg
            int weiOffsetTmp = crs + 8 + tx % 8;
            // #pragma unroll
            for (int i = 0; i < 4; ++i) {
              if (weiOffsetTmp < weightKOffset &&
                  by * 128 + tx / 8 * 4 + i < outC) {
                weight_ldg_reg[i] =
                    kernel[weiOffset + weiOffsetTmp + i * weightKOffset];
              } else {
                weight_ldg_reg[i] = 0.0;
              }
            }
            curC =
                (crs + 8 + tx / 32) / (kernelH * kernelW); /* channel offset */
            curR = ((crs + 8 + tx / 32) % (kernelH * kernelW)) /
                   kernelW; /* kernel r offset */
            curS = ((crs + 8 + tx / 32) % (kernelH * kernelW)) %
                   kernelW; /* kernel s offset */

            // #pragma unroll
            for (int i = 0; i < 4; ++i) {
              int curH = posh_ori[i] + curR; /* input h */
              int curW = posw_ori[i] + curS; /* input w */
              int inOffsetTmp = curC * inChannelOffset + curH * inW + curW;
              if (curH >= 0 && curW >= 0 && curW < inW && curH < inH &&
                  curC < inC) {
                input_ldg_reg[i] = in[inOffset + inOffsetTmp];
              } else {
                input_ldg_reg[i] = 0.0;
              }
            }
            int load_flag = write_flag ^ 1;
            // #pragma unroll
            for (int subcrs = 0; subcrs < 8 - 1; ++subcrs) {
              // #pragma unroll
              for (int i = 0; i < 4; ++i) {
                weight_frag[(subcrs + 1) % 2][i] =
                    smemweight[load_flag * 132 * 8 + weight_lds_addr +
                               (subcrs + 1) * 132 + i];
                weight_frag[(subcrs + 1) % 2][i + 4] =
                    smemweight[load_flag * 132 * 8 + weight_lds_addr +
                               (subcrs + 1) * 132 + i + 16];
              }
              // #pragma unroll
              for (int i = 0; i < 4; ++i) {
                input_frag[(subcrs + 1) % 2][i] =
                    smeminput[load_flag * 128 * 8 + input_lds_addr +
                              (subcrs + 1) * 128 + i];
                input_frag[(subcrs + 1) % 2][i + 4] =
                    smeminput[load_flag * 128 * 8 + input_lds_addr +
                              (subcrs + 1) * 128 + i + 32];
              }

              // #pragma unroll
              for (int i = 0; i < 8; ++i) {
                // #pragma unroll
                for (int j = 0; j < 8; ++j) {
                  output_frag[i][j] +=
                      weight_frag[subcrs % 2][i] * input_frag[subcrs % 2][j];
                }
              }
            }
            // sts
            for (int i = 0; i < 4; ++i) {
              smemweight[write_flag * 132 * 8 + weight_sts_addr + i] =
                  weight_ldg_reg[i];
            }
            for (int i = 0; i < 4; ++i) {
              smeminput[write_flag * 128 * 8 + input_sts_addr + i * 32] =
                  input_ldg_reg[i];
            }
            item.barrier();
            write_flag ^= 1;
            // #pragma unroll
            for (int i = 0; i < 4; ++i) {
              weight_frag[0][i] =
                  smemweight[(load_flag ^ 1) * 132 * 8 + weight_lds_addr + i];
              weight_frag[0][i + 4] = smemweight[(load_flag ^ 1) * 132 * 8 +
                                                 weight_lds_addr + i + 16];
            }
            // #pragma unroll
            for (int i = 0; i < 4; ++i) {
              input_frag[0][i] =
                  smeminput[(load_flag ^ 1) * 128 * 8 + input_lds_addr + i];
              input_frag[0][i + 4] = smeminput[(load_flag ^ 1) * 128 * 8 +
                                               input_lds_addr + i + 32];
            }
            // #pragma unroll
            for (int i = 0; i < 8; ++i) {
              // #pragma unroll
              for (int j = 0; j < 8; ++j) {
                output_frag[i][j] += weight_frag[1][i] * input_frag[1][j];
              }
            }
          }

          // reuse smem
          float *smemoutput = reinterpret_cast<float *>(smem);

          uint32_t output_sts_addr =
              warp_id * 512 + mma_tid_y * 4 * 8 * 4 + mma_tid_x * 4;
          uint32_t output_lds_addr = warp_id * 512 + lane_id;

          uint32_t m_idx = by * 128 + warp_id / 2 * 32;
          uint32_t n_idx = bx * 128 + warp_id % 2 * 64 + lane_id;

          // #pragma unroll
          for (int i = 0; i < 2; ++i) {
            // #pragma unroll
            for (int j = 0; j < 2; ++j) {
              item.barrier();

              // #pragma unroll
              for (int subi = 0; subi < 4; ++subi) {
                // #pragma unroll
                for (int subj = 0; subj < 4; ++subj) {
                  // output sts
                  smemoutput[output_sts_addr + subi * 8 * 4 + subj] =
                      output_frag[i * 4 + subi][j * 4 + subj];
                }
              }
              item.barrier();

              // #pragma unroll
              for (int subk = 0; subk < 16; ++subk) {
                int outOffset = z * outC * outH * outW +
                                (m_idx + i * 16 + subk) * outH * outW + n_idx +
                                j * 32;
                if ((m_idx + i * 16 + subk) < outC &&
                    (n_idx + j * 32) < outH * outW)
                  out[outOffset] = smemoutput[output_lds_addr + subk * 32];
              }
            }
          }
        });
  });
}
}  // namespace cnn_base
}  // namespace cnn
}  // namespace xhcl

#endif  //   __SYCL_IMPLICIT_GEMM_BF16_IMPL_CPP__
