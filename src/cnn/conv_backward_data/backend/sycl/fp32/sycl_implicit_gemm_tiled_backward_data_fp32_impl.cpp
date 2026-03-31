#ifndef __SYCL_IMPLICIT_GEMM_TILED_BACKWARD_DATA_FP32_IMPL_CPP__
#define __SYCL_IMPLICIT_GEMM_TILED_BACKWARD_DATA_FP32_IMPL_CPP__

#include "sycl_conv_backward_data_impl.hpp"
#include <cstdlib>
#include <cstring>

namespace xhcl
{
    namespace cnn
    {
        namespace cnn_base
        {

            /**
           
             * M: 输入通道 (C_in)
             * N: 空间维度 (N * H * W)
             * K: 输出通道 * Kh * Kw (C_out * R * S)
             *
             * @tparam TILE_M Y方向tile大小（通道维度），支持64/128
             * @tparam TILE_N X方向tile大小（空间维度），支持64/128/256
             */
            template <typename T, int TILE_M, int TILE_N, bool SPEC_7X7 = false>
            void implicit_gemm_nchw_tiled_kernel(
                ::sycl::nd_item<3> item,
                const T *__restrict grad_output,
                const T *__restrict weight, // 滤波器
                T *__restrict grad_input,
                ::sycl::local_accessor<T, 1> smem_grad_output,
                ::sycl::local_accessor<T, 1> smem_weight,
                const int n, const int c, const int h, const int w, // 输入维度
                const int k,                                        // 输出通道
                const int r, const int s,                           // 卷积核 H, W
                const int oh, const int ow,                         // 输出 H, W
                const int p, const int q,                           // 填充 H, W
                const int u, const int v,                           // 步幅 H, W
                const int dh, const int dw,                         // 膨胀 H, W
                const T alpha, const T beta)
            {
                // ----------------------------------------------------------------------
                // 1. 线程与块索引 (匹配 CUDA: tx, bx, by, bz)
                // 线程映射，一个block 256线程，分成8个warp，每个warp 32线程。块映射到输出空间维度 (bx) 和输入通道维度 (by)，以及批次维度 (bz)
                // ----------------------------------------------------------------------
                // SYCL nd_item<3> 映射:

                int tx = item.get_local_id(2); // 当前线程在 Thread Block 内的 ID (0~255)
                int bx = item.get_group(2);    // Block X 坐标，对应 GEMM 的 N 维度（空间维度，H*W）
                int by = item.get_group(1);    // Block Y 坐标，对应 GEMM 的 M 维度（输入通道 C_in）
                int bz = item.get_group(0);    // Block Z 坐标，对应 Batch N

                // Warp 分块计算，而是按 Warp (32个线程) 为单位进行重新映射，为了配合 GPU 的硬件执行单元或减少共享内存冲突
                int lane_id = tx % 32; // 当前线程在 Warp 内的编号 (0-31)
                int warp_id = tx / 32; // 当前线程属于哪个 Warp (0-7，因为 256/32=8 个 Warp)
                int mma_tid_x = (lane_id / 2) % 8;
                int mma_tid_y = (lane_id / 16) * 2 + (lane_id % 2);

                // LDS 地址：当线程从共享内存（LDS）读取数据进行计算时，它应该读哪里
                // weight_lds_addr 对应块内的 'y' (通道) 维度
                int weight_lds_addr = (warp_id / 2) * 32 + mma_tid_y * 4;
                // gradoutput_lds_addr 对应块内的 'x' (空间) 维度
                int gradoutput_lds_addr = (warp_id % 2) * 64 + mma_tid_x * 4;

                // 全局坐标基址：线程的局部身份映射回显存中的真实数据索引
                // x: 空间索引基址 (像素索引)
                int x_coord = bx * TILE_N + gradoutput_lds_addr;
                // y: 通道索引基址
                int y_coord = by * TILE_M + weight_lds_addr;
                // z: 批次索引
                int z_coord = bz;

                // 用于全局加载 (Ldg) 的寄存器
                T weight_ldg_reg[4];
                T gradoutput_ldg_reg[4];

                // 用于坐标的寄存器
                int posOh_ori[4];
                int posOw_ori[4];
                long long base_spatial_offset[4];

// 预计算 GradInput 的空间坐标 (h, w):预计算空间坐标，定义张量步长以及共享内存布局
// 匹配 CUDA 逻辑: posOh = ((idx) / w) - (r - 1 - p);
                int idx0 = bx * TILE_N + lane_id;
                int idx0_oh = idx0 / w;
                int idx0_ow = idx0 - idx0_oh * w;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    int curOh = idx0_oh - (r - 1 - p);
                    int curOw = idx0_ow - (s - 1 - q);
                    posOh_ori[i] = curOh;
                    posOw_ori[i] = curOw;
                    base_spatial_offset[i] = (long long)curOh * ow + curOw;

                    if (i < 3)
                    {
                        idx0_ow += 32;
                        if (idx0_ow >= w)
                        {
                            int carry = idx0_ow / w;
                            idx0_ow -= carry * w;
                            idx0_oh += carry;
                        }
                    }
                }

                // 偏移量
                // weight: NCHW [OutC][InC][R][S]
                // CUDA: weiCOffset = r * s; weiKOffset = c * r * s;

                int weiCOffset = r * s;
                int weiKOffset = c * r * s;

                // GradOutput: NCHW [N][K][Oh][Ow]
                int outKOffset = oh * ow;
                int outOffset = z_coord * k * oh * ow;

                // 我们需要当前块的输入通道起点
                int weiC = (by * TILE_M + tx / 8 * 4);

                // STS 地址 (存储到共享内存) - 使用136避免bank冲突
                int weight_sts_addr = (tx % 8) * 136 + (tx / 8) * 4;
                constexpr int GO_STRIDE_K = (TILE_N <= 64) ? 64 : 128;
                int gradoutput_sts_addr = (tx / 32) * GO_STRIDE_K + (tx % 32);

                constexpr int GO_STAGE_STRIDE = 8 * GO_STRIDE_K;
                constexpr int WEI_STAGE_STRIDE = 8 * 136;
                int lds_read_stage = 0;
                int lds_write_stage = 1;

                // 向量化类型定义 (用于合并内存访问)
                using float4 = ::sycl::vec<float, 4>;

                // 用于计算的寄存器
                T weight_frag[8];
                T gradoutput_frag[8];
                T gradinput_frag[8][8];

#pragma unroll
                for (int i = 0; i < 8; ++i)
                {
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                    {
                        gradinput_frag[i][j] = 0.0f;
                    }
                }

                // 2. 主循环 - 软件流水线

                // 循环遍历 (OutC * Kh * Kw)
                int total_krs = r * s * k;
                int rs_size = r * s;

                // --- 序幕: 加载第一个块 (krs = 0) ---
                int krs = 0;

                // 增量坐标更新的追踪器 (Trackers)
                // 权重加载追踪器
                int w_trk_curK = 0;
                int w_trk_rs = tx % 8; // 假设 krs 从 0 开始
                while (w_trk_rs >= rs_size)
                {
                    w_trk_rs -= rs_size;
                    w_trk_curK++;
                }

                // GradOutput 加载追踪器
                int go_trk_flat = tx / 32;
                int go_trk_curK = 0;
                int go_trk_r = 0;
                int go_trk_s = 0;

                {
                    go_trk_curK = go_trk_flat / rs_size;
                    int rem = go_trk_flat % rs_size;
                    go_trk_r = rem / s;
                    go_trk_s = rem % s;
                }
                // ----------------------------------------------------------------------
                // 序幕: 加载第一个块 (krs = 0) - 优化版本
                // ----------------------------------------------------------------------

                // 预先计算边界掩码，避免重复判断
                bool weight_valid = (long long)(krs + tx % 8) < total_krs;

                {
// 加载权重 -  (如果地址对齐)
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        if (weight_valid)
                        {
                            long long w_idx = (long long)w_trk_curK * weiKOffset + (long long)(weiC + i) * weiCOffset + w_trk_rs;
                            weight_ldg_reg[i] = weight[w_idx];
                        }
                        else
                        {
                            weight_ldg_reg[i] = 0.0f;
                        }
                    }

                    // 加载 GradOutput - 预计算基址减少重复运算
                    bool go_valid = (long long)go_trk_flat < total_krs;
                    long long dynamic_spatial = (long long)go_trk_r * ow + go_trk_s;
                    long long go_base_offset = (long long)go_trk_curK * outKOffset + dynamic_spatial;

#pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        long long outOffsetTmp = go_base_offset + base_spatial_offset[i];

                        int curOh = posOh_ori[i] + go_trk_r;
                        int curOw = posOw_ori[i] + go_trk_s;

                        if (go_valid && curOh >= 0 && curOw >= 0 && curOw < ow && curOh < oh)
                        {
                            gradoutput_ldg_reg[i] = grad_output[outOffset + outOffsetTmp];
                        }
                        else
                        {
                            gradoutput_ldg_reg[i] = 0.0f;
                        }
                    }

// 存储到共享内存
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        smem_weight[lds_read_stage * WEI_STAGE_STRIDE + weight_sts_addr + i] = weight_ldg_reg[i];
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        smem_grad_output[lds_read_stage * GO_STAGE_STRIDE + gradoutput_sts_addr + i * 32] = gradoutput_ldg_reg[i];
                    }
                    item.barrier(::sycl::access::fence_space::local_space);
                }

                // --- 主循环 -  (双缓冲 + 软件流水线) ---
                {
                    const bool is_1x1 = (r == 1 && s == 1);

                    if (is_1x1)
                    {
                        for (; krs < total_krs; krs += 8)
                        {
#pragma unroll
                            for (int subkrs = 0; subkrs < 8; ++subkrs)
                            {
                                int offset_w = lds_read_stage * WEI_STAGE_STRIDE + weight_lds_addr + subkrs * 136;
                                int offset_g = lds_read_stage * GO_STAGE_STRIDE + gradoutput_lds_addr + subkrs * GO_STRIDE_K;

#pragma unroll
                                for (int i = 0; i < 4; ++i)
                                {
                                    weight_frag[i] = smem_weight[offset_w + i];
                                    weight_frag[i + 4] = smem_weight[offset_w + i + 16];
                                }
#pragma unroll
                                for (int i = 0; i < 4; ++i)
                                {
                                    gradoutput_frag[i] = smem_grad_output[offset_g + i];
                                    gradoutput_frag[i + 4] = smem_grad_output[offset_g + i + 32];
                                }

#pragma unroll
                                for (int i = 0; i < 8; ++i)
                                {
#pragma unroll
                                    for (int j = 0; j < 8; ++j)
                                    {
                                        gradinput_frag[i][j] += weight_frag[i] * gradoutput_frag[j];
                                    }
                                }
                            }

                            // 1x1 时 rs 恒为 0，直接更新 K 追踪器。
                            w_trk_curK += 8;
                            w_trk_rs = 0;
                            go_trk_curK += 8;

                            bool next_weight_valid = (long long)(krs + 8 + tx % 8) < total_krs;
                            bool next_go_valid = (long long)(krs + 8 + go_trk_flat) < total_krs;
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                            {
                                if (next_weight_valid)
                                {
                                    long long w_idx = (long long)w_trk_curK * weiKOffset + (long long)(weiC + i) * weiCOffset + w_trk_rs;
                                    weight_ldg_reg[i] = weight[w_idx];
                                }
                                else
                                {
                                    weight_ldg_reg[i] = 0.0f;
                                }
                            }

                            long long go_base_offset = (long long)go_trk_curK * outKOffset;

#pragma unroll
                            for (int i = 0; i < 4; ++i)
                            {
                                long long outOffsetTmp = go_base_offset + base_spatial_offset[i];

                                int curOh = posOh_ori[i];
                                int curOw = posOw_ori[i];

                                if (next_go_valid && curOh >= 0 && curOw >= 0 && curOw < ow && curOh < oh)
                                {
                                    gradoutput_ldg_reg[i] = grad_output[outOffset + outOffsetTmp];
                                }
                                else
                                {
                                    gradoutput_ldg_reg[i] = 0.0f;
                                }
                            }

#pragma unroll
                            for (int i = 0; i < 4; ++i)
                            {
                                smem_weight[lds_write_stage * WEI_STAGE_STRIDE + weight_sts_addr + i] = weight_ldg_reg[i];
                            }
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                            {
                                smem_grad_output[lds_write_stage * GO_STAGE_STRIDE + gradoutput_sts_addr + i * 32] = gradoutput_ldg_reg[i];
                            }

                            item.barrier(::sycl::access::fence_space::local_space);

                            int stage_tmp = lds_read_stage;
                            lds_read_stage = lds_write_stage;
                            lds_write_stage = stage_tmp;
                        }
                    }
                    else
                    {
                        for (; krs < total_krs; krs += 8)
                        {
#pragma unroll
                            for (int subkrs = 0; subkrs < 8; ++subkrs)
                            {
                                int offset_w = lds_read_stage * WEI_STAGE_STRIDE + weight_lds_addr + subkrs * 136;
                                int offset_g = lds_read_stage * GO_STAGE_STRIDE + gradoutput_lds_addr + subkrs * GO_STRIDE_K;

#pragma unroll
                                for (int i = 0; i < 4; ++i)
                                {
                                    weight_frag[i] = smem_weight[offset_w + i];
                                    weight_frag[i + 4] = smem_weight[offset_w + i + 16];
                                }
#pragma unroll
                                for (int i = 0; i < 4; ++i)
                                {
                                    gradoutput_frag[i] = smem_grad_output[offset_g + i];
                                    gradoutput_frag[i + 4] = smem_grad_output[offset_g + i + 32];
                                }

#pragma unroll
                                for (int i = 0; i < 8; ++i)
                                {
#pragma unroll
                                    for (int j = 0; j < 8; ++j)
                                    {
                                        gradinput_frag[i][j] += weight_frag[i] * gradoutput_frag[j];
                                    }
                                }
                            }

                            w_trk_rs += 8;
                            while (w_trk_rs >= rs_size)
                            {
                                w_trk_rs -= rs_size;
                                w_trk_curK++;
                            }

                            go_trk_s += 8;
                            while (go_trk_s >= s)
                            {
                                go_trk_s -= s;
                                go_trk_r++;
                            }
                            while (go_trk_r >= r)
                            {
                                go_trk_r -= r;
                                go_trk_curK++;
                            }

                            bool next_weight_valid = (long long)(krs + 8 + tx % 8) < total_krs;
                            bool next_go_valid = (long long)(krs + 8 + go_trk_flat) < total_krs;
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                            {
                                if (next_weight_valid)
                                {
                                    long long w_idx = (long long)w_trk_curK * weiKOffset + (long long)(weiC + i) * weiCOffset + w_trk_rs;
                                    weight_ldg_reg[i] = weight[w_idx];
                                }
                                else
                                {
                                    weight_ldg_reg[i] = 0.0f;
                                }
                            }

                            long long dynamic_spatial = (long long)go_trk_r * ow + go_trk_s;
                            long long go_base_offset = (long long)go_trk_curK * outKOffset + dynamic_spatial;

#pragma unroll
                            for (int i = 0; i < 4; ++i)
                            {
                                long long outOffsetTmp = go_base_offset + base_spatial_offset[i];

                                int curOh = posOh_ori[i] + go_trk_r;
                                int curOw = posOw_ori[i] + go_trk_s;

                                if (next_go_valid && curOh >= 0 && curOw >= 0 && curOw < ow && curOh < oh)
                                {
                                    gradoutput_ldg_reg[i] = grad_output[outOffset + outOffsetTmp];
                                }
                                else
                                {
                                    gradoutput_ldg_reg[i] = 0.0f;
                                }
                            }

#pragma unroll
                            for (int i = 0; i < 4; ++i)
                            {
                                smem_weight[lds_write_stage * WEI_STAGE_STRIDE + weight_sts_addr + i] = weight_ldg_reg[i];
                            }
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                            {
                                smem_grad_output[lds_write_stage * GO_STAGE_STRIDE + gradoutput_sts_addr + i * 32] = gradoutput_ldg_reg[i];
                            }

                            item.barrier(::sycl::access::fence_space::local_space);

                            int stage_tmp = lds_read_stage;
                            lds_read_stage = lds_write_stage;
                            lds_write_stage = stage_tmp;
                        }
                    }
                }

                // ----------------------------------------------------------------------
                // 3. 存储到全局内存 
                // ----------------------------------------------------------------------
                long long batch_offset = (long long)z_coord * c * h * w;
                int hw_limit = h * w;
                bool is_beta_zero = (beta == (T)0);

                // 预计算常量减少重复运算
                int y_base = y_coord;
                int x_base = x_coord;

                // 大块数据多数处于有效范围，优先走无边界判断的快路径。
                bool interior_tile = (x_base + 35 < hw_limit) && (y_base + 19 < c);

                if (interior_tile)
                {
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        int y_final = y_base + i;
                        int y_final_2 = y_final + 16;

#pragma unroll
                        for (int j = 0; j < 4; ++j)
                        {
                            int x_final = x_base + j;
                            int x_final_2 = x_final + 32;

                            long long gi_idx_00 = batch_offset + (long long)y_final * hw_limit + x_final;
                            long long gi_idx_01 = batch_offset + (long long)y_final * hw_limit + x_final_2;
                            long long gi_idx_10 = batch_offset + (long long)y_final_2 * hw_limit + x_final;
                            long long gi_idx_11 = batch_offset + (long long)y_final_2 * hw_limit + x_final_2;

                            T result_00 = gradinput_frag[i][j] * alpha;
                            T result_01 = gradinput_frag[i][j + 4] * alpha;
                            T result_10 = gradinput_frag[i + 4][j] * alpha;
                            T result_11 = gradinput_frag[i + 4][j + 4] * alpha;

                            if (is_beta_zero)
                            {
                                grad_input[gi_idx_00] = result_00;
                                grad_input[gi_idx_01] = result_01;
                                grad_input[gi_idx_10] = result_10;
                                grad_input[gi_idx_11] = result_11;
                            }
                            else
                            {
                                grad_input[gi_idx_00] = result_00 + grad_input[gi_idx_00] * beta;
                                grad_input[gi_idx_01] = result_01 + grad_input[gi_idx_01] * beta;
                                grad_input[gi_idx_10] = result_10 + grad_input[gi_idx_10] * beta;
                                grad_input[gi_idx_11] = result_11 + grad_input[gi_idx_11] * beta;
                            }
                        }
                    }
                    return;
                }

#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    int y_final = y_base + i;
                    int y_final_2 = y_final + 16;
                    bool y_valid = (y_final < c);
                    bool y2_valid = (y_final_2 < c);

#pragma unroll
                    for (int j = 0; j < 4; ++j)
                    {
                        int x_final = x_base + j;
                        int x_final_2 = x_final + 32;

                        // 元素 0,0
                        if (x_final < hw_limit && y_valid)
                        {
                            long long gi_idx = batch_offset + (long long)y_final * hw_limit + x_final;
                            T result = gradinput_frag[i][j] * alpha;
                            grad_input[gi_idx] = is_beta_zero ? result : (result + grad_input[gi_idx] * beta);
                        }

                        // 元素 0,1 (+32 空间)
                        if (x_final_2 < hw_limit && y_valid)
                        {
                            long long gi_idx = batch_offset + (long long)y_final * hw_limit + x_final_2;
                            T result = gradinput_frag[i][j + 4] * alpha;
                            grad_input[gi_idx] = is_beta_zero ? result : (result + grad_input[gi_idx] * beta);
                        }

                        // 元素 1,0 (+16 通道)
                        if (x_final < hw_limit && y2_valid)
                        {
                            long long gi_idx = batch_offset + (long long)y_final_2 * hw_limit + x_final;
                            T result = gradinput_frag[i + 4][j] * alpha;
                            grad_input[gi_idx] = is_beta_zero ? result : (result + grad_input[gi_idx] * beta);
                        }

                        // 元素 1,1 (+16 通道, +32 空间)
                        if (x_final_2 < hw_limit && y2_valid)
                        {
                            long long gi_idx = batch_offset + (long long)y_final_2 * hw_limit + x_final_2;
                            T result = gradinput_frag[i + 4][j + 4] * alpha;
                            grad_input[gi_idx] = is_beta_zero ? result : (result + grad_input[gi_idx] * beta);
                        }
                    }
                }
            }

            /**
             * @brief 根据输入维度选择最优tile配置
             * @return {tile_m, tile_n, threads_per_block}
             */
            struct TileConfig
            {
                int tile_m;//通道方向的分块大小
                int tile_n;//空间维度的分块大小（H*W）
                int threads;//一个block中的线程数量
            };

            TileConfig parseForcedTileFromEnv()//手动指定tile配置，如果没有设置就返回{0,0,0}表示不强制使用某个配置，由程序自动选择
            {
                const char *forced = std::getenv("XHCL_BWD_FORCE_TILE");
                if (forced == nullptr)
                {
                    return {0, 0, 0};
                }

                if (std::strcmp(forced, "64x64") == 0)
                {
                    return {64, 64, 256};
                }
                if (std::strcmp(forced, "64x128") == 0)
                {
                    return {64, 128, 256};
                }
                if (std::strcmp(forced, "128x64") == 0)
                {
                    return {128, 64, 256};
                }
                if (std::strcmp(forced, "128x128") == 0)
                {
                    return {128, 128, 256};
                }
                if (std::strcmp(forced, "128x256") == 0)
                {
                    return {128, 256, 256};
                }

                return {0, 0, 0};
            }

            TileConfig selectOptimalTileConfig(int c_in, int spatial_size)
            {
                TileConfig forced = parseForcedTileFromEnv();
                if (forced.tile_m != 0)
                {
                    return forced;
                }

                // 共享内存限制检查（保守估计48KB）
                const int MAX_SMEM_KB = 48;

                // 分档策略（去掉 256 宽度路径）：
                // 1) 特别小的特征图且通道少，用 64x64 减少闲置线程
                if (spatial_size <= 64 && c_in <= 64)
                {
                    return {64, 64, 256};
                }

                // 2) 小/中等空间且通道较少，拉宽 X 方向提升并行度
                if (spatial_size <= 128 && c_in <= 96)
                {
                    return {64, 128, 256};
                }

                // 3) 通道多但空间不大，拉高 Y 方向
                if (spatial_size <= 128 && c_in > 160)
                {
                    return {128, 64, 256};
                }

                // 4) 其他情况（大空间或中等通道）使用平衡的 128x128
                return {128, 128, 256};
            }

            void im2col_gemm_backward_data_fp32_tiled(xhcl::handle &handle,
                                                      ::sycl::buffer<float> *grad_output_buf,
                                                      ::sycl::buffer<float> *filter_buf,
                                                      ::sycl::buffer<float> *grad_input_buf,
                                                      xhcl::cnn::conv_params &params, void *alpha,
                                                      void *beta)
            {
                auto queue = static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

                float alpha_val = (alpha != nullptr) ? *static_cast<float *>(alpha) : 1.0f;
                float beta_val = (beta != nullptr) ? *static_cast<float *>(beta) : 0.0f;

                int n = params.n;
                int c_in = params.c_in;
                int c_out = params.c_out;
                int in_h = params.in_h;
                int in_w = params.in_w;
                int out_h = params.out_h;
                int out_w = params.out_w;
                int k_h = params.k_h;
                int k_w = params.k_w;
                int h_pad = params.h_pad;
                int w_pad = params.w_pad;
                int h_stride = params.h_stride;
                int w_stride = params.w_stride;
                int h_dilation = 1;
                int w_dilation = 1;

                int total_spatial = in_h * in_w;

                // 动态选择最优tile配置
                TileConfig config = selectOptimalTileConfig(c_in, total_spatial);//根据C_in和空间大小选择分块策略
                int TILE_M = config.tile_m;
                int TILE_N = config.tile_n;
                int threads = config.threads;

                // Grid 设置逻辑 (网格划分) - 动态tile大小
                // --------------------------------------------------------
                // 为了并行计算，我们将结果矩阵 (GradInput) 视为一个巨大的二维平面，
                // 并将其切分成若干个 TILE_M x TILE_N 的小方块 (Tile)，每个 Block 负责计算一块。
                //
                // 1. 横向切分 (BlockX): 负责 空间维度 (H*W)
                //    blockx = 总像素数 / TILE_N (向上取整)
                //
                // 2. 纵向切分 (BlockY): 负责 通道维度 (Cin)
                //    blocky = 总通道数 / TILE_M (向上取整)
                //
                // 动态调整使得小特征图不会产生大量闲置线程，大特征图能充分利用计算资源
                // --------------------------------------------------------
                size_t blockx = (total_spatial + TILE_N - 1) / TILE_N; // 每个blockx负责 TILE_N 个像素点,向上取整看看需要多少块
                size_t blocky = (c_in + TILE_M - 1) / TILE_M;          // blocky 数量 (通道)
                size_t blockz = n;                                     // blockz 数量 (批次)
                ::sycl::range<3> local_range(1, 1, threads);
                ::sycl::range<3> global_range(blockz, blocky, blockx * threads);

                // Lambda dispatcher - 根据配置调用对应的kernel实例
                auto dispatch_kernel = [&](auto tile_m_const, auto tile_n_const, auto spec7_const)
                {
                    constexpr int TM = decltype(tile_m_const)::value;
                    constexpr int TN = decltype(tile_n_const)::value;
                    constexpr bool SPEC7 = decltype(spec7_const)::value;

                    // 计算共享内存大小 - 动态适配
                    constexpr int GO_STRIDE = (TN <= 64) ? 64 : 128;
                    int smem_grad_out_size = 2 * 8 * GO_STRIDE;
                    int smem_weight_size = 2 * 8 * 136;

                    queue->submit([&](::sycl::handler &cgh)
                                  {
          auto acc_grad_out = grad_output_buf->get_access<::sycl::access::mode::read>(cgh);
          auto acc_filter = filter_buf->get_access<::sycl::access::mode::read>(cgh);
          auto acc_grad_in = grad_input_buf->get_access<::sycl::access::mode::read_write>(cgh);
          
          ::sycl::local_accessor<float, 1> smem_grad_out(::sycl::range<1>(smem_grad_out_size), cgh);
          ::sycl::local_accessor<float, 1> smem_weight(::sycl::range<1>(smem_weight_size), cgh);
          
          cgh.parallel_for(
              ::sycl::nd_range<3>(global_range, local_range),
              [=](::sycl::nd_item<3> item) [[intel::kernel_args_restrict]] {
                  implicit_gemm_nchw_tiled_kernel<float, TM, TN, SPEC7>(
                      item,
                      acc_grad_out.get_multi_ptr<::sycl::access::decorated::no>().get(),
                      acc_filter.get_multi_ptr<::sycl::access::decorated::no>().get(),
                      acc_grad_in.get_multi_ptr<::sycl::access::decorated::no>().get(),
                      smem_grad_out, smem_weight,
                      n, c_in, in_h, in_w,
                      c_out,
                      k_h, k_w,
                      out_h, out_w,
                      h_pad, w_pad,
                      h_stride, w_stride,
                      h_dilation, w_dilation,
                      alpha_val, beta_val
                  );
              }); });
                };

                // 编译期dispatch到具体的kernel实例
                using std::integral_constant;
                constexpr auto spec7_false = integral_constant<bool, false>{};
                if (TILE_M == 64 && TILE_N == 64)
                {
                    dispatch_kernel(integral_constant<int, 64>{}, integral_constant<int, 64>{}, spec7_false);
                }
                else if (TILE_M == 64 && TILE_N == 128)
                {
                    dispatch_kernel(integral_constant<int, 64>{}, integral_constant<int, 128>{}, spec7_false);
                }
                else if (TILE_M == 128 && TILE_N == 64)
                {
                    dispatch_kernel(integral_constant<int, 128>{}, integral_constant<int, 64>{}, spec7_false);
                }
                else if (TILE_M == 128 && TILE_N == 256)
                {
                    dispatch_kernel(integral_constant<int, 128>{}, integral_constant<int, 256>{}, spec7_false);
                }
                else
                { // 默认 128x128
                    dispatch_kernel(integral_constant<int, 128>{}, integral_constant<int, 128>{}, spec7_false);
                }

            }

        } // namespace cnn_base
    } // namespace cnn
} // namespace xhcl

#endif 

