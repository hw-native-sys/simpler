/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */
#include <pto/pto-inst.hpp>
#include <wse/group.h>
#include <wse/pipe_sync.h>

namespace mhc_ref {

using BF = __bf16;

// ---- 模型与部署形状（部署表 D103–D106 口径）----
constexpr unsigned kTokenCount = 8;     // 4 PE × 每 PE 2 token
constexpr unsigned kStreamCount = 4;    // hc_mult：残差流路数
constexpr unsigned kHiddenSize = 5120;   // 每路宽度（args.dim）
constexpr unsigned kTileWidth = 32;     // VEC tile 处理宽度 = 全算子的列块粒度
constexpr unsigned kMixCount = 24;       // (2+hc)·hc 个系数投影

// 每 token 的 32 个统计槽：[0..23] mixes、[24] z²、[25] y²、[26..31] padding。
constexpr unsigned kStatSlots = 32;                       // 统计区宽度
constexpr unsigned kStatMixes = 0;                         // [0..23] mixes 部分和段起点
constexpr unsigned kStatSumSqZ = 24;                        // Σ(z²) 下标
constexpr unsigned kStatSumSqY = 25;                        // Σ(y²) 下标
constexpr float kRmsEpsilon = 1e-20f;       // rsqrt 分母 eps（与 ffn128 一致；CANN 融合算子为 1e-6，数值影响可忽略）
constexpr float kSinkhornEpsilon = 1e-6f;  // sigmoid 后所加 eps 与 sinkhorn 分母 eps（与 CANN/HF 一致）
constexpr unsigned kSinkhornPasses = 20;   // sinkhorn 交替归一化轮数
// owner block 数：5120 列均分给 80 个 block（每 block 64 列），
//   120 个物理 Core 中，80 个参与计算。
constexpr unsigned kOwnerCount = 80;
constexpr unsigned kColumnCount = 64;

// ---- tile 基础件 ----
// CubeM32 layout：M32 cell = 32 行 × 1 列 = 128 B。
// 数据按列向量排列：32 个元素排在 cell 的 32 行（1 个 cell，32 lane 全有效）。
// pto::TLOAD/pto::TSTORE 自动做 ND2M32/M322ND 转换（SRAM 侧 pto::RowMajor 连续排列）。
// 全局视图使用连续的 C 行 × 1 列。
template <class T, unsigned C>
using TileRow = pto::Tile<pto::Location::Vec, T, 32, 1, pto::BLayout::CubeM32, C, 1>;
template <class T, unsigned C>
using GlobalRow = pto::global_tensor<T, pto::RowMajor<C, 1>>;
// 单值标量中转 tile：32 行 × 1 列 = 1 cell，valid 1 行 × 1 列
using ScalarSlot = pto::Tile<pto::Location::Vec, float, 32, 1, pto::BLayout::CubeM32, 1, 1>;

// 标量借 tile 单值原语：写 scratch → pto::TLOAD → 特殊函数 → pto::TSTORE → volatile 读回。
// 标量平方根使用向量特殊函数单元。
static float tile_sqrt(float x, float *scratch) {
    *scratch = x;
    GlobalRow<float, 1> mem(scratch);
    ScalarSlot a, b;
    pto::TLOAD(a, mem);
    pto::TSQRT(b, a);
    pto::TSTORE(mem, b);
    pipe_sync();
    return *reinterpret_cast<volatile float *>(scratch);
}

// CubeM32 是 C 行 × 1 列，沿行求和正好是 pto::TCOLSUM：只写回 1 个 FP32，
// 不再把 32 个值落 SRAM 再标量累加。
template <unsigned C>
static float tile_row_sum(TileRow<float, C> &v, float *scratch) {
    ScalarSlot total;
    GlobalRow<float, 1> dest(scratch);
    pto::TCOLSUM(total, v);
    pto::TSTORE(dest, total);
    pipe_sync();
    return *reinterpret_cast<volatile float *>(scratch);
}

static void clear_contribution_row(float *stats_row) {
    TileRow<float, kTileWidth> zero;
    pto::TEXPANDS(zero, 0.f);
    GlobalRow<float, kTileWidth> dest(stats_row);
    pto::TSTORE(dest, zero);
}

// 一条输入流 × 标量：BF16 读入 → FP32 → 乘系数（pto::TMULS 广播）
static void scale_input_stream(BF *source, float weight, TileRow<float, kTileWidth> &result) {
    GlobalRow<BF, kTileWidth> memory(source);
    TileRow<BF, kTileWidth> raw;
    TileRow<float, kTileWidth> value;
    pto::TLOAD(raw, memory);
    pto::TCVT<pto::LINX_RNE>(value, raw);
    pto::TMULS(result, value, weight);
}

// 本核列块阶段的两个统计量部分和（跨块累加后进统计行 [24]/[25]）
struct LocalSums {
    float sum_sq_z_flat;  // Σ(z²)：4 路全上取后的平方和（flat=20480 分母）
    float sum_sq_y;       // Σ(y²)：hc_pre 输出（5120 分母）
};

// ③ hc_pre 的一个 32 列块 + 统计量部分和：
//   y[block..] = Σ_ch pre_prev[ch]·Z[ch][block..]
// 精度路径与源码一致：FP32 求和 → pto::TCVT 舍 BF16 落地 → 再上取算 y²
//（双舍入语义：统计读的是存储值）；z² 用 4 路上取后的平方和。
// 累加配对序与 ffn128/mix_chunk 一致。
static void hc_pre_tile(BF *z, unsigned block, unsigned stream_stride, const float *mix_coefficients,
                 BF *y_block, float *scratch, LocalSums &sums) {
    TileRow<BF, kTileWidth> z_raw0, z_raw1, z_raw2, z_raw3, y_bf16;
    TileRow<float, kTileWidth> x0, x1, x2, x3, weighted0, weighted1, weighted2, weighted3;
    TileRow<float, kTileWidth> sum01, sum012, y_fp32, y_upcast, y_squared;
    GlobalRow<BF, kTileWidth> source0(z + block), source1(z + stream_stride + block),
        source2(z + 2 * stream_stride + block), source3(z + 3 * stream_stride + block),
        y_dest(y_block);
    pto::TLOAD(z_raw0, source0);
    pto::TLOAD(z_raw1, source1);
    pto::TLOAD(z_raw2, source2);
    pto::TLOAD(z_raw3, source3);
    pto::TCVT<pto::LINX_RNE>(x0, z_raw0);
    pto::TCVT<pto::LINX_RNE>(x1, z_raw1);
    pto::TCVT<pto::LINX_RNE>(x2, z_raw2);
    pto::TCVT<pto::LINX_RNE>(x3, z_raw3);
    // y = Σ_ch pre_prev[ch]·x[ch]（pre_prev 在 mix_coefficients[0..3]）
    pto::TMULS(weighted0, x0, mix_coefficients[0]);
    pto::TMULS(weighted1, x1, mix_coefficients[1]);
    pto::TMULS(weighted2, x2, mix_coefficients[2]);
    pto::TMULS(weighted3, x3, mix_coefficients[3]);
    pto::TADD(sum01, weighted0, weighted1);
    pto::TADD(sum012, sum01, weighted2);
    pto::TADD(y_fp32, sum012, weighted3);
    // 落 BF16，再上取算 y²（统计读存储值）
    pto::TCVT<pto::LINX_RNE>(y_bf16, y_fp32);
    pto::TSTORE(y_dest, y_bf16);
    pto::TCVT<pto::LINX_RNE>(y_upcast, y_bf16);
    pto::TMUL(y_squared, y_upcast, y_upcast);
    sums.sum_sq_y += tile_row_sum<kTileWidth>(y_squared, scratch);
    // Σ(z²)：4 路各自平方后 (x0²+x1²)+(x2²+x3²)
    TileRow<float, kTileWidth> sq0, sq1, sq2, sq3, sq01, sq23, sq_all;
    pto::TMUL(sq0, x0, x0);
    pto::TMUL(sq1, x1, x1);
    pto::TMUL(sq2, x2, x2);
    pto::TMUL(sq3, x3, x3);
    pto::TADD(sq01, sq0, sq1);
    pto::TADD(sq23, sq2, sq3);
    pto::TADD(sq_all, sq01, sq23);
    sums.sum_sq_z_flat += tile_row_sum<kTileWidth>(sq_all, scratch);
}


// ② mixes 全量 GEMM（M-split）：每个 PE 独立做完整 [M=8, K=4*width, N=32] GEMM。
//   A = z[token][stream*64+col]（BF16，行距 4*width=256，z 天然 [8][256] 布局），
//   B = 全量权重 [4 流][64][32] = [256][32]（FP32，4 PE 共享、冗余读）。
//   K=256 分 4 次 pto::TMATMUL 累加（K tile=64），每 PE 产出完整 [8][32]，
//   4 个 PE 冗余计算，每个 PE 使用独立输出缓冲并提取自己的 token。
template <unsigned KTile, unsigned KTotal, unsigned InputStride>
static void cube_mixes_full(const BF *z_all, const float *packed_weights,
                             float *stats_out) {
    static_assert(KTotal % KTile == 0);
    constexpr auto opt = pto::fixp::Options<pto::FixpAttr::keep_acc()>{};
    pto::CubeTileM32<BF, 8, KTile> a;
    pto::CubeTileN8<float, KTile, 32> b;
    pto::CubeAccumulatorM32<float, 8, 32> acc, next;
    auto *previous = &acc;
    auto *destination = &next;
    pto::global_tensor<BF, pto::RowMajor<8, KTile, InputStride>> x0(const_cast<BF *>(z_all));
    pto::global_tensor<float, pto::RowMajor<KTile, 32>> w0(const_cast<float *>(packed_weights));
    pto::TLOAD(a, x0);
    pto::TLOAD(b, w0);
    pto::TMATMUL(acc, a, b, opt.raw_acc());
    for (unsigned k = KTile; k < KTotal; k += KTile) {
        pto::global_tensor<BF, pto::RowMajor<8, KTile, InputStride>> ak(const_cast<BF *>(z_all + k));
        pto::global_tensor<float, pto::RowMajor<KTile, 32>> bk(const_cast<float *>(packed_weights + k * 32));
        pto::TLOAD(a, ak);
        pto::TLOAD(b, bk);
        pto::TMATMUL_ACC(*destination, *previous, a, b, opt.raw_acc().acc_hint());
        auto *tmp = previous;
        previous = destination;
        destination = tmp;
    }
    pto::global_tensor<float, pto::RowMajor<8, 32>> dst(stats_out);
    pto::TSTORE(dst, *previous);
}

// ffn_norm 的一个 32 列块：y（BF16，本核 norm 缓冲）→ FP32 → ×rsqrt → ×gamma → BF16。
// 原地读写：source 与 dest 是同一段列。各核只处理本核列段。
// 由任务 4 的 AllGather 拼接。
static void normalize_tile(const BF *y_block, BF *gamma_block, float inv_rms, BF *dst_block,
                   float *scratch) {
    (void)scratch;
    TileRow<BF, kTileWidth> y_raw, gamma_raw, out_bf16;
    TileRow<float, kTileWidth> y_fp32, gamma_fp32, scaled, product;
    GlobalRow<const BF, kTileWidth> source(y_block);
    GlobalRow<BF, kTileWidth> gamma_source(gamma_block), dest(dst_block);
    pto::TLOAD(y_raw, source);
    pto::TCVT<pto::LINX_RNE>(y_fp32, y_raw);
    pto::TLOAD(gamma_raw, gamma_source);
    pto::TCVT<pto::LINX_RNE>(gamma_fp32, gamma_raw);
    pto::TMULS(scaled, y_fp32, inv_rms);
    pto::TMUL(product, scaled, gamma_fp32);
    pto::TCVT<pto::LINX_RNE>(out_bf16, product);
    pto::TSTORE(dest, out_bf16);
}

// 每行四个有效系数。
using Vec4c = pto::Tile<pto::Location::Vec, float, 32, 1, pto::BLayout::CubeM32, 4, 1>;   // 4 lane
using G4c = GlobalRow<float, 4>;

// 4 lane 标量行归约，与原始加法顺序一致。
static float vec4c_sum(Vec4c &v, float *scratch) {
    G4c mem(scratch);
    pto::TSTORE(mem, v);
    pipe_sync();
    return scratch[0] + scratch[1] + scratch[2] + scratch[3];
}
static float vec4c_max(Vec4c &v, float *scratch) {
    G4c mem(scratch);
    pto::TSTORE(mem, v);
    pipe_sync();
    float m = scratch[0];
    for (unsigned i = 1; i < 4; i++)
        if (scratch[i] > m) m = scratch[i];
    return m;
}

// dst = num / (1 + exp(-z))，逐 lane（num = 1.0 / 2.0）
static void sigmoid4(Vec4c &dst, Vec4c &z, float num, Vec4c &one) {
    Vec4c neg, e, den, numv;
    pto::TMULS(neg, z, -1.f);
    pto::TEXP(e, neg);
    pto::TADD(den, e, one);        // 1 + exp(-z)
    pto::TMULS(numv, one, num);
    pto::TDIV(dst, numv, den);
}

// Sinkhorn 由四个行 pto::Tile 表示；列归约使用逐 lane 加法。
// 单行 softmax：r = exp(r - rowmax(r)) / rowsum(…) + eps     （eps 在除法后加）
static void sink_softmax_row(Vec4c &r, float *scratch) {
    float mx = vec4c_max(r, scratch);
    Vec4c mxb, d, e, sumb, t;
    pto::TEXPANDS(mxb, mx);               // 广播 max 到 4 lane
    pto::TSUB(d, r, mxb);
    pto::TEXP(e, d);
    float sum = vec4c_sum(e, scratch);
    pto::TEXPANDS(sumb, sum);              // ★ 这一步的除法不加 eps
    pto::TDIV(t, e, sumb);
    pto::TADDS(r, t, kSinkhornEpsilon);    // ★ eps 在除法之后加
}

// 单行归一化：r /= (rowsum(r) + eps)     （eps 在分母）
static void sink_row_norm1(Vec4c &r, float *scratch) {
    float sum = vec4c_sum(r, scratch) + kSinkhornEpsilon;
    Vec4c bcast;
    pto::TEXPANDS(bcast, sum);            // 分母（不是倒数）：与标量版 r/=(sum+eps) 一致
    pto::TDIV(r, r, bcast);               // 原地：dst 与 src0 同一 tile（见下方注）
}

// 列归一化：colsum = ((r0+r1)+r2)+r3，逐 lane 除（eps 在分母）
static void sink_col_norm4(Vec4c &r0, Vec4c &r1, Vec4c &r2, Vec4c &r3) {
    Vec4c s01, s012, csum, ce;
    pto::TADD(s01,  r0, r1);
    pto::TADD(s012, s01, r2);
    pto::TADD(csum, s012, r3);
    pto::TADDS(ce, csum, kSinkhornEpsilon);
    pto::TDIV(r0, r0, ce);                // 原地：四行各除自己那一列的和
    pto::TDIV(r1, r1, ce);
    pto::TDIV(r2, r2, ce);
    pto::TDIV(r3, r3, ce);
}

// ① 行 softmax ② 第 0 轮只做列，其后 19 轮 行→列
static void sinkhorn_rows(Vec4c &r0, Vec4c &r1, Vec4c &r2, Vec4c &r3, float *scratch) {
    sink_softmax_row(r0, scratch);
    sink_softmax_row(r1, scratch);
    sink_softmax_row(r2, scratch);
    sink_softmax_row(r3, scratch);
    sink_col_norm4(r0, r1, r2, r3);
    for (unsigned pass = 1; pass < kSinkhornPasses; ++pass) {
        sink_row_norm1(r0, scratch);
        sink_row_norm1(r1, scratch);
        sink_row_norm1(r2, scratch);
        sink_row_norm1(r3, scratch);
        sink_col_norm4(r0, r1, r2, r3);
    }
}
// ②c 归约后的系数收尾（每核冗余、全核一致）：
//   pre[j]  = sigmoid(v[j]·inv·scale[0] + bias[j]) + eps            值域 (eps, 1+eps)
//   post[j] = 2·sigmoid(v[4+j]·inv·scale[1] + bias[4+j])            值域 (0, 2)
//   comb    = v[8..24]·inv·scale[2] + bias[8..24]，随后 20 轮 Sinkhorn
// 输入 v=统计行（[0..23] 是 AllReduce 后的完整 mixes 原始值），sum_sq_z=行[24]。
//
static void finalize_coefficients(const float *v, float sum_sq_z, const float *scales, const float *bias,
                           float *scratch, float *out24) {
    // 1/rms(z)：与标量版逐位相同（1×1 tile 借 SFU）
    const float inv = 1.f / tile_sqrt(sum_sq_z * (1.f / (kStreamCount * kHiddenSize)) + kRmsEpsilon, scratch);
    float *vp = const_cast<float *>(v);
    float *bp = const_cast<float *>(bias);

    // pre[0..3]：sigmoid(((v·inv)·scale0)+bias) + eps   —— 直读 v / 直写 out24
    {
        G4c vx(vp + 0), bx(bp + 0), ox(out24 + 0);
        Vec4c vb, bb, z1, z, one, sig, sig_eps;
        pto::TEXPANDS(one, 1.f);
        pto::TLOAD(vb, vx);                 // 读 v[0..3]   = 4 float = 16 B
        pto::TLOAD(bb, bx);                 // 读 bias[0..3]= 4 float = 16 B
        pto::TMULS(z1, vb, inv);            // (v*inv)
        pto::TMULS(z, z1, scales[0]);       // 再乘 scale（保持左结合，避免换舍入）
        pto::TADD(z, z, bb);
        sigmoid4(sig, z, 1.f, one);
        pto::TADDS(sig_eps, sig, kSinkhornEpsilon);
        pto::TSTORE(ox, sig_eps);           // 写 out24[0..3] = 16 B（valid 字节，不碰 [4..]）
    }
    // post[4..7]：2·sigmoid(((v·inv)·scale1)+bias)，不加 eps
    {
        G4c vx(vp + 4), bx(bp + 4), ox(out24 + 4);
        Vec4c vb, bb, z1, z, one, sig;
        pto::TEXPANDS(one, 1.f);
        pto::TLOAD(vb, vx);                 // 读 v[4..7]    = 16 B
        pto::TLOAD(bb, bx);                 // 读 bias[4..7] = 16 B
        pto::TMULS(z1, vb, inv);
        pto::TMULS(z, z1, scales[1]);
        pto::TADD(z, z, bb);
        sigmoid4(sig, z, 2.f, one);
        pto::TSTORE(ox, sig);               // 写 out24[4..7] = 16 B
    }
    // comb[8..23]：原始 logits，**按 4 个行 tile** 读入（每行 4 float = 16 B）
    {
        G4c m0(vp + 8),  m1(vp + 12), m2(vp + 16), m3(vp + 20);
        G4c b0(bp + 8),  b1(bp + 12), b2(bp + 16), b3(bp + 20);
        Vec4c r0, r1, r2, r3;
        Vec4c t1, t2;
        // r_i = ((v_i · inv) · scale2) + bias_i   —— 两次 pto::TMULS 保持左结合
        pto::TLOAD(t1, m0); pto::TMULS(t2, t1, inv); pto::TMULS(t1, t2, scales[2]); pto::TLOAD(t2, b0); pto::TADD(r0, t1, t2);
        pto::TLOAD(t1, m1); pto::TMULS(t2, t1, inv); pto::TMULS(t1, t2, scales[2]); pto::TLOAD(t2, b1); pto::TADD(r1, t1, t2);
        pto::TLOAD(t1, m2); pto::TMULS(t2, t1, inv); pto::TMULS(t1, t2, scales[2]); pto::TLOAD(t2, b2); pto::TADD(r2, t1, t2);
        pto::TLOAD(t1, m3); pto::TMULS(t2, t1, inv); pto::TMULS(t1, t2, scales[2]); pto::TLOAD(t2, b3); pto::TADD(r3, t1, t2);
        // 20 轮 Sinkhorn：行归约走标量 SRAM 往返，elementwise 仍在 tile 里
        sinkhorn_rows(r0, r1, r2, r3, scratch);
        G4c o0(out24 + 8), o1(out24 + 12), o2(out24 + 16), o3(out24 + 20);
        pto::TSTORE(o0, r0);                // 每行 16 B，共 64 B
        pto::TSTORE(o1, r1);
        pto::TSTORE(o2, r2);
        pto::TSTORE(o3, r3);
    }
}
static void post_and_mix_ffn(BF *residual_base, BF *attention, const float *coefficients, const float *weights,
                             BF *post_z, BF *norm, float *statistics, float *scratch, float *gemm_out,
                             unsigned pe, const wse::BlockGroup &block_group) {
    const unsigned first_token = 2 * pe;
    // 保存每 token 的 Σz²/Σy²——mixes GEMM 覆盖整行 stats_row（32 槽），GEMM 后回写。
    LocalSums saved_sums[2] = {{0.f, 0.f}, {0.f, 0.f}};

    for (unsigned token = first_token; token < first_token + 2; ++token) {
        float *stats_row = statistics + kStatSlots * token;
        clear_contribution_row(stats_row);
        // 本 token 的 24 个系数（上一算子产出）：pre[0..3] | post[4..7] | comb[8..23]
        const float *mix_coefficients = coefficients + kMixCount * token;
        const unsigned input_stride = kColumnCount;
        BF *attention_row = attention + token * input_stride;
        BF *residual = residual_base + kStreamCount * token * input_stride;
        BF *z = post_z + kStreamCount * token * kColumnCount;
        LocalSums sums = {0.f, 0.f};

        for (unsigned block = 0; block < kColumnCount; block += kTileWidth) {
            // ① HC Post：保持源算子的列块、流循环和加法顺序。
            TileRow<BF, kTileWidth> post_raw;
            TileRow<float, kTileWidth> post_att;
            GlobalRow<BF, kTileWidth> attention_source(attention_row + block);
            pto::TLOAD(post_raw, attention_source);
            pto::TCVT<pto::LINX_RNE>(post_att, post_raw);
            for (unsigned out_stream = 0; out_stream < kStreamCount; ++out_stream) {
                TileRow<float, kTileWidth> a0, a1, a2, a3;
                TileRow<float, kTileWidth> sum01, sum012, sum4, weighted, output;
                // 残差混合项：4 条输入流分别乘 comb[out][in]
                scale_input_stream(residual + block, mix_coefficients[8 + out_stream], a0);
                scale_input_stream(residual + input_stride + block, mix_coefficients[12 + out_stream], a1);
                scale_input_stream(residual + 2 * input_stride + block, mix_coefficients[16 + out_stream], a2);
                scale_input_stream(residual + 3 * input_stride + block, mix_coefficients[20 + out_stream], a3);
                pto::TADD(sum01, a0, a1);
                pto::TADD(sum012, sum01, a2);
                pto::TADD(sum4, sum012, a3);
                // + post[out]·Y 展开项 → 一次舍 BF16 落地（y.type_as(x) 语义）
                pto::TMULS(weighted, post_att, mix_coefficients[4 + out_stream]);
                pto::TADD(output, weighted, sum4);
                pto::TCVT<pto::LINX_RNE>(post_raw, output);
                GlobalRow<BF, kTileWidth> z_dest(z + out_stream * kColumnCount + block);
                pto::TSTORE(z_dest, post_raw);
            }
            // --- ③ hc_pre（本块）+ 统计量部分和；y 直接落本核 norm 缓冲 ---
            BF *y_dest = norm + token * kColumnCount + block;
            hc_pre_tile(z, block, kColumnCount, mix_coefficients, y_dest, scratch, sums);
        }
        // 保存统计量——mixes GEMM 输出 [8][32] 覆盖整行 stats_row（24-31 列为零），
        // Σz²/Σy² 在 GEMM 之后回写 slot 24/25。
        saved_sums[token - first_token] = sums;
    }

    // 四个 PE 发布全部 PostZ 行后，各自执行完整投影。
    pipe_sync();
    block_group.sync();
    cube_mixes_full<64, 256, 256>(post_z, weights, gemm_out);

    // 从 GEMM 输出提取本 PE 的 2 个 token，写入 statistics（全 32 槽 tile copy，
    // slot 24-31 = GEMM 补零；Σz²/Σy² 随后回写 slot 24/25）。
    for (unsigned token = first_token; token < first_token + 2; ++token) {
        float *stats_row = statistics + kStatSlots * token;
        float *gemm_row = gemm_out + kStatSlots * token;
        TileRow<float, kTileWidth> row;
        GlobalRow<float, kTileWidth> src(gemm_row), dst(stats_row);
        pto::TLOAD(row, src);
        pto::TSTORE(dst, row);
        pipe_sync();
        stats_row[kStatSumSqZ] = saved_sums[token - first_token].sum_sq_z_flat;
        stats_row[kStatSumSqY] = saved_sums[token - first_token].sum_sq_y;
    }
    pipe_sync();
}

static void normalize_ffn_owner(float *statistics, BF *norm, BF *gamma, const float *scale,
                                const float *bias, float *ffn_coeff, float *scratch, unsigned pe) {
    const unsigned first_token = 2 * pe;
    for (unsigned token = first_token; token < first_token + 2; ++token) {
        float *stats_row = statistics + kStatSlots * token;
        const float inv_rms = 1.f / tile_sqrt(stats_row[kStatSumSqY] / kHiddenSize + kRmsEpsilon, scratch);
        for (unsigned block = 0; block < kColumnCount; block += kTileWidth) {
            // 输入是本核 y（任务 1 写入 norm 缓冲），原地归一化
            BF *shard = norm + token * kColumnCount + block;
            normalize_tile(shard, gamma + block,
                           inv_rms, shard, scratch);
        }
        finalize_coefficients(stats_row, stats_row[kStatSumSqZ], scale,
                               bias, scratch,
                               ffn_coeff + kMixCount * token);
    }
    pipe_sync();
}

}  // namespace mhc_ref
