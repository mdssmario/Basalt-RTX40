// src/models/museglimmer/kernels/kv_fp4.cuh - the NVFP4 KV cache's rows (KvType::N4), as Meta publishes it for the global
// layers: groups of 16 channels, each an E4M3 scale (the group's largest |value| / 6, rounded to nearest E4M3) and E2M1
// codes rounded to nearest (ties to even) against the decoded scale, no tensor scale. A code's value times its scale is
// exact in fp16, so decoding to fp16 rounds nothing. The format's layout is kernels.hpp's kv_cell_bytes. Device inlines.
#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace basalt::models::museglimmer {

/// The E4M3 scale byte of a group of 16 whose largest magnitude is `amax`: amax / 6 to nearest, at least the smallest
/// positive E4M3 (2^-9, so an all-zero group's scale is a valid divisor).
__device__ __forceinline__ uint32_t kv4_scale_code(float amax) {
    return (uint32_t) __nv_cvt_float_to_fp8(fmaxf(amax, 6.0f * 0.001953125f) / 6.0f, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ uint32_t kv4_e4m3_f16_bits(uint32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return (uint32_t) __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) c, __NV_E4M3).x;
#else
    const uint32_t s = (c & 0x80u) << 8, a = c & 0x7Fu, m = a & 7u, lz = __clz(m);
    const uint32_t sub = ((36u - lz) << 10) + ((m << (lz - 28u)) << 7);
    const uint32_t r = a >= 8u ? (a << 7) + 0x2000u : sub;
    return s | (a == 0u ? 0u : a == 0x7Fu ? 0x7FFFu : r);
#endif
}

__device__ __forceinline__ float kv4_scale_value(uint32_t code) {
    return __half2float(__ushort_as_half((unsigned short) kv4_e4m3_f16_bits(code)));
}

/// The E2M1 code (magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6 as 0..7, bit 3 the sign) nearest `v`, ties to the even code; |v| is
/// at most 6.
__device__ __forceinline__ uint32_t kv4_code(float v) {
    const float a = fabsf(v);
    uint32_t m;
    if (a <= 0.25f) m = 0;
    else if (a < 0.75f) m = 1;
    else if (a <= 1.25f) m = 2;
    else if (a < 1.75f) m = 3;
    else if (a <= 2.5f) m = 4;
    else if (a < 3.5f) m = 5;
    else if (a <= 5.0f) m = 6;
    else m = 7;
    return m | ((__float_as_uint(v) >> 31) << 3);
}

/// Eight channels from four code bytes (channel 2i in byte i's low nibble) and their group's scale byte, as four fp16 pairs.
__device__ __forceinline__ uint32_t kv4_e2m1x2_bits(uint32_t byte) {
    return __byte_perm(0x3E3C3800u, 0x46444240u, ((byte & 7u) << 4) | ((byte & 0x70u) << 8)) |
           ((byte & 8u) << 12) | ((byte & 0x80u) << 24);
}
__device__ __forceinline__ uint4 kv4_decode8(uint32_t codes, uint32_t scale_code) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000
    const __half s_h = __ushort_as_half((unsigned short) kv4_e4m3_f16_bits(scale_code));
    const __half2 s2 = __half2(s_h, s_h);
    unsigned o[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const uint32_t b = (codes >> (8 * e)) & 0xffu;
        const uint32_t c0 = b & 15u, c1 = b >> 4;
        const uint32_t sel = ((c0 & 7u) << 4) | ((c1 & 7u) << 12);
        const uint32_t h2 = __byte_perm(0x3E3C3800u, 0x46444240u, sel) | ((c0 & 8u) << 12) | ((c1 & 8u) << 28);
        const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&h2), s2);
        o[e] = *reinterpret_cast<const unsigned*>(&v);
    }
    return make_uint4(o[0], o[1], o[2], o[3]);
#else
    const unsigned short sh = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) scale_code, __NV_E4M3).x;
    const unsigned sc2 = (unsigned) sh | ((unsigned) sh << 16);
    uint4 out;
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        ".reg .b32 t0, t1, t2, t3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 t0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 t1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 t2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 t3, b3;\n"
        "mul.rn.f16x2 %0, t0, %5;\n"
        "mul.rn.f16x2 %1, t1, %5;\n"
        "mul.rn.f16x2 %2, t2, %5;\n"
        "mul.rn.f16x2 %3, t3, %5;\n"
        "}\n"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "r"(codes), "r"(sc2));
    return out;
#endif
}

}  // namespace basalt::models::museglimmer
