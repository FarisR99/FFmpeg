/*
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

/**
 * @file
 * CUDA conversions between NV12/P010 and packed RGB (8-bit RGBA, or packed
 * 10-bit RGB), for filters around NVIDIA's RGB-only effects. The kernels are
 * in rgb_yuv.cu.
 */

#ifndef AVFILTER_CUDA_RGB_YUV_H
#define AVFILTER_CUDA_RGB_YUV_H

#include "libavutil/hwcontext_cuda_internal.h"
#include "libavutil/pixfmt.h"

#include "libavfilter/formats.h"

/* Must match FFCUDARGBYUVParams in rgb_yuv.cu. */
typedef struct FFCUDARGBYUVParams {
    float m[3][3];
    float y_off, y_scale;
    float c_off, c_scale;
    float cx, cy;
    int width, height;
    int high_bit;
    int rgb10;
} FFCUDARGBYUVParams;

typedef struct FFCUDARGBYUV {
    CUmodule module;
    CUfunction yuv_to_rgb, rgb_to_yuv, swap_rb;
} FFCUDARGBYUV;

/** The YCbCr matrices the kernels implement. */
int ff_cuda_rgbyuv_matrix_supported(enum AVColorSpace csp);

/**
 * The matrices YUV output can have, BT.601 first: negotiation picks the
 * first one when nothing narrows the list, as in scale_cuda.
 */
AVFilterFormats *ff_cuda_rgbyuv_color_spaces(void);

/**
 * Fill p for converting fmt (nv12 or p010) to RGB (to_rgb) or from RGB, with
 * the RGB side packed 10-bit if rgb10. Unspecified means BT.601, as in
 * scale_cuda and swscale; range and chroma siting must be resolved by the
 * caller, except that unspecified siting means left.
 */
int ff_cuda_rgbyuv_set_params(void *log_ctx, FFCUDARGBYUVParams *p, int to_rgb,
                              enum AVPixelFormat fmt, enum AVColorSpace csp,
                              enum AVColorRange range, enum AVChromaLocation loc,
                              int width, int height, int rgb10);

/** Load the kernels; the CUDA context must be current. */
int ff_cuda_rgbyuv_load(void *log_ctx, AVCUDADeviceContext *hwctx, FFCUDARGBYUV *k);

/** Unload the kernels; the CUDA context must be current. */
void ff_cuda_rgbyuv_unload(void *log_ctx, AVCUDADeviceContext *hwctx, FFCUDARGBYUV *k);

/** NV12/P010 planes to packed RGB in dst, on stream. */
int ff_cuda_rgbyuv_to_rgb(void *log_ctx, AVCUDADeviceContext *hwctx,
                          const FFCUDARGBYUV *k, CUstream stream,
                          const FFCUDARGBYUVParams *p,
                          uint8_t *const src[2], const int src_pitch[2],
                          CUdeviceptr dst, int dst_pitch);

/** Packed RGB in src to NV12/P010 planes, on stream. */
int ff_cuda_rgbyuv_from_rgb(void *log_ctx, AVCUDADeviceContext *hwctx,
                            const FFCUDARGBYUV *k, CUstream stream,
                            const FFCUDARGBYUVParams *p,
                            CUdeviceptr src, int src_pitch,
                            uint8_t *const dst[2], const int dst_pitch[2]);

/** Swap R and B of 8-bit RGBA, p->width x p->height, on stream. */
int ff_cuda_rgbyuv_swap_rb(void *log_ctx, AVCUDADeviceContext *hwctx,
                           const FFCUDARGBYUV *k, CUstream stream,
                           const FFCUDARGBYUVParams *p,
                           CUdeviceptr src, int src_pitch,
                           CUdeviceptr dst, int dst_pitch);

#endif /* AVFILTER_CUDA_RGB_YUV_H */
