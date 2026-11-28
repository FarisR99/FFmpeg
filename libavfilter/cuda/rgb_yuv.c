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

#include <string.h>

#include "libavutil/csp.h"
#include "libavutil/cuda_check.h"
#include "libavutil/log.h"
#include "libavutil/pixdesc.h"

#include "rgb_yuv.h"
#include "load_helper.h"

#define CHECK_CU(x) FF_CUDA_CHECK_DL(log_ctx, hwctx->internal->cuda_dl, x)
#define DIV_UP(a, b) (((a) + (b) - 1) / (b))
#define BLOCKX 32
#define BLOCKY 8

int ff_cuda_rgbyuv_matrix_supported(enum AVColorSpace csp)
{
    return av_csp_luma_coeffs_from_avcsp(csp) &&
           csp != AVCOL_SPC_RGB       && csp != AVCOL_SPC_BT2020_CL &&
           csp != AVCOL_SPC_YCGCO     && csp != AVCOL_SPC_YCGCO_RE &&
           csp != AVCOL_SPC_YCGCO_RO  && csp != AVCOL_SPC_ICTCP &&
           csp != AVCOL_SPC_IPT_C2;
}

AVFilterFormats *ff_cuda_rgbyuv_color_spaces(void)
{
    AVFilterFormats *ret = NULL;

    if (ff_add_format(&ret, AVCOL_SPC_SMPTE170M) < 0 ||
        ff_add_format(&ret, AVCOL_SPC_UNSPECIFIED) < 0)
        return NULL;
    for (int csp = 0; csp < AVCOL_SPC_NB; csp++) {
        if (csp == AVCOL_SPC_SMPTE170M || !ff_cuda_rgbyuv_matrix_supported(csp))
            continue;
        if (ff_add_format(&ret, csp) < 0)
            return NULL;
    }
    return ret;
}

/* Chroma sample position within a 2x2 luma block. */
static void chroma_position(enum AVChromaLocation loc, float *cx, float *cy)
{
    switch (loc) {
    case AVCHROMA_LOC_CENTER:     *cx = 0.5f; *cy = 0.5f; break;
    case AVCHROMA_LOC_TOPLEFT:    *cx = 0.0f; *cy = 0.0f; break;
    case AVCHROMA_LOC_TOP:        *cx = 0.5f; *cy = 0.0f; break;
    case AVCHROMA_LOC_BOTTOMLEFT: *cx = 0.0f; *cy = 1.0f; break;
    case AVCHROMA_LOC_BOTTOM:     *cx = 0.5f; *cy = 1.0f; break;
    default:                      *cx = 0.0f; *cy = 0.5f; break; /* left */
    }
}

int ff_cuda_rgbyuv_set_params(void *log_ctx, FFCUDARGBYUVParams *p, int to_rgb,
                              enum AVPixelFormat fmt, enum AVColorSpace csp,
                              enum AVColorRange range, enum AVChromaLocation loc,
                              int width, int height, int rgb10)
{
    const AVLumaCoefficients *coeffs;
    const int high = fmt == AV_PIX_FMT_P010;
    const int full = range == AVCOL_RANGE_JPEG;
    const float y_off   = full ? 0.0f : (high ? 64.0f : 16.0f);
    const float y_span  = full ? (high ? 1023.0f : 255.0f) : (high ? 876.0f : 219.0f);
    const float c_off   = high ? 512.0f : 128.0f;
    const float c_span  = full ? (high ? 1023.0f : 255.0f) : (high ? 896.0f : 224.0f);
    double kr, kg, kb;

    if (csp == AVCOL_SPC_UNSPECIFIED)
        csp = AVCOL_SPC_SMPTE170M;
    if (!ff_cuda_rgbyuv_matrix_supported(csp)) {
        av_log(log_ctx, AV_LOG_ERROR, "Unsupported YCbCr matrix %s.\n",
               av_color_space_name(csp));
        return AVERROR(ENOSYS);
    }
    coeffs = av_csp_luma_coeffs_from_avcsp(csp);
    kr = av_q2d(coeffs->cr);
    kg = av_q2d(coeffs->cg);
    kb = av_q2d(coeffs->cb);

    memset(p, 0, sizeof(*p));
    if (to_rgb) {
        p->m[0][0] = 1.0f; p->m[0][2] = 2.0 * (1.0 - kr);
        p->m[1][0] = 1.0f; p->m[1][1] = -2.0 * kb * (1.0 - kb) / kg;
                           p->m[1][2] = -2.0 * kr * (1.0 - kr) / kg;
        p->m[2][0] = 1.0f; p->m[2][1] = 2.0 * (1.0 - kb);
        p->y_scale = 1.0f / y_span;
        p->c_scale = 1.0f / c_span;
    } else {
        p->m[0][0] = kr; p->m[0][1] = kg; p->m[0][2] = kb;
        p->m[1][0] = -kr / (2.0 * (1.0 - kb));
        p->m[1][1] = -kg / (2.0 * (1.0 - kb));
        p->m[1][2] = 0.5f;
        p->m[2][0] = 0.5f;
        p->m[2][1] = -kg / (2.0 * (1.0 - kr));
        p->m[2][2] = -kb / (2.0 * (1.0 - kr));
        p->y_scale = y_span;
        p->c_scale = c_span;
    }
    p->y_off    = y_off;
    p->c_off    = c_off;
    p->width    = width;
    p->height   = height;
    p->high_bit = high;
    p->rgb10    = rgb10;
    chroma_position(loc, &p->cx, &p->cy);

    av_log(log_ctx, AV_LOG_VERBOSE, "%s %s: %s, %s range, %s chroma\n",
           to_rgb ? "Input" : "Output", av_get_pix_fmt_name(fmt),
           av_color_space_name(csp), full ? "full" : "limited",
           av_chroma_location_name(loc == AVCHROMA_LOC_UNSPECIFIED ?
                                   AVCHROMA_LOC_LEFT : loc));
    return 0;
}

int ff_cuda_rgbyuv_load(void *log_ctx, AVCUDADeviceContext *hwctx, FFCUDARGBYUV *k)
{
    CudaFunctions *cu = hwctx->internal->cuda_dl;
    int ret;

    extern const unsigned char ff_rgb_yuv_ptx_data[];
    extern const unsigned int ff_rgb_yuv_ptx_len;

    ret = ff_cuda_load_module(log_ctx, hwctx, &k->module,
                              ff_rgb_yuv_ptx_data, ff_rgb_yuv_ptx_len);
    if (ret >= 0)
        ret = CHECK_CU(cu->cuModuleGetFunction(&k->yuv_to_rgb, k->module,
                                               "rgbyuv_yuv_to_rgb"));
    if (ret >= 0)
        ret = CHECK_CU(cu->cuModuleGetFunction(&k->rgb_to_yuv, k->module,
                                               "rgbyuv_rgb_to_yuv"));
    if (ret >= 0)
        ret = CHECK_CU(cu->cuModuleGetFunction(&k->swap_rb, k->module,
                                               "rgbyuv_swap_rb"));
    return ret;
}

void ff_cuda_rgbyuv_unload(void *log_ctx, AVCUDADeviceContext *hwctx, FFCUDARGBYUV *k)
{
    CudaFunctions *cu = hwctx->internal->cuda_dl;

    if (k->module)
        CHECK_CU(cu->cuModuleUnload(k->module));
    memset(k, 0, sizeof(*k));
}

int ff_cuda_rgbyuv_to_rgb(void *log_ctx, AVCUDADeviceContext *hwctx,
                          const FFCUDARGBYUV *k, CUstream stream,
                          const FFCUDARGBYUVParams *p,
                          uint8_t *const src[2], const int src_pitch[2],
                          CUdeviceptr dst, int dst_pitch)
{
    CudaFunctions *cu = hwctx->internal->cuda_dl;
    int pitch_y = src_pitch[0], pitch_uv = src_pitch[1];
    void *args[] = { (void *)&src[0], &pitch_y, (void *)&src[1], &pitch_uv,
                     &dst, &dst_pitch, (void *)p };

    return CHECK_CU(cu->cuLaunchKernel(k->yuv_to_rgb,
                                       DIV_UP(p->width, BLOCKX), DIV_UP(p->height, BLOCKY), 1,
                                       BLOCKX, BLOCKY, 1, 0, stream, args, NULL));
}

int ff_cuda_rgbyuv_from_rgb(void *log_ctx, AVCUDADeviceContext *hwctx,
                            const FFCUDARGBYUV *k, CUstream stream,
                            const FFCUDARGBYUVParams *p,
                            CUdeviceptr src, int src_pitch,
                            uint8_t *const dst[2], const int dst_pitch[2])
{
    CudaFunctions *cu = hwctx->internal->cuda_dl;
    int pitch_y = dst_pitch[0], pitch_uv = dst_pitch[1];
    void *args[] = { &src, &src_pitch, (void *)&dst[0], &pitch_y,
                     (void *)&dst[1], &pitch_uv, (void *)p };

    return CHECK_CU(cu->cuLaunchKernel(k->rgb_to_yuv,
                                       DIV_UP(DIV_UP(p->width, 2), BLOCKX),
                                       DIV_UP(DIV_UP(p->height, 2), BLOCKY), 1,
                                       BLOCKX, BLOCKY, 1, 0, stream, args, NULL));
}

int ff_cuda_rgbyuv_swap_rb(void *log_ctx, AVCUDADeviceContext *hwctx,
                           const FFCUDARGBYUV *k, CUstream stream,
                           const FFCUDARGBYUVParams *p,
                           CUdeviceptr src, int src_pitch,
                           CUdeviceptr dst, int dst_pitch)
{
    CudaFunctions *cu = hwctx->internal->cuda_dl;
    void *args[] = { &src, &src_pitch, &dst, &dst_pitch, (void *)p };

    return CHECK_CU(cu->cuLaunchKernel(k->swap_rb,
                                       DIV_UP(p->width, BLOCKX), DIV_UP(p->height, BLOCKY), 1,
                                       BLOCKX, BLOCKY, 1, 0, stream, args, NULL));
}
