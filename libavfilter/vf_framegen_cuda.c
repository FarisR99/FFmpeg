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
 * NVIDIA Video Frame Generation (Maxine Video Effects SDK) on CUDA frames:
 * multiplies the frame rate by generating frames between each input pair.
 *
 * The SDK is not linked. NVVideoEffects.dll and NVCVImage.dll are loaded at
 * runtime; they need nvVFXVideoFrameGeneration.dll (the model) next to them.
 * The effect works on 8-bit RGBA, or packed 10-bit RGB for 10-bit input;
 * other formats are converted to and from it by the kernels in cuda/rgb_yuv.cu.
 */

#include "config.h"

#include "libavutil/common.h"
#include "libavutil/cuda_check.h"
#include "libavutil/hwcontext.h"
#include "libavutil/hwcontext_cuda_internal.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"

#include "compat/w32dlfcn.h"

#include "avfilter.h"
#include "filters.h"
#include "formats.h"

#include "cuda/rgb_yuv.h"

#define CHECK_CU(x) FF_CUDA_CHECK_DL(ctx, s->hwctx->internal->cuda_dl, x)

/*
 * The parts of the Video Effects SDK's C API used here (nvVideoEffects.h,
 * nvCVImage.h; MIT licensed). NvCVImage must match the SDK's layout.
 */
#define NVVFX_DLL_NAME   "NVVideoEffects.dll"
#define NVCVIMAGE_DLL_NAME "NVCVImage.dll"
#define VFG_EFFECT       "VideoFrameGeneration"

enum {
    NVCV_RGBA    = 6,
    NVCV_RGB10A2 = 13,
    NVCV_U8      = 1,
    NVCV_P32     = 11,
    NVCV_CHUNKY  = 0,
    NVCV_GPU     = 1,
};

typedef struct NvCVImage {
    unsigned int width, height;
    int pitch;
    int pixel_format;
    int component_type;
    unsigned char pixel_bytes, component_bytes, num_components, planar;
    unsigned char gpu_mem, colorspace, reserved[2];
    void *pixels;
    void *delete_ptr;
    void (*delete_proc)(void *p);
    unsigned long long buffer_bytes;
} NvCVImage;

typedef int  (*nvvfx_create_fn)(const char *effect, void **handle);
typedef void (*nvvfx_destroy_fn)(void *handle);
typedef int  (*nvvfx_set_u32_fn)(void *handle, const char *param, unsigned int val);
typedef int  (*nvvfx_set_image_fn)(void *handle, const char *param, NvCVImage *im);
typedef int  (*nvvfx_set_stream_fn)(void *handle, const char *param, CUstream stream);
typedef int  (*nvvfx_load_fn)(void *handle);
typedef int  (*nvvfx_run_fn)(void *handle, int async);
typedef int  (*nvcv_image_init_fn)(NvCVImage *im, unsigned width, unsigned height,
                                   int pitch, void *pixels, int format, int type,
                                   unsigned layout, unsigned mem_space);
typedef const char *(*nvcv_error_string_fn)(int code);

enum FGConv {
    CONV_NONE,  /* rgba, rgb0, x2bgr10: used as is */
    CONV_SWAP,  /* bgra, bgr0: R and B swapped */
    CONV_YUV,   /* nv12, p010 */
};

enum { IMG_PREV, IMG_CUR, IMG_OUT, IMG_NB };

static const enum AVPixelFormat supported_formats[] = {
    AV_PIX_FMT_RGBA, AV_PIX_FMT_RGB0, AV_PIX_FMT_BGRA, AV_PIX_FMT_BGR0,
    AV_PIX_FMT_NV12, AV_PIX_FMT_P010, AV_PIX_FMT_X2BGR10,
};

typedef struct FrameGenCUDAContext {
    const AVClass *class;

    int multiplier;
    int mode;
    int shot_change;

    AVCUDADeviceContext *hwctx;
    CUstream cu_stream;

    enum AVPixelFormat fmt;
    enum FGConv conv;
    int rgb10;
    FFCUDARGBYUV kernels;
    FFCUDARGBYUVParams to_rgb, from_rgb;

    HMODULE vfx_dll, cvimage_dll;
    nvvfx_create_fn      vfx_create;
    nvvfx_destroy_fn     vfx_destroy;
    nvvfx_set_u32_fn     vfx_set_u32;
    nvvfx_set_image_fn   vfx_set_image;
    nvvfx_set_stream_fn  vfx_set_stream;
    nvvfx_load_fn        vfx_load;
    nvvfx_run_fn         vfx_run;
    nvcv_image_init_fn   image_init;
    nvcv_error_string_fn error_string;
    void *effect;

    /* The effect's images: the previous and current input, and the output. */
    CUdeviceptr buf[IMG_NB];
    size_t pitch;
    NvCVImage img[IMG_NB];

    int     have_prev;
    int64_t prev_pts;   /* in the output time base */
} FrameGenCUDAContext;

static const char *vfx_error(FrameGenCUDAContext *s, int err)
{
    const char *str = s->error_string ? s->error_string(err) : NULL;
    return str ? str : "unknown error";
}

#define VFX_CHECK(call, what) do {                                          \
        int err_ = (call);                                                  \
        if (err_) {                                                         \
            av_log(ctx, AV_LOG_ERROR, "Video Frame Generation: %s failed: " \
                   "%s (%d).\n", what, vfx_error(s, err_), err_);           \
            return AVERROR_EXTERNAL;                                        \
        }                                                                   \
    } while (0)

static av_cold void framegen_uninit(AVFilterContext *ctx)
{
    FrameGenCUDAContext *s = ctx->priv;

    if (s->hwctx) {
        CudaFunctions *cu = s->hwctx->internal->cuda_dl;
        CUcontext dummy;

        CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
        CHECK_CU(cu->cuCtxSynchronize());
        if (s->effect)
            s->vfx_destroy(s->effect);
        for (int i = 0; i < IMG_NB; i++)
            if (s->buf[i])
                CHECK_CU(cu->cuMemFree(s->buf[i]));
        ff_cuda_rgbyuv_unload(ctx, s->hwctx, &s->kernels);
        CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    }
    s->effect = NULL;
    memset(s->buf, 0, sizeof(s->buf));

    if (s->vfx_dll)
        dlclose(s->vfx_dll);
    if (s->cvimage_dll)
        dlclose(s->cvimage_dll);
    s->vfx_dll = s->cvimage_dll = NULL;
}

static av_cold int load_libraries(AVFilterContext *ctx)
{
    FrameGenCUDAContext *s = ctx->priv;

    s->vfx_dll     = dlopen(NVVFX_DLL_NAME, 0);
    s->cvimage_dll = dlopen(NVCVIMAGE_DLL_NAME, 0);
    if (!s->vfx_dll || !s->cvimage_dll) {
        av_log(ctx, AV_LOG_ERROR, "Could not load %s. Place " NVVFX_DLL_NAME
               ", " NVCVIMAGE_DLL_NAME " and nvVFXVideoFrameGeneration.dll "
               "(NVIDIA's Video Effects runtime) next to the program.\n",
               s->vfx_dll ? NVCVIMAGE_DLL_NAME : NVVFX_DLL_NAME);
        return AVERROR_EXTERNAL;
    }

#define LOAD(dll, field, type, sym) do {                                     \
        s->field = (type)dlsym(s->dll, sym);                                 \
        if (!s->field) {                                                     \
            av_log(ctx, AV_LOG_ERROR, "Video Effects runtime has no " sym ".\n"); \
            return AVERROR_EXTERNAL;                                         \
        }                                                                    \
    } while (0)
    LOAD(vfx_dll,     vfx_create,     nvvfx_create_fn,     "NvVFX_CreateEffect");
    LOAD(vfx_dll,     vfx_destroy,    nvvfx_destroy_fn,    "NvVFX_DestroyEffect");
    LOAD(vfx_dll,     vfx_set_u32,    nvvfx_set_u32_fn,    "NvVFX_SetU32");
    LOAD(vfx_dll,     vfx_set_image,  nvvfx_set_image_fn,  "NvVFX_SetImage");
    LOAD(vfx_dll,     vfx_set_stream, nvvfx_set_stream_fn, "NvVFX_SetCudaStream");
    LOAD(vfx_dll,     vfx_load,       nvvfx_load_fn,       "NvVFX_Load");
    LOAD(vfx_dll,     vfx_run,        nvvfx_run_fn,        "NvVFX_Run");
    LOAD(cvimage_dll, image_init,     nvcv_image_init_fn,  "NvCVImage_Init");
#undef LOAD
    /* Only for messages. */
    s->error_string = (nvcv_error_string_fn)dlsym(s->cvimage_dll,
                                                  "NvCV_GetErrorStringFromCode");
    return 0;
}

static int format_is_supported(enum AVPixelFormat fmt)
{
    for (int i = 0; i < FF_ARRAY_ELEMS(supported_formats); i++)
        if (supported_formats[i] == fmt)
            return 1;
    return 0;
}

/* Create the effect and its images; the CUDA context must be current. */
static av_cold int init_effect(AVFilterContext *ctx, int w, int h)
{
    FrameGenCUDAContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    static const char *const image_params[IMG_NB] = {
        "SrcImage0", "SrcImage1", "DstImage0",
    };
    const int format = s->rgb10 ? NVCV_RGB10A2 : NVCV_RGBA;
    const int type   = s->rgb10 ? NVCV_P32 : NVCV_U8;
    int ret;

    VFX_CHECK(s->vfx_create(VFG_EFFECT, &s->effect), "creating the effect");
    /* The model and shot change detection are chosen before loading. */
    VFX_CHECK(s->vfx_set_u32(s->effect, "Mode", s->mode), "setting the mode");
    if (!s->shot_change)
        VFX_CHECK(s->vfx_set_u32(s->effect, "AutomaticShotChangeDetectionEnabled", 0),
                  "disabling shot change detection");

    for (int i = 0; i < IMG_NB; i++) {
        size_t pitch;
        ret = CHECK_CU(cu->cuMemAllocPitch(&s->buf[i], &pitch, w * 4, h, 16));
        if (ret < 0)
            return ret;
        s->pitch = pitch;
        VFX_CHECK(s->image_init(&s->img[i], w, h, s->pitch,
                                (void *)(uintptr_t)s->buf[i], format, type,
                                NVCV_CHUNKY, NVCV_GPU), "wrapping a buffer");
        VFX_CHECK(s->vfx_set_image(s->effect, image_params[i], &s->img[i]),
                  "setting an image");
    }

    VFX_CHECK(s->vfx_set_u32(s->effect, "InputWidth",  w), "setting the width");
    VFX_CHECK(s->vfx_set_u32(s->effect, "InputHeight", h), "setting the height");
    VFX_CHECK(s->vfx_set_u32(s->effect, "BatchSize", 1), "setting the batch size");
    /* Run on the filter's stream, so that the conversions around it are
     * ordered without waiting on the CPU. */
    VFX_CHECK(s->vfx_set_stream(s->effect, "CudaStream", s->cu_stream),
              "setting the CUDA stream");
    VFX_CHECK(s->vfx_load(s->effect), "loading the model (it needs an RTX 40 "
              "series GPU or newer and nvVFXVideoFrameGeneration.dll)");
    return 0;
}

static av_cold int framegen_config_output(AVFilterLink *outlink)
{
    AVFilterContext *ctx = outlink->src;
    AVFilterLink *inlink = ctx->inputs[0];
    FilterLink *il = ff_filter_link(inlink);
    FilterLink *ol = ff_filter_link(outlink);
    FrameGenCUDAContext *s = ctx->priv;
    AVHWFramesContext *in_frames;
    CudaFunctions *cu;
    CUcontext dummy;
    const int w = inlink->w, h = inlink->h;
    int ret;

    if (!il->hw_frames_ctx) {
        av_log(ctx, AV_LOG_ERROR, "No hw context provided on input\n");
        return AVERROR(EINVAL);
    }
    in_frames = (AVHWFramesContext *)il->hw_frames_ctx->data;
    s->fmt = in_frames->sw_format;
    if (!format_is_supported(s->fmt)) {
        av_log(ctx, AV_LOG_ERROR, "Unsupported input format %s; framegen_cuda "
               "takes rgba, rgb0, bgra, bgr0, nv12, p010 and x2bgr10.\n",
               av_get_pix_fmt_name(s->fmt));
        return AVERROR(ENOSYS);
    }
    /* The model's limit. */
    if (FFMAX(w, h) < 640 || FFMIN(w, h) < 360) {
        av_log(ctx, AV_LOG_ERROR, "The input must be at least 640x360, not %dx%d.\n",
               w, h);
        return AVERROR(EINVAL);
    }

    s->rgb10 = s->fmt == AV_PIX_FMT_P010 || s->fmt == AV_PIX_FMT_X2BGR10;
    s->conv  = s->fmt == AV_PIX_FMT_NV12 || s->fmt == AV_PIX_FMT_P010 ? CONV_YUV :
               s->fmt == AV_PIX_FMT_BGRA || s->fmt == AV_PIX_FMT_BGR0 ? CONV_SWAP :
                                                                        CONV_NONE;
    memset(&s->to_rgb, 0, sizeof(s->to_rgb));
    s->to_rgb.width  = w;
    s->to_rgb.height = h;
    s->from_rgb = s->to_rgb;
    if (s->conv == CONV_YUV) {
        /* The same description both ways, so the round trip is close to exact. */
        const enum AVColorRange range = inlink->color_range == AVCOL_RANGE_JPEG ?
                                        AVCOL_RANGE_JPEG : AVCOL_RANGE_MPEG;
        ret = ff_cuda_rgbyuv_set_params(ctx, &s->to_rgb, 1, s->fmt, inlink->colorspace,
                                        range, inlink->chroma_location, w, h, s->rgb10);
        if (ret >= 0)
            ret = ff_cuda_rgbyuv_set_params(ctx, &s->from_rgb, 0, s->fmt, inlink->colorspace,
                                            range, inlink->chroma_location, w, h, s->rgb10);
        if (ret < 0)
            return ret;
    }

    framegen_uninit(ctx);
    s->hwctx     = in_frames->device_ctx->hwctx;
    s->cu_stream = s->hwctx->stream;
    s->have_prev = 0;
    cu = s->hwctx->internal->cuda_dl;

    outlink->time_base = av_mul_q(inlink->time_base, (AVRational){ 1, s->multiplier });
    if (il->frame_rate.num > 0 && il->frame_rate.den > 0)
        ol->frame_rate = av_mul_q(il->frame_rate, (AVRational){ s->multiplier, 1 });
    av_buffer_unref(&ol->hw_frames_ctx);
    ol->hw_frames_ctx = av_buffer_ref(il->hw_frames_ctx);
    if (!ol->hw_frames_ctx)
        return AVERROR(ENOMEM);

    ret = load_libraries(ctx);
    if (ret < 0)
        return ret;

    ret = CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
    if (ret < 0)
        return ret;
    if (s->conv != CONV_NONE)
        ret = ff_cuda_rgbyuv_load(ctx, s->hwctx, &s->kernels);
    if (ret >= 0)
        ret = init_effect(ctx, w, h);
    CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    if (ret < 0)
        return ret;

    av_log(ctx, AV_LOG_VERBOSE, "%dx%d %s, x%d, mode %d, shot change detection %s\n",
           w, h, av_get_pix_fmt_name(s->fmt), s->multiplier, s->mode,
           s->shot_change ? "on" : "off");
    return 0;
}

/* Copy a w x h image of 4-byte pixels, on the filter's stream. */
static int copy_image(AVFilterContext *ctx, CUdeviceptr dst, size_t dst_pitch,
                      CUdeviceptr src, size_t src_pitch)
{
    FrameGenCUDAContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    AVFilterLink *inlink = ctx->inputs[0];
    CUDA_MEMCPY2D cpy = {
        .srcMemoryType = CU_MEMORYTYPE_DEVICE,
        .srcDevice     = src,
        .srcPitch      = src_pitch,
        .dstMemoryType = CU_MEMORYTYPE_DEVICE,
        .dstDevice     = dst,
        .dstPitch      = dst_pitch,
        .WidthInBytes  = inlink->w * 4,
        .Height        = inlink->h,
    };

    return CHECK_CU(cu->cuMemcpy2DAsync(&cpy, s->cu_stream));
}

/* Convert a frame into the effect's current-input image. */
static int frame_to_image(AVFilterContext *ctx, const AVFrame *in)
{
    FrameGenCUDAContext *s = ctx->priv;
    const CUdeviceptr dst = s->buf[IMG_CUR];

    switch (s->conv) {
    case CONV_YUV:
        return ff_cuda_rgbyuv_to_rgb(ctx, s->hwctx, &s->kernels, s->cu_stream,
                                     &s->to_rgb, in->data, in->linesize,
                                     dst, s->pitch);
    case CONV_SWAP:
        return ff_cuda_rgbyuv_swap_rb(ctx, s->hwctx, &s->kernels, s->cu_stream,
                                      &s->to_rgb, (CUdeviceptr)in->data[0],
                                      in->linesize[0], dst, s->pitch);
    default:
        return copy_image(ctx, dst, s->pitch, (CUdeviceptr)in->data[0],
                          in->linesize[0]);
    }
}

/* Convert the effect's output image into a frame. */
static int image_to_frame(AVFilterContext *ctx, AVFrame *out)
{
    FrameGenCUDAContext *s = ctx->priv;
    const CUdeviceptr src = s->buf[IMG_OUT];

    switch (s->conv) {
    case CONV_YUV:
        return ff_cuda_rgbyuv_from_rgb(ctx, s->hwctx, &s->kernels, s->cu_stream,
                                       &s->from_rgb, src, s->pitch,
                                       out->data, out->linesize);
    case CONV_SWAP:
        return ff_cuda_rgbyuv_swap_rb(ctx, s->hwctx, &s->kernels, s->cu_stream,
                                      &s->from_rgb, src, s->pitch,
                                      (CUdeviceptr)out->data[0], out->linesize[0]);
    default:
        return copy_image(ctx, (CUdeviceptr)out->data[0], out->linesize[0],
                          src, s->pitch);
    }
}

/* Generate frame index i of the pair (prev, cur); the context must be current. */
static int generate(AVFilterContext *ctx, AVFrame *out, int i)
{
    FrameGenCUDAContext *s = ctx->priv;

    /* Setting the multiplier resets the frame index, so set both each time. */
    VFX_CHECK(s->vfx_set_u32(s->effect, "FrameMultiplier", s->multiplier),
              "setting the multiplier");
    VFX_CHECK(s->vfx_set_u32(s->effect, "FrameIndex", i), "setting the frame index");
    VFX_CHECK(s->vfx_run(s->effect, 1), "running");
    return image_to_frame(ctx, out);
}

static int framegen_filter_frame(AVFilterLink *inlink, AVFrame *in)
{
    AVFilterContext *ctx = inlink->dst;
    AVFilterLink *outlink = ctx->outputs[0];
    FilterLink *ol = ff_filter_link(outlink);
    FrameGenCUDAContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    const int64_t pts = in->pts == AV_NOPTS_VALUE ? AV_NOPTS_VALUE :
                        av_rescale_q(in->pts, inlink->time_base, outlink->time_base);
    /* No pair across a missing timestamp or a step back (a seek). */
    const int pair = s->have_prev && pts != AV_NOPTS_VALUE && pts > s->prev_pts;
    CUcontext dummy;
    int ret;

    ret = CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
    if (ret < 0)
        goto fail;
    ret = frame_to_image(ctx, in);

    for (int i = 1; ret >= 0 && pair && i < s->multiplier; i++) {
        const int64_t step = (pts - s->prev_pts) / s->multiplier;
        AVFrame *out = av_frame_alloc();

        if (!out) {
            ret = AVERROR(ENOMEM);
            break;
        }
        ret = av_hwframe_get_buffer(ol->hw_frames_ctx, out, 0);
        if (ret >= 0)
            ret = generate(ctx, out, i);
        if (ret >= 0)
            ret = av_frame_copy_props(out, in);
        if (ret < 0) {
            av_frame_free(&out);
            break;
        }
        /* The output time base is the input's divided by the multiplier, so
         * pts - prev_pts is a multiple of it. */
        out->pts      = s->prev_pts + (pts - s->prev_pts) * i / s->multiplier;
        out->duration = step;
        out->flags   &= ~AV_FRAME_FLAG_KEY;
        CHECK_CU(cu->cuCtxPopCurrent(&dummy));
        ret = ff_filter_frame(outlink, out);
        if (ret >= 0)
            ret = CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
        if (ret < 0)
            goto fail;
    }

    /* The current input becomes the previous one of the next pair. */
    if (ret >= 0)
        ret = copy_image(ctx, s->buf[IMG_PREV], s->pitch, s->buf[IMG_CUR], s->pitch);
    CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    if (ret < 0)
        goto fail;

    s->have_prev = pts != AV_NOPTS_VALUE;
    s->prev_pts  = pts;

    /* The input frame itself, which lasts one output interval. */
    in->pts = pts;
    return ff_filter_frame(outlink, in);

fail:
    av_frame_free(&in);
    return ret;
}

#define OFFSET(x) offsetof(FrameGenCUDAContext, x)
#define FLAGS (AV_OPT_FLAG_FILTERING_PARAM | AV_OPT_FLAG_VIDEO_PARAM)
static const AVOption framegen_cuda_options[] = {
    { "multiplier", "multiply the frame rate by this", OFFSET(multiplier), AV_OPT_TYPE_INT, { .i64 = 2 }, 2, 8, FLAGS },
    { "mode", "model complexity", OFFSET(mode), AV_OPT_TYPE_INT, { .i64 = 1 }, 0, 2, FLAGS, .unit = "mode" },
        { "low",    NULL, 0, AV_OPT_TYPE_CONST, { .i64 = 0 }, 0, 0, FLAGS, .unit = "mode" },
        { "medium", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = 1 }, 0, 0, FLAGS, .unit = "mode" },
        { "high",   NULL, 0, AV_OPT_TYPE_CONST, { .i64 = 2 }, 0, 0, FLAGS, .unit = "mode" },
    { "shot_change", "repeat frames instead of interpolating across a detected cut", OFFSET(shot_change), AV_OPT_TYPE_BOOL, { .i64 = 1 }, 0, 1, FLAGS },
    { NULL }
};

AVFILTER_DEFINE_CLASS(framegen_cuda);

static const AVFilterPad framegen_cuda_inputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .filter_frame = framegen_filter_frame,
    },
};

static const AVFilterPad framegen_cuda_outputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .config_props = framegen_config_output,
    },
};

const FFFilter ff_vf_framegen_cuda = {
    .p.name         = "framegen_cuda",
    .p.description  = NULL_IF_CONFIG_SMALL("NVIDIA Video Frame Generation"),
    .p.priv_class   = &framegen_cuda_class,
    .priv_size      = sizeof(FrameGenCUDAContext),
    .uninit         = framegen_uninit,
    FILTER_INPUTS(framegen_cuda_inputs),
    FILTER_OUTPUTS(framegen_cuda_outputs),
    FILTER_SINGLE_PIXFMT(AV_PIX_FMT_CUDA),
    .flags_internal = FF_FILTER_FLAG_HWFRAME_AWARE,
};
