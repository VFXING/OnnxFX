// Image <-> tensor conversion driven by an effect manifest (header-only; shared by the plug-in
// and bench_effect). Tensors are float NCHW, RGB, values (pixel - mean) / std with pixels in 0..1.
#pragma once
#include <algorithm>
#include <cmath>
#include <string>
#include <atomic>
#include <thread>
#include <vector>

#include "manifest.h"

namespace onnxfx::processing {

// Runs f(begin, end) over [0, n) split across CPU cores. Every loop here touches each element once
// and only writes its own slice, so slices are independent. Small jobs stay on the calling thread.
// Extra worker threads all parallelFor calls in this module may use at once. Hosts such as After
// Effects render several frames at the same time; without a shared budget every render would start
// its own 16 threads and the CPU work would slow down ~10x (measured in AE 2027).
inline std::atomic<int>& parallelBusy() {
    static std::atomic<int> busy{0};
    return busy;
}

template <class F>
void parallelFor(int n, F&& f, int minPerThread = 16) {
    static const int cores = std::clamp((int)std::thread::hardware_concurrency(), 1, 16);
    int extra = std::min(cores, std::max(1, n / std::max(1, minPerThread))) - 1;
    if (extra > 0) {
        const int before = parallelBusy().fetch_add(extra);
        const int allowed = std::clamp(cores - 1 - before, 0, extra);
        if (allowed < extra) parallelBusy().fetch_sub(extra - allowed);
        extra = allowed;
    }
    if (extra <= 0) { f(0, n); return; }
    const int threads = extra + 1;
    const int chunk = (n + threads - 1) / threads;
    std::vector<std::thread> pool;
    pool.reserve(extra);
    for (int t = 1; t < threads; ++t) {
        const int a = t * chunk, b = std::min(n, a + chunk);
        if (a < b) pool.emplace_back([&f, a, b] { f(a, b); });
    }
    f(0, std::min(n, chunk));
    for (std::thread& th : pool) th.join();
    parallelBusy().fetch_sub(extra);
}

// sRGB transfer curve, via lookup tables (a pow() per pixel costs ~10 ms per 1080p frame).
// Hosts such as Natron and Nuke hand effects linear-light pixels; the models were trained on
// display-encoded images, so linear input is encoded before inference and RGB results decoded after.
inline float srgbEncodeExact(float v) { return v <= 0.0031308f ? v * 12.92f : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f; }
inline float srgbDecodeExact(float v) { return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f); }

struct Curve {
    static constexpr int N = 4096;
    float t[N + 1];
    template <class F> explicit Curve(F f) { for (int i = 0; i <= N; ++i) t[i] = f((float)i / N); }
    float operator()(float v) const {  // v outside 0..1 is clamped
        const float f = std::clamp(v, 0.0f, 1.0f) * N;
        const int i = std::min((int)f, N - 1);
        return t[i] + (t[i + 1] - t[i]) * (f - i);
    }
};
inline float srgbEncode(float v) { static const Curve c(srgbEncodeExact); return c(v); }
inline float srgbDecode(float v) { static const Curve c(srgbDecodeExact); return c(v); }

// rowRGBA(y) returns a pointer to TOP-DOWN row y of an interleaved float RGBA image (w x h).
// linearIn: the pixels are linear light and are sRGB-encoded before normalising.
// The tensor is NCHW, or NHWC when the manifest says "input.layout": "nhwc".
template <class RowFn>
// mask (for an effect with "input.mask"): one plane at mw x mh, 1 where the layer is not fully opaque.
void toTensor(RowFn rowRGBA, int w, int h, int mw, int mh, const EffectManifest& m, std::vector<float>& tensor,
              bool linearIn = false, std::vector<float>* mask = nullptr) {
    const size_t plane = (size_t)mw * mh;
    const int nc = m.inputChannels;  // 3, or 1: grey
    tensor.resize(plane * nc);
    if (mask) mask->resize(plane);
    float scale[3], offset[3];  // v * scale + offset == (v * range - mean) / std, v in 0..1
    for (int c = 0; c < 3; ++c) scale[c] = m.inputRange / m.stdev[c], offset[c] = -m.mean[c] / m.stdev[c];
    const float sx = (float)w / mw, sy = (float)h / mh;
    parallelFor(mh, [&](int yBegin, int yEnd) {
    for (int y = yBegin; y < yEnd; ++y) {
        const float fy = std::clamp((y + 0.5f) * sy - 0.5f, 0.0f, (float)(h - 1));
        const int y0 = (int)fy, y1 = std::min(y0 + 1, h - 1);
        const float ty = fy - y0;
        const float *r0 = rowRGBA(y0), *r1 = rowRGBA(y1);
        for (int x = 0; x < mw; ++x) {
            const float fx = std::clamp((x + 0.5f) * sx - 0.5f, 0.0f, (float)(w - 1));
            const int x0 = (int)fx, x1 = std::min(x0 + 1, w - 1);
            const float tx = fx - x0;
            float rgb[3];
            for (int c = 0; c < 3; ++c) {
                const float top = r0[x0 * 4 + c] * (1 - tx) + r0[x1 * 4 + c] * tx;
                const float bot = r1[x0 * 4 + c] * (1 - tx) + r1[x1 * 4 + c] * tx;
                rgb[c] = std::clamp(top * (1 - ty) + bot * ty, 0.0f, 1.0f);
                if (linearIn) rgb[c] = srgbEncode(rgb[c]);
            }
            if (mask) {
                const float top = r0[x0 * 4 + 3] * (1 - tx) + r0[x1 * 4 + 3] * tx;
                const float bot = r1[x0 * 4 + 3] * (1 - tx) + r1[x1 * 4 + 3] * tx;
                (*mask)[(size_t)y * mw + x] = top * (1 - ty) + bot * ty < 0.999f ? 1.0f : 0.0f;
            }
            if (nc == 1) rgb[0] = 0.299f * rgb[0] + 0.587f * rgb[1] + 0.114f * rgb[2];
            for (int c = 0; c < nc; ++c) {
                const float v = nc == 1 ? rgb[0] : rgb[m.inputBGR ? 2 - c : c];  // BGR: tensor channel 0 is blue
                const size_t at = m.inputNHWC ? ((size_t)y * mw + x) * nc + c : c * plane + (size_t)y * mw + x;
                tensor[at] = v * scale[c] + offset[c];
            }
        }
    }
    });
}

// Bilinear resize of one plane (sw x sh) to w x h, top-down rows.
inline void resizePlane(const float* src, int sw, int sh, int w, int h, float* dst) {
    const float sx = (float)sw / w, sy = (float)sh / h;
    parallelFor(h, [&](int yBegin, int yEnd) {
    for (int y = yBegin; y < yEnd; ++y) {
        const float fy = std::clamp((y + 0.5f) * sy - 0.5f, 0.0f, (float)(sh - 1));
        const int y0 = (int)fy, y1 = std::min(y0 + 1, sh - 1);
        const float ty = fy - y0;
        for (int x = 0; x < w; ++x) {
            const float fx = std::clamp((x + 0.5f) * sx - 0.5f, 0.0f, (float)(sw - 1));
            const int x0 = (int)fx, x1 = std::min(x0 + 1, sw - 1);
            const float tx = fx - x0;
            const float top = src[(size_t)y0 * sw + x0] * (1 - tx) + src[(size_t)y0 * sw + x1] * tx;
            const float bot = src[(size_t)y1 * sw + x0] * (1 - tx) + src[(size_t)y1 * sw + x1] * tx;
            dst[(size_t)y * w + x] = top * (1 - ty) + bot * ty;
        }
    }
    });
}

// Softmax probability of class k at every pixel of a [classes, oh, ow] score tensor, written
// into the first plane of raw (which is reused as scratch).
inline void classProbability(std::vector<float>& raw, int classes, size_t plane, int k) {
    std::vector<float> prob(plane);
    parallelFor((int)plane, [&](int b, int e) {
        for (size_t i = (size_t)b; i < (size_t)e; ++i) {
            float mx = raw[i];
            for (int c = 1; c < classes; ++c) mx = std::max(mx, raw[c * plane + i]);
            float sum = 0;
            for (int c = 0; c < classes; ++c) sum += std::exp(raw[c * plane + i] - mx);
            prob[i] = std::exp(raw[k * plane + i] - mx) / sum;
        }
    }, 4096);
    std::copy(prob.begin(), prob.end(), raw.begin());
}

// Model output (shape ends in [channels, oh, ow] or [oh, ow], or [oh, ow, channels] for nhwc) ->
// result planes at the model's output size ow x oh, left in raw: normalised as the manifest says,
// one plane (the probability of class cls) for class outputs. chans = planes in the result.
// Returns false if the shape does not fit the manifest.
inline bool modelResult(std::vector<float>& raw, const std::vector<int64_t>& shapeIn, const EffectManifest& m, int cls,
                        int& ow, int& oh, int& chans, std::string& err) {
    if (shapeIn.size() < 2) { err = "model output has fewer than 2 dimensions"; return false; }
    std::vector<int64_t> shape = shapeIn;
    if (m.outputNHWC) {  // [.., h, w, c] -> planar [.., c, h, w]
        if (shape.size() < 3) { err = "an nhwc output needs [height, width, channels]"; return false; }
        const int64_t c = shape[shape.size() - 1], ww = shape[shape.size() - 2], hh = shape[shape.size() - 3];
        const size_t px = (size_t)hh * ww;
        if (c <= 0 || raw.size() < px * c) { err = "model output is smaller than its shape"; return false; }
        std::vector<float> planar(px * c);
        parallelFor((int)px, [&](int b, int e) {
            for (size_t i = (size_t)b; i < (size_t)e; ++i)
                for (int64_t k = 0; k < c; ++k) planar[k * px + i] = raw[i * c + k];
        }, 4096);
        std::copy(planar.begin(), planar.end(), raw.begin());
        shape.resize(shape.size() - 3);
        shape.insert(shape.end(), {c, hh, ww});
    }
    ow = (int)shape[shape.size() - 1], oh = (int)shape[shape.size() - 2];
    const size_t plane = (size_t)ow * oh;
    if (ow <= 0 || oh <= 0 || raw.size() < plane * m.outChannels) {
        err = "model output is smaller than " + std::to_string(m.outChannels) + " x " + std::to_string(oh) + " x " + std::to_string(ow);
        return false;
    }
    if (m.isClasses()) {
        if (shape.size() < 3 || shape[shape.size() - 3] != m.outChannels) {
            err = "the manifest lists " + std::to_string(m.outChannels) + " classes but the model output has " +
                  (shape.size() < 3 ? std::string("no class dimension") : std::to_string(shape[shape.size() - 3]) + " channels");
            return false;
        }
        classProbability(raw, m.outChannels, plane, std::clamp(cls, 0, m.outChannels - 1));
        chans = 1;
        raw.resize(plane);
        return true;
    }
    chans = m.outChannels;
    raw.resize(plane * chans);
    if (m.outScale != 1 || m.outOffset != 0)
        parallelFor((int)raw.size(), [&](int a, int b) {
            for (int i = a; i < b; ++i) raw[i] = raw[i] * m.outScale + m.outOffset;
        }, 65536);
    if (m.outputBGR && chans == 3) std::swap_ranges(raw.begin(), raw.begin() + plane, raw.begin() + 2 * plane);
    if (m.normalize == EffectManifest::Normalize::MinMax) {
        auto [mn, mx] = std::minmax_element(raw.begin(), raw.end());
        const float lo = *mn, range = std::max(*mx - lo, 1e-6f);
        for (float& v : raw) v = (v - lo) / range;
    } else if (m.normalize == EffectManifest::Normalize::Clamp) {
        for (float& v : raw) v = std::clamp(v, 0.0f, 1.0f);
    } else if (m.normalize == EffectManifest::Normalize::Sigmoid) {  // logits -> 0..1
        parallelFor((int)raw.size(), [&](int a, int b) {
            for (int i = a; i < b; ++i) raw[i] = 1.0f / (1.0f + std::exp(-raw[i]));
        }, 65536);
    }
    return true;
}

// chans planes of ow x oh -> chans planes of w x h.
inline void resizeResult(const std::vector<float>& res, int ow, int oh, int chans, int w, int h, std::vector<float>& out) {
    out.resize((size_t)w * h * chans);
    for (int c = 0; c < chans; ++c) resizePlane(&res[(size_t)c * ow * oh], ow, oh, w, h, &out[(size_t)c * w * h]);
}

// modelResult, then resized to the frame size w x h.
inline bool fromTensor(std::vector<float>& raw, const std::vector<int64_t>& shape, const EffectManifest& m, int w, int h,
                       std::vector<float>& out, std::string& err, int cls = 0) {
    int ow = 0, oh = 0, chans = 0;
    if (!modelResult(raw, shape, m, cls, ow, oh, chans, err)) return false;
    resizeResult(raw, ow, oh, chans, w, h, out);
    return true;
}

// Writes the planar result (w x h, top-down) into the host's RGBA frame for the window
// x in [x0, x1), top-down y in [y0, y1). src(x, y) and dst(x, y) return the RGBA pixel at result
// coordinates. view: 0 = grey, 1 = cut-out (alpha). linear: decode RGB results to linear light.
// straight: the host's pixels have straight (unpremultiplied) alpha, as After Effects' do; else premultiplied.
template <class SrcPx, class DstPx>
void writeResult(const std::vector<float>& out, int w, int h, int x0, int x1, int y0, int y1, const EffectManifest& m,
                 int view, bool linear, SrcPx src, DstPx dst, bool straight = false) {
    const size_t plane = (size_t)w * h;
    const bool rgb = m.outChannels == 3 && !m.isClasses();
    const bool fill = !m.maskInput.empty();
    parallelFor(y1 - y0, [&](int b, int e) {
        for (int y = y0 + b; y < y0 + e; ++y) {
            for (int x = x0; x < x1; ++x) {
                const size_t i = (size_t)y * w + x;
                const float* s = src(x, y);
                float* d = dst(x, y);
                if (rgb) {
                    d[0] = out[i], d[1] = out[plane + i], d[2] = out[2 * plane + i], d[3] = s[3];
                    if (linear) d[0] = srgbDecode(d[0]), d[1] = srgbDecode(d[1]), d[2] = srgbDecode(d[2]);
                    if (fill) {  // the layer over the model's picture: s * a + fill * (1 - a) (premultiplied s already has the * a)
                        const float a = std::clamp(s[3], 0.0f, 1.0f), k = 1.0f - a, sa = straight ? a : 1.0f;
                        d[0] = s[0] * sa + d[0] * k, d[1] = s[1] * sa + d[1] * k, d[2] = s[2] * sa + d[2] * k, d[3] = 1.0f;
                    }
                } else if (view == 1) {  // cut-out: alpha = source alpha x model output (premultiplied hosts: RGB too)
                    const float a = out[i], c = straight ? 1.0f : a;
                    d[0] = s[0] * c, d[1] = s[1] * c, d[2] = s[2] * c, d[3] = s[3] * a;
                } else {
                    d[0] = d[1] = d[2] = out[i];
                    d[3] = 1.0f;
                }
            }
        }
    });
}

}  // namespace onnxfx::processing
