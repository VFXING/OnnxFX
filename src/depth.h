// Depth Anything V2 pre/post-processing (header-only, shared by the plug-in and the benchmark).
// Model: onnx-community/depth-anything-v2-small (Apache-2.0).
//   input  pixel_values    float [1, 3, H, W], H and W multiples of 14, ImageNet-normalised RGB
//   output predicted_depth float [1, H, W], relative inverse depth (bigger = closer)
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

namespace onnxfx::depth {

// Model resolution: short side ~= shortSide, both sides multiples of 14, aspect kept.
inline void modelSize(int w, int h, int shortSide, int& mw, int& mh) {
    auto r14 = [](double v) { return std::max(14, (int)std::lround(v / 14.0) * 14); };
    if (h <= w) { mh = r14(shortSide); mw = r14((double)shortSide * w / h); }
    else        { mw = r14(shortSide); mh = r14((double)shortSide * h / w); }
}

// rowRGBA(y) returns a pointer to TOP-DOWN row y of an interleaved float RGBA image (w x h).
template <class RowFn>
void preprocess(RowFn rowRGBA, int w, int h, int mw, int mh, std::vector<float>& tensor) {
    static const float mean[3] = {0.485f, 0.456f, 0.406f}, stdv[3] = {0.229f, 0.224f, 0.225f};
    const size_t plane = (size_t)mw * mh;
    tensor.resize(plane * 3);
    const float sx = (float)w / mw, sy = (float)h / mh;
    for (int y = 0; y < mh; ++y) {
        const float fy = std::clamp((y + 0.5f) * sy - 0.5f, 0.0f, (float)(h - 1));
        const int y0 = (int)fy, y1 = std::min(y0 + 1, h - 1);
        const float ty = fy - y0;
        const float *r0 = rowRGBA(y0), *r1 = rowRGBA(y1);
        for (int x = 0; x < mw; ++x) {
            const float fx = std::clamp((x + 0.5f) * sx - 0.5f, 0.0f, (float)(w - 1));
            const int x0 = (int)fx, x1 = std::min(x0 + 1, w - 1);
            const float tx = fx - x0;
            for (int c = 0; c < 3; ++c) {
                const float top = r0[x0 * 4 + c] * (1 - tx) + r0[x1 * 4 + c] * tx;
                const float bot = r1[x0 * 4 + c] * (1 - tx) + r1[x1 * 4 + c] * tx;
                const float v = std::clamp(top * (1 - ty) + bot * ty, 0.0f, 1.0f);
                tensor[c * plane + (size_t)y * mw + x] = (v - mean[c]) / stdv[c];
            }
        }
    }
}

// Normalises the depth map to 0..1 (min-max) and resizes it bilinearly to w x h (top-down rows).
inline void postprocess(const std::vector<float>& d, int dw, int dh, int w, int h, std::vector<float>& out) {
    auto [mnIt, mxIt] = std::minmax_element(d.begin(), d.end());
    const float mn = *mnIt, range = std::max(*mxIt - mn, 1e-6f);
    out.resize((size_t)w * h);
    const float sx = (float)dw / w, sy = (float)dh / h;
    for (int y = 0; y < h; ++y) {
        const float fy = std::clamp((y + 0.5f) * sy - 0.5f, 0.0f, (float)(dh - 1));
        const int y0 = (int)fy, y1 = std::min(y0 + 1, dh - 1);
        const float ty = fy - y0;
        for (int x = 0; x < w; ++x) {
            const float fx = std::clamp((x + 0.5f) * sx - 0.5f, 0.0f, (float)(dw - 1));
            const int x0 = (int)fx, x1 = std::min(x0 + 1, dw - 1);
            const float tx = fx - x0;
            const float top = d[(size_t)y0 * dw + x0] * (1 - tx) + d[(size_t)y0 * dw + x1] * tx;
            const float bot = d[(size_t)y1 * dw + x0] * (1 - tx) + d[(size_t)y1 * dw + x1] * tx;
            out[(size_t)y * w + x] = ((top * (1 - ty) + bot * ty) - mn) / range;
        }
    }
}

}  // namespace onnxfx::depth
