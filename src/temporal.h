// Temporal smoothing and the result cache.
//
// Smoothing is order-independent: the result for frame t depends only on the source frames
// t-r .. t+r, never on what was rendered before. Hosts skip frames during playback and render out
// of order (DaVinci Resolve does both), so anything that remembers "the previous render" would
// give different pictures in playback, scrubbing and export.
//
// Each frame's model result is cached under (effect instance, frame time, settings), together with
// a small thumbnail of the source frame. A cached result is used only if the source frame's
// thumbnail still matches, so an upstream change (a grade, another clip) runs the model again.
// The match has a tolerance because hosts do not always return bit-identical pixels for the same
// frame: DaVinci Resolve 20.1 gave slightly different pixels for a frame fetched as a neighbour and
// the same frame fetched again later, so an exact hash of the input missed most of the time.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "processing.h"

namespace onnxfx::temporal {

// One frame's result at the model's output size (see processing::modelResult).
// guide: the source frame's luma at the same size (see lumaGuide), for smoothing.
// thumb: the source frame's luma at kThumb x kThumb, to check that a cached result still fits.
struct FrameResult {
    std::vector<float> planes, guide, thumb;
    int ow = 0, oh = 0, chans = 0;
    size_t bytes() const { return (planes.size() + guide.size() + thumb.size()) * sizeof(float); }
};

constexpr int kThumb = 48;
constexpr float kThumbMeanTol = 0.003f, kThumbMaxTol = 0.03f;  // luma, 0..1

inline uint64_t mixKey(uint64_t h, uint64_t v) { return (h ^ (v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2))) * 0xff51afd7ed558ccdull; }

// Least-recently-used cache of frame results, bounded in bytes. Thread-safe.
class ResultCache {
public:
    explicit ResultCache(size_t maxBytes) : maxBytes_(maxBytes) {}

    std::shared_ptr<const FrameResult> get(uint64_t key) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = map_.find(key);
        if (it == map_.end()) { ++misses_; return nullptr; }
        order_.splice(order_.begin(), order_, it->second);
        ++hits_;
        return it->second->second;
    }

    // get() without counting a hit or miss.
    std::shared_ptr<const FrameResult> peek(uint64_t key) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = map_.find(key);
        return it == map_.end() ? nullptr : it->second->second;
    }

    void put(uint64_t key, std::shared_ptr<const FrameResult> r) {
        if (!r || r->bytes() > maxBytes_) return;
        std::lock_guard<std::mutex> lock(mutex_);
        if (auto it = map_.find(key); it != map_.end()) {
            bytes_ -= it->second->second->bytes();
            order_.erase(it->second);
            map_.erase(it);
        }
        bytes_ += r->bytes();
        order_.emplace_front(key, std::move(r));
        map_[key] = order_.begin();
        while (bytes_ > maxBytes_ && !order_.empty()) {
            bytes_ -= order_.back().second->bytes();
            map_.erase(order_.back().first);
            order_.pop_back();
        }
    }

    void stats(size_t& hits, size_t& misses, size_t& bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        hits = hits_, misses = misses_, bytes = bytes_;
    }

private:
    using Entry = std::pair<uint64_t, std::shared_ptr<const FrameResult>>;
    std::mutex mutex_;
    std::list<Entry> order_;  // most recent first
    std::unordered_map<uint64_t, std::list<Entry>::iterator> map_;
    size_t maxBytes_, bytes_ = 0, hits_ = 0, misses_ = 0;
};

// Luma of the source frame (w x h, rows from rowRGBA(y), top-down) averaged down to gw x gh.
// Used to see where the picture itself changed between frames.
template <class RowFn>
void lumaGuide(RowFn rowRGBA, int w, int h, int gw, int gh, std::vector<float>& g) {
    g.assign((size_t)gw * gh, 0.0f);
    processing::parallelFor(gh, [&](int b, int e) {
        std::vector<double> acc(gw);
        std::vector<int> cnt(gw);
        for (int gy = b; gy < e; ++gy) {
            std::fill(acc.begin(), acc.end(), 0.0);
            std::fill(cnt.begin(), cnt.end(), 0);
            const int y0 = (int)((int64_t)gy * h / gh), y1 = std::max(y0 + 1, (int)((int64_t)(gy + 1) * h / gh));
            for (int y = y0; y < std::min(y1, h); ++y) {
                const float* r = rowRGBA(y);
                for (int gx = 0; gx < gw; ++gx) {
                    const int x0 = (int)((int64_t)gx * w / gw), x1 = std::max(x0 + 1, (int)((int64_t)(gx + 1) * w / gw));
                    double s = 0;
                    for (int x = x0; x < std::min(x1, w); ++x) {
                        const float* p = r + (size_t)x * 4;
                        s += 0.2126f * std::clamp(p[0], 0.0f, 1.0f) + 0.7152f * std::clamp(p[1], 0.0f, 1.0f) + 0.0722f * std::clamp(p[2], 0.0f, 1.0f);
                    }
                    acc[gx] += s;
                    cnt[gx] += std::min(x1, w) - x0;
                }
            }
            for (int gx = 0; gx < gw; ++gx) g[(size_t)gy * gw + gx] = cnt[gx] ? (float)(acc[gx] / cnt[gx]) : 0.0f;
        }
    }, 4);
}

// Thumbnail of a source frame (see FrameResult::thumb): the luma of every second pixel of every
// second row, averaged into kThumb x kThumb cells. It only has to tell frames apart, so a quarter of
// the pixels is enough.
template <class RowFn>
void thumbnail(RowFn rowRGBA, int w, int h, std::vector<float>& t) {
    t.assign((size_t)kThumb * kThumb, 0.0f);
    processing::parallelFor(kThumb, [&](int b, int e) {
        for (int gy = b; gy < e; ++gy) {
            const int y0 = (int)((int64_t)gy * h / kThumb), y1 = std::max(y0 + 1, (int)((int64_t)(gy + 1) * h / kThumb));
            for (int gx = 0; gx < kThumb; ++gx) {
                const int x0 = (int)((int64_t)gx * w / kThumb), x1 = std::max(x0 + 1, (int)((int64_t)(gx + 1) * w / kThumb));
                double s = 0;
                int n = 0;
                for (int y = y0; y < std::min(y1, h); y += 2) {
                    const float* r = rowRGBA(y);
                    for (int x = x0; x < std::min(x1, w); x += 2, ++n) {
                        const float* p = r + (size_t)x * 4;
                        s += 0.2126f * std::clamp(p[0], 0.0f, 1.0f) + 0.7152f * std::clamp(p[1], 0.0f, 1.0f) + 0.0722f * std::clamp(p[2], 0.0f, 1.0f);
                    }
                }
                t[(size_t)gy * kThumb + gx] = n ? (float)(s / n) : 0.0f;
            }
        }
    }, 2);
}

// True if two thumbnails show the same frame. meanDiff/maxDiff report how far apart they are.
inline bool sameFrame(const std::vector<float>& a, const std::vector<float>& b, float& meanDiff, float& maxDiff) {
    meanDiff = maxDiff = 1.0f;
    if (a.size() != b.size() || a.empty()) return false;
    double sum = 0;
    float mx = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        sum += d;
        mx = std::max(mx, d);
    }
    meanDiff = (float)(sum / a.size()), maxDiff = mx;
    return meanDiff <= kThumbMeanTol && maxDiff <= kThumbMaxTol;
}

// One input to blend(): a frame's result and its offset from the frame being rendered (0 = that frame).
struct Sample {
    const FrameResult* result;
    int offset;
};

// Per-pixel weighted average of the samples' results. A neighbour at offset k gets
// exp(-0.5 (k/r)^2) * exp(-(d/sigma)^2), where d is how much the source luma at that pixel differs
// from the rendered frame's: where the picture moved, neighbours fade out, which limits ghosting.
// samples[0] must be offset 0. Neighbours of a different size are ignored.
inline void blend(const std::vector<Sample>& samples, int radius, float sigma, std::vector<float>& out) {
    const FrameResult& c = *samples[0].result;
    const size_t plane = (size_t)c.ow * c.oh;
    out = c.planes;
    std::vector<const Sample*> use;
    for (size_t s = 1; s < samples.size(); ++s) {
        const FrameResult& r = *samples[s].result;
        if (r.ow == c.ow && r.oh == c.oh && r.chans == c.chans && r.guide.size() == plane) use.push_back(&samples[s]);
    }
    if (use.empty() || radius <= 0 || c.guide.size() != plane) return;
    const std::vector<float>& g0 = c.guide;
    const float inv = 1.0f / std::max(sigma, 1e-4f);
    processing::parallelFor((int)plane, [&](int b, int e) {
        for (size_t i = (size_t)b; i < (size_t)e; ++i) {
            float wsum = 1.0f;
            float acc[4] = {0, 0, 0, 0};
            for (int ch = 0; ch < std::min(c.chans, 4); ++ch) acc[ch] = c.planes[ch * plane + i];
            for (const Sample* s : use) {
                const float k = (float)s->offset / radius, d = (s->result->guide[i] - g0[i]) * inv;
                const float wt = std::exp(-0.5f * k * k - d * d);
                wsum += wt;
                for (int ch = 0; ch < std::min(c.chans, 4); ++ch) acc[ch] += wt * s->result->planes[ch * plane + i];
            }
            for (int ch = 0; ch < std::min(c.chans, 4); ++ch) out[ch * plane + i] = acc[ch] / wsum;
        }
    }, 4096);
}

}  // namespace onnxfx::temporal
