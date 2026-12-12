// Temporal smoothing and the result cache.
//
// Smoothing is order-independent: the result for frame t depends only on the source frames
// t-r .. t+r, never on what was rendered before. Hosts skip frames during playback and render out
// of order (DaVinci Resolve does both), so anything that remembers "the previous render" would
// give different pictures in playback, scrubbing and export.
//
// Each frame's model result is cached under a hash of the model's input tensor, so neighbours
// already computed (and repeated render calls for the same frame) cost no inference.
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
struct FrameResult {
    std::vector<float> planes, guide;
    int ow = 0, oh = 0, chans = 0;
    size_t bytes() const { return (planes.size() + guide.size()) * sizeof(float); }
};

// 64-bit hash of the tensor contents and a seed (effect, class, input size...). Four lanes of
// FNV-style mixing over 32-bit words, so it runs at memory speed.
inline uint64_t hashTensor(const std::vector<float>& v, uint64_t seed) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(v.data());
    const size_t n = v.size();
    uint64_t lane[4] = {0xcbf29ce484222325ull ^ seed, 0x84222325cbf29ce4ull, 0x9e3779b97f4a7c15ull, 0xc2b2ae3d27d4eb4full ^ n};
    size_t i = 0;
    for (; i + 4 <= n; i += 4)
        for (int k = 0; k < 4; ++k) lane[k] = (lane[k] ^ p[i + k]) * 0x100000001b3ull;
    for (; i < n; ++i) lane[0] = (lane[0] ^ p[i]) * 0x100000001b3ull;
    uint64_t h = seed;
    for (uint64_t l : lane) { h ^= l + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); }
    return h;
}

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
