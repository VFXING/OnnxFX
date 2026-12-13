// SAM 2.1 video tracking (see tracker.h). The graphs are the ONNX export of
// facebook/sam2.1-hiera-tiny with its memory modules (square-zero-labs/sam2.1-tiny-video-onnx):
//   image encoder    pixel_values [1,3,1024,1024] -> feats0, feats1, feats2, feats2_no_mem, vision_pos_embed
//   mask decoder     feats0, feats1, feats2_cond, input_points [1,1,N,2], input_labels [1,1,N]
//                    -> low_res_mask [1,1,256,256], high_res_mask, object_score_logits, object_pointer [1,1,256]
//   memory encoder   feats2, high_res_mask, object_score_logits [1,1], binarize -> memory_tokens, memory_pos [4096,1,64]
//   memory attention current features + positions [4096,1,256], memory + positions [28736,1,64] -> conditioned_feats
//   pointer_tpos     normalized_diffs [16] -> pointer_pos [16,64]
// The loop follows the export's reference (checked against PyTorch there): the key frame's memory
// (temporal encoding row 6) plus the 6 most recent frames' (rows offset - 1), padded to 7 blocks by
// repeating the last, and 16 object pointers (the key frame's, then the most recent, padded the same
// way) as 4 tokens of 64 each with pointer_tpos positions for |offset| / 15.
#include "tracker.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <unordered_map>

#include "json.h"
#include "log.h"
#include "ort_loader.h"
#include "processing.h"
#include "temporal.h"

namespace onnxfx::tracker {
namespace {

constexpr int kImage = 1024, kTokens = 64 * 64, kMemDim = 64, kHidden = 256;
constexpr int kMemBlocks = 7, kRecent = kMemBlocks - 1, kPointers = 16;
constexpr size_t kMaxTracks = 8;

// One effect's graphs, opened on first use and kept for the life of the process.
struct Graphs {
    OnnxModel *enc = nullptr, *dec = nullptr, *menc = nullptr, *att = nullptr, *ptp = nullptr;
    std::vector<float> tpe;  // kMemBlocks x kMemDim temporal positional encoding
    bool tried = false, ok = false;
};
std::map<size_t, Graphs> gGraphs;  // under engine::runtimeMutex()

struct Memory {
    std::vector<float> tokens, pos;  // kTokens x kMemDim each
    int frame = 0;
};
struct Pointer {
    std::vector<float> v;  // kHidden
    int frame = 0;
};
struct Direction {
    int frontier = 0;            // last frame tracked this way
    std::deque<Memory> recent;   // newest last, at most kRecent
    std::deque<Pointer> pointers;  // newest last, at most kPointers - 1
};
struct Stored {
    std::vector<uint8_t> mask;  // kMaskRes x kMaskRes, probability x 255
    std::vector<float> thumb;   // the source frame's thumbnail (temporal.h)
};
struct Track {
    std::mutex m;
    bool seeded = false;
    Memory cond;
    Pointer condPtr;
    Direction fwd, bwd;
    std::unordered_map<int, Stored> frames;
    uint64_t lastUse = 0;
    void reset() {
        seeded = false;
        cond = {}, condPtr = {}, fwd = {}, bwd = {};
        frames.clear();
    }
};
std::mutex gTracksMutex;
std::unordered_map<uint64_t, std::shared_ptr<Track>> gTracks;
uint64_t gTick = 0;

bool readFile(const std::wstring& path, std::string& text) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream s;
    s << f.rdbuf();
    text = s.str();
    return true;
}

// With engine::runtimeMutex() held.
Graphs* graphs(size_t index) {
    Graphs& g = gGraphs[index];
    if (g.tried) return g.ok ? &g : nullptr;
    g.tried = true;
    const EffectManifest& fx = engine::effects()[index];
    std::string text;
    try {
        if (!readFile(fx.pipelineFile("constants"), text)) throw std::runtime_error("cannot read the constants file");
        const json::Value c = json::parse(text);
        const json::Value* t = c.find("memory_temporal_positional_encoding");
        if (!t || !t->isArray() || t->a.size() != kMemBlocks) throw std::runtime_error("no 7-row memory_temporal_positional_encoding");
        for (const json::Value& row : t->a) {
            if (!row.isArray() || row.a.size() != kMemDim) throw std::runtime_error("memory_temporal_positional_encoding rows need 64 values");
            for (const json::Value& v : row.a) g.tpe.push_back((float)v.n);
        }
    } catch (const std::exception& e) {
        log(fx.id + ": constants: " + e.what());
        return nullptr;
    }
    g.enc = engine::openPipelineModel(fx.id, fx.modelGpu, {});
    g.dec = g.enc ? engine::openPipelineModel(fx.id, fx.pipelineFile("mask_decoder"), {}) : nullptr;
    g.menc = g.dec ? engine::openPipelineModel(fx.id, fx.pipelineFile("memory_encoder"), {}) : nullptr;
    g.att = g.menc ? engine::openPipelineModel(fx.id, fx.pipelineFile("memory_attention"), {}) : nullptr;
    g.ptp = g.att ? engine::openPipelineModel(fx.id, fx.pipelineFile("pointer_tpos"), {{"num_pointers", kPointers}}) : nullptr;
    g.ok = g.ptp != nullptr;
    return g.ok ? &g : nullptr;
}

bool run(const std::string& id, OnnxModel* m, const std::vector<const NamedTensor*>& in, const std::vector<std::string>& outs,
         std::vector<NamedTensor>& out) {
    std::string err;
    std::lock_guard<std::mutex> lock(engine::runtimeMutex());
    if (m->runNamed(in, outs, out, err)) return true;
    log(id + ": RUN FAILED: " + err);
    return false;
}

struct Features {
    NamedTensor f0, f1, f2, f2NoMem, pos;
};

bool encode(const EffectManifest& fx, Graphs& g, const engine::RowFn& rows, int w, int h, bool linear, Features& f) {
    NamedTensor px{"pixel_values", {1, 3, kImage, kImage}};
    processing::toTensor(rows, w, h, kImage, kImage, fx, px.data, linear);
    std::vector<NamedTensor> o;
    if (!run(fx.id, g.enc, {&px}, {"feats0", "feats1", "feats2", "feats2_no_mem", "vision_pos_embed"}, o)) return false;
    f.f0 = std::move(o[0]), f.f1 = std::move(o[1]), f.f2 = std::move(o[2]), f.f2NoMem = std::move(o[3]), f.pos = std::move(o[4]);
    return true;
}

struct Decoded {
    NamedTensor low, high, score, pointer;
};

// cond: the image features the decoder conditions on (renamed to its input name here).
bool decode(const EffectManifest& fx, Graphs& g, Features& f, NamedTensor& cond, const NamedTensor& points, const NamedTensor& labels,
            Decoded& d) {
    cond.name = "feats2_cond";
    std::vector<NamedTensor> o;
    if (!run(fx.id, g.dec, {&f.f0, &f.f1, &cond, &points, &labels}, {"low_res_mask", "high_res_mask", "object_score_logits", "object_pointer"},
             o))
        return false;
    d.low = std::move(o[0]), d.high = std::move(o[1]), d.score = std::move(o[2]), d.pointer = std::move(o[3]);
    if (d.low.data.size() != (size_t)kMaskRes * kMaskRes || d.pointer.data.size() != kHidden || d.score.data.size() != 1) {
        log(fx.id + ": unexpected mask decoder output sizes");
        return false;
    }
    return true;
}

bool encodeMemory(const EffectManifest& fx, Graphs& g, Features& f, Decoded& d, bool binarize, int frame, Memory& mem) {
    d.score.shape = {1, 1};
    NamedTensor bin{"binarize", {}, {binarize ? 1.0f : 0.0f}};
    std::vector<NamedTensor> o;
    if (!run(fx.id, g.menc, {&f.f2, &d.high, &d.score, &bin}, {"memory_tokens", "memory_pos"}, o)) return false;
    if (o[0].data.size() != (size_t)kTokens * kMemDim || o[1].data.size() != (size_t)kTokens * kMemDim) {
        log(fx.id + ": unexpected memory encoder output sizes");
        return false;
    }
    mem.tokens = std::move(o[0].data), mem.pos = std::move(o[1].data), mem.frame = frame;
    return true;
}

Stored store(const NamedTensor& low, std::vector<float> thumb) {
    Stored s;
    s.mask.resize(low.data.size());
    for (size_t i = 0; i < low.data.size(); ++i)
        s.mask[i] = (uint8_t)std::lround(255.0f / (1.0f + std::exp(-std::clamp(low.data[i], -60.0f, 60.0f))));
    s.thumb = std::move(thumb);
    return s;
}

bool seed(const EffectManifest& fx, Graphs& g, Track& t, const Prompt& p, int key, const engine::RowFn& rows, int w, int h, bool linear) {
    Features f;
    if (!encode(fx, g, rows, w, h, linear, f)) return false;
    const float x0 = std::min(p.x0, p.x1), x1 = std::max(p.x0, p.x1), y0 = std::min(p.y0, p.y1), y1 = std::max(p.y0, p.y1);
    NamedTensor pts{"input_points"}, labels{"input_labels"};
    if (x1 - x0 < 0.005f && y1 - y0 < 0.005f) {  // a click
        pts.shape = {1, 1, 1, 2}, pts.data = {(x0 + x1) * 0.5f * kImage, (y0 + y1) * 0.5f * kImage};
        labels.shape = {1, 1, 1}, labels.ints = {1};
    } else {  // a box: top-left (label 2), bottom-right (label 3)
        pts.shape = {1, 1, 2, 2}, pts.data = {x0 * kImage, y0 * kImage, x1 * kImage, y1 * kImage};
        labels.shape = {1, 1, 2}, labels.ints = {2, 3};
    }
    Decoded d;
    if (!decode(fx, g, f, f.f2NoMem, pts, labels, d) || !encodeMemory(fx, g, f, d, true, key, t.cond)) return false;
    t.condPtr = {std::move(d.pointer.data), key};
    std::vector<float> thumb;
    temporal::thumbnail(rows, w, h, thumb);
    t.frames[key] = store(d.low, std::move(thumb));
    t.fwd = {}, t.bwd = {};
    t.fwd.frontier = t.bwd.frontier = key;
    t.seeded = true;
    return true;
}

// Tracks `frame`, the next one after dir's frontier.
bool step(const EffectManifest& fx, Graphs& g, Track& t, Direction& dir, int frame, const engine::RowFn& rows, int w, int h, bool linear) {
    Features f;
    if (!encode(fx, g, rows, w, h, linear, f)) return false;

    // Memory bank: the key frame's memory, then the recent frames' (newest first), padded to 7 blocks.
    std::vector<std::pair<const Memory*, int>> blocks{{&t.cond, kMemBlocks - 1}};
    for (auto it = dir.recent.rbegin(); it != dir.recent.rend(); ++it)
        blocks.push_back({&*it, std::clamp(std::abs(frame - it->frame), 1, kRecent) - 1});
    while (blocks.size() < kMemBlocks) blocks.push_back(blocks.back());
    // Object pointers: the key frame's, then the recent ones (newest first), padded to 16.
    std::vector<const Pointer*> ptrs{&t.condPtr};
    for (auto it = dir.pointers.rbegin(); it != dir.pointers.rend() && ptrs.size() < kPointers; ++it) ptrs.push_back(&*it);
    while (ptrs.size() < kPointers) ptrs.push_back(ptrs.back());
    NamedTensor diffs{"normalized_diffs", {kPointers}};
    for (const Pointer* q : ptrs) diffs.data.push_back(std::abs(frame - q->frame) / (float)(kPointers - 1));
    std::vector<NamedTensor> po;
    if (!run(fx.id, g.ptp, {&diffs}, {"pointer_pos"}, po)) return false;
    if (po[0].data.size() != (size_t)kPointers * kMemDim) {
        log(fx.id + ": unexpected pointer_tpos output size");
        return false;
    }

    const size_t memRows = (size_t)kMemBlocks * kTokens + kPointers * (kHidden / kMemDim);
    NamedTensor mem{"memory", {(int64_t)memRows, 1, kMemDim}}, memPos{"memory_pos", {(int64_t)memRows, 1, kMemDim}};
    mem.data.reserve(memRows * kMemDim), memPos.data.reserve(memRows * kMemDim);
    for (const auto& [m, row] : blocks) {
        mem.data.insert(mem.data.end(), m->tokens.begin(), m->tokens.end());
        const float* pe = &g.tpe[(size_t)row * kMemDim];
        for (int k = 0; k < kTokens; ++k)
            for (int c = 0; c < kMemDim; ++c) memPos.data.push_back(m->pos[(size_t)k * kMemDim + c] + pe[c]);
    }
    for (size_t i = 0; i < ptrs.size(); ++i) {
        mem.data.insert(mem.data.end(), ptrs[i]->v.begin(), ptrs[i]->v.end());  // 256 = 4 tokens of 64
        for (int k = 0; k < kHidden / kMemDim; ++k) memPos.data.insert(memPos.data.end(), &po[0].data[i * kMemDim], &po[0].data[(i + 1) * kMemDim]);
    }
    // Current features [1,256,64,64] -> tokens [4096,1,256].
    auto tokens = [](const NamedTensor& x, const char* name) {
        NamedTensor t{name, {kTokens, 1, kHidden}};
        t.data.resize((size_t)kTokens * kHidden);
        for (int c = 0; c < kHidden; ++c)
            for (int k = 0; k < kTokens; ++k) t.data[(size_t)k * kHidden + c] = x.data[(size_t)c * kTokens + k];
        return t;
    };
    if (f.f2.data.size() != (size_t)kHidden * kTokens || f.pos.data.size() != (size_t)kHidden * kTokens) {
        log(fx.id + ": unexpected image encoder output sizes");
        return false;
    }
    const NamedTensor cur = tokens(f.f2, "current_vision_features"), curPos = tokens(f.pos, "current_vision_position_embeddings");
    std::vector<NamedTensor> ao;
    if (!run(fx.id, g.att, {&cur, &curPos, &mem, &memPos}, {"conditioned_feats"}, ao)) return false;

    const NamedTensor pts{"input_points", {1, 1, 1, 2}, {0.0f, 0.0f}}, labels{"input_labels", {1, 1, 1}, {}, {-1}};
    Decoded d;
    Memory m;
    if (!decode(fx, g, f, ao[0], pts, labels, d) || !encodeMemory(fx, g, f, d, false, frame, m)) return false;
    dir.recent.push_back(std::move(m));
    while (dir.recent.size() > kRecent) dir.recent.pop_front();
    dir.pointers.push_back({std::move(d.pointer.data), frame});
    while (dir.pointers.size() > kPointers - 1) dir.pointers.pop_front();
    std::vector<float> thumb;
    temporal::thumbnail(rows, w, h, thumb);
    t.frames[frame] = store(d.low, std::move(thumb));
    dir.frontier = frame;
    return true;
}

uint64_t trackKey(size_t index, uint64_t instance, int keyFrame, const Prompt& p, bool linear) {
    uint64_t k = temporal::mixKey(index, instance);
    for (float v : {p.x0, p.y0, p.x1, p.y1}) k = temporal::mixKey(k, (uint64_t)std::llround(v * 100000.0));
    k = temporal::mixKey(k, (uint64_t)(int64_t)keyFrame);
    return temporal::mixKey(k, linear ? 1 : 0);
}

std::shared_ptr<Track> findTrack(uint64_t key, bool create) {
    std::lock_guard<std::mutex> lock(gTracksMutex);
    auto it = gTracks.find(key);
    if (it != gTracks.end()) {
        it->second->lastUse = ++gTick;
        return it->second;
    }
    if (!create) return nullptr;
    while (gTracks.size() >= kMaxTracks) {  // drop the least recently used track nobody is using
        auto oldest = gTracks.end();
        for (auto i = gTracks.begin(); i != gTracks.end(); ++i)
            if (i->second.use_count() == 1 && (oldest == gTracks.end() || i->second->lastUse < oldest->second->lastUse)) oldest = i;
        if (oldest == gTracks.end()) break;
        gTracks.erase(oldest);
    }
    auto t = std::make_shared<Track>();
    t->lastUse = ++gTick;
    gTracks[key] = t;
    return t;
}

void toFloat(const Stored& s, std::vector<float>& out) {
    out.resize(s.mask.size());
    for (size_t i = 0; i < s.mask.size(); ++i) out[i] = s.mask[i] / 255.0f;
}

}  // namespace

bool matte(size_t index, uint64_t instance, int keyFrame, const Prompt& prompt, bool linear, int frame, const engine::RowFn& rows, int w,
           int h, const FetchFn& fetch, const std::function<bool()>& aborted, std::vector<float>& out, Info& info) {
    using Clock = std::chrono::steady_clock;
    const EffectManifest& fx = engine::effects()[index];
    std::shared_ptr<Track> track = findTrack(trackKey(index, instance, keyFrame, prompt, linear), true);
    std::lock_guard<std::mutex> lock(track->m);
    std::vector<float> thumb;
    temporal::thumbnail(rows, w, h, thumb);
    if (auto it = track->frames.find(frame); it != track->frames.end()) {
        float meanDiff = 0, maxDiff = 0;
        if (temporal::sameFrame(it->second.thumb, thumb, meanDiff, maxDiff)) {
            toFloat(it->second, out);
            info.cached = true;
            return true;
        }
        char buf[200];
        snprintf(buf, sizeof(buf), "%s t=%d: the source changed (thumbnail mean diff %.4f, max %.4f): tracking again from key frame %d",
                 fx.id.c_str(), frame, meanDiff, maxDiff, keyFrame);
        log(buf);
        track->reset();
    }
    Graphs* g = nullptr;
    {
        std::lock_guard<std::mutex> rl(engine::runtimeMutex());
        g = graphs(index);
    }
    if (!g) return false;
    info.provider = g->enc->provider();
    const auto t0 = Clock::now();
    bool ok = true;
    if (!track->seeded) {
        char buf[200];
        snprintf(buf, sizeof(buf), "%s: new track from key frame %d, box %.3f,%.3f - %.3f,%.3f (0..1 of the frame, top-down)", fx.id.c_str(),
                 keyFrame, prompt.x0, prompt.y0, prompt.x1, prompt.y1);
        log(buf);
        if (frame == keyFrame) ok = seed(fx, *g, *track, prompt, keyFrame, rows, w, h, linear);
        else if (!fetch(keyFrame, [&](const engine::RowFn& r, int fw, int fh) { ok = seed(fx, *g, *track, prompt, keyFrame, r, fw, fh, linear); })) {
            log(fx.id + ": cannot read key frame " + std::to_string(keyFrame) + " from the host");
            return false;
        }
        if (!ok) return false;
        ++info.tracked;
    }
    Direction& dir = frame >= keyFrame ? track->fwd : track->bwd;
    const int stepBy = frame >= keyFrame ? 1 : -1;
    const int startedAt = dir.frontier;
    double stepMs = 0;  // in the model; the rest of the time is the host handing over frames
    auto timedStep = [&](int f, const engine::RowFn& r, int fw, int fh) {
        const auto s0 = Clock::now();
        const bool done = step(fx, *g, *track, dir, f, r, fw, fh, linear);
        stepMs += std::chrono::duration<double, std::milli>(Clock::now() - s0).count();
        return done;
    };
    while (dir.frontier != frame) {
        if (aborted && aborted()) {
            log(fx.id + ": tracking cancelled by the host at frame " + std::to_string(dir.frontier));
            return false;
        }
        const int f = dir.frontier + stepBy;
        if (f == frame) ok = timedStep(f, rows, w, h);
        else if (!fetch(f, [&](const engine::RowFn& r, int fw, int fh) { ok = timedStep(f, r, fw, fh); })) {
            log(fx.id + ": cannot read frame " + std::to_string(f) + " from the host");
            return false;
        }
        if (!ok) return false;
        ++info.tracked;
    }
    info.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    toFloat(track->frames[frame], out);
    char buf[300];
    const int n = std::max(1, info.tracked);
    snprintf(buf, sizeof(buf), "%s t=%d: tracked %d frame(s) from %d (key frame %d) in %.0f ms, %.0f ms per frame (model %.0f, host %.0f), via %s",
             fx.id.c_str(), frame, info.tracked, startedAt, keyFrame, info.ms, info.ms / n, stepMs / n, (info.ms - stepMs) / n,
             info.provider.c_str());
    log(buf);
    return true;
}

bool pending(size_t index, uint64_t instance, int keyFrame, const Prompt& prompt, bool linear, int frame, int& from, int& to) {
    from = std::min(keyFrame, frame), to = std::max(keyFrame, frame);
    std::shared_ptr<Track> track = findTrack(trackKey(index, instance, keyFrame, prompt, linear), false);
    if (!track) return true;
    std::unique_lock<std::mutex> lock(track->m, std::try_to_lock);
    if (!lock.owns_lock() || !track->seeded) return true;  // busy tracking: say the whole range
    if (track->frames.count(frame)) return false;
    const Direction& dir = frame >= keyFrame ? track->fwd : track->bwd;
    from = std::min(dir.frontier, frame), to = std::max(dir.frontier, frame);
    return true;
}

}  // namespace onnxfx::tracker
