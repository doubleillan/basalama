// Real file-backed CPU fixture. No CUDA model, peer, cache, startup or inference.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "models/deepseek41/stage_device_reader.hpp"
#include "models/deepseek41/stage_metadata.hpp"
#include "models/deepseek41/stage_cache.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace ds = basalt::models::deepseek41;
using ds::StageDeviceReader;
using ds::StageEnd;

struct RecordingPlan {
    std::vector<int> descriptors;
    std::vector<basalt::core::LoadItem> items;

    int file_fd(int fd) {
        assert(fd >= 0);
        descriptors.push_back(fd);
        return int(descriptors.size() - 1);
    }
    void add(basalt::core::LoadItem item) { items.push_back(item); }
};

struct Fixture {
    std::filesystem::path path;
    ~Fixture() {
        std::error_code err;
        std::filesystem::remove(path, err);
    }
    std::string utf8() const {
        const auto p = path.u8string();
        return {p.begin(), p.end()};
    }
};

bool write_fixture(const Fixture& f, bool overlap = false, const std::vector<std::string>& dense = {}) {
    std::ofstream file(f.path, std::ios::binary | std::ios::trunc);
    auto number = [&](auto x) { file.write(reinterpret_cast<const char*>(&x), sizeof x); };
    auto text = [&](std::string_view s) { number(uint64_t(s.size())); file.write(s.data(), std::streamsize(s.size())); };
    std::vector<std::pair<std::string_view, uint32_t>> names = {
        {"blk.0.ffn_gate_inp.weight", 30}, {"blk.19.ffn_norm.weight", 0}, {"blk.20.ffn_norm.weight", 0},
        {"blk.20.ffn_gate_exps.weight", 0}, {"blk.20.engram_gate.weight", 0},
        {"output.weight", 0}, {"output_norm.weight", 0}, {"token_embd.weight", 0}, {"per_layer_token_embd.weight", 0},
        {"blk.30.ffn_norm.weight", 0}, {"blk.31.ffn_norm.weight", 0},
    };
    if (!dense.empty()) {
        names.clear();
        for (const auto& key : dense) names.emplace_back(key, 0);
    }
    number(uint32_t(0x46554747)); number(uint32_t(3)); number(uint64_t(std::size(names))); number(uint64_t(5));
    text("general.architecture"); number(uint32_t(basalt::MetaType::STRING)); text("deepseek41");
    auto kv = [&](std::string_view k, uint32_t x) { text(k); number(uint32_t(basalt::MetaType::U32)); number(x); };
    kv("deepseek41.block_count", 40); kv("deepseek41.embedding_length", 5120);
    kv("basalama.stage.first_layer", 0); kv("basalama.stage.last_layer", 39);
    uint64_t at = 0;
    for (auto [k, type] : names) {
        text(k); number(uint32_t(1)); number(uint64_t(4)); number(type);
        number(overlap && at == 32 ? uint64_t(0) : at);
        at += 32;
    }
    while (file && (uint64_t(file.tellp()) % 32)) file.put(0);
    for (size_t i = 0; i < std::size(names); ++i) {
        std::array<char, 32> bytes;
        bytes.fill(char(11 + i));
        file.write(bytes.data(), std::streamsize(bytes.size()));
    }
    return bool(file);
}

std::string recipe(const basalt::GgufModel& model, StageEnd role, const std::vector<std::string>& names,
                   std::string_view mutate = {}, int cut = 20) {
    const bool front = role == StageEnd::Front;
    std::ostringstream s;
    s << R"({"format":"deepseek1214-device-extents-v1","role":")" << (front ? "front" : "rear") << '"'
      << R"(,"begin":)" << (front ? 0 : cut) << R"(,"end":)" << (front ? cut : 40)
      << R"(,"shard_sizes":[)" << model.shard(0).file_size() << R"(],"tensors":{)";
    bool comma = false;
    for (const auto& name : names) {
        if (comma) s << ',';
        comma = true;
        const auto* t = model.find(name);
        assert(t);
        s << '"' << name << R"(":{"shard":)" << (mutate == "shard" ? 1 : 0)
          << R"(,"type_id":)" << (mutate == "type" ? t->type + 1 : t->type)
          << R"(,"offset":)" << model.shard(0).data_start() + t->offset + (mutate == "offset" ? 1 : 0)
          << R"(,"bytes":)" << basalt::tensor_payload_bytes(*t) + (mutate == "bytes" ? 1 : 0)
          << R"(,"shape":[)" << t->shape[0] + (mutate == "shape" ? 1 : 0) << "]}";
    }
    s << "}}";
    return s.str();
}

void check_compression_metadata() {
    basalt::MetaValue raw;
    raw.type = basalt::MetaType::ARRAY;
    raw.elem = basalt::MetaType::U32;
    for (unsigned il = 0; il < 43; ++il) {
        basalt::MetaValue v;
        v.u = il < 2 || il >= 40 ? 0 : il < 20 ? 2 : 1;
        raw.items.push_back(v);
    }
    raw.count = raw.items.size();
    const auto extended = ds::stage_meta::compression_ratios(&raw);
    assert(extended && extended->size() == 40 && extended->at(19) == 2 && extended->at(20) == 1);
    raw.items[42].u = 1;
    assert(!ds::stage_meta::compression_ratios(&raw));
    raw.items.resize(40);
    raw.count = 40;
    assert(ds::stage_meta::compression_ratios(&raw) == extended);
    raw.items[20].u = 2;
    assert(!ds::stage_meta::compression_ratios(&raw));  // a different KV dependency across the split
    raw.items[20].u = 1;
    raw.items[20].type = basalt::MetaType::F32;
    raw.items[20].f = 1;
    assert(!ds::stage_meta::compression_ratios(&raw));  // integer metadata, not a coercion
    raw.items[20].type = basalt::MetaType::U32;
    raw.items.pop_back();
    assert(!ds::stage_meta::compression_ratios(&raw));
}

void check_cache_batch() {
    using namespace ds::stage_cache;
    ReplicaCursor cursor;
    assert(cursor.commit(0, 52) && cursor.ready(52));
    assert(!cursor.commit(51, 2) && !cursor.commit(52, 0) && !cursor.commit(52, 1048576));
    assert(cursor.commit(52, 256) && cursor.commit(308) && cursor.ready(309));
    cursor.reset();
    assert(cursor.ready(0));
    for (int ratio : {1, 2}) {
        for (int pos : {0, 1, 17, 255}) {
            for (int count : {1, 2, 3, 31, 52, 256, 1024}) {
                const Rows frame{pos, count, ratio};
                std::vector<uint8_t> data(frame.stride() * count, 0xff);
                int complete = 0;
                for (int t = 0; t < count; ++t) {
                    const int visible = (pos + t + 1) / ratio;
                    if ((pos + t + 1) % ratio == 0) {
                        assert(t == frame.first_complete() + ratio * complete);
                        assert(visible - 1 == frame.first_cache_row() + complete);
                        ++complete;
                    }
                    const int32_t last = visible - 1, zero = 0;
                    auto* row = data.data() + t * frame.stride();
                    std::memcpy(row + Tail::kSelectedOffset, &last, 4);
                    if (ratio == 1) std::memcpy(row + Tail::kCandidateCountOffset, &zero, 4);
                }
                assert(frame.complete_count() == complete && frame.validate(data));
                assert(!frame.validate(std::span<const uint8_t>(data).subspan(1)));
                // A middle position cannot select a row made visible only later in this frame.
                const int t = count / 2;
                const int32_t future = (pos + t + 1) / ratio;
                std::memcpy(data.data() + t * frame.stride() + Tail::kSelectedOffset, &future, 4);
                assert(!frame.validate(data));
            }
        }
    }
}

void check_cache_tail() {
    using namespace ds::stage_cache;
    ReplicaCursor cursor;
    assert(cursor.commit(0) && !cursor.commit(0) && !cursor.commit(2) && cursor.commit(1));
    cursor.reset();
    assert(!cursor.commit(1) && cursor.commit(0) && cursor.commit(1));
    std::vector<uint8_t> tail(Tail::kBytes, 0xff);
    const auto write = [&](size_t off, int32_t val) { std::memcpy(tail.data() + off, &val, sizeof(val)); };
    const auto half = std::span<const uint8_t>(tail).first(Tail::kCandidateCountOffset);
    assert(valid(half, 0, 2) && !valid(half, 0, 1) && !valid(tail, 0, 2));
    write(Tail::kSelectedOffset, 0);
    assert(!valid(half, 0, 2) && valid(half, 1, 2));
    write(Tail::kSelectedOffset, 1);
    assert(!valid(half, 2, 2) && valid(half, 3, 2));
    write(Tail::kSelectedOffset, 0);
    write(Tail::kCandidateCountOffset, 1);
    write(Tail::kCandidateIdsOffset, 0);
    assert(valid(tail, 0) && valid(tail, 30) && !valid(tail, -1));
    assert(!valid(std::span<const uint8_t>(tail).first(tail.size() - 1), 30));
    write(Tail::kCandidateCountOffset, 2);
    write(Tail::kCandidateIdsOffset + sizeof(int32_t), 1);
    assert(!valid(tail, 7) && valid(tail, 8));
    write(Tail::kCandidateIdsOffset + sizeof(int32_t), 0);
    assert(!valid(tail, 8));  // duplicate candidate
    write(Tail::kCandidateIdsOffset + sizeof(int32_t), 1);
    write(Tail::kSelectedOffset + 2 * sizeof(int32_t), 3);
    assert(!valid(tail, 8));  // populated slot after padding
    write(Tail::kSelectedOffset + 2 * sizeof(int32_t), -1);
    write(Tail::kSelectedOffset + sizeof(int32_t), 9);
    assert(!valid(tail, 8) && valid(tail, 9));   // future position
    write(Tail::kCandidateCountOffset, INT32_MAX);
    assert(!valid(tail, 30));

    // Empty, partial and full lists. A stray byte anywhere in the padded suffix is still invalid.
    std::fill(tail.begin(), tail.end(), 0xff);
    write(Tail::kCandidateCountOffset, 0);
    assert(valid(tail, 0));
    for (size_t i : {Tail::kSelectedOffset + 5, Tail::kCandidateCountOffset - 1,
                     Tail::kCandidateIdsOffset, Tail::kCandidateIdsOffset + 333, Tail::kBytes - 1}) {
        tail[i] = 0xfe;
        assert(!valid(tail, 0));
        if (i < Tail::kCandidateCountOffset) assert(!valid(half, 0, 2));
        tail[i] = 0xff;
    }
    constexpr int last = ds::IndexerArgs{}.block_size * Tail::kCandidateCount - 1;
    for (int j = 0; j < Tail::kSelectedCount; ++j) write(Tail::kSelectedOffset + sizeof(int32_t) * j, j);
    for (int j = 0; j < Tail::kCandidateCount; ++j) write(Tail::kCandidateIdsOffset + sizeof(int32_t) * j, j);
    write(Tail::kCandidateCountOffset, Tail::kCandidateCount);
    assert(valid(tail, last) && valid(half, last, 2));
    write(Tail::kCandidateCountOffset, Tail::kCandidateCount - 1);
    assert(!valid(tail, last));
    write(Tail::kBytes - sizeof(int32_t), -1);
    assert(valid(tail, last));
    write(Tail::kCandidateCountOffset, Tail::kCandidateCount);
    assert(!valid(tail, last));  // a declared candidate cannot be padding
}

int main(int argc, char** argv) {
    check_compression_metadata();
    check_cache_tail();
    check_cache_batch();
    // Optional gate for a local generated real descriptor: headers and open only, never a payload read.
    if (argc == 2) {
        std::string err, metadata;
        for (int c = std::getchar(); c != EOF && metadata.size() <= 256 * 1024; c = std::getchar())
            metadata.push_back(static_cast<char>(c));
        const basalt::GgufModel model(basalt::gguf_split_paths(argv[1]));
        if (!ds::stage_meta::compression_ratios(model.meta().get("deepseek41.attention.compress_ratios"))) {
            std::fputs("1214 compression metadata does not match the stage contract\n", stderr);
            return 1;
        }
        const auto reader = StageDeviceReader::bind(model, StageEnd::Front, metadata, err);
        if (!reader) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        std::puts("ds41_stage_device_reader_test: front header and descriptor bound (no payload reads)");
        return 0;
    }

    const auto id = std::chrono::steady_clock::now().time_since_epoch().count();
    Fixture f{std::filesystem::temp_directory_path() / ("ds41_stage_device_" + std::to_string(id) + ".gguf")};
    std::string err;
    {
        // Exercise native reader admission with over 800 owned records per
        // large stage, using a small file with the full set of layer names.
        std::vector<std::string> keys{"output.weight", "output_norm.weight"};
        for (int il = 0; il < 40; ++il) {
            for (const char* suffix : {
                    "attn_norm.weight", "attn_kv.weight", "attn_kv_a_norm.weight", "attn_q_a.weight", "attn_q_a_norm.weight",
                    "attn_q_b.weight", "attn_output_a.weight", "attn_output_b.weight", "attn_sinks.weight", "ffn_norm.weight",
                    "ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                    "ffn_down_shexp.weight", "hc_attn_fn.weight", "hc_ffn_fn.weight", "hc_attn_base.weight",
                    "hc_ffn_base.weight", "hc_attn_scale.weight", "hc_ffn_scale.weight"})
                keys.push_back("blk." + std::to_string(il) + "." + suffix);
        }
        assert(write_fixture(f, false, keys));
        const basalt::GgufModel model({f.utf8()});
        for (int cut = 1; cut < 40; ++cut) {
            std::vector<std::string> lhs(keys.begin() + 2, keys.begin() + 2 + 21 * cut);
            std::vector<std::string> rhs(keys.begin() + 2 + 21 * cut, keys.end());
            rhs.insert(rhs.end(), keys.begin(), keys.begin() + 2);
            assert(StageDeviceReader::bind(model, StageEnd::Front, recipe(model, StageEnd::Front, lhs, {}, cut), err, cut));
            assert(StageDeviceReader::bind(model, StageEnd::Rear, recipe(model, StageEnd::Rear, rhs, {}, cut), err, cut));
        }
    }
    assert(write_fixture(f));
    std::unique_ptr<StageDeviceReader> front, rear;
    {
        const basalt::GgufModel model({f.utf8()});
        std::vector<std::string> fs{"blk.0.ffn_gate_inp.weight", "blk.19.ffn_norm.weight"};
        std::vector<std::string> rs{"blk.20.ffn_norm.weight", "blk.30.ffn_norm.weight", "blk.31.ffn_norm.weight",
                                    "output.weight", "output_norm.weight"};
        const auto fn = recipe(model, StageEnd::Front, fs), rn = recipe(model, StageEnd::Rear, rs);
        front = StageDeviceReader::bind(model, StageEnd::Front, fn, err);
        rear = StageDeviceReader::bind(model, StageEnd::Rear, rn, err);
        assert(front && rear);
        const int c31 = ds::stage_handoff::kCacheStageCut;
        const std::vector<std::string> wide{"blk.0.ffn_gate_inp.weight", "blk.19.ffn_norm.weight",
                                            "blk.20.ffn_norm.weight", "blk.30.ffn_norm.weight"};
        const std::vector<std::string> narrow{"blk.31.ffn_norm.weight", "output.weight", "output_norm.weight"};
        const auto wf = StageDeviceReader::bind(model, StageEnd::Front, recipe(model, StageEnd::Front, wide, {}, c31), err, c31);
        const auto nr = StageDeviceReader::bind(model, StageEnd::Rear, recipe(model, StageEnd::Rear, narrow, {}, c31), err, c31);
        assert(wf && nr && wf->find("blk.30.ffn_norm.weight") && !nr->find("blk.30.ffn_norm.weight"));
        assert(!wf->find("blk.31.ffn_norm.weight") && nr->find("blk.31.ffn_norm.weight"));
        assert(!StageDeviceReader::bind(model, StageEnd::Rear, rn, err, c31));  // wrong cut
        assert(!StageDeviceReader::bind(model, StageEnd::Front, rn, err));  // role can't be overruled
        for (const auto& bad : {"shard", "offset", "bytes", "shape", "type"})
            assert(!StageDeviceReader::bind(model, StageEnd::Front, recipe(model, StageEnd::Front, fs, bad), err));
        assert(!StageDeviceReader::bind(model, StageEnd::Front, recipe(model, StageEnd::Front, {fs[0]}), err));
        for (const auto& forbidden : {"output.weight", "token_embd.weight", "blk.20.ffn_norm.weight",
                                      "per_layer_token_embd.weight", "blk.20.ffn_gate_exps.weight"}) {
            auto extra = fs;
            extra.push_back(forbidden);
            assert(!StageDeviceReader::bind(model, StageEnd::Front, recipe(model, StageEnd::Front, extra), err));
        }
        for (const auto& forbidden : {"token_embd.weight", "per_layer_token_embd.weight",
                                      "blk.20.ffn_gate_exps.weight", "blk.20.engram_gate.weight"}) {
            auto extra = rs;
            extra.push_back(forbidden);
            assert(!StageDeviceReader::bind(model, StageEnd::Rear, recipe(model, StageEnd::Rear, extra), err));
        }
    }
    // Header reader already destroyed: the validated local read handles own the file.
    const auto* gate = front->find("blk.0.ffn_gate_inp.weight");
    assert(gate && gate->bytes == 8 && gate->device_bytes == 16 && gate->type == 30 && gate->device_type == 0);
    std::array<uint8_t, 8> raw;
    assert(front->read("blk.0.ffn_gate_inp.weight", raw, err));
    assert(std::all_of(raw.begin(), raw.end(), [](uint8_t x) { return x == 11; }));
    raw.fill(92);
    assert(!front->read("blk.19.ffn_norm.weight", raw, err));  // short span
    assert(!front->read("blk.20.ffn_norm.weight", raw, err));  // off-stage
    assert(std::all_of(raw.begin(), raw.end(), [](uint8_t x) { return x == 92; }));
    std::array<uint8_t, 16> rear_raw;
    assert(rear->read("output.weight", rear_raw, err));
    assert(std::all_of(rear_raw.begin(), rear_raw.end(), [](uint8_t x) { return x == 16; }));
    assert(!rear->find("token_embd.weight"));
    assert(!front->find("output.weight"));

    // Emit the same read items the CUDA staged loader consumes, without touching a device.
    RecordingPlan plan;
    std::array<uint8_t, 16> device_fixture;
    device_fixture.fill(42);
    auto* device = device_fixture.data();
    assert(!front->enqueue_device("output.weight", device, 16, 0, plan, err));
    assert(!rear->enqueue_device("blk.0.ffn_gate_inp.weight", device, 16, 0, plan, err));
    assert(!front->enqueue_device("blk.0.ffn_gate_inp.weight", device, 8, 0, plan, err));
    assert(!front->enqueue_device("blk.0.ffn_gate_inp.weight", nullptr, 16, 0, plan, err));
    assert(!front->enqueue_device("blk.0.ffn_gate_inp.weight", device, 16, -1, plan, err));
    assert(plan.items.empty() && plan.descriptors.empty());

    assert(front->enqueue_device("blk.0.ffn_gate_inp.weight", device, 16, 0, plan, err));
    const auto* head = rear->find("output.weight");
    assert(head && rear->enqueue_device("output.weight", device, 16, 1, plan, err));
    assert(err.empty() && plan.items.size() == 2 && plan.descriptors.size() == 2);
    assert(std::all_of(device_fixture.begin(), device_fixture.end(), [](uint8_t x) { return x == 42; }));
    assert(plan.items[0].file == 0 && plan.items[0].off == gate->file_offset && plan.items[0].bytes == 8);
    assert(plan.items[0].dev == device && plan.items[0].device == 0 &&
           plan.items[0].conv == basalt::core::Conv::Bf16ToF32 && !plan.items[0].host && !plan.items[0].from);
    assert(plan.items[1].file == 1 && plan.items[1].off == head->file_offset && plan.items[1].bytes == 16);
    assert(plan.items[1].dev == device && plan.items[1].device == 1 && plan.items[1].conv == basalt::core::Conv::Copy);
    assert(basalt::platform::pread_all(plan.descriptors[0], raw.data(), raw.size(), plan.items[0].off));
    assert(basalt::platform::pread_all(plan.descriptors[1], rear_raw.data(), rear_raw.size(), plan.items[1].off));
    assert(std::all_of(raw.begin(), raw.end(), [](uint8_t x) { return x == 11; }));
    assert(std::all_of(rear_raw.begin(), rear_raw.end(), [](uint8_t x) { return x == 16; }));

    // A local file that is externally truncated produces an I/O failure, not a read past the buffer.
    std::filesystem::resize_file(f.path, 32);
    assert(!rear->read("output.weight", rear_raw, err));

    Fixture duplicate{std::filesystem::temp_directory_path() / ("ds41_stage_device_overlap_" + std::to_string(id) + ".gguf")};
    assert(write_fixture(duplicate, true));
    const basalt::GgufModel model({duplicate.utf8()});
    assert(!StageDeviceReader::bind(model, StageEnd::Front,
            recipe(model, StageEnd::Front, {"blk.0.ffn_gate_inp.weight", "blk.19.ffn_norm.weight"}), err));
    assert(err.find("overlapping") != std::string::npos);
    std::puts("ds41_stage_device_reader_test: ok");
}
