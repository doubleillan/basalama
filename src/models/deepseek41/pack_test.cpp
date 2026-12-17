// src/models/deepseek41/pack_test.cpp - CPU unit tests for DeepSeek-V4.1 open_pack validation:
// geometry bounds, tensor table bounds, experts.layout duplicate/zero/bounds checks, and Engram
// row types (IQ4_NL, Q5_K, Q6_K, MXFP4, MXFP8) and hash/section bounds. No GPU.
#include "models/deepseek41/pack.hpp"

#include "basalt/core/model_format.hpp"
#include "models/deepseek41/engram_rows.hpp"
#include "models/deepseek41/expert_blob_io.hpp"
#include "models/deepseek41/gguf_expert_stream.hpp"
#include "models/deepseek41/stage_metadata.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace basalt::models::deepseek41;

namespace {

int g_fail = 0;

void check(bool ok, const char* what, const std::string& detail = {}) {
    if (!ok) {
        if (detail.empty()) std::printf("FAIL: %s\n", what);
        else std::printf("FAIL: %s (%s)\n", what, detail.c_str());
        ++g_fail;
    }
}

void test_expert_blob_spans() {
    constexpr uint64_t embd = 512, ff = 256, experts = 3;
    constexpr uint64_t gu = 2 * 56 * ff, down = 50 * embd, bytes = 2 * gu + down;
    const std::array<ExpertRoleTensor, 3> roles{{
        {8, 29, 11, gu * experts, 11 + gu * experts, {embd, ff, experts}},
        {9, 29, 23, gu * experts, 23 + gu * experts, {embd, ff, experts}},
        {10, 19, 35, down * experts, 35 + down * experts, {ff, embd, experts}},
    }};
    ExpertBlobRead plan;
    check(plan_gguf_expert_read(roles, embd, ff, experts, 2, plan), "IQ GGUF expert is planned");
    check(plan.count == 3 && plan.bytes == bytes, "IQ GGUF plan covers all roles");
    std::vector<uint8_t> split(bytes), packed(bytes);
    size_t seen = 0;
    check(plan.into_with(split.data(), split.size(), [&](int fd, void* dst, uint64_t n, uint64_t off) {
        const size_t i = seen++;
        if (i >= roles.size()) return false;
        const uint64_t stride = i == 2 ? down : gu;
        if (fd != roles[i].fd || n != stride || off != roles[i].offset + 2 * stride) return false;
        std::memset(dst, (int) (i + 1), (size_t) n);
        return true;
    }) && seen == 3, "read expert 2 with three exact per-role positions");
    check(!plan.into_with(split.data(), split.size() - 1, [](auto...) { return true; }), "reject wrong output size");
    check(!plan.into_with(split.data(), split.size(), [](int, void*, uint64_t, uint64_t) { return false; }),
          "propagate an underlying short read");
    check(plan_packed_expert_read(7, 1000, 100 + bytes, 100, bytes, plan), "packed expert is planned");
    check(plan.into_with(packed.data(), packed.size(), [&](int fd, void* dst, uint64_t n, uint64_t off) {
        if (fd != 7 || n != bytes || off != 1100) return false;
        auto* op = static_cast<uint8_t*>(dst);
        std::memset(op, 1, gu);
        std::memset(op + gu, 2, gu);
        std::memset(op + 2 * gu, 3, down);
        return true;
    }) && packed == split, "split role order and payload match the unchanged packed ABI");
    check(!plan_packed_expert_read(7, 1000, 99 + bytes, 100, bytes, plan) && plan.count == 0,
          "reject packed range crossing section boundary");
    check(!plan_packed_expert_read(7, UINT64_MAX, 1, 0, 1, plan), "reject packed offset overflow");
    check(!plan_gguf_expert_read(roles, embd, ff, experts, experts, plan), "reject expert outside layer");
    auto bad = roles;
    bad[2].file_bytes--;
    check(!plan_gguf_expert_read(bad, embd, ff, experts, 0, plan) && plan.count == 0,
          "reject truncated GGUF role even when reading its first expert");
    bad = roles;
    bad[1].type = 22;
    check(!plan_gguf_expert_read(bad, embd, ff, experts, 0, plan), "reject mixed gate and up quantization");
    bad = roles;
    bad[2].type = 0;
    check(!plan_gguf_expert_read(bad, embd, ff, experts, 0, plan), "reject type with unknown block layout");
    bad = roles;
    bad[2].shape = {embd, ff, experts};
    check(!plan_gguf_expert_read(bad, embd, ff, experts, 0, plan), "reject transposed down role");
    bad = roles;
    bad[0].bytes--;
    check(!plan_gguf_expert_read(bad, embd, ff, experts, 0, plan), "reject invalid quantized extent length");
}

std::string utf8_path(const std::filesystem::path& p) {
    const std::u8string u = p.u8string();
    return std::string(reinterpret_cast<const char*>(u.data()), u.size());
}

struct TempPack {
    std::filesystem::path path;
    ~TempPack() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    std::string str() const { return utf8_path(path); }
};

using SectionSpec = std::pair<std::string, std::vector<uint8_t>>;

bool write_pack(const std::filesystem::path& path, const std::vector<SectionSpec>& secs) {
    using namespace basalt::core;
    std::vector<uint8_t> head((size_t) kHeaderBytes, 0);
    FileHeader h{};
    std::memcpy(h.magic, kModelMagic, sizeof kModelMagic);
    h.version = kModelVersion;
    h.n_sections = (uint32_t) secs.size();

    uint64_t off = kSectionAlign;
    std::vector<uint64_t> offs;
    offs.reserve(secs.size());
    for (size_t i = 0; i < secs.size(); ++i) {
        SectionEntry e{};
        const size_t nlen = secs[i].first.size() < sizeof e.name ? secs[i].first.size() : sizeof e.name;
        std::memcpy(e.name, secs[i].first.data(), nlen);
        e.offset = off;
        e.bytes = secs[i].second.size();
        std::memcpy(head.data() + sizeof(FileHeader) + i * sizeof(SectionEntry), &e, sizeof e);
        offs.push_back(off);
        const uint64_t end = off + e.bytes;
        off = ((end + kSectionAlign - 1) / kSectionAlign) * kSectionAlign;
        if (off == offs.back()) off += kSectionAlign;
    }
    h.file_bytes = off;
    std::memcpy(head.data(), &h, sizeof h);

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(head.data()), (std::streamsize) head.size());
    for (size_t i = 0; i < secs.size(); ++i) {
        if (secs[i].second.empty()) continue;
        f.seekp((std::streamoff) offs[i]);
        f.write(reinterpret_cast<const char*>(secs[i].second.data()), (std::streamsize) secs[i].second.size());
    }
    if (h.file_bytes > 0) {
        const char zero = 0;
        f.seekp((std::streamoff) (h.file_bytes - 1));
        f.write(&zero, 1);
    }
    return (bool) f;
}

std::vector<uint8_t> bytes_of(const std::string& s) {
    return std::vector<uint8_t>(s.begin(), s.end());
}

void test_private_stage_manifest() {
    using stage_meta::private_manifest;
    TempPack p{std::filesystem::temp_directory_path() / "ds41-private-stage-pack-test.basalt"};
    const auto open = [&](const std::vector<SectionSpec>& sections, basalt::core::ModelFile& f) {
        std::string err;
        return write_pack(p.path, sections) && f.open(p.str(), err) && f.load_meta(err);
    };
    const SectionSpec meta = {"meta", bytes_of(R"({"stage_source":"test.gguf"})")};
    const SectionSpec recipe = {"stage.recipe", bytes_of("{}")};
    const SectionSpec map = {"stage.token_map", std::vector<uint8_t>(stage_meta::kVocab * sizeof(int32_t))};
    basalt::core::ModelFile f;
    check(open({meta, recipe, map}, f) && private_manifest(f, 1, 20), "private front worker needs a valid reference, not a tokenizer section");
    check(!private_manifest(f, 0, 20) && !private_manifest(f, 1, 21), "ordinary serving and wrong cut are not private workers");
    check(open({meta, recipe}, f) && private_manifest(f, 2, 20) && !private_manifest(f, 1, 20), "only rear can omit the Engram token map");
    check(open({{"meta", bytes_of("{}")}, recipe, map}, f) && !private_manifest(f, 1, 20), "missing local source is not a private worker");
    auto bad_map = map;
    bad_map.second.pop_back();
    check(open({meta, recipe, bad_map}, f) && !private_manifest(f, 1, 20), "short token map is refused");
    auto bad_recipe = recipe;
    bad_recipe.second.resize(stage_meta::kMaxRecipeBytes + 1);
    check(open({meta, bad_recipe, map}, f) && !private_manifest(f, 1, 20), "oversized recipe is refused before it is read");
}

struct Spec {
    std::string geometry =
        R"({"block_count":2,"embedding_length":256,"expert_count":4,"expert_used_count":2,)"
        R"("expert_feed_forward_length":256,"expert_shared_count":1,"attention.compress_ratios":[0,2]})";
    std::string gguf_kv =
        R"({"tokenizer.ggml.tokens":["a","b","c","d"],"deepseek41.engram.token_map":[0,1,2,3]})";
    std::string tensors =
        R"({"token_embd.weight":{"type_id":14,"shape":[256,4],"offset":0,"bytes":64}})";
    bool include_engram_meta = true;
    std::string engram_meta =
        R"({"section":"engram","rows":5,"row_values":256,"row_bytes":144,"type_id":20,)"
        R"("ple.layers":[1],"ple.ngram_size":3,"ple.heads_per_ngram":1,"engram.pad_token_id":2,)"
        R"("ple.layer_multipliers":[7,11,13],"ple.head_vocab_sizes":[2,3],"ple.head_offsets":[0,2]})";
    std::string layout = "# experts v5\n0 19 16 0 32\n1 19 16 128 32\n";
    size_t gguf_bytes = 256;
    size_t experts_bytes = 256;
    bool include_experts_section = true;
    size_t engram_bytes = 5 * 144;
    bool include_engram_section = true;

    std::vector<SectionSpec> sections() const {
        std::string meta = "{\"arch\":\"deepseek41\",\"geometry\":" + geometry +
                           ",\"gguf_kv\":" + gguf_kv + ",\"tensors\":" + tensors;
        if (include_engram_meta) meta += ",\"engram\":" + engram_meta;
        meta += "}";
        std::vector<SectionSpec> s;
        s.push_back({"meta", bytes_of(meta)});
        s.push_back({"gguf", std::vector<uint8_t>(gguf_bytes, 0)});
        if (include_experts_section) s.push_back({"experts", std::vector<uint8_t>(experts_bytes, 0)});
        s.push_back({"experts.layout", bytes_of(layout)});
        if (include_engram_section) s.push_back({"engram", std::vector<uint8_t>(engram_bytes, 0)});
        return s;
    }
};

int g_case_id = 0;

bool write_expert_gguf(const std::filesystem::path& path, uint32_t layers, uint32_t lo, uint32_t hi, bool sliced) {
    constexpr uint64_t embd = 512, ff = 256, experts = 3, gu = 56 * embd, dn = 50 * embd;
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    auto number = [&](auto v) { file.write(reinterpret_cast<const char*>(&v), sizeof v); };
    auto string = [&](std::string_view v) { number(uint64_t(v.size())); file.write(v.data(), (std::streamsize) v.size()); };
    number(uint32_t(0x46554747)); number(uint32_t(3)); number(uint64_t(3 * (hi - lo))); number(uint64_t(sliced ? 7 : 5));
    string("general.architecture"); number(uint32_t(basalt::MetaType::STRING)); string("deepseek41");
    auto kv = [&](const char* name, uint32_t value) { string(name); number(uint32_t(basalt::MetaType::U32)); number(value); };
    kv("deepseek41.block_count", layers); kv("deepseek41.embedding_length", embd);
    kv("deepseek41.expert_feed_forward_length", ff); kv("deepseek41.expert_count", experts);
    if (sliced) { kv("basalama.stage.first_layer", lo); kv("basalama.stage.last_layer", layers - 1); }
    const auto write_tensor = [&](const std::string& key, uint32_t type, uint64_t width, uint64_t height, uint64_t off) {
        string(key); number(uint32_t(3)); number(width); number(height); number(experts); number(type); number(off);
    };
    for (uint32_t l = lo; l < hi; ++l) {
        const auto p = "blk." + std::to_string(l) + ".ffn_";
        const uint64_t at = (l - lo) * experts * (2 * gu + dn);
        write_tensor(p + "gate_exps.weight", 29, embd, ff, at);
        write_tensor(p + "up_exps.weight", 29, embd, ff, at + experts * gu);
        write_tensor(p + "down_exps.weight", 19, ff, embd, at + experts * 2 * gu);
    }
    while ((uint64_t) file.tellp() % 32 && file) file.put(0);
    for (uint32_t l = lo; l < hi; ++l) {
        for (int role = 0; role < 3; ++role) {
            for (uint64_t e = 0; e < experts; ++e) {
                const std::string body((size_t) (role == 2 ? dn : gu), (char) (l * 4 + role * 17 + e + 1));
                file.write(body.data(), (std::streamsize) body.size());
            }
        }
    }
    return (bool) file;
}

void test_gguf_expert_stage() {
    // A real GGUF header and separate IQ tensor bodies. Stage 2 maps to tier-local layer 0; descriptor lifetime
    // outlives the header reader and source shared_ptr through the same callback an ExpertTierSpec would hold.
    TempPack tp{std::filesystem::temp_directory_path() /
                ("ds41_expert_stage_test_" + std::to_string(++g_case_id) + ".gguf")};
    constexpr uint64_t gu = 56 * 512, dn = 50 * 512;
    if (!write_expert_gguf(tp.path, 4, 2, 3, true)) {
        check(false, "write raw GGUF expert stage");
        return;
    }
    std::string err;
    GgufExpertStream::Reader callback;
    {
        const basalt::GgufModel view({tp.str()});
        auto stream = GgufExpertStream::open(view, 2, 3, err);
        check((bool) stream, "open raw GGUF stage only for global layer 2", err);
        if (!stream) return;
        check(!GgufExpertStream::open(view, 1, 3, err), "cannot acquire slices outside declared GGUF stage");
        check(!GgufExpertStream::open(view, 2, 4, err), "cannot acquire a layer missing its expert tensors");
        check(!GgufExpertStream::tier_reader(stream, 2, 4), "tier cannot escape source ownership");
        callback = GgufExpertStream::tier_reader(std::move(stream), 2, 3);
    }
    ExpertBlobRead read;
    std::vector<uint8_t> out(2 * gu + dn);
    check(callback && callback(0, 2, read) && read.into(out.data(), out.size()), "owned descriptors read native expert");
    bool matches = true;
    for (size_t i = 0; i < out.size(); ++i) matches = matches && out[i] == (i < gu ? 11 : i < 2 * gu ? 28 : 45);
    check(matches, "native raw bytes exactly match the independently generated role payloads");
    check(callback && !callback(1, 2, read) && !callback(-1, 0, read) && !callback(0, 3, read),
          "tier-local layer and expert range checks");
}

void test_pack_raw_expert_reference() {
    const auto dir = std::filesystem::temp_directory_path();
    const std::string tag = "ds41_expert_ref_test_" + std::to_string(++g_case_id);
    TempPack source{dir / (tag + ".gguf")}, pack{dir / (tag + ".basalt")};
    if (!write_expert_gguf(source.path, 2, 0, 2, false)) {
        check(false, "write GGUF reference source");
        return;
    }
    const uint64_t size = std::filesystem::file_size(source.path);
    const auto make_ref = [&](const std::string& name, uint64_t expected, const char* format, bool packed, bool engram) {
        Spec sp;
        sp.geometry =
            R"({"block_count":2,"embedding_length":512,"expert_count":3,"expert_used_count":2,)"
            R"("expert_feed_forward_length":256,"expert_shared_count":1,"attention.compress_ratios":[0,2]})";
        sp.include_experts_section = packed;
        sp.include_engram_meta = sp.include_engram_section = engram;
        auto parts = sp.sections();
        if (!packed) std::erase_if(parts, [](const SectionSpec& s) { return s.first == "experts.layout"; });
        for (auto& [section, data] : parts) {
            if (section != "meta") continue;
            data.pop_back();
            const auto ref = bytes_of(",\"experts_gguf\":{\"format\":\"" + std::string(format) +
                                      "\",\"shard\":\"" + name + "\",\"shard_sizes\":[" + std::to_string(expected) + "]}}");
            data.insert(data.end(), ref.begin(), ref.end());
        }
        return write_pack(pack.path, parts);
    };
    {
        Pack opened;
        std::string err;
        check(make_ref(tag + ".gguf", size, "deepseek41-iq-roles-v1", false, true) && open_pack(pack.str(), opened, err),
              "ordinary DeepSeek nonexpert pack can name a complete colocated expert source", err);
        check(opened.raw_experts && opened.engram.present && opened.experts_range.empty() && opened.experts.size() == 2,
              "explicit experts reference is activated without a packed expert copy");
        ExpertBlobRead read;
        std::vector<uint8_t> bytes(512 * (56 + 56 + 50));
        check(opened.raw_experts && opened.raw_experts->plan(1, 2, read) && read.into(bytes.data(), bytes.size()) &&
              bytes.front() == 7 && bytes.back() == 41, "activated DeepSeek pack reads the referenced expert exactly");
    }
    for (const auto& [name, expected, format, packed, engram, want] : std::vector<std::tuple<std::string, uint64_t,
         const char*, bool, bool, const char*>>{
             {tag + ".gguf", size + 1, "deepseek41-iq-roles-v1", false, true, "shard size mismatch"},
             {tag + ".gguf", size, "unknown", false, true, "invalid or conflicting"},
             {tag + ".gguf", size, "deepseek41-iq-roles-v1", true, true, "invalid or conflicting"},
             {tag + ".gguf", size, "deepseek41-iq-roles-v1", false, false, "requires the packed Engram"},
             {"../" + tag + ".gguf", size, "deepseek41-iq-roles-v1", false, true, "invalid or conflicting"},
         }) {
        Pack opened;
        std::string err;
        check(make_ref(name, expected, format, packed, engram) && !open_pack(pack.str(), opened, err) &&
              !opened.raw_experts && err.find(want) != std::string::npos, want, err);
    }
}

void test_packed_expert_file() {
    const auto dir = std::filesystem::temp_directory_path();
    TempPack tp{dir / ("ds41_pack_test_" + std::to_string(++g_case_id) + ".basalt")};
    auto sections = Spec{}.sections();
    for (auto& [name, data] : sections)
        if (name == "experts")
            for (size_t i = 0; i < data.size(); ++i) data[i] = (uint8_t) i;
    if (!write_pack(tp.path, sections)) {
        check(false, "write synthetic pack for positional expert read");
        return;
    }
    Pack p;
    std::string err;
    if (!open_pack(tp.str(), p, err)) {
        check(false, "open synthetic pack for positional expert read", err);
        return;
    }
    const int fd = basalt::platform::open_fd_utf8(tp.str());
    const auto& layer = p.experts[1];
    ExpertBlobRead plan;
    std::array<uint8_t, 32> blob{};
    check(plan_packed_expert_read(fd, p.experts_range.offset, p.experts_range.bytes,
                                 layer.blob_offset(2), layer.blob_size(2), plan) && plan.into(blob.data(), blob.size()),
          "read layer 1 expert 2 from packed file");
    if (fd >= 0) basalt::platform::close_fd(fd);
    bool expected = true;
    for (size_t i = 0; i < blob.size(); ++i) expected = expected && blob[i] == 192 + i;
    check(expected, "packed expert fetch reads exactly the expected on-disk extent");
}

bool try_open(const Spec& sp, Pack& p, std::string& err) {
    const std::filesystem::path dir = std::filesystem::temp_directory_path();
    TempPack tp{dir / ("ds41_pack_test_" + std::to_string(++g_case_id) + ".basalt")};
    if (!write_pack(tp.path, sp.sections())) {
        err = "write_pack failed";
        return false;
    }
    return open_pack(tp.str(), p, err);
}

void expect_reject(const Spec& sp, const char* label, const char* needle) {
    Pack p;
    std::string err;
    const bool ok = try_open(sp, p, err);
    check(!ok && err.find(needle) != std::string::npos, label, ok ? "unexpectedly accepted" : err);
    check(!p.engram.present, label, "engram.present stayed set after failure");
}

}  // namespace

int main() {
    test_private_stage_manifest();
    test_expert_blob_spans();
    test_gguf_expert_stage();
    test_pack_raw_expert_reference();
    test_packed_expert_file();
    // 1. Valid packs across all five supported Engram row types (IQ4_NL, Q5_K, Q6_K, MXFP4, MXFP8).
    struct RowTypeCase {
        int type;
        size_t row_bytes;
        const char* name;
    };
    const RowTypeCase types[] = {
        {kEngramIq4Nl, 144, "IQ4_NL"},
        {kEngramQ5K, 176, "Q5_K"},
        {kEngramQ6K, 210, "Q6_K"},
        {kEngramMxfp4, 136, "MXFP4"},
        {kEngramMxfp8, 264, "MXFP8"},
    };
    for (const RowTypeCase& tc : types) {
        Spec sp;
        sp.engram_meta =
            "{\"section\":\"engram\",\"rows\":5,\"row_values\":256,\"row_bytes\":" + std::to_string(tc.row_bytes) +
            ",\"type_id\":" + std::to_string(tc.type) +
            ",\"ple.layers\":[1],\"ple.ngram_size\":3,\"ple.heads_per_ngram\":1,\"engram.pad_token_id\":2,"
            "\"ple.layer_multipliers\":[7,11,13],\"ple.head_vocab_sizes\":[2,3],\"ple.head_offsets\":[0,2]}";
        sp.engram_bytes = 5 * tc.row_bytes;
        Pack p;
        std::string err;
        const bool ok = try_open(sp, p, err);
        check(ok && p.engram.present && p.engram.type == tc.type && p.engram.row_bytes == (uint32_t) tc.row_bytes &&
                  p.engram.rows == 5 && p.geo.n_vocab == 4,
              tc.name, err);
    }

    // 2. Valid pack without Engram and with experts.layout v7 (up == gu).
    {
        Spec sp;
        sp.include_engram_meta = false;
        sp.include_engram_section = false;
        sp.layout = "# experts v7\n0 19 16 0 32 19\n1 19 16 128 32 19\n";
        Pack p;
        std::string err;
        const bool ok = try_open(sp, p, err);
        check(ok && !p.engram.present && p.experts.size() == 2 && p.experts[1].offset == 128, "valid no-engram v7", err);
    }

    // 3. Geometry rejections.
    {
        Spec sp;
        sp.geometry =
            R"({"block_count":2,"embedding_length":300,"expert_count":4,"expert_used_count":2,)"
            R"("expert_feed_forward_length":256,"expert_shared_count":1})";
        expect_reject(sp, "n_embd not multiple of 32", "meta.geometry");
    }
    {
        Spec sp;
        sp.geometry =
            R"({"block_count":2,"embedding_length":256,"expert_count":16,"expert_used_count":9,)"
            R"("expert_feed_forward_length":256,"expert_shared_count":1})";
        expect_reject(sp, "n_used > 8", "meta.geometry");
    }
    {
        Spec sp;
        sp.geometry =
            R"({"block_count":2,"embedding_length":256,"expert_count":4,"expert_used_count":5,)"
            R"("expert_feed_forward_length":256,"expert_shared_count":1})";
        expect_reject(sp, "n_used > n_expert", "meta.geometry");
    }
    {
        Spec sp;
        sp.geometry =
            R"({"block_count":2,"embedding_length":256,"expert_count":4,"expert_used_count":2,)"
            R"("expert_feed_forward_length":100,"expert_shared_count":1})";
        expect_reject(sp, "n_ff_exp not multiple of 32", "meta.geometry");
    }
    {
        Spec sp;
        sp.geometry =
            R"({"block_count":2,"embedding_length":256,"expert_count":4,"expert_used_count":2,)"
            R"("expert_feed_forward_length":256,"expert_shared_count":-1})";
        expect_reject(sp, "negative n_shared", "meta.geometry");
    }
    {
        Spec sp;
        sp.geometry =
            R"({"block_count":2,"embedding_length":256,"expert_count":4,"expert_used_count":2,)"
            R"("expert_feed_forward_length":256,"expert_shared_count":1,"attention.compress_ratios":[0,-2]})";
        expect_reject(sp, "negative compress ratio", "compress ratio");
    }
    {
        Spec sp;
        sp.gguf_kv = R"({"deepseek41.engram.token_map":[0,1,2,3]})";
        expect_reject(sp, "missing vocabulary", "vocabulary");
    }

    // 4. Tensor table rejections.
    {
        Spec sp;
        sp.tensors = R"({"bad":123})";
        expect_reject(sp, "tensor not an object", "not an object");
    }
    {
        Spec sp;
        sp.tensors = R"({"token_embd.weight":{"type_id":14,"shape":[256,4],"bytes":64}})";
        expect_reject(sp, "tensor missing offset", "offset");
    }
    {
        Spec sp;
        sp.tensors = R"({"token_embd.weight":{"type_id":14,"shape":[256,4],"offset":200,"bytes":64}})";
        expect_reject(sp, "tensor runs past section", "past the end");
    }

    // 5. Experts section and layout rejections.
    {
        Spec sp;
        sp.include_experts_section = false;
        expect_reject(sp, "missing experts section", "missing experts section");
    }
    {
        Spec sp;
        sp.layout = "# experts v5\n0 19 16 0 0\n1 19 16 128 32\n";
        expect_reject(sp, "zero blob_bytes", "bad line");
    }
    {
        Spec sp;
        sp.layout = "# experts v5\n0 19 16 0 32\n0 19 16 128 32\n";
        expect_reject(sp, "duplicate expert layer", "duplicate layer");
    }
    {
        Spec sp;
        sp.layout = "# experts v5\n0 19 16 0 32\n1 19 16 200 32\n";
        expect_reject(sp, "expert layer past section end", "bad line");
    }

    // 6. Engram rejections.
    {
        Spec sp;
        sp.engram_meta = R"({"section":"engram","row_values":256,"row_bytes":144,"type_id":20})";
        expect_reject(sp, "engram missing rows", "missing rows");
    }
    {
        Spec sp;
        sp.engram_meta =
            R"({"section":"engram","rows":5,"row_values":256,"row_bytes":144,"type_id":12,)"
            R"("ple.layers":[1],"ple.ngram_size":3,"ple.heads_per_ngram":1,"engram.pad_token_id":2,)"
            R"("ple.layer_multipliers":[7,11,13],"ple.head_vocab_sizes":[2,3],"ple.head_offsets":[0,2]})";
        expect_reject(sp, "unsupported engram type Q4_K", "Q6_K, MXFP4 and MXFP8");
    }
    {
        Spec sp;
        sp.engram_bytes = 4 * 144;
        expect_reject(sp, "engram rows exceed section bytes", "exceed its section");
    }
    {
        Spec sp;
        sp.engram_meta =
            R"({"section":"engram","rows":5,"row_values":256,"row_bytes":144,"type_id":20,)"
            R"("ple.layers":[2],"ple.ngram_size":3,"ple.heads_per_ngram":1,"engram.pad_token_id":2,)"
            R"("ple.layer_multipliers":[7,11,13],"ple.head_vocab_sizes":[2,3],"ple.head_offsets":[0,2]})";
        expect_reject(sp, "engram layer out of range", "layer out of range");
    }
    {
        Spec sp;
        sp.engram_meta =
            R"({"section":"engram","rows":5,"row_values":256,"row_bytes":144,"type_id":20,)"
            R"("ple.layers":[1],"ple.ngram_size":10,"ple.heads_per_ngram":1,"engram.pad_token_id":2,)"
            R"("ple.layer_multipliers":[1,2,3,4,5,6,7,8,9,10],"ple.head_vocab_sizes":[1,1,1,1,1,1,1,1,1],)"
            R"("ple.head_offsets":[0,0,0,0,0,0,0,0,0]})";
        expect_reject(sp, "engram n_gram > 9", "n-gram geometry");
    }
    {
        Spec sp;
        sp.engram_meta =
            R"({"section":"engram","rows":5,"row_values":256,"row_bytes":144,"type_id":20,)"
            R"("ple.layers":[1],"ple.ngram_size":3,"ple.heads_per_ngram":1,"engram.pad_token_id":2,)"
            R"("ple.layer_multipliers":[7,11,13],"ple.head_vocab_sizes":[0,3],"ple.head_offsets":[0,2]})";
        expect_reject(sp, "engram zero head vocab size", "zero head vocab size");
    }
    {
        Spec sp;
        sp.engram_meta =
            R"({"section":"engram","rows":5,"row_values":256,"row_bytes":144,"type_id":20,)"
            R"("ple.layers":[1],"ple.ngram_size":3,"ple.heads_per_ngram":1,"engram.pad_token_id":2,)"
            R"("ple.layer_multipliers":[7,11,13],"ple.head_vocab_sizes":[2,4],"ple.head_offsets":[0,2]})";
        expect_reject(sp, "engram head range exceeds table rows", "exceeds table rows");
    }
    {
        Spec sp;
        sp.engram_meta =
            R"({"section":"engram","rows":5,"row_values":256,"row_bytes":144,"type_id":20,)"
            R"("ple.layers":[1],"ple.ngram_size":3,"ple.heads_per_ngram":1,"engram.pad_token_id":99,)"
            R"("ple.layer_multipliers":[7,11,13],"ple.head_vocab_sizes":[2,3],"ple.head_offsets":[0,2]})";
        expect_reject(sp, "engram pad_token_id out of range", "pad_token_id");
    }

    // 7. v8 per-expert layout (STQ-Trellis mixed rates).
    {
        Spec sp;
        // layer 0: 4 experts with sizes 64, 48, 32, 32 (total 176, max 64); layer 1: uniform 4 * 32 = 128
        sp.layout = "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert 4, total 304)\n"
                    "0 208 208 0 64 208\n"
                    "e 0 3 192 192 192 32\n"
                    "e 0 0 208 208 208 64\n"
                    "e 0 1 200 196 200 48\n"
                    "e 0 2 192 192 192 32\n"
                    "1 192 192 176 32 192\n";
        sp.experts_bytes = 304;
        Pack p;
        std::string err;
        check(try_open(sp, p, err), "v8 mixed per-expert + uniform pack opens", err);
        if (p.experts.size() == 2) {
            const ExpertLayer& l0 = p.experts[0];
            const ExpertLayer& l1 = p.experts[1];
            check(l0.has_per_expert() && !l1.has_per_expert(), "v8 per-expert flag per layer");
            check(l0.blob_bytes == 64 && l0.total_bytes(4) == 176, "v8 layer 0 slot and total bytes");
            check(l0.blob_offset(0) == 0 && l0.blob_offset(1) == 64 && l0.blob_offset(2) == 112 &&
                      l0.blob_offset(3) == 144,
                  "v8 layer 0 cumulative offsets");
            check(l0.gu_type_of(1) == 200 && l0.d_type_of(1) == 196 && l0.blob_size(1) == 48,
                  "v8 layer 0 mixed gu/d expert");
            check(l1.blob_offset(2) == 176 + 64 && l1.total_bytes(4) == 128, "v8 uniform layer 1");
        }
    }
    {
        Spec sp;
        sp.layout = "# experts v8\n"
                    "0 208 208 0 64 208\n"
                    "e 0 0 208 208 208 64\n"
                    "e 0 1 192 192 192 32\n"
                    "e 0 2 192 192 192 32\n"
                    "1 192 192 128 32 192\n";
        sp.experts_bytes = 256;
        expect_reject(sp, "v8 missing expert line", "missing expert");
    }
    {
        Spec sp;
        sp.layout = "# experts v8\n"
                    "0 208 208 0 64 208\n"
                    "e 0 0 208 208 200 64\n"
                    "e 0 1 192 192 192 32\n"
                    "e 0 2 192 192 192 32\n"
                    "e 0 3 192 192 192 32\n"
                    "1 192 192 160 32 192\n";
        sp.experts_bytes = 288;
        expect_reject(sp, "v8 gate/up type mismatch", "gate and up differ");
    }
    {
        Spec sp;
        sp.layout = "# experts v8\n"
                    "0 208 208 0 80 208\n"
                    "e 0 0 208 208 208 64\n"
                    "e 0 1 192 192 192 32\n"
                    "e 0 2 192 192 192 32\n"
                    "e 0 3 192 192 192 32\n"
                    "1 192 192 160 32 192\n";
        sp.experts_bytes = 288;
        expect_reject(sp, "v8 slot bytes mismatch", "widest expert");
    }

    // Native-width dense tensor type validation (#1898)
    {
        Spec sp;
        sp.tensors =
            R"({"token_embd.weight":{"type_id":14,"shape":[256,4],"offset":0,"bytes":32},)"
            R"("output_norm.weight":{"type_id":0,"shape":[256],"offset":32,"bytes":16},)"
            R"("blk.0.hc_attn_fn.weight":{"type_id":0,"shape":[256,24],"offset":48,"bytes":16},)"
            R"("blk.0.attn_compressor_kv.weight":{"type_id":30,"shape":[256,16],"offset":64,"bytes":16},)"
            R"("blk.0.indexer.attn_k.weight":{"type_id":30,"shape":[256,16],"offset":80,"bytes":16},)"
            R"("blk.0.ffn_gate_inp.weight":{"type_id":30,"shape":[256,4],"offset":96,"bytes":16},)"
            R"("blk.1.ffn_gate_inp.weight":{"type_id":0,"shape":[256,4],"offset":112,"bytes":16},)"
            R"("blk.0.attn_kv.weight":{"type_id":8,"shape":[256,16],"offset":128,"bytes":16}})";
        Pack p;
        std::string err;
        check(try_open(sp, p, err), "valid F32/BF16 native tensors + F32/BF16 router + Q8_0 attn_kv accepted", err);
    }
    for (const auto& [tname, tid, want] : std::vector<std::tuple<const char*, int, const char*>>{
             {"blk.0.hc_attn_fn.weight", 8, "expected F32 (type 0)"},
             {"blk.1.hc_ffn_fn.weight", 30, "expected F32 (type 0)"},
             {"blk.0.attn_norm.weight", 30, "expected F32 (type 0)"},
             {"blk.0.exp_probs_b_vl.bias", 8, "expected F32 (type 0)"},
             {"output_norm.weight", 8, "expected F32 (type 0)"},
             {"blk.0.ffn_gate_inp.weight", 8, "expected F32 (type 0) or BF16 (type 30)"},
             {"blk.0.attn_compressor_kv.weight", 8, "expected BF16 (type 30)"},
             {"blk.0.attn_compressor_gate.weight", 0, "expected BF16 (type 30)"},
             {"blk.0.indexer.attn_k.weight", 8, "expected BF16 (type 30)"},
             {"blk.0.indexer.attn_q_b.weight", 0, "expected BF16 (type 30)"},
             {"blk.0.indexer.proj.weight", 8, "expected BF16 (type 30)"},
         }) {
        Spec sp;
        sp.tensors = std::string(R"({"token_embd.weight":{"type_id":14,"shape":[256,4],"offset":0,"bytes":32},")") +
                     tname + R"(":{"type_id":)" + std::to_string(tid) + R"(,"shape":[256,4],"offset":32,"bytes":32}})";
        expect_reject(sp, tname, want);
    }

    if (g_fail == 0) std::printf("ds41_pack_test: ok\n");
    return g_fail ? 1 : 0;
}
