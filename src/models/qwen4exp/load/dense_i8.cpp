// src/models/qwen4exp/load/dense_i8.cpp - see dense_i8.hpp.
#include "dense_i8.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/decode/native_dense.hpp"

namespace basalt::models::qwen4exp {

namespace {
bool place_impl(const basalt::core::ModelFile& mf, const std::string& section,
                const std::vector<DenseI8::Placed>& plan, basalt::core::WeightTable& wt, uint8_t* block, int dev,
                void* q8_1, basalt::core::LoadPlan& reads, std::string& err) {
    const basalt::core::FileRange r = mf.range(section);
    if (r.empty()) {
        err = "dense_i8: the pack has no " + section + " section";
        return false;
    }
    const int file = reads.file(r.path);
    for (const DenseI8::Placed& p : plan) {
        const DenseI8::Tensor& t = *p.t;
        const basalt::core::WeightRef* ref = wt.find(t.name);
        if (ref == nullptr) {
            err = "dense_i8: " + t.name + " is in the dense index but not in the weight table";
            return false;
        }
        if (ref->ne0 != (int64_t) t.in || ref->ne1 != (int64_t) t.out || t.in % 128 != 0 || t.out % 128 != 0) {
            err = "dense_i8: " + t.name + " is " + std::to_string(t.out) + " x " + std::to_string(t.in) + " in the index, " +
                  std::to_string(ref->ne1) + " x " + std::to_string(ref->ne0) + " in the model";
            return false;
        }
        uint8_t* codes = block + p.at;
        uint8_t* scales = codes + t.codes_bytes();
        basalt::core::LoadItem c;
        c.file = file;
        c.off = r.offset + t.offset;
        c.bytes = t.in * t.out;
        c.dev = codes;
        c.device = dev;
        reads.add(c);
        basalt::core::LoadItem sc = c;
        sc.off = r.offset + t.scales_offset;
        sc.bytes = t.out * 4;
        sc.dev = scales;
        reads.add(sc);
        wt.set_i8(t.name, codes, scales);
        // decode reads the same copy as a native matrix of the int8-row form, the scales right after the codes
        if (q8_1 != nullptr && basalt::core::NativeDense::projection_name(t.name) &&
            !wt.set_native(t.name, codes, basalt::kernels::kNativeI8Row, q8_1)) {
            err = "dense_i8: " + t.name + " also has GGUF blocks loaded";
            return false;
        }
    }
    return true;
}
}  // namespace

bool DenseI8::place(const basalt::core::ModelFile& mf, basalt::core::WeightTable& wt, uint8_t* block, int64_t lb, int64_t le,
                    bool outside, int dev, void* q8_1, basalt::core::LoadPlan& reads, std::string& err) const {
    return place_impl(mf, section_, place_plan(lb, le, outside), wt, block, dev, q8_1, reads, err);
}

bool DenseI8::place(const basalt::core::ModelFile& mf, basalt::core::WeightTable& wt, uint8_t* block,
                    const basalt::core::ExpertLayerRange& range, int64_t n_layers, bool outside, int dev, void* q8_1,
                    basalt::core::LoadPlan& reads, std::string& err) const {
    return place_impl(mf, section_, place_plan(range, n_layers, outside), wt, block, dev, q8_1, reads, err);
}

}  // namespace basalt::models::qwen4exp
