#include "common.hpp"

namespace basalt::core {

using namespace mtp_detail;

const float* MtpDrafter::f32(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "f32") return (const float*) (dense_ + t.off);
    return nullptr;
}
const uint16_t* MtpDrafter::bf16(const char* name) const {
    for (const auto& t : tensors_)
        if (t.name == name && t.kind == "bf16") return t.dev ? (const uint16_t*) t.dev : (const uint16_t*) (dense_ + t.off);
    return nullptr;
}
const uint16_t* MtpDrafter::hc(const char* name) const {
    for (const auto& t : tensors_)
        if (t.name == name && t.kind == "fp8") return (const uint16_t*) t.dev;
    return bf16(name);
}
const void* MtpDrafter::q8(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "q8_0") return dense_ + t.off;
    return nullptr;
}

bool MtpDrafter::parse_index(const FileRange& index, std::vector<Tensor>& out, std::string& err) {
    std::vector<uint8_t> idx_text;
    if (!read_file(index, idx_text)) { err = "mtp: cannot open " + index.path; return false; }
    std::istringstream idx(std::string(idx_text.begin(), idx_text.end()));
    std::string line;
    while (std::getline(idx, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line);
        Tensor t;
        is >> t.name >> t.kind >> t.rows >> t.cols >> t.off >> t.bytes;
        if (!is) { err = "mtp: malformed dense index line: " + line; return false; }
        out.push_back(t);
    }
    return true;
}

bool MtpDrafter::expert_format(const MtpFiles& files, const ModelGeometry& g, basalt::kernels::NativeExpertLayout& L, uint64_t& blob,
                               std::string& err) {
    L = {};
    blob = basalt::kernels::cpu::q2_blob_bytes(g.n_embd, g.n_ff);
    if (files.experts_layout.empty()) return true;
    std::vector<uint8_t> text;
    if (!read_file(files.experts_layout, text)) { err = "mtp: cannot read the experts' layout in " + files.experts_layout.path; return false; }
    std::istringstream in(std::string(text.begin(), text.end()));
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line);
        int layer = 0, gu = -1, d = -1, up = -1;
        uint64_t off = 0, bytes = 0;
        is >> layer >> gu >> d >> off >> bytes;
        if (!is || off != 0) { err = "mtp: malformed experts' layout line: " + line; return false; }
        if (!(is >> up)) up = gu;
        if (!basalt::kernels::native_expert_supported(gu, d, g.n_embd, g.n_ff, up)) {
            err = "mtp: no kernels for draft experts of types " + std::to_string(gu) + "/" + std::to_string(d);
            return false;
        }
        L = basalt::kernels::native_expert_layout(gu, d, g.n_embd, g.n_ff, 0.0f, up);
        // the blobs are read where the file's bytes land, so their stride is the file's; the activations are q8_1 rows
        if (L.bytes != bytes || basalt::kernels::native_expert_stride(gu, bytes) != bytes ||
            basalt::kernels::native_expert_scratch_bytes(L, 8) != basalt::kernels::native_expert_scratch_bytes(8, g.n_ff)) {
            err = "mtp: draft experts of types " + std::to_string(gu) + "/" + std::to_string(d) + " are not laid out for the drafter";
            return false;
        }
        blob = bytes;
        return true;
    }
    err = "mtp: the experts' layout is empty";
    return false;
}

bool MtpDrafter::is_hc8_matrix(const Tensor& t) {
    return t.kind == "bf16" && t.name.find("hyper_connection") != std::string::npos &&
           t.name.find("input_mix_weight_") != std::string::npos && (uint64_t) t.rows * (uint64_t) t.cols * 2 == t.bytes;
}

bool MtpDrafter::plan_bytes(const MtpFiles& files, const ModelGeometry& g, uint64_t& out, std::string& err) {
    uint64_t dense = files.dense.size();
    if (hc_fp8_loaded()) {   // the 2048-wide shape: the blob holds no down or up matrix; their FP8 rows beside it
        for (const auto& [name, c] : hc_fp8_all())
            if (name.rfind("mtp.", 0) == 0)
                dense += (((uint64_t) c.rows * c.cols + 255) & ~255ull) + (((uint64_t) c.rows * 2 + 255) & ~255ull);
    } else if (basalt::kernels::hc8_only()) {   // the dense blob without the matrices that are held as 8-bit copies only
        std::vector<Tensor> tensors;
        if (!parse_index(files.index, tensors, err)) return false;
        uint64_t kept = 0;
        for (const Tensor& t : tensors) {
            if (is_hc8_matrix(t)) continue;
            kept = ((kept + 255) & ~(uint64_t) 255) + t.bytes;
        }
        dense = kept;
    }
    basalt::kernels::NativeExpertLayout L;
    uint64_t blob = 0;
    if (!expert_format(files, g, L, blob, err)) return false;
    out = dense + (uint64_t) g.n_expert * blob;
    return true;
}

ModelGeometry MtpDrafter::draft_geometry(const MtpFiles& files, const ModelGeometry& g) {
    ModelGeometry d = g;
    basalt::kernels::NativeExpertLayout L;
    uint64_t blob = 0;
    std::string err;   // load() reports it
    if (!expert_format(files, g, L, blob, err)) return d;
    if (blob > 0 && files.experts.size() >= blob) d.n_expert = (int64_t) (files.experts.size() / blob);
    return d;
}

}
