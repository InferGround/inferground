// The DeepGEMM configurations the vendored heuristics pick for every token count of a call site,
// with the vendor code itself (host only: no GPU, no compile). tools/jit-enumerate.py drives it:
// it derives the call sites from the collected instance list and fills the returned
// configuration fields into a collected instance's source of the same site.
//
// stdin, one site per line (fields separated by spaces):
//   1d1d <id> <Normal|Batched> <n> <k> <num_groups> <a> <b> <cd> <major_a> <major_b> <acc> <num_sms> <det> <m_lo> <m_hi>
//     a, b, cd: fp8 | fp4 | bf16 | fp32; major: K | MN; acc, det: 0 | 1
//   bf16 <id> <n> <k> <cd> <major_a> <major_b> <acc> <num_sms> <det> <m_lo> <m_hi>
//   gate <id> <hidden> <num_routed_experts> <num_sms> <det> <m_lo> <m_hi>
//   mhc  <id> <hidden> <num_sms> <det> <m_lo> <m_hi>
// stdout, one line per distinct configuration of a site: <id> <fields...>
//   1d1d: block_m block_n block_k swizzle_a swizzle_b swizzle_cd num_stages num_tma_store_stages
//         num_non_epilogue_threads num_epilogue_threads cluster_size multicast num_sms swap_ab
//   bf16: block_m block_n block_k swizzle_a swizzle_b swizzle_cd num_stages
//         num_non_epilogue_threads num_epilogue_threads cluster_size multicast num_sms swap_ab
//   gate: num_gate_threads num_mma_ctas num_split_k num_expert_groups
//   mhc:  num_splits
#include "jit_kernels/heuristics/sm100.hpp"
#include "jit_kernels/heuristics/mega_gate.hpp"
#include "apis/mega_mhc.hpp"

#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

at::ScalarType dtype(const std::string& s) {
    if (s == "fp8") return torch::kFloat8_e4m3fn;
    if (s == "fp4") return deep_gemm::kPackedFP4;
    if (s == "bf16") return torch::kBFloat16;
    if (s == "fp32") return torch::kFloat;
    throw std::runtime_error("unknown dtype " + s);
}

cute::UMMA::Major major(const std::string& s) {
    if (s == "K") return cute::UMMA::Major::K;
    if (s == "MN") return cute::UMMA::Major::MN;
    throw std::runtime_error("unknown major " + s);
}

std::string fields(const std::vector<long>& v) {
    std::string out;
    for (const auto x : v)
        out += " " + std::to_string(x);
    return out;
}

}  // namespace

int main() {
    using namespace deep_gemm;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty())
            continue;
        std::istringstream in(line);
        std::string kind, id;
        in >> kind >> id;
        std::set<std::string> seen;
        if (kind == "1d1d") {
            std::string type, a, b, cd, ma, mb;
            int n, k, groups, acc, sms, det, m_lo, m_hi;
            in >> type >> n >> k >> groups >> a >> b >> cd >> ma >> mb >> acc >> sms >> det >> m_lo >> m_hi;
            heuristics_runtime->use_deterministic_algorithms(det != 0);
            for (int m = m_lo; m <= m_hi; ++ m) {
                const auto desc = GemmDesc {
                    .gemm_type = type == "Batched" ? GemmType::Batched : GemmType::Normal,
                    .kernel_type = KernelType::Kernel1D1D,
                    .m = m, .n = n, .k = k, .num_groups = groups,
                    .a_dtype = dtype(a), .b_dtype = dtype(b), .cd_dtype = dtype(cd),
                    .major_a = major(ma), .major_b = major(mb),
                    .with_accumulation = acc != 0,
                    .num_sms = sms, .tc_util = 100, .compiled_dims = "nk"
                };
                const auto c = get_best_config<SM100ArchSpec>(desc);
                seen.insert(fields({c.layout.block_m, c.layout.block_n, c.layout.block_k,
                                    c.storage_config.swizzle_a_mode, c.storage_config.swizzle_b_mode, c.storage_config.swizzle_cd_mode,
                                    c.pipeline_config.num_stages, c.pipeline_config.num_tma_store_stages,
                                    c.launch_config.num_non_epilogue_threads, c.launch_config.num_epilogue_threads,
                                    c.layout.get_cluster_size(), c.layout.cluster_n > 1 ? 1 : 0,
                                    c.launch_config.num_sms, c.layout.swap_ab ? 1 : 0}));
            }
        } else if (kind == "bf16") {
            std::string cd, ma, mb;
            int n, k, acc, sms, det, m_lo, m_hi;
            in >> n >> k >> cd >> ma >> mb >> acc >> sms >> det >> m_lo >> m_hi;
            heuristics_runtime->use_deterministic_algorithms(det != 0);
            for (int m = m_lo; m <= m_hi; ++ m) {
                const auto desc = GemmDesc {
                    .gemm_type = GemmType::Normal,
                    .kernel_type = KernelType::KernelNoSF,
                    .m = m, .n = n, .k = k, .num_groups = 1,
                    .a_dtype = torch::kBFloat16, .b_dtype = torch::kBFloat16, .cd_dtype = dtype(cd),
                    .major_a = major(ma), .major_b = major(mb),
                    .with_accumulation = acc != 0,
                    .num_sms = sms, .tc_util = 100, .compiled_dims = "nk"
                };
                const auto c = get_best_config<SM100ArchSpec>(desc);
                seen.insert(fields({c.layout.block_m, c.layout.block_n, c.layout.block_k,
                                    c.storage_config.swizzle_a_mode, c.storage_config.swizzle_b_mode, c.storage_config.swizzle_cd_mode,
                                    c.pipeline_config.num_stages,
                                    c.launch_config.num_non_epilogue_threads, c.launch_config.num_epilogue_threads,
                                    c.layout.get_cluster_size(), c.layout.cluster_n > 1 ? 1 : 0,
                                    c.launch_config.num_sms, c.layout.swap_ab ? 1 : 0}));
            }
        } else if (kind == "gate") {
            int hidden, experts, sms, det, m_lo, m_hi;
            in >> hidden >> experts >> sms >> det >> m_lo >> m_hi;
            heuristics_runtime->use_deterministic_algorithms(det != 0);
            for (int m = m_lo; m <= m_hi; ++ m) {
                const auto c = get_mega_gate_config(m, hidden, experts, sms);
                seen.insert(fields({c.num_gate_threads, c.num_mma_ctas, c.num_split_k, c.num_expert_groups}));
            }
        } else if (kind == "mhc") {
            int hidden, sms, det, m_lo, m_hi;
            in >> hidden >> sms >> det >> m_lo >> m_hi;
            heuristics_runtime->use_deterministic_algorithms(det != 0);
            for (int m = m_lo; m <= m_hi; ++ m) {
                const auto blocks = mega_mhc::mhc_layout::Workspace<>::get_num_m_blocks(static_cast<uint32_t>(m));
                seen.insert(fields({static_cast<long>(mega_mhc::get_num_splits(blocks, hidden, sms))}));
            }
        } else {
            std::cerr << "unknown site kind " << kind << "\n";
            return 2;
        }
        for (const auto& s : seen)
            std::cout << id << s << "\n";
    }
    return 0;
}
