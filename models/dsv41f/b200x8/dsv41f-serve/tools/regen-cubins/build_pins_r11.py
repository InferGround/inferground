#!/usr/bin/env python3
"""Harvest DeepInfer TileLang kernels for the DSpark configuration (CPU only).

Reuses build_pins.build_tilelang (cache-manifest integrity, symbol/parameter contract,
device-constant checks, binary-cache key recomputation, nvcc cross-compile and SASS
comparison) for kernels that DeepInfer itself compiled under nextn 5. Pins are written to
<out>/<ENV>/kernel.cubin with <out>/manifest.json and <out>/pins.tsv; use a different --out
than the base-set harvest (build_pins.py), whose manifest is not touched.

Takes the same options as build_pins.py (--jit-cache, --tilelang-src, --deepgemm-cache, --out,
--nvcc, --no-lineinfo/--lineinfo, ...). Usage: build_pins_r11.py --out DIR [options] [ENV ...]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_pins as bp  # noqa: E402

EX = bp.EX

SPECS = [
    dict(env="DS41F_R11_NATIVE_DECODE_SWA_R134_DIR", kind="tilelang", jit_key="ac9aa73b",
         symbols={"_fused_norm_rope_hadamard_cast_store_kvcache_kernel": [
             "quant", "sf", "cos", "positions", "sin", "slots", "weight", "x", "rope_stride", "rows",
             "block_count", "quant_stride", "sf_stride", "block_stride", "x_stride"]},
         checks=["fp8_e4_t* cache_quant", "(num_blocks * 134)", "(slot / 134)"],
         old_pin=dict(sha256="68e5103fad39a24b1470484e8b73186f2a41627a1050aaf3797b55dc92c46727",
                      path=f"{EX}/dsv41f-r10-native-decode-swa-68e5103fad39a24b1470/kernel.cubin",
                      sass_equal_expected=False),
         replaces="DS41F_R10_NATIVE_DECODE_SWA_DIR", note="ring 129 -> 134 (window 128 + MAX_BACKTRACKING 6)"),
    dict(env="DS41F_R11_NATIVE_SWA_INDEX_R134_DIR", kind="tilelang", jit_key="c294c833",
         symbols={"_load_kv_index_kernel": ["indices", "offset_lengths", "batch"]},
         single_kernel=True, checks=["int broadcast_var_1 = 134;", "(offset / 134)"],
         old_pin=dict(sha256="c7f940e0d6941619a7464ce830c855fc24d6f082fb35a0a0fd1a694ed1c528fd",
                      path=f"{EX}/dsv41f-r9-tilelang-load-kv-index-tl-0d110674-v1/candidate-exact.cubin",
                      sass_equal_expected=False),
         replaces="DS41F_R10_NATIVE_SWA_INDEX_DIR", note="load_kv_index_tl(128, 134)"),
    dict(env="DS41F_R11_NATIVE_PREFILL_STORE_SWA_R134_DIR", kind="tilelang", jit_key="751dca7f",
         symbols={"_store_kv_cache_kernel": ["input", "scales", "values", "slots", "rows", "blocks", "row_stride",
                                             "block_stride", "row_stride", "block_stride"]},
         checks=["/ 134) + ((slot_idx", "fp8_e4_t* kv_cache_value"],
         old_pin=dict(sha256="cd01d1a4102be34ca8b25ca05081f03184adf6fb5e3eb55125c29d231c7bec6c",
                      path=f"{EX}/dsv41f-r10-batch-prefill-store-swa-cd01d1a4102be34ca8b2/kernel.cubin",
                      sass_equal_expected=False),
         replaces="DS41F_R10_NATIVE_PREFILL_STORE_SWA_DIR", note="store_kv_cache(fp8, 134)"),
    dict(env="DS41F_R11_NATIVE_PREFILL_LOAD_SWA_R134_DIR", kind="tilelang", jit_key="dfb8ab3d",
         symbols={"_load_paged_kv_cache_kernel": ["output", "scales", "values", "segments", "count", "row_stride",
                                                  "block_stride", "row_stride", "block_stride"]},
         # TileLang folds "row < 134" with row = by*32 + i*8 + (tid >> 5) into "(by*16 + i*4 + (tid >> 6)) < 67".
         checks=["fp8_e4_t* kv_cache_value", ") < 67) &&"],
         old_pin=dict(sha256="24c275c09b9837a29358f38253664db346371d288c11407bdf800ad8cf42d569",
                      path=f"{EX}/dsv41f-r10-batch-prefill-load-swa-24c275c09b9837a29358/kernel.cubin",
                      sass_equal_expected=False),
         replaces="DS41F_R10_NATIVE_PREFILL_LOAD_SWA_DIR", note="load_paged_kv_cache(fp8, 134); grid y stays ceil(134/32)=5"),
    dict(env="DS41F_R11_NATIVE_DFLASH_INPUT_STORE_DIR", kind="tilelang", jit_key="8c95e6ee",
         symbols={"_dflash_input_store_kernel": ["out", "x", "n", "out_stride"]},
         checks=["(int64_t)20480)", "(int64_t)5120))"],
         replaces="(new) DeepInfer dflash_input_store_tl(5120, 4)",
         note="mean of the 4 HC streams [n,4,5120] -> bf16 slice of dflash_input [n,15360] (layers 37/38/39)"),
    dict(env="DS41F_R11_NATIVE_DFLASH_GET_INPUT_DIR", kind="tilelang", jit_key="ad6d897a",
         symbols={"_get_fused_dflash_get_input_kernel": [
             "ftp", "gate_force_random_out", "input_ids_out", "kv_index_out", "last_valid_offset",
             "newx_slot_mapping_out", "positions", "positions_out", "slot_mapping_swa", "valid_token_mask_out",
             "dflash_block_size", "kv_index_out_shape0", "kv_len", "real_cnt", "total_q", "window_size"]},
         checks=["% 134)", "* (int64_t)192)"],
         replaces="(new) DeepInfer get_fused_dflash_get_input_tl(134, 192, True, True)",
         note="draft metadata: acc = pos[ftp] + lvo; kv index [rows, 192] = 128 main keys + 5 draft keys"),
    dict(env="DS41F_R11_NATIVE_CAST_15360_DIR", kind="tilelang", jit_key="b34d6b7e",
         symbols={"per_token_cast_kernel_kernel": ["out", "out_sf", "x", "num_tokens", "out_sf_stride"]},
         checks=["15360", "__launch_bounds__(64, 1)"],
         replaces="(new) tile_kernels per_token_cast(hidden 15360, e4m3, 32, ue8m0), small_batch (<= 4096 tokens)",
         note="H2 cast of dflash_input before main_proj; per_token_cast_cuda small_batch: 64 threads x 32 elements"),
    dict(env="DS41F_R11_NATIVE_CAST_15360_LARGE_DIR", kind="tilelang", jit_key="74ec2bbc",
         symbols={"per_token_cast_kernel_kernel": ["out", "out_sf", "x", "num_tokens", "out_sf_stride"]},
         checks=["15360", "__launch_bounds__(32, 1)"],
         replaces="(new) tile_kernels per_token_cast(hidden 15360, e4m3, 32, ue8m0), large batch (> 4096 tokens)",
         note="H2 cast of dflash_input for tails above 4096 rows (short-prompt batches): 32 threads, same grid"),
    dict(env="DS41F_R11_NATIVE_GATHER_512B_DIR", kind="tilelang", jit_key="aa50de32",
         symbols={"_gather_kernel": ["INDEX", "X", "Y", "m", "n"]},
         checks=["* (int64_t)512) +", "__launch_bounds__(256, 1)"],
         replaces="(new) DeepInfer gather_tl with 512-byte rows",
         note="markov_head.embed [129280, 256] bf16 row gather by previous draft token"),
    dict(env="DS41F_R11_NATIVE_GRAMMAR_BITMASK_DIR", kind="tilelang",
         jit_key="eb61db6b273f7824392d0311bd596fe3870cd22b476019d40a487780b1a4959d",
         symbols={"_apply_token_bitmask_by_step_inplace_kernel": [
             "bitmask", "indices", "logits", "bitmask_rows", "bitmask_stride", "logits_rows", "logits_stride",
             "num_rows"]},
         single_kernel=True, checks=["< 505)"],
         replaces=None, note="G2: DeepInfer's apply_token_bitmask_by_step_inplace, vocab 129280 (505 x 256), no ftp"),
    # The cache entry comes from a DeepInfer run at temperature 1 with speculation (DSpark reject
    # sampling): the JIT cache needs that run too (regen.sh step 1).
    dict(env="DS41F_R11_NATIVE_FUSED_SAMPLER_REJECT_DIR", kind="tilelang",
         jit_key="a43731aec4720fb74388e4128d793dd373ffc5de1d73f4eb079d87f03fe99f23",
         recorded=dict(source_sha256="f20a4a74a69b25125d5ab29dda1302625a02b95fb5826b5235fb7cd490e86d3d",
                       cache_key="a43731aec4720fb74388e4128d793dd373ffc5de1d73f4eb079d87f03fe99f23"),
         symbols={"_fused_sample_kernel": ["logits", "lse", "temperatures", "logits_stride", "temperature_stride",
                                           "count"],
                  "_fused_sample_kernel_1": [
             "accept_probs", "accept_result_verify", "token", "draft_selected_logprobs", "is_verify",
             "draft_ids", "draft_logprobs", "logits", "logprobs", "lse", "read_rows", "position", "seed",
             "temperatures", "top_k", "top_p", "top_k_stride", "draft_logprobs_stride", "logits_stride",
             "logprobs_stride", "top_p_stride", "pool_rows", "seed_offset", "temperature_stride", "count"]},
         checks=["129280", "__launch_bounds__(256, 3) _fused_sample_kernel(",
                 "__launch_bounds__(256, 4) _fused_sample_kernel_1(", "is_verify[", "mtp_info_read_rows["],
         host_checks=["((int64_t)67584)", "((int64_t)49152)", "((int64_t)256)"],
         replaces="(new) DeepInfer fused_sample_tl(129280, True, True)",
         note=("verify rows of sampled requests: DeepInfer's rejection sampling against the draft logprobs "
               "(threads 256; LSE smem 67584, sample smem 49152; vocab 129280)")),
    dict(env="DS41F_R11_NATIVE_HEAD_160_DIR", kind="deepgemm", dg_entry="sm100_bf16_gemm.33634cf2edbee2b939b9b6dffe5d07c0",
         recorded=dict(source_sha256="f61fb2f1ed39252da30db4073236dacc5dc7fcf11efc5b87af44e6ce05f139f7", cache_key="33634cf2edbee2b939b9b6dffe5d07c0", bytes=50216),
         symbols={}, replaces="(new) DeepInfer DeepGEMM instance", note="draft head: BLOCK_M 160, 8 stages; launch load 80x128, store 16x128, smem 230204"),
    dict(env="DS41F_R11_NATIVE_MARKOV_16_DIR", kind="deepgemm", dg_entry="sm100_bf16_gemm.a8b940f0879acd352d147bd693ba1d9f",
         recorded=dict(source_sha256="2b9322a7ffbffe4e1b3558274a169c514a1233c3cbf229248b8dcfff2670b627", cache_key="a8b940f0879acd352d147bd693ba1d9f", bytes=38176),
         symbols={}, replaces="(new) DeepInfer DeepGEMM instance", note="markov_head.head K=256 accumulate (C += A B), BLOCK_M 16, 12 stages; launch as head 1..16"),
    dict(env="DS41F_R11_NATIVE_MARKOV_32_DIR", kind="deepgemm", dg_entry="sm100_bf16_gemm.3df08e999c64e8a58290857a2cc0c1f6",
         recorded=dict(source_sha256="922f34abcebdb34e3aa0394d5b4b4c6eb71a1b851b009923d2081660baed8e1f", cache_key="3df08e999c64e8a58290857a2cc0c1f6", bytes=39360),
         symbols={}, replaces="(new) DeepInfer DeepGEMM instance", note="markov_head.head K=256 accumulate (C += A B), BLOCK_M 32, 11 stages; launch as head 24/32"),
    dict(env="DS41F_R11_NATIVE_HEAD_192_DIR", kind="deepgemm",
         dg_entry="sm100_bf16_gemm.e8d403dd4d99b2ebdfb89066d2bdc920",
         recorded=dict(source_sha256="4aef56f3205f068083ba93d654ef90526d413f84f1f8e9e84697adbb7062499e", cache_key="e8d403dd4d99b2ebdfb89066d2bdc920", bytes=43024),
         symbols={}, replaces="(new) DeepInfer BLOCK_M 192 vocabulary head",
         note="sm100_bf16_gemm_impl<K,K,0,129280,5120,192,128,64,...,7 stages,...>; DeepInfer's own 192-row verify head"),
]


def main():
    ap = argparse.ArgumentParser(description="Harvest the DSpark-configuration DSV41F pinned cubins (CPU only)")
    bp.add_common_args(ap)
    a = ap.parse_args()
    bp.configure(a)
    out_dir = bp.OUT
    os.makedirs(out_dir, exist_ok=True)
    binmap = bp.binary_map()
    json.dump(bp.binary_map(relative=True),
              open(os.path.join(out_dir, "jit-cache-kernel-to-cubin.json"), "w"), indent=1)
    rust_all = "".join(open(os.path.join(bp.RUST, f)).read() for f in sorted(os.listdir(bp.RUST))
                       if f.endswith(".rs"))
    only = set(a.envs)
    mpath = os.path.join(out_dir, "manifest.json")
    manifest = json.load(open(mpath))["entries"] if os.path.exists(mpath) else {}
    for spec in SPECS:
        env = spec["env"]
        if (only and env not in only) or (spec.get("on_request") and env not in only):
            continue
        print(f"== {env}", flush=True)
        cubin, ev, failures, key, src_sha, info = bp.harvest(spec, binmap)
        dest = os.path.join(out_dir, env)
        entry = dict(dir=dest, replaces=spec["replaces"], note=spec["note"], rust_symbols=list(spec["symbols"]),
                     rust_arguments=spec["symbols"])
        if cubin is None or failures:
            ev.pop("_compiled_source", None)
            ev.pop("kernel_cu", None)
            entry.update(new_cubin_sha256=None, confidence="missing", failures=failures, identity_evidence=ev)
            print("   FAIL", failures, flush=True)
        else:
            kernel = bp.write_kernel(spec, dest, cubin, ev, key, src_sha)
            new_sha = bp.fsha(os.path.join(dest, "kernel.cubin"))
            entry.update(new_cubin_sha256=new_sha, new_cubin_bytes=os.path.getsize(os.path.join(dest, "kernel.cubin")),
                         new_sha_pinned_in_rust=new_sha in rust_all,
                         source_cubin=cubin, confidence="deepinfer-cache", deepinfer_kernel=kernel,
                         identity_evidence=ev)
            hp = ev.get("delivered_host_path_strings", {})
            print(f"   OK {new_sha}{'' if entry['new_sha_pinned_in_rust'] else ' (sha not pinned in the Rust source)'}"
                  f"{' host-path strings: ' + str(hp.get('absolute')) if hp.get('absolute') else ''}", flush=True)
        manifest[env] = entry
    json.dump(dict(description="R11-5 DSpark-configuration pins harvested from DeepInfer's TileLang / DeepGEMM caches "
                               "(CPU only)",
                   generator="models/dsv41f/b200x8/dsv41f-serve/tools/regen-cubins/build_pins_r11.py",
                   build=bp.build_settings(), entries=dict(sorted(manifest.items()))),
              open(mpath, "w"), indent=1)
    bp.write_pins_tsv(os.path.join(out_dir, "pins.tsv"), manifest)
    if any(e["confidence"] == "missing" for e in manifest.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
