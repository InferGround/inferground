/* d41f_w4c_sampling_variants.h - the sampler group's variant table.
 *
 * Single source for "which bound variant does this factory tuple select". The
 * launcher translation unit (csrc/cuda/w4c_sampling_cuda.cu) includes this file
 * to build an id enum, a table and the generic matcher its entries call, and the
 * non-GPU gate (src/w4c_sampling.rs::dispatch_gate::
 * variant_selection_matches_the_table) parses the same file and asserts the
 * selected name for a list of tuples, plus the tuples that must select nothing.
 * A table edit that the launch code does not follow, or the other way round,
 * therefore turns that test red instead of silently launching the wrong kernel.
 *
 * Entry ids (k0..k3 are the factory scalars, in the order the launcher passes
 * them; `-1` is a wildcard):
 *
 *   0 prepare_verification_metadata  no key (num_steps never reaches device code)
 *   1 expand_sampling_params         no key
 *   2 map_lookup                     k0 = mode, k1 = value_dtype, k2 = force_topk
 *   3 remap_draft_topk               k0 = force_topk
 *   4 get_accept_result              k0 = has_golden
 *   5 finalize_verification          k0 = has_sum_smaller_probs,
 *                                    k1 = has_confidence, k2 = num_steps,
 *                                    k3 = num_stop_tokens
 *
 * A tuple that matches no row selects nothing (the entry returns
 * D41F_ERR_UNSUPPORTED naming the tuple); a tuple that matches two rows is a
 * table bug and is reported as such rather than resolved by order.
 */

#ifndef D41F_W4C_VARIANT
#error "define D41F_W4C_VARIANT(id, entry, k0, k1, k2, k3, name) before including \
d41f_w4c_sampling_variants.h"
#endif

D41F_W4C_VARIANT(prepare_metadata_steps3, 0, -1, -1, -1, -1,
                 "prepare_verification_metadata_tl/steps3")
D41F_W4C_VARIANT(expand_params_default, 1, -1, -1, -1, -1, "expand_sampling_params_tl/default")
/* mode 0 = BY_INDEX (i32 values, top-32) and mode 1 = BY_KEY (f32 values, top-64). */
D41F_W4C_VARIANT(map_lookup_by_index, 2, 0, 5, 32, -1, "map_lookup_tl/topk32_by_index_i32")
D41F_W4C_VARIANT(map_lookup_by_key, 2, 1, 0, 64, -1, "map_lookup_tl/topk64_by_key_f32")
D41F_W4C_VARIANT(remap_topk64, 3, 64, -1, -1, -1, "remap_draft_topk_tl/topk64_v4096")
D41F_W4C_VARIANT(accept_golden0, 4, 0, -1, -1, -1, "get_accept_result_tl/golden0")
D41F_W4C_VARIANT(accept_golden1, 4, 1, -1, -1, -1, "get_accept_result_tl/golden1")
D41F_W4C_VARIANT(finalize_conf0, 5, 0, 0, 3, -1,
                 "finalize_verification_tl/ssp0_conf0_s3_st1")
D41F_W4C_VARIANT(finalize_conf1, 5, 1, 1, 3, 2, "finalize_verification_tl/ssp1_conf1_s3_st2")

#undef D41F_W4C_VARIANT
