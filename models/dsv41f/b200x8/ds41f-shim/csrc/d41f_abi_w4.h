/* d41f_abi_w4.h - C ABI for the TileLang operator families (DeepInfer port).
 *
 * One header per group so each porting task owns its own file; the umbrella is
 * included from d41f_abi.h. Contract for every entry in this tree:
 *
 *   - POD descriptors only (d41f_tensor); the caller keeps ownership;
 *   - output descriptors are non-const pointers, inputs are const;
 *   - the host scalars the kernel needs are passed by value;
 *   - `void *stream` is always the last parameter and may be null (default stream);
 *   - returns a D41F_* status; no exception may cross the boundary, the reason
 *     goes to d41f_last_error();
 *   - parameters that TileLang treats as compile-time constants (factory args)
 *     are runtime scalars here; the implementation dispatches or specialises and
 *     says in a comment how, so the ABI stays stable across that choice.
 */
#ifndef D41F_ABI_W4_H
#define D41F_ABI_W4_H

#include "d41f_abi_w4a_idx.h"
#include "d41f_abi_w4a_kv.h"
#include "d41f_abi_w4a_meta.h"
#include "d41f_abi_w4a_decode.h"
#include "d41f_abi_w4a_sched.h"
#include "d41f_abi_w4a_yoco.h"

#include "d41f_abi_w4b_gather.h"
#include "d41f_abi_w4b_kvcache.h"
#include "d41f_abi_w4b_quant.h"
#include "d41f_abi_w4b_dflash.h"

#include "d41f_abi_w4c_fused.h"
#include "d41f_abi_w4c_sampling.h"
#include "d41f_abi_w4c_vision.h"

#endif
