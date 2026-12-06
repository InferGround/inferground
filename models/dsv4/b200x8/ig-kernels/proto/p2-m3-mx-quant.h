/* P2-M3 numeric layer -- forwarding header.
 *
 * The layer was promoted into the library tree in P2-M4 so the engine's
 * trtllm-gen expert path and this prototype share ONE implementation (the
 * bytes the lease proof covered). The single source of truth is
 *   models/dsv4/b200x8/ig-kernels/cuda/dg_trtllm_fp4_mx.h
 * and this file only keeps the prototype's include line working, so the
 * frozen p2-m3/p2-m4 payloads still build against the same code.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
#ifndef P2_M3_MX_QUANT_FORWARD_H
#define P2_M3_MX_QUANT_FORWARD_H
#include "../cuda/dg_trtllm_fp4_mx.h"
#endif
