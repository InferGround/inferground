/* d41f_internal.h - shim-internal helpers (not part of the C ABI surface).
 *
 * Every translation unit that rejects a call owns a message, and all of them
 * must land in the same thread-local buffer that d41f_last_error() returns.
 * That buffer lives in d41f_shim.cpp, so operator groups report through this
 * setter instead of redefining one (which would split the error channel).
 */
#ifndef D41F_INTERNAL_H
#define D41F_INTERNAL_H

#ifdef __cplusplus
extern "C" {
#endif

/* Copies `message` into the shim's thread-local error slot. Null is ignored. */
void d41f_internal_set_error(const char *message);

#ifdef __cplusplus
}
#endif

#endif
