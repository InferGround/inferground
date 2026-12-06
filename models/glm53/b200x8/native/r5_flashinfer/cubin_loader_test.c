#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include "cubin_loader.c"

static r5_fmha_cubin_callback callback;
static _Thread_local int sent;
static _Thread_local char first;
static const char hash[] = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

static void fake_callback(r5_fmha_cubin_callback cb) { callback = cb; }
static void fake_set(const char *image, int n) {
    sent = n;
    first = n ? image[0] : 0;
}
static void *foreign(void *arg) {
    (void)arg;
    callback("artifact//fixture.cubin", hash);
    assert(!sent && !r5_fmha_cubin_hits() && r5_fmha_cubin_misses() == 1);
    return NULL;
}

int main(void) {
    const struct r5_fmha_cubin table[] = {{"artifact//fixture.cubin", hash, "ELF", 3}};
    assert(r5_fmha_register_cubins(fake_callback, fake_set, table, 1) == 0);
    callback("artifact//fixture.cubin", hash);
    assert(sent == 3 && first == 'E' && r5_fmha_cubin_hits() == 1);
    callback("artifact//fixture.cubin", "unknown sha");
    assert(sent == 0 && first == 0 && r5_fmha_cubin_misses() == 1);
    callback("artifact/fixture.cubin", hash);
    assert(sent == 0 && r5_fmha_cubin_misses() == 2);
    assert(r5_fmha_register_cubins(fake_callback, fake_set, table, 1) != 0);
    pthread_t thread;
    assert(pthread_create(&thread, NULL, foreign, NULL) == 0);
    assert(pthread_join(thread, NULL) == 0);
    puts("R5_FLASHINFER_CUBIN_ALLOWLIST PASS");
}
