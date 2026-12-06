#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "initialize.c"

static int called;

static int init(void *handle, const TVMFFIAny *args, int32_t count, TVMFFIAny *out) {
    assert(handle == NULL && count == 2 && out->type_index == kTVMFFINone);
    assert(args[0].type_index == kTVMFFIRawStr && strcmp(args[0].v_c_str, "/vendor") == 0);
    assert(args[1].type_index == kTVMFFIRawStr && strcmp(args[1].v_c_str, "/cuda") == 0);
    ++called;
    return 19;
}

int main(void) {
    assert(r5_deepgemm_initialize(NULL, "/vendor", "/cuda") == -1001);
    assert(r5_deepgemm_initialize(init, "vendor", "/cuda") == -1001);
    assert(r5_deepgemm_initialize(init, "/vendor", NULL) == -1001);
    assert(called == 0);
    assert(r5_deepgemm_initialize(init, "/vendor", "/cuda") == 19);
    assert(called == 1);
    puts("R5_NATIVE_DEEPGEMM_INIT_ABI PASS");
}
