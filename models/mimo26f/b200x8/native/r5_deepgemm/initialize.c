#include <stddef.h>

#include "tvm_ffi_c_api.h"

int r5_deepgemm_initialize(TVMFFISafeCallType init, const char *package, const char *cuda) {
    if (!init || !package || package[0] != '/' || !cuda || cuda[0] != '/') return -1001;
    const TVMFFIAny args[] = {
        {.type_index = kTVMFFIRawStr, .v_c_str = package},
        {.type_index = kTVMFFIRawStr, .v_c_str = cuda},
    };
    TVMFFIAny out = {.type_index = kTVMFFINone};
    return init(NULL, args, 2, &out);
}
