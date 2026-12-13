// R1 S4c: SGLang 0.5.23's FA4 (CuTe DSL) forward, as the exported tvm-ffi objects SGLang's
// JITPersistentCache writes (vendor/sglang-0.5.23/cute, byte-identical to the server's; PROVENANCE.md).
//
// build.rs links each object unchanged into a shared object (NEEDED libcute_dsl_runtime.so and
// libtvm_ffi.so of SGLang's venv, RUNPATH to them); the crate embeds that shared object and this glue
// loads it from a memfd (no file next to the binary, no link step at run time). The call is the one
// tvm-ffi makes when SGLang calls the compiled function: the exported entry `__tvm_ffi_func` with the
// 21 arguments of its signature
//   (mQ, mK, mV, mO: DLTensor bf16 4-D; mLSE: None; softmax_scale: float; mCuSeqlensQ/K, mSeqUsedQ/K,
//    mPageTable, window_size_left/right, learnable_sink, descale_tensors, blocksparse_tensors: None;
//    aux_data: ffi.Array[None, None]; mBias, mSFQ, mSFK, mSFV: None)
// on the stream set with TVMFFIEnvSetStream (the entry reads it with TVMFFIEnvGetStream).
// The tvm-ffi C API is looked up through the loaded object (its NEEDED libtvm_ffi.so), so this TU
// links nothing of tvm-ffi itself. English-only code.

#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include <dlpack/dlpack.h>
#include <tvm/ffi/c_api.h>

namespace {

typedef int (*SetStreamFn)(int32_t, int32_t, void*, void**);
typedef int (*GetGlobalFn)(const TVMFFIByteArray*, TVMFFIObjectHandle*);
typedef int (*CallFn)(TVMFFIObjectHandle, TVMFFIAny*, int32_t, TVMFFIAny*);
typedef int (*DecRefFn)(TVMFFIObjectHandle);
typedef void (*MoveErrFn)(TVMFFIObjectHandle*);

struct Fa4 {
  void* lib = nullptr;
  int fd = -1;
  TVMFFISafeCallType entry = nullptr;
  SetStreamFn set_stream = nullptr;
  GetGlobalFn get_global = nullptr;
  CallFn call = nullptr;
  DecRefFn decref = nullptr;
  MoveErrFn move_err = nullptr;
  TVMFFIObjectHandle aux = nullptr;  // ffi.Array[None, None], built once
};

void put(char* info, int len, const std::string& s) {
  if (info && len > 0) {
    std::snprintf(info, (size_t)len, "%s", s.c_str());
  }
}

std::string raised(const Fa4* f) {
  TVMFFIObjectHandle e = nullptr;
  f->move_err(&e);
  if (!e) return "no error object";
  const TVMFFIErrorCell* c = TVMFFIErrorGetCellPtr(e);
  std::string s = std::string(c->kind.data, c->kind.size) + ": " + std::string(c->message.data, c->message.size);
  f->decref(e);
  return s;
}

}  // namespace

extern "C" int mxh3_fa4_open(const void* image, int64_t bytes, const char* label, void** out, char* info,
                             int len) {
  Fa4* f = new Fa4();
  f->fd = memfd_create(label, MFD_CLOEXEC);
  if (f->fd < 0) {
    put(info, len, std::string("memfd_create failed for ") + label);
    delete f;
    return 1;
  }
  const char* p = static_cast<const char*>(image);
  int64_t done = 0;
  while (done < bytes) {
    ssize_t n = write(f->fd, p + done, (size_t)(bytes - done));
    if (n <= 0) {
      put(info, len, std::string("memfd write failed for ") + label);
      close(f->fd);
      delete f;
      return 1;
    }
    done += n;
  }
  std::string path = "/proc/self/fd/" + std::to_string(f->fd);
  f->lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!f->lib) {
    const char* e = dlerror();
    put(info, len, std::string("dlopen ") + label + ": " + (e ? e : "?"));
    close(f->fd);
    delete f;
    return 1;
  }
  f->entry = (TVMFFISafeCallType)dlsym(f->lib, "__tvm_ffi_func");
  f->set_stream = (SetStreamFn)dlsym(f->lib, "TVMFFIEnvSetStream");
  f->get_global = (GetGlobalFn)dlsym(f->lib, "TVMFFIFunctionGetGlobal");
  f->call = (CallFn)dlsym(f->lib, "TVMFFIFunctionCall");
  f->decref = (DecRefFn)dlsym(f->lib, "TVMFFIObjectDecRef");
  f->move_err = (MoveErrFn)dlsym(f->lib, "TVMFFIErrorMoveFromRaised");
  if (!f->entry || !f->set_stream || !f->get_global || !f->call || !f->decref || !f->move_err) {
    put(info, len, std::string("missing tvm-ffi symbols in ") + label);
    dlclose(f->lib);
    close(f->fd);
    delete f;
    return 1;
  }
  TVMFFIByteArray name{"ffi.Array", 9};
  TVMFFIObjectHandle array_fn = nullptr;
  if (f->get_global(&name, &array_fn) != 0 || !array_fn) {
    put(info, len, "ffi.Array: " + raised(f));
    dlclose(f->lib);
    close(f->fd);
    delete f;
    return 1;
  }
  TVMFFIAny nones[2];
  std::memset(nones, 0, sizeof(nones));  // kTVMFFINone == 0
  TVMFFIAny arr;
  std::memset(&arr, 0, sizeof(arr));
  int rc = f->call(array_fn, nones, 2, &arr);
  f->decref(array_fn);
  if (rc != 0 || arr.type_index != kTVMFFIArray) {
    put(info, len, "ffi.Array(None, None): " + (rc ? raised(f) : std::string("not an Array")));
    dlclose(f->lib);
    close(f->fd);
    delete f;
    return 1;
  }
  f->aux = arr.v_obj;
  *out = f;
  return 0;
}

extern "C" void mxh3_fa4_close(void* handle) {
  Fa4* f = static_cast<Fa4*>(handle);
  if (!f) return;
  if (f->aux) f->decref(f->aux);
  // The CuTe runtime keeps the loaded CUDA library for the process; the object stays mapped.
  delete f;
}

namespace {

// The exported entry with q/k/v/o as 4-D bf16 DLTensors of the given shapes and element strides.
int fa4_call(Fa4* f, int device, void* stream, void* q, void* k, void* v, void* o, int64_t* qs, int64_t* qst,
             int64_t* ks, int64_t* kst, int64_t* vst, int64_t* ost, double scale, char* info, int len) {
  DLDevice dev{kDLCUDA, device};
  DLDataType bf16{kDLBfloat, 16, 1};
  DLTensor tq{q, dev, 4, bf16, qs, qst, 0};
  DLTensor tk{k, dev, 4, bf16, ks, kst, 0};
  DLTensor tv{v, dev, 4, bf16, ks, vst, 0};
  DLTensor to{o, dev, 4, bf16, qs, ost, 0};
  TVMFFIAny a[21];
  std::memset(a, 0, sizeof(a));
  DLTensor* ts[4] = {&tq, &tk, &tv, &to};
  for (int i = 0; i < 4; ++i) {
    a[i].type_index = kTVMFFIDLTensorPtr;
    a[i].v_ptr = ts[i];
  }
  a[5].type_index = kTVMFFIFloat;
  a[5].v_float64 = scale;
  a[16].type_index = kTVMFFIArray;
  a[16].v_obj = static_cast<TVMFFIObject*>(f->aux);
  void* previous = nullptr;
  if (f->set_stream(kDLCUDA, device, stream, &previous) != 0) {
    put(info, len, "TVMFFIEnvSetStream: " + raised(f));
    return 1;
  }
  TVMFFIAny ret;
  std::memset(&ret, 0, sizeof(ret));
  int rc = f->entry(nullptr, a, 21, &ret);
  std::string err = rc ? raised(f) : std::string();
  f->set_stream(kDLCUDA, device, previous, nullptr);
  if (rc != 0) {
    put(info, len, "fa4 forward: " + err);
    return 1;
  }
  return 0;
}

}  // namespace

// q/o: [batch, seq, hq, d], k/v: [batch, seq, hkv, d], all bf16 contiguous on `device`.
extern "C" int mxh3_fa4_fwd(void* handle, int device, void* stream, void* q, void* k, void* v, void* o,
                            int64_t batch, int64_t seq, int64_t hq, int64_t hkv, int64_t d, double scale,
                            char* info, int len) {
  int64_t qs[4] = {batch, seq, hq, d}, qst[4] = {seq * hq * d, hq * d, d, 1};
  int64_t ks[4] = {batch, seq, hkv, d}, kst[4] = {seq * hkv * d, hkv * d, d, 1};
  return fa4_call(static_cast<Fa4*>(handle), device, stream, q, k, v, o, qs, qst, ks, kst, kst, qst, scale, info,
                  len);
}

// R3-1: [batch, seq, h, d] views with explicit element strides (q / k / v share `qkv_st`, as the token-major
// [seq, h, 3, d] DiT exchange buffer gives; o has `o_st`), equal head counts. The tensors SGLang hands the
// compiled function: FlashAttentionImpl.forward passes the segment views of that buffer unchanged and FA4
// allocates o contiguous [1, seq, h, d].
extern "C" int mxh3_fa4_fwd_strided(void* handle, int device, void* stream, void* q, void* k, void* v, void* o,
                                    int64_t batch, int64_t seq, int64_t h, int64_t d, const int64_t* qkv_st,
                                    const int64_t* o_st, double scale, char* info, int len) {
  int64_t s[4] = {batch, seq, h, d};
  int64_t qst[4] = {qkv_st[0], qkv_st[1], qkv_st[2], qkv_st[3]};
  int64_t ost[4] = {o_st[0], o_st[1], o_st[2], o_st[3]};
  return fa4_call(static_cast<Fa4*>(handle), device, stream, q, k, v, o, s, qst, s, qst, qst, ost, scale, info,
                  len);
}
