/* cudart_ctx_stub.c -- a CPU stand-in for the five CUDA runtime calls ctxprobe.py makes, for its rehearsal only.
 *
 * A context is a file CTX_STUB_DIR/ctx.<device>.<pid> holding its size in MiB (CTX_STUB_MIB, default 512), which
 * fake_smi.py reads as nvidia-smi would. The current device is per thread; a thread that never set one reads 0.
 *   CTX_STUB_MODE=eager  cudaSetDevice creates the device's context (the CUDA 12 behaviour the probe asks about)
 *   CTX_STUB_MODE=lazy   only cudaFree creates one
 *   CTX_STUB_FAIL_DEVICE=N  cudaSetDevice(N) fails (a broken rank)
 * Built by cp-ctxprobe.sh in MOCK mode with the host's cc; never on a GPU host's lease.
 * English-only code (gate: scripts/check-code-english.sh). */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static __thread int current = -1;

static void make_context(int device) {
  const char *dir = getenv("CTX_STUB_DIR");
  const char *mib = getenv("CTX_STUB_MIB");
  char path[4096];
  if (!dir) return;
  snprintf(path, sizeof path, "%s/ctx.%d.%d", dir, device, (int)getpid());
  int fd = open(path, O_WRONLY | O_CREAT | O_EXCL, 0644);
  if (fd < 0) return; /* exists already: one primary context a device and process */
  dprintf(fd, "%s\n", mib ? mib : "512");
  close(fd);
}

static int eager(void) {
  const char *m = getenv("CTX_STUB_MODE");
  return !m || strcmp(m, "lazy") != 0;
}

int cudaSetDevice(int device) {
  const char *fail = getenv("CTX_STUB_FAIL_DEVICE");
  if (device < 0 || device > 7) return 101;
  if (fail && atoi(fail) == device) return 101;
  current = device;
  if (eager()) make_context(device);
  return 0;
}

int cudaGetDevice(int *device) {
  *device = current < 0 ? 0 : current;
  return 0;
}

int cudaFree(void *p) {
  (void)p;
  if (current < 0) current = 0;
  make_context(current);
  return 0;
}

int cudaRuntimeGetVersion(int *v) {
  *v = 13000;
  return 0;
}
