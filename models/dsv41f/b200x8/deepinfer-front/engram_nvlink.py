# SPDX-License-Identifier: Apache-2.0
"""NVLink Engram fetch for DeepInfer on a node whose GPUs have no usable RDMA NICs.

DeepEP-V2's Engram fetch (deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh) issues every row read
as an NCCL GIN (GDAKI) RDMA get, intra-node included. On the node used for the performance page the
GPU-attached NICs are down and the remaining IB ports sit across the CPU socket or host bridge, so a
32768-token prefill step waits 5.3 s for 1.57 M 256-byte reads per rank.

This module replaces only the transport. Each rank keeps its own shard of each layer's table in torch
symmetric memory, so every rank can load any peer's shard over NVLink; the full scale-factor table is
replicated per GPU. A Triton kernel gathers rows and scale factors into buffers with DeepEP's exact
layouts:
  rows  : per layer [num_tokens, entries * hidden] e4m3, entry e = token * entries + slot
  sf    : per layer as_strided({num_tokens, entries * packs}, {1, align(num_tokens, 4)})
Indices keep DeepEP's meaning: [layers, tokens, entries] int32 global rows; owner rank =
row // rows_per_rank, local row = row % rows_per_rank; negative rows are skipped (DeepEP skips them too,
leaving the slot stale). The rows and scale factors handed to the model are the same values DeepEP's
fetch returns.

serve.py calls `install()` before the model is built when the configuration sets "engram_nvlink" (it
patches DeepInfer's userbuffer.allocate_engram). Requires DEEPINFER_ENGRAM_FORCE_GPU_STORAGE=1 so the
checkpoint shard handed to write() is device memory.
"""
import torch
import torch.distributed as dist
import triton
import triton.language as tl

ALIGNED_SF_PACKS = 4  # deep_ep common/compiled.cuh: 16 / sizeof(sf_pack_t)


@triton.jit
def _fetch_kernel(idx_ptr, bases_ptr, out_ptr, sf_ptr, out_sf_ptr,
                  num_entries, rows_per_rank, sf_hidden_stride,
                  ENTRIES: tl.constexpr, ROW_WORDS: tl.constexpr, NSF: tl.constexpr,
                  BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    e = pid * BLOCK + tl.arange(0, BLOCK)
    in_range = e < num_entries
    g = tl.load(idx_ptr + e, mask=in_range, other=-1)
    valid = in_range & (g >= 0)
    g64 = tl.where(valid, g, 0).to(tl.int64)
    owner = g64 // rows_per_rank
    local = g64 % rows_per_rank
    base = tl.load(bases_ptr + owner, mask=valid, other=0)
    words = tl.arange(0, ROW_WORDS)
    src = (base + local * (ROW_WORDS * 8))[:, None] + (words * 8)[None, :]
    vals = tl.load(src.to(tl.pointer_type(tl.int64)), mask=valid[:, None], other=0)
    e64 = e.to(tl.int64)
    tl.store(out_ptr + e64[:, None] * ROW_WORDS + words[None, :], vals, mask=valid[:, None])
    token = e64 // ENTRIES
    slot = e64 % ENTRIES
    for p in tl.static_range(NSF):
        s = tl.load(sf_ptr + g64 * NSF + p, mask=valid, other=0)
        tl.store(out_sf_ptr + token + (slot * NSF + p) * sf_hidden_stride, s, mask=valid)


class NvlEngramBuffer:
    """Drop-in for the part of deep_ep.EngramBuffer DeepInfer uses: write, fetch, destroy."""

    BLOCK = 64

    def __init__(self, group, num_entries_per_layer, hidden_size, max_num_tokens,
                 num_entries_per_token, dtype, num_sf_packs):
        import torch.distributed._symmetric_memory as symm_mem

        assert dtype == torch.float8_e4m3fn and num_sf_packs > 0, (dtype, num_sf_packs)
        assert hidden_size % 8 == 0
        self.group = group
        self.rank, self.world = group.rank(), group.size()
        self.rows_per_rank = list(num_entries_per_layer)
        self.hidden = hidden_size
        self.max_num_tokens = max_num_tokens
        self.entries = num_entries_per_token
        self.num_sf_packs = num_sf_packs
        self.layers = len(num_entries_per_layer)
        device = torch.device("cuda", torch.cuda.current_device())
        self.shards, self.handles, self.bases = [], [], []
        for rows in self.rows_per_rank:
            shard = symm_mem.empty(rows * hidden_size, dtype=torch.uint8, device=device)
            handle = symm_mem.rendezvous(shard, group=group)
            self.shards.append(shard)
            self.handles.append(handle)
            self.bases.append(torch.tensor([int(p) for p in handle.buffer_ptrs], dtype=torch.int64,
                                           device=device))
        self.sf_full = [None] * self.layers
        self.sf_dtype = None
        width = num_entries_per_token * hidden_size
        self.recv = torch.empty((self.layers, max_num_tokens, width), dtype=torch.float8_e4m3fn,
                                device=device)
        self.recv_words = self.recv.view(torch.int64)
        self.sf_backing = None
        group_barrier(group)

    def nbytes(self):
        return sum(s.numel() for s in self.shards) + self.recv.numel()

    def write(self, storages, sfs=None):
        assert len(storages) == self.layers and sfs is not None and len(sfs) == self.layers
        for layer, (storage, sf) in enumerate(zip(storages, sfs)):
            assert storage.is_cuda and storage.is_contiguous()
            assert tuple(storage.shape) == (self.rows_per_rank[layer], self.hidden), storage.shape
            assert storage.dtype == torch.float8_e4m3fn
            # FORCE_GPU_STORAGE=1 keeps the checkpoint shard in device memory, so this is a plain copy.
            assert storage.untyped_storage().device.type == "cuda"
            self.shards[layer].copy_(storage.view(torch.uint8).flatten())
            assert sf.is_cuda and sf.is_contiguous() and sf.element_size() == 4
            assert tuple(sf.shape) == (self.world * self.rows_per_rank[layer], self.num_sf_packs), sf.shape
            self.sf_full[layer] = sf.clone()
            self.sf_dtype = sf.dtype
        stride = _align(self.max_num_tokens, ALIGNED_SF_PACKS)
        self.sf_backing = torch.empty((self.layers, self.entries * self.num_sf_packs * stride),
                                      dtype=self.sf_dtype, device=self.recv.device)
        torch.cuda.synchronize()
        group_barrier(self.group)

    def fetch(self, indices, num_qps=None, use_tma_aligned_col_major_sf=True):
        assert use_tma_aligned_col_major_sf
        layers, num_tokens, entries = indices.shape
        assert layers == self.layers and entries == self.entries and num_tokens <= self.max_num_tokens
        assert indices.dtype == torch.int32 and indices.is_cuda and indices.is_contiguous()
        sf_hidden_stride = _align(num_tokens, ALIGNED_SF_PACKS)
        sf_layer_stride = self.entries * self.num_sf_packs * sf_hidden_stride
        num_entries = num_tokens * entries
        grid = (triton.cdiv(num_entries, self.BLOCK),)
        flat_sf = self.sf_backing.view(-1)
        outputs = []
        for layer in range(self.layers):
            out_sf = flat_sf[layer * sf_layer_stride:(layer + 1) * sf_layer_stride]
            if num_entries > 0:
                _fetch_kernel[grid](
                    indices[layer], self.bases[layer], self.recv_words[layer], self.sf_full[layer], out_sf,
                    num_entries, self.rows_per_rank[layer], sf_hidden_stride,
                    ENTRIES=entries, ROW_WORDS=self.hidden // 8, NSF=self.num_sf_packs, BLOCK=self.BLOCK)
            rows = self.recv[layer, :num_tokens]
            sf = out_sf.as_strided((num_tokens, entries * self.num_sf_packs), (1, sf_hidden_stride))
            outputs.append((rows, sf))
        return [(lambda pair=pair: pair) for pair in outputs]

    def destroy(self):
        self.handles = self.shards = self.bases = self.sf_full = []
        self.recv = self.recv_words = self.sf_backing = None


def _align(x, a):
    return (x + a - 1) // a * a


def group_barrier(group):
    torch.cuda.synchronize()
    dist.barrier(group=group)


def install():
    """Patch DeepInfer's userbuffer so Engram uses NvlEngramBuffer. Returns a record for the run log."""
    import os

    from deepinfer.model_executor.parallel_utils import userbuffer as ub

    assert os.environ.get("DEEPINFER_ENGRAM_FORCE_GPU_STORAGE") == "1", "NVLink Engram needs DEEPINFER_ENGRAM_FORCE_GPU_STORAGE=1"

    def allocate_engram(self, engram_group, num_entries_per_layer, hidden_size, max_num_tokens,
                        num_entries_per_token, dtype, num_sf_packs=0):
        assert self.engram is None, "allocate_engram can only be called once"
        self.engram = NvlEngramBuffer(engram_group, num_entries_per_layer, hidden_size, max_num_tokens,
                                      num_entries_per_token, dtype, num_sf_packs)
        ub.logger.info(f"NVLink Engram: {self.engram.nbytes() / 2**30:.2f} GiB symmetric shards + recv, "
                       f"rows_per_rank={num_entries_per_layer}, entries/token={num_entries_per_token}, "
                       f"max_tokens={max_num_tokens}, sf_packs={num_sf_packs}")
        return self.engram

    ub._UserBufferManager.allocate_engram = allocate_engram
    import hashlib

    return dict(engram_nvlink=True, source_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest())
