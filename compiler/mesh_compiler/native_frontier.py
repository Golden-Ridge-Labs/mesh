from __future__ import annotations

from array import array
import ctypes as ct
from contextlib import contextmanager
import struct
from functools import cache, lru_cache
import hashlib
import math
import os
from pathlib import Path
import platform
import subprocess
import tempfile
from threading import local

from .physical_types import BufferRole
from .page_table_ir import BufferLifetime, ProgramPageTableEntry, pack_cooperative_page_table


def binary_source():
    root = Path(__file__).with_name("csrc")
    return (root/"binary_tiles.h").read_bytes().replace(b'#include "tile_codec.h"', (root/"tile_codec.h").read_bytes())


@cache
def _kernel():
    src = Path(__file__).with_name("csrc") / "pareto.cpp"
    digest = hashlib.sha256(src.read_bytes() + src.with_suffix(".hpp").read_bytes() + binary_source()).hexdigest()
    root = Path.home() / ".cache" / "mesh" / platform.system() / platform.machine()
    root.mkdir(parents=True, exist_ok=True)
    lib = root / f"pareto-{digest}.so"
    if not lib.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            out = Path(tmp) / lib.name
            flags = ["-x", "objective-c++", "-fobjc-arc", "-framework", "Metal",
                     "-framework", "Foundation"] if platform.system() == "Darwin" else []
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-shared",
                            "-fPIC", *flags, str(src), "-o", str(out)], check=True)
            out.replace(lib)
    lib = ct.CDLL(str(lib))
    ptr, size = ct.c_void_p, ct.c_size_t
    lib.mesh_binary_bind.argtypes = [ptr, ct.c_uint, ct.c_uint, ct.c_uint] + [ptr]*2
    lib.mesh_binary_bind.restype = ct.c_uint
    for fn in (lib.mesh_binary_pack, lib.mesh_binary_product):
        fn.argtypes = [ptr, ptr, ptr, ptr, ct.c_uint]
        fn.restype = None
    lib.mesh_skyline.argtypes = [ptr, size, ptr]
    lib.mesh_skyline.restype = size
    lib.mesh_allocate.argtypes = [ptr, ptr, size, ct.c_double, ct.c_double, ptr]
    lib.mesh_allocate.restype = size
    lib.mesh_l1.argtypes = []
    lib.mesh_l1.restype = size
    lib.mesh_index.argtypes = [ptr, size, size, ptr, ptr, ptr, size]
    lib.mesh_index.restype = size
    lib.mesh_query.argtypes = [ptr, size, size, ct.c_double, ptr, ptr, ptr, size, size, size, size, ptr, size, size]
    lib.mesh_query.restype = None
    lib.mesh_unstripe.argtypes = [ptr, size, size, size, ptr]
    lib.mesh_unstripe.restype = None
    lib.mesh_select.argtypes = [ptr, size, ptr]
    lib.mesh_select.restype = size
    if platform.system() == "Darwin":
        lib.mesh_binary_pipeline.argtypes = [ptr, ct.c_char_p, ct.c_char_p]
        lib.mesh_binary_pipeline.restype = ptr
        lib.mesh_query_pipeline.argtypes = [ptr]
        lib.mesh_query_pipeline.restype = ptr
        lib.mesh_limits.argtypes = [ptr, size, size, size, ct.c_double, ptr, ptr]
        lib.mesh_limits.restype = None
    return lib


@lru_cache(maxsize=128)
def _layout(capacity, dims, ranks, gpu, slots, tile):
    cost_bytes = capacity * dims * ct.sizeof(ct.c_double)
    indices = capacity * ct.sizeof(ct.c_size_t)
    span = tile * ((capacity + 8 * tile * ranks - 1) // (8 * tile * ranks))
    extra = (BufferLifetime("edges", 2 * indices, 1, 4),
             BufferLifetime("limits", 2 * cost_bytes, 1, 4)) if gpu else ()
    entry = ProgramPageTableEntry("pareto", 0, (
        BufferLifetime("cost", cost_bytes, 0, 4),
        BufferLifetime("order", indices, 1, 4),
        BufferLifetime("hot", max(1, slots * 2 * dims * ct.sizeof(ct.c_double)), 1, 4),
        BufferLifetime("lower", cost_bytes, 1, 4),
        BufferLifetime("part", span, 2, 3),
        BufferLifetime("mask", span * ranks, 3, 4),
        BufferLifetime("ordered", span * ranks, 4, 4),
        BufferLifetime("result", indices, 4, 4), *extra,
    ))
    return pack_cooperative_page_table((entry,))


@lru_cache(maxsize=4)
def _pipeline(device, handle):
    from .metal_solved_exec import MetalPipeline
    with device._rt.autorelease_pool():
        p = _kernel().mesh_query_pipeline(handle)
        if not p:
            raise RuntimeError("Metal frontier pipeline compilation failed")
        return MetalPipeline(p, "query", device._rt.u(p, b"maxTotalThreadsPerThreadgroup"),
                             device._rt.u(p, b"threadExecutionWidth"))


class FrontierProgram:
    """Build a witness index once, query contiguous rows, concatenate packed masks."""

    def __init__(self, capacity, dims, ranks=1, device=None):
        if min(capacity, dims, ranks) < 1:
            raise ValueError("Expected positive capacity, dimension and rank count")
        self.capacity, self.dims, self.ranks = capacity, dims, ranks
        self.lib = _kernel()
        budget = self.lib.mesh_l1() // 2
        limit = min(capacity, budget // (2 * dims * ct.sizeof(ct.c_double)))
        self.slots = (1 << ((limit + 1).bit_length() - 1)) - 1
        tile_limit = min(64, budget // (8 * dims * ct.sizeof(ct.c_double))) if budget else 64
        self.tile = 1 << (max(1, tile_limit).bit_length() - 1)
        self.plan = _layout(capacity, dims, ranks, device is not None, self.slots, self.tile)
        size = self.plan.total_page_table_bytes
        self.storage = device.alloc_buffer(size) if device else ct.create_string_buffer(size)
        base = self.storage.ptr if device else ct.addressof(self.storage)
        self.ptr = {k: base + v for k, v in self.plan.offsets_for_role("pareto", BufferRole.TEMPORARY).items()}
        self.n = 0
        self.device = device
        self.generation = 0
        self.accelerated = False

    def bind(self, values):
        n, rem = divmod(len(values), self.dims)
        if rem or not 0 < n <= self.capacity or values.typecode != "d":
            raise ValueError("Expected a complete matrix of host costs within the planned capacity")
        self.generation += 1
        self.n = n
        self.accelerated = False
        stripe = self.tile * 8 * self.ranks
        self.span = self.tile * ((n + stripe - 1) // stripe)
        p = self.ptr
        ct.memmove(p["cost"], values.buffer_info()[0], len(values) * values.itemsize)
        self.count = self.lib.mesh_index(p["cost"], n, self.dims, p["order"], p["lower"], p["hot"], self.slots)

    def prepare_metal(self, eps):
        self.pipeline = _pipeline(self.device, self.device.device_handle)
        p = self.ptr
        self.lib.mesh_limits(p["cost"], self.n, self.dims, self.count, eps, p["edges"], p["limits"])
        self.metal_eps = eps
        self.accelerated = True

    def _dispatch(self, rank):
        enc = self.device.new_command_encoder()
        enc.set_pipeline(self.pipeline)
        offsets = self.plan.offsets_for_role("pareto", BufferRole.TEMPORARY)
        for slot, name in enumerate(("cost", "order", "lower", "edges", "limits", "part")):
            enc.set_buffer(self.storage, offsets[name], slot)
        enc.set_bytes(struct.pack("<7Q", self.count, self.dims, rank, self.n, self.span, self.ranks, self.tile * 8), 6)
        enc.dispatch(((self.span + 31) // 32, 1, 1), (256, 1, 1))
        enc.commit_and_wait()

    @contextmanager
    def distributed(self, rank, comm_id, eps, timeout_ms=15000):
        """Bind identical cost pages across the group once, then exchange only mask spans."""
        from .metal_direct_ring import _bind_mesh0_aot_symbols

        alloc = self.device._mesh0
        ctx, lib = alloc._ctx, alloc._lib
        _bind_mesh0_aot_symbols(lib, ct.POINTER(type(ctx)))
        coord = lib.mesh_coord_open(ct.byref(ctx), rank, self.ranks, comm_id.encode(), timeout_ms)
        if not coord:
            raise RuntimeError(f"Could not join Pareto group {comm_id} on rank {rank}")

        def exchange(src, dst, size):
            rc = lib.mesh_coord_allgather(coord, src, dst, size, timeout_ms)
            if rc:
                raise RuntimeError(f"Frontier mask exchange failed on rank {rank} (rc={rc})")

        generation = self.generation

        def run():
            if not coord or self.generation != generation:
                raise RuntimeError("Costs changed during a distributed frontier generation")
            return self.replay(eps, rank, exchange)

        original = self.tile, self.span
        try:
            digest = hashlib.sha256(struct.pack("<QQd", self.n, self.dims, eps))
            digest.update((ct.c_double * (self.n * self.dims)).from_address(self.ptr["cost"]))
            signature = digest.digest()
            record = struct.Struct("<32sI")
            signatures = ct.create_string_buffer(record.size * self.ranks)
            exchange(record.pack(signature, self.tile), signatures, record.size)
            records = tuple(record.iter_unpack(signatures.raw))
            if any(sig != signature for sig, _ in records):
                raise ValueError("Ranks bound different cost matrices or tolerances")
            self.tile = min(tile for _, tile in records)
            stripe = self.tile * 8 * self.ranks
            self.span = self.tile * ((self.n + stripe - 1) // stripe)
            yield run
        finally:
            self.tile, self.span = original
            lib.mesh_coord_close(coord)
            coord = None

    def replay(self, eps, rank=0, allgather=None):
        if not self.n or not 0 <= rank < self.ranks:
            raise ValueError("Bind costs and select a rank in the planned range")
        p = self.ptr
        if self.accelerated and eps == self.metal_eps:
            self._dispatch(rank)
        else:
            self.lib.mesh_query(p["cost"], self.count, self.dims, eps, p["order"], p["lower"], p["hot"], self.slots,
                                rank, self.ranks, self.n, p["part"], self.span, self.tile)
        if self.ranks == 1:
            return ct.string_at(p["part"], (self.n + 7) // 8)
        allgather(p["part"], p["mask"], self.span)
        self.lib.mesh_unstripe(p["mask"], self.ranks, self.span, self.tile, p["ordered"])
        return ct.string_at(p["ordered"], (self.n + 7) // 8)

    def select(self, mask):
        if len(mask) != (self.n + 7) // 8:
            raise ValueError("Mask does not match the bound rows")
        buf = self.ptr["result"]
        count = self.lib.mesh_select(mask, self.n, buf)
        return (ct.c_size_t * count).from_address(buf)[:]


_workspace = local()


def survivor_indices(rows, eps):
    n = dims = 0
    values = array("d")
    for n, row in enumerate(rows, 1):
        start = len(values)
        values.extend(map(float, row))
        if n == 1:
            dims = len(values)
        if len(values) - start != dims:
            raise ValueError("Inconsistent Pareto cost dimensions")
    if not dims:
        return range(n)
    if dims == 3 and eps == 0 and all(map(math.isfinite, values)):
        out = (ct.c_size_t * n)()
        return out[:_kernel().mesh_skyline(values.buffer_info()[0], n, out)]
    program = getattr(_workspace, "program", None)
    if program is None or program.capacity < n or program.dims != dims:
        program = _workspace.program = FrontierProgram(1 << (n - 1).bit_length(), dims)
    program.bind(values)
    return program.select(program.replay(eps))


def allocate_frontiers(fronts, resource, byte_cap, kl_cap):
    return allocate_costs(fronts, lambda item: (item.total_bytes, item.weighted_kl, resource(item)), byte_cap, kl_cap)


def allocate_costs(fronts, axes, byte_cap, error_cap):
    rows, ends = array("d"), array("Q")
    for front in fronts:
        for item in front:
            row = axes(item)
            if not all(map(math.isfinite, row)) or min(row[:2]) < 0:
                raise ValueError(f"Invalid allocation costs {row}")
            rows.extend(row)
        ends.append(len(rows) // 3)
    path = (ct.c_size_t * len(ends))()
    if _kernel().mesh_allocate(rows.buffer_info()[0], ends.buffer_info()[0], len(ends), byte_cap, error_cap, path):
        return list(path)
    return None
