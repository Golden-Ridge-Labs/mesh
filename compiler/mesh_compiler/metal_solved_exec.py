# SPDX-License-Identifier: Apache-2.0
"""Pure Branchless Flat Metal 4 Executor over ``SolvedTileGraph``.

Executes pre-solved graphs through ONE ``MTLCommandBuffer`` per step with
``MTLSharedEvent``, ``dispatch_indirect`` (``IndirectGridSpec``), ``TransferEdge``,
``ArtifactCache``, and ``metal_ffi``. Zero planning, zero heuristics, zero re-solving.
"""

from __future__ import annotations

from .node_annotations import SplitStage
from .physical_types import BufferRef, BufferRole, MegaBindingRole, KernelEffects, DispatchKind, DomainBindingRecipe, OperandSide, StreamBinding
from .codec_types import StreamRole

from .algebra import FrameCastOp
from .operation_types import AwaitMode, StageRole, CollectiveAlgebra, MonoidKind

from .codec_types import KernelExecutionMode, ExecCodomain, ExecutionMode

from .codec_algebra import CodecExpr, ATOM_WIRE_BF16

from functools import cached_property

from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass, replace
import hashlib
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import threading
from typing import Any
import weakref

import torch

from .artifact_cache import ArtifactCache, ArtifactKey, sha256_hex
from .basis_gauge_types import SyncDomainKind, SyncEdge, SyncTypestateError
from .fabric_flow_ir import CrossingEpilogueFusion, DagExecutionSchedule, ExecutionLoweringPlan, ExecutionTransport, TileTransferEdge
from .graph_lowering_dp import SolvedTileGraph, SolvedTileOp, compile_to_solved_tile_graph
from .hardware_model import NodeArch, air_capability_for_node, get_node_arch
from .solved_graph_executor import (
    ARENA_ALIGN_BYTES, BaseSolvedGraphExecutor, allow_frontend, apply_discharged_transfer_plans,
    auto_pack_weights, build_transfer_plan_lookup, ceil_div, discharge_transfer_receipt,
    edge_torch_dtype, extract_transfer_spec, inject_outer_fission_metadata, is_transfer_solved_op, merge_param_tensors, open_execution_receipt,
    prepare_graph_memory_layout, resolve_compiled_schedule, resolve_edge_bytes,
    resolve_indirect_grid_binding, resolve_op_prog, resolve_weight_stream_map,
    torch_dtype_nbytes, validate_solved_graph, verify_solved_sync_edges,
)
from .solver_dispatch import LoweredDispatchArtifact, LoweredSolvedGraph, lower_solved_tile_graph
from .tile_monoid_ir import LoweringISA, ParetoTilePlan, TileMonoidProgram
from .page_table_ir import CooperativePageTablePlan, PersistentStatePort

_FFI_LOCK = threading.Lock()
_DYLIB_CACHE: dict[Path, ctypes.CDLL] = {}
_FRAMEWORK_CACHE: dict[str, ctypes.CDLL] = {}
_METAL_GRAPH_EXEC_LIB: ctypes.CDLL | None = None
_METAL_GRAPH_EXEC_MM = Path(__file__).resolve().parent / "csrc" / "metal_graph_exec.mm"
_APPLE_FW = {"libobjc.A.dylib": "/usr/lib/libobjc.A.dylib", "objc": "/usr/lib/libobjc.A.dylib", "libSystem.B.dylib": "/usr/lib/libSystem.B.dylib", "System": "/usr/lib/libSystem.B.dylib"}
_MTL_STORAGE_SHARED, _MTL_CMD_COMPLETED, _MTL_CMD_ERROR = 0, 4, 5
_MTL_DISPATCH_SERIAL, _MTL_DISPATCH_CONCURRENT, _MTL_BARRIER_SCOPE_BUFFERS = 0, 1, 1
_MESH_PAGE_BYTES, _MTL_PAGE_ALIGN_BYTES, _MESH0_EXTENT_SHIFT, _DEFAULT_GEN_SLOTS = 4096, 16384, 18, 4
_MESH0_EXTENT_PAGES = 1 << _MESH0_EXTENT_SHIFT
_MESH0_EXTENT_MASK = _MESH0_EXTENT_PAGES - 1


def load_apple_framework(name: str) -> ctypes.CDLL:
    n = name.strip()
    fw = n.removesuffix(".framework")
    path = _APPLE_FW.get(n) or (n if n.startswith("/") else (f"/usr/lib/{n}" if n.endswith(".dylib") else f"/System/Library/Frameworks/{fw}.framework/{fw}"))
    with _FFI_LOCK:
        if path not in _FRAMEWORK_CACHE:
            _FRAMEWORK_CACHE[path] = ctypes.CDLL(path)
        return _FRAMEWORK_CACHE[path]


def load_metal_dylib(env_var: str, filenames: Sequence[str], *, extra_dirs: Sequence[Path] = ()) -> ctypes.CDLL:
    root = Path(__file__).resolve().parents[2]
    dirs = [*map(Path, extra_dirs), root / "rdma" / ".build", root / "rdma", root / "compiler" / "mesh_compiler" / "csrc", Path.home() / "mesh" / "rdma" / ".build", Path("/usr/local/mesh/lib")]
    cands: list[Path] = []
    if env_var and (raw := os.environ.get(env_var, "").strip()):
        ep = Path(raw).expanduser()
        cands.extend((ep,) if ep.is_file() else ((ep / fn for fn in filenames) if ep.is_dir() else ()))
    cands.extend(Path(fn).expanduser() for fn in filenames if Path(fn).expanduser().is_absolute())
    cands.extend(d.expanduser() / fn for d in dirs for fn in filenames if not Path(fn).is_absolute())
    if (chosen := next((c.resolve() for c in cands if c.is_file()), None)) is None:
        raise FileNotFoundError(f"Could not locate Metal dylib [{', '.join(filenames)}] (env={env_var!r})")
    with _FFI_LOCK:
        if chosen not in _DYLIB_CACHE:
            _DYLIB_CACHE[chosen] = ctypes.CDLL(str(chosen))
        return _DYLIB_CACHE[chosen]


class MTLSize(ctypes.Structure):
    _fields_ = (("width", ctypes.c_uint64), ("height", ctypes.c_uint64), ("depth", ctypes.c_uint64))


class MTLDispatchThreadgroupsIndirectArguments(ctypes.Structure):
    _fields_ = (("threadgroups_per_grid_x", ctypes.c_uint32), ("threadgroups_per_grid_y", ctypes.c_uint32), ("threadgroups_per_grid_z", ctypes.c_uint32))


_MTL_INDIRECT_ARGS_BYTES = ctypes.sizeof(MTLDispatchThreadgroupsIndirectArguments)


def _bind_c(lib: ctypes.CDLL, sym: str, at: list[Any], rt: Any) -> Any:
    fn = getattr(lib, sym)
    fn.argtypes, fn.restype = at, rt
    return fn


def _req(h: int, msg: str, exc: type[Exception] = RuntimeError) -> int:
    if not h:
        raise exc(msg)
    return h


def _align_mtl_page(nbytes: int) -> int:
    return ((max(_MTL_PAGE_ALIGN_BYTES, int(nbytes)) + _MTL_PAGE_ALIGN_BYTES - 1) // _MTL_PAGE_ALIGN_BYTES) * _MTL_PAGE_ALIGN_BYTES


class _ObjCRuntime:
    """Typed ARM64-safe ``objc_msgSend`` bindings."""

    _instance: _ObjCRuntime | None = None

    def __init__(self) -> None:
        objc, sys_lib, metal = load_apple_framework("libobjc.A.dylib"), load_apple_framework("libSystem.B.dylib"), load_apple_framework("Metal")
        load_apple_framework("Foundation")
        vp, u64, cstr = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_char_p
        self._objc_getClass: Any = _bind_c(objc, "objc_getClass", [cstr], vp)
        self._sel_registerName: Any = _bind_c(objc, "sel_registerName", [cstr], vp)
        self._pool_push: Any = _bind_c(objc, "objc_autoreleasePoolPush", [], vp)
        self._pool_pop: Any = _bind_c(objc, "objc_autoreleasePoolPop", [vp], None)
        self._dd_create: Any = _bind_c(sys_lib, "dispatch_data_create", [vp, ctypes.c_size_t, vp, vp], vp)
        self._dd_release: Any = _bind_c(sys_lib, "dispatch_release", [vp], None)
        self._mtl_default_dev: Any = _bind_c(metal, "MTLCreateSystemDefaultDevice", [], vp)
        addr = _req(int(ctypes.cast(objc.objc_msgSend, vp).value or 0), "Failed to resolve objc_msgSend")
        self.msg_void, self.msg_ptr, self.msg_u64, self.msg_cstr = ctypes.CFUNCTYPE(None, vp, vp)(addr), ctypes.CFUNCTYPE(vp, vp, vp)(addr), ctypes.CFUNCTYPE(u64, vp, vp)(addr), ctypes.CFUNCTYPE(cstr, vp, vp)(addr)
        self.msg_double = ctypes.CFUNCTYPE(ctypes.c_double, vp, vp)(addr)
        self.msg_ptr_cstr, self.msg_ptr_u64_u64 = ctypes.CFUNCTYPE(vp, vp, vp, cstr)(addr), ctypes.CFUNCTYPE(vp, vp, vp, u64, u64)(addr)
        self.msg_ptr_u64, self.msg_void_u64 = ctypes.CFUNCTYPE(vp, vp, vp, u64)(addr), ctypes.CFUNCTYPE(None, vp, vp, u64)(addr)
        self.msg_ptr_ptr_u64_u64_ptr, self.msg_ptr_ptr = ctypes.CFUNCTYPE(vp, vp, vp, vp, u64, u64, vp)(addr), ctypes.CFUNCTYPE(vp, vp, vp, vp)(addr)
        self.msg_ptr_ptr_outptr, self.msg_void_ptr = ctypes.CFUNCTYPE(vp, vp, vp, vp, ctypes.POINTER(vp))(addr), ctypes.CFUNCTYPE(None, vp, vp, vp)(addr)
        self.msg_void_ptr_u64, self.msg_void_ptr_u64_u64 = ctypes.CFUNCTYPE(None, vp, vp, vp, u64)(addr), ctypes.CFUNCTYPE(None, vp, vp, vp, u64, u64)(addr)
        self.msg_void_size_size, self.msg_void_ptr_u64_size = ctypes.CFUNCTYPE(None, vp, vp, MTLSize, MTLSize)(addr), ctypes.CFUNCTYPE(None, vp, vp, vp, u64, MTLSize)(addr)
        self.msg_void_blit = ctypes.CFUNCTYPE(None, vp, vp, vp, u64, vp, u64, u64)(addr)
        self._sels: dict[bytes, int] = {}
        self.cls_nsstring = int(self._objc_getClass(b"NSString") or 0)

    @classmethod
    def get(cls) -> _ObjCRuntime:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def sel(self, name: bytes) -> int:
        if (s := self._sels.get(name)) is None:
            s = self._sels[name] = int(self._sel_registerName(name) or 0)
        return s
    def p(self, h: int, name: bytes) -> int: return int(self.msg_ptr(h, self.sel(name)) or 0)
    def u(self, h: int, name: bytes) -> int: return int(self.msg_u64(h, self.sel(name)))
    def v(self, h: int, name: bytes) -> None: self.msg_void(h, self.sel(name))
    def retain(self, h: int) -> int:
        return self.p(h, b"retain") if h else 0
    def release(self, h: int) -> None:
        if h: self.v(h, b"release")
    def make_nsstring(self, text: str) -> int: return int(self.msg_ptr_cstr(self.p(self.cls_nsstring, b"alloc"), self.sel(b"initWithUTF8String:"), text.encode("utf-8")) or 0)
    def nsstring_to_str(self, ptr: int) -> str:
        raw = self.msg_cstr(ptr, self.sel(b"UTF8String")) if ptr else None
        return raw.decode("utf-8", errors="replace") if raw else ""
    def nserror_to_str(self, err: int) -> str: return (self.nsstring_to_str(self.p(err, b"localizedDescription")) or "unknown Metal error") if err else "unknown Metal error"
    @contextmanager
    def autorelease_pool(self) -> Iterator[None]:
        pool = int(self._pool_push() or 0)
        try: yield
        finally:
            if pool: self._pool_pop(pool)
    def create_dispatch_data(self, data: bytes) -> int:
        return int(self._dd_create(ctypes.cast(ctypes.create_string_buffer(data, len(data)), ctypes.c_void_p), len(data), None, None) or 0)


class _MeshCtx(ctypes.Structure):
    _fields_ = (("M", ctypes.c_void_p), ("len", ctypes.c_size_t), ("fd", ctypes.c_int))


class _Mesh0Allocator:
    """Zero-escape ``/mesh0`` physical page-table allocator backed by ``libmesh.dylib``."""

    def __init__(self, lib: ctypes.CDLL, ctx: _MeshCtx) -> None:
        self._lib, self._ctx, self._attached = lib, ctx, True

    @classmethod
    def try_attach(cls) -> _Mesh0Allocator | None:
        try:
            lib = load_metal_dylib("MESH_LIB", ("libmesh.dylib",))
        except (FileNotFoundError, OSError):
            return None
        vp, u32, pctx = ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(_MeshCtx)
        for sym, at, rt in (
            ("mesh_attach", [pctx], ctypes.c_int), ("mesh_detach", [pctx], ctypes.c_int),
            ("mesh_alloc_contiguous_defrag", [pctx, u32, u32, ctypes.POINTER(u32), ctypes.POINTER(vp)], ctypes.c_int),
            ("mesh_defrag_gather", [pctx, ctypes.POINTER(u32), u32, ctypes.POINTER(u32), ctypes.POINTER(vp)], ctypes.c_int),
            ("mesh_release_run", [pctx, u32, u32], None),
        ):
            _bind_c(lib, sym, at, rt)
        ctx = _MeshCtx()
        return cls(lib, ctx) if (int(lib.mesh_attach(ctypes.byref(ctx))) == 0 and ctx.M) else None

    def alloc_aligned(self, nbytes: int) -> tuple[int, int, int, int]:
        if not self._attached:
            raise RuntimeError("/mesh0 allocator has been detached")
        alloc_bytes = _align_mtl_page(nbytes)
        npages, bp, ptr = alloc_bytes // _MESH_PAGE_BYTES, ctypes.c_uint32(0), ctypes.c_void_p(0)
        rc = int(self._lib.mesh_alloc_contiguous_defrag(ctypes.byref(self._ctx), npages, 4, ctypes.byref(bp), ctypes.byref(ptr)))
        if rc != 0 or not ptr.value:
            raise MemoryError(f"/mesh0 contiguous defrag allocation failed ({npages} pages, rc={rc}); refusing outside-/mesh0 escape")
        return int(ptr.value), alloc_bytes, int(bp.value), npages

    def defrag_gather(self, src_pages: Sequence[int]) -> tuple[int, int, int, int]:
        if not self._attached:
            raise RuntimeError("/mesh0 allocator has been detached")
        if not (cnt := len(src_pages)):
            raise ValueError("defrag_gather requires at least one source page")
        bp, ptr = ctypes.c_uint32(0), ctypes.c_void_p(0)
        rc = int(self._lib.mesh_defrag_gather(ctypes.byref(self._ctx), (ctypes.c_uint32 * cnt)(*(int(p) for p in src_pages)), cnt, ctypes.byref(bp), ctypes.byref(ptr)))
        if rc != 0 or not ptr.value:
            raise MemoryError(f"/mesh0 defrag_gather failed ({cnt} pages, rc={rc})")
        return int(ptr.value), cnt * _MESH_PAGE_BYTES, int(bp.value), cnt

    def release_run(self, base_page: int, npages: int) -> None:
        if self._attached and npages > 0:
            self._lib.mesh_release_run(ctypes.byref(self._ctx), int(base_page), int(npages))

    def close(self) -> None:
        if self._attached:
            self._lib.mesh_detach(ctypes.byref(self._ctx))
            self._attached = False


class _MetalHandle:
    _closed_label = "Metal object"

    def __init__(self, handle: int, *, owns_handle: bool = True) -> None:
        self._rt, self._handle, self._owns_handle = _ObjCRuntime.get(), int(handle), bool(owns_handle)

    @property
    def handle(self) -> int:
        return _req(self._handle, f"{self._closed_label} has been closed")

    def close(self) -> None:
        if self._handle:
            if self._owns_handle:
                self._rt.release(self._handle)
            self._handle = 0

    def __del__(self) -> None:
        try:
            self.close()
        except (OSError, RuntimeError, AttributeError):
            pass


class MetalBuffer(_MetalHandle):
    """Unified-memory ``MTLResourceStorageModeShared`` wrapper over ``id<MTLBuffer>``."""

    _closed_label = "MetalBuffer"

    def __init__(
        self, handle: int, nbytes: int, ptr: int, *, base_offset: int = 0, owns_handle: bool = True,
        mesh0_owner: tuple[_Mesh0Allocator, int, int] | None = None, mesh0_base_page: int | None = None,
    ) -> None:
        super().__init__(handle, owns_handle=owns_handle)
        self.nbytes, self.ptr, self.base_offset, self._mesh0_owner = int(nbytes), int(ptr), int(base_offset), mesh0_owner
        self._mesh0_base_page: int | None = mesh0_owner[1] if mesh0_owner is not None else mesh0_base_page

    @property
    def contents_ptr(self) -> int:
        return self.ptr

    @property
    def gpu_address(self) -> int:
        return self._rt.u(self.handle, b"gpuAddress") + self.base_offset

    @property
    def is_mesh0_backed(self) -> bool:
        return self._mesh0_base_page is not None

    @property
    def mesh0_base_page(self) -> int | None:
        return self._mesh0_base_page

    def _check_range(self, op: str, offset: int, length: int) -> None:
        if offset < 0 or length < 0 or offset + length > self.nbytes:
            raise ValueError(f"{op} [{offset}, {offset + length}) exceeds {self.nbytes}")

    def slice(self, byte_offset: int, nbytes: int) -> MetalBuffer:
        """Return a non-owning sub-buffer view at ``byte_offset`` (4KB-aligned views inherit ``mesh0_base_page``)."""
        off, sz = int(byte_offset), int(nbytes)
        self._check_range("slice", off, sz)
        sub_page = (self._mesh0_base_page + (off // _MESH_PAGE_BYTES)) if (self._mesh0_base_page is not None and (off % _MESH_PAGE_BYTES) == 0) else None
        return MetalBuffer(self.handle, sz, self.ptr + off, base_offset=self.base_offset + off, owns_handle=False, mesh0_owner=None, mesh0_base_page=sub_page)

    def copy_from_bytes(self, data: bytes | bytearray | memoryview, offset: int = 0) -> None:
        raw = data if isinstance(data, bytes) else bytes(data)
        self._check_range("copy_from_bytes", int(offset), len(raw))
        if raw:
            ctypes.memmove(self.ptr + int(offset), raw, len(raw))

    def copy_from_tensor(self, tensor: torch.Tensor, offset: int = 0) -> None:
        if tensor.device.type != "cpu":
            raise RuntimeError(f"MetalBuffer expects CPU unified-memory tensors; got {tensor.device}")
        src = tensor if tensor.is_contiguous() else tensor.contiguous()
        nbytes = int(src.numel() * src.element_size())
        self._check_range("copy_from_tensor", int(offset), nbytes)
        if nbytes > 0:
            ctypes.memmove(self.ptr + int(offset), int(src.data_ptr()), nbytes)

    def to_bytes(self, offset: int = 0, nbytes: int | None = None) -> bytes:
        count = (self.nbytes - int(offset)) if nbytes is None else int(nbytes)
        self._check_range("to_bytes", int(offset), count)
        return ctypes.string_at(self.ptr + int(offset), count) if count > 0 else b""

    def as_tensor(self, shape: Sequence[int], dtype: torch.dtype, offset: int = 0) -> torch.Tensor:
        sh = tuple(int(d) for d in shape)
        byte_len = (math.prod(sh) if sh else 1) * torch_dtype_nbytes(dtype)
        self._check_range("as_tensor", int(offset), byte_len)
        mem = memoryview((ctypes.c_ubyte * max(1, byte_len)).from_address(self.ptr + int(offset)))
        with allow_frontend("metal_buffer_as_tensor"):
            v = torch.frombuffer(mem, dtype=torch.uint8)[:byte_len].view(dtype)
            return v.view(sh) if sh else v.reshape(())

    def close(self) -> None:
        super().close()
        self.ptr = 0
        if self._mesh0_owner is not None:
            alloc, bp, np = self._mesh0_owner
            self._mesh0_owner = None
            alloc.release_run(bp, np)


class MetalSharedEvent(_MetalHandle):
    _closed_label = "MetalSharedEvent"

    @property
    def signaled_value(self) -> int:
        return self._rt.u(self.handle, b"signaledValue")


class MetalPipeline(_MetalHandle):
    def __init__(self, handle: int, kernel_name: str, max_threads_per_tg: int, simd_width: int) -> None:
        super().__init__(handle)
        self.kernel_name, self._closed_label = kernel_name, f"MetalPipeline {kernel_name!r}"
        self.max_threads_per_tg, self.simd_width = int(max_threads_per_tg), int(simd_width)


class _MetalStepTiming(ctypes.Structure):
    _fields_ = [
        ("wall_us", ctypes.c_double), ("gpu_us", ctypes.c_double),
        ("kick_to_gpu_us", ctypes.c_double), ("prepare_us", ctypes.c_double),
        ("source", ctypes.c_int),
    ]

    def as_dict(self, active_transport: str) -> dict[str, float | str]:
        return {
            "wall_us": self.wall_us,
            "gpu_us": self.gpu_us,
            "host_overhead_us": max(0.0, self.wall_us - self.gpu_us) if math.isfinite(self.gpu_us) else self.gpu_us,
            "prepare_us": self.prepare_us,
            "kick_to_gpu_us": self.kick_to_gpu_us,
            "active_transport": active_transport,
            "timing_source": ("unavailable", "gpu_counters", "coherent_markers", "command_buffer")[self.source],
        }


def _set_native_icb_controls(lib: ctypes.CDLL, graph: int, dev: MetalDevice, cap: Any = None) -> None:
    psos = dev.icb_control_pipelines(cap)
    names = ("wait_step", "sig_step", "cb_finished", "copy_u32", "ingest_u32", "publish_u32")
    if lib.mesh_metal_graph_set_icb_control_psos(graph, *(psos[f"air_icb_{name}"].handle for name in names)) != 0:
        raise RuntimeError("mesh_metal_graph_set_icb_control_psos failed")


def _load_metal_graph_exec_lib() -> ctypes.CDLL:
    global _METAL_GRAPH_EXEC_LIB
    with _FFI_LOCK:
        if _METAL_GRAPH_EXEC_LIB is not None:
            return _METAL_GRAPH_EXEC_LIB
        if not _METAL_GRAPH_EXEC_MM.is_file():
            raise FileNotFoundError(f"Missing Metal native executor source: {_METAL_GRAPH_EXEC_MM}")
        src_bytes = _METAL_GRAPH_EXEC_MM.read_bytes()
        digest = hashlib.sha256(src_bytes).hexdigest()[:16]
        cache_root = Path(os.environ.get("MESH_COMPILER_CACHE_DIR") or (Path.home() / ".cache" / "mesh_compiler")) / "metal_graph_exec"
        try:
            cache_root.mkdir(parents=True, exist_ok=True)
        except OSError:
            cache_root = Path(tempfile.gettempdir()) / "mesh_compiler_metal_graph_exec"
            cache_root.mkdir(parents=True, exist_ok=True)
        out_dylib = cache_root / f"libmetal_graph_exec_{digest}.dylib"
        if not out_dylib.is_file():
            clang = shutil.which("clang++") or "/usr/bin/clang++"
            tmp = out_dylib.with_suffix(f".{os.getpid()}.tmp.dylib")
            res = subprocess.run(
                [clang, "-O3", "-std=c++20", "-shared", "-fPIC", "-fobjc-arc", "-framework", "Metal", "-framework", "Foundation", str(_METAL_GRAPH_EXEC_MM), "-o", str(tmp)],
                capture_output=True, text=True, check=False,
            )
            if res.returncode != 0:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"clang++ build of metal_graph_exec.mm failed ({res.returncode}):\n{res.stderr}")
            os.replace(tmp, out_dylib)
        lib = ctypes.CDLL(str(out_dylib))
        vp, ci, u32, u64, f64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_double
        _bind_c(lib, "mesh_metal_compile_pso_icb", [vp, vp, ctypes.POINTER(vp)], vp)
        _bind_c(lib, "mesh_metal_graph_available", [vp], ci)
        _bind_c(lib, "mesh_metal_graph_create", [vp, vp, ci, ci, vp, vp, vp], vp)
        _bind_c(lib, "mesh_metal_graph_destroy", [vp], None)
        _bind_c(lib, "mesh_metal_graph_drain", [vp], ci)
        _bind_c(lib, "mesh_metal_graph_set_megakernel", [vp, vp, u32, u32, ci, vp, vp, vp], ci)
        _bind_c(lib, "mesh_metal_graph_set_megakernel_domains", [vp, ci, vp, vp, vp, vp, vp, ci, vp, vp, vp], ci)
        _bind_c(lib, "mesh_metal_graph_set_icb_control_psos", [vp, vp, vp, vp, vp, vp, vp], ci)
        _bind_c(lib, "mesh_metal_graph_add_resident", [vp, vp], ci)
        _bind_c(lib, "mesh_metal_graph_add_input_binding", [vp, vp, u64, vp, u64, vp, vp, vp], ci)
        _bind_c(lib, "mesh_metal_graph_add_output_binding", [vp, vp, u64, u64, vp, vp], ci)
        _bind_c(lib, "mesh_metal_graph_add_writeback", [vp, vp, u64, vp, u64, u64], ci)
        _bind_c(lib, "mesh_metal_graph_add_dispatch_step", [vp, ci, ci, vp, u32, u32, u32, u32, u32, u32, ci, vp, u64, ci, vp, vp, vp, ci, vp, vp, vp], ci)
        _bind_c(lib, "mesh_metal_graph_add_blit_step", [vp, ci, vp, u64, vp, u64, u64], ci)
        _bind_c(lib, "mesh_metal_graph_set_stream_sync", [vp, ci, ci, vp, vp, ci, u64], ci)
        _bind_c(lib, "mesh_metal_graph_set_stream_strides", [vp, vp, vp], ci)
        _bind_c(lib, "mesh_metal_graph_finalize", [vp], ci)
        _bind_c(lib, "mesh_metal_graph_finalize_with_plan", [vp, ci, ci], ci)
        _bind_c(lib, "mesh_metal_graph_active_transport", [vp], ci)
        _bind_c(lib, "mesh_metal_graph_submit_with_inputs", [vp, ci, u64, ci, vp, vp, ci, ci, ci, ci, ctypes.POINTER(u32), ctypes.POINTER(vp)], ci)
        _bind_c(lib, "mesh_metal_graph_wait", [vp, u32, ci], ci)
        _bind_c(lib, "mesh_metal_graph_slot_gpu_us", [vp, ci], f64)
        _bind_c(lib, "mesh_metal_graph_slot_wall_us", [vp, ci], f64)
        _bind_c(lib, "mesh_metal_graph_uses_gpu_counters", [vp], ci)
        _bind_c(lib, "mesh_metal_graph_slot_timing", [vp, ci, ctypes.POINTER(_MetalStepTiming)], None)
        _bind_c(lib, "mesh_metal_graph_seq_timing", [vp, ci, u32, ctypes.POINTER(_MetalStepTiming)], ci)
        _bind_c(lib, "mesh_metal_graph_run_collective_steps", [vp, u64, u64, ctypes.POINTER(_MetalStepTiming)], ci)
        _bind_c(lib, "mesh_metal_graph_set_ring_patch_counters", [vp, u64, u64, vp], ci)
        _bind_c(lib, "mesh_metal_graph_add_ring_crossing_patch", [vp, ci, u64, vp, vp, vp, ci, vp, vp, vp], ci)
        _bind_c(lib, "mesh_metal_pipeline_supports_icb", [vp], ci)
        _bind_c(lib, "mesh_metal_graph_run_sync", [vp, ci, u64, ci, vp, vp, ci], ci)
        _bind_c(lib, "mesh_metal_graph_register_nocopy", [vp, vp, u64], u64)
        _bind_c(lib, "mesh_metal_graph_unregister_nocopy", [vp, vp], None)
        _bind_c(lib, "mesh_metal_graph_set_input_direct_va_step", [vp, ci, ci, ci], ci)
        _METAL_GRAPH_EXEC_LIB = lib
        return lib


class MetalPendingCommandBuffer:
    __slots__ = ("_rt", "_cmd_buf", "signal_value", "_done", "_native_lib", "_native_graph", "_native_seq", "_native_slot", "_timing")

    def __init__(
        self, cmd_buf: int, signal_value: int = 0, *,
        native_lib: ctypes.CDLL | None = None, native_graph: int = 0, native_seq: int = 0, native_slot: int = 0,
    ) -> None:
        self._rt = _ObjCRuntime.get()
        self._cmd_buf = self._rt.retain(cmd_buf) if native_graph else int(cmd_buf)
        self.signal_value, self._done = int(signal_value), False
        self._native_lib, self._native_graph, self._native_seq, self._native_slot = native_lib, int(native_graph), int(native_seq), int(native_slot)
        self._timing: _MetalStepTiming | None = None

    @property
    def gpu_time_us(self) -> float:
        if self._timing is not None:
            return self._timing.gpu_us
        return 0.0 if self._done else self._read_timing().gpu_us

    def _read_timing(self) -> _MetalStepTiming:
        timing = _MetalStepTiming()
        if self._native_lib is not None and self._native_graph:
            self._native_lib.mesh_metal_graph_seq_timing(
                self._native_graph, self._native_slot, self._native_seq, ctypes.byref(timing),
            )
        if self._cmd_buf:
            rt = self._rt
            start = rt.msg_double(self._cmd_buf, rt.sel(b"GPUStartTime"))
            end = rt.msg_double(self._cmd_buf, rt.sel(b"GPUEndTime"))
            if end > start > 0.0:
                timing.gpu_us = (end - start) * 1e6
                timing.source = 3
            else:
                timing.gpu_us = 0.0
        elif math.isnan(timing.gpu_us):
            timing.gpu_us = 0.0
        return timing

    def _release_cmd_buf(self) -> None:
        cmd_buf, self._cmd_buf = self._cmd_buf, 0
        if cmd_buf:
            self._rt.release(cmd_buf)

    def wait(self) -> None:
        if self._done:
            return
        if self._native_lib is not None and self._native_graph:
            try:
                rc = int(self._native_lib.mesh_metal_graph_wait(self._native_graph, self._native_seq, self._native_slot))
                if rc != 0:
                    raise RuntimeError(f"Native Metal graph wait failed (rc={rc})")
                self._timing = self._read_timing()
            finally:
                self._done = True
                self._release_cmd_buf()
            return
        rt = self._rt
        try:
            rt.v(self._cmd_buf, b"waitUntilCompleted")
            if (st := rt.u(self._cmd_buf, b"status")) == _MTL_CMD_ERROR or st != _MTL_CMD_COMPLETED:
                raise RuntimeError(f"Metal command buffer failed (status={st}): {rt.nserror_to_str(rt.p(self._cmd_buf, b'error'))}")
            self._timing = self._read_timing()
        finally:
            self._done = True
            self._release_cmd_buf()

    def __del__(self) -> None:
        try:
            self._release_cmd_buf()
        except (OSError, RuntimeError, AttributeError):
            pass


class MetalCommandEncoder:
    """Single-``MTLCommandBuffer`` concurrent compute + blit + ``MTLSharedEvent`` encoder."""

    def __init__(self, device: MetalDevice, *, resident_resources: tuple[Any, int] | None = None, queue_handle: int | None = None, use_autorelease_pool: bool = True) -> None:
        self._rt = _ObjCRuntime.get()
        self._pool = int(self._rt._pool_push() or 0) if use_autorelease_pool else 0
        self._sel_pso = self._rt.sel(b"setComputePipelineState:")
        self._sel_buf = self._rt.sel(b"setBuffer:offset:atIndex:")
        self._sel_bytes = self._rt.sel(b"setBytes:length:atIndex:")
        self._sel_disp = self._rt.sel(b"dispatchThreadgroups:threadsPerThreadgroup:")
        self._sel_disp_ind = self._rt.sel(b"dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:")
        self._sel_bar = self._rt.sel(b"memoryBarrierWithScope:")
        self._sel_cenc_dt = self._rt.sel(b"computeCommandEncoderWithDispatchType:")
        qh = int(queue_handle) if queue_handle is not None else device.queue_handle
        self._cmd_buf = self._rt.p(qh, b"commandBufferWithUnretainedReferences") or self._rt.p(qh, b"commandBuffer")
        if not self._cmd_buf:
            self._pop_pool()
            raise RuntimeError("Failed to allocate MTLCommandBuffer")
        self._compute_enc, self._blit_enc, self._committed, self._resident_resources, self._compute_res_bound = 0, 0, False, resident_resources, False

    def _open_compute_encoder(self) -> int:
        return _req(int(self._rt.msg_ptr_u64(self._cmd_buf, self._sel_cenc_dt, _MTL_DISPATCH_CONCURRENT) or 0), "Failed to allocate concurrent MTLComputeCommandEncoder (serial fallback forbidden)")

    def _pop_pool(self) -> None:
        if self._pool:
            self._rt._pool_pop(self._pool)
            self._pool = 0

    def _end_encoders(self) -> None:
        for attr in ("_compute_enc", "_blit_enc"):
            if h := getattr(self, attr):
                self._rt.v(h, b"endEncoding")
                setattr(self, attr, 0)
        self._compute_res_bound = False

    def _ensure_encoder(self, want_compute: bool) -> int:
        if self._committed:
            raise RuntimeError("MetalCommandEncoder already committed")
        cur, other = (("_compute_enc", "_blit_enc") if want_compute else ("_blit_enc", "_compute_enc"))
        if oh := getattr(self, other):
            self._rt.v(oh, b"endEncoding")
            setattr(self, other, 0)
            if not want_compute:
                self._compute_res_bound = False
        if not (enc := int(getattr(self, cur))):
            enc = _req(self._open_compute_encoder() if want_compute else self._rt.p(self._cmd_buf, b"blitCommandEncoder"), f"Failed to open {'compute' if want_compute else 'blit'}CommandEncoder")
            setattr(self, cur, enc)
            if want_compute:
                self._compute_res_bound = False
        if want_compute and not self._compute_res_bound and self._resident_resources is not None:
            res_arr, count = self._resident_resources
            if count > 0:
                self._rt.msg_void_ptr_u64_u64(enc, self._rt.sel(b"useResources:count:usage:"), ctypes.cast(res_arr, ctypes.c_void_p), int(count), 1)
            self._compute_res_bound = True
        return enc

    def memory_barrier_buffers(self) -> None:
        self._rt.msg_void_u64(self._ensure_encoder(True), self._sel_bar, _MTL_BARRIER_SCOPE_BUFFERS)

    def set_pipeline(self, pipeline: MetalPipeline) -> None: self._rt.msg_void_ptr(self._ensure_encoder(True), self._sel_pso, pipeline.handle)
    def set_buffer(self, buf: MetalBuffer, offset: int, index: int) -> None: self._rt.msg_void_ptr_u64_u64(self._ensure_encoder(True), self._sel_buf, buf.handle, buf.base_offset + int(offset), int(index))
    def set_bytes(self, data: bytes, index: int) -> None: self._rt.msg_void_ptr_u64_u64(self._ensure_encoder(True), self._sel_bytes, ctypes.cast(ctypes.create_string_buffer(data, len(data)), ctypes.c_void_p), len(data), int(index))
    def dispatch(self, grid: tuple[int, int, int], threadgroup: tuple[int, int, int]) -> None: self._rt.msg_void_size_size(self._ensure_encoder(True), self._sel_disp, MTLSize(*(max(1, int(x)) for x in grid)), MTLSize(*(max(1, int(x)) for x in threadgroup)))
    def dispatch_indirect(self, pipeline: MetalPipeline, buffers: Sequence[tuple[int, MetalBuffer, int] | tuple[MetalBuffer, int] | MetalBuffer], indirect_buf: MetalBuffer, indirect_offset_bytes: int, threads_per_tg: tuple[int, int, int], *, const_bindings: Sequence[tuple[int, bytes]] = ()) -> None:
        off = int(indirect_offset_bytes)
        if off < 0 or (off % 4) != 0 or off + _MTL_INDIRECT_ARGS_BYTES > indirect_buf.nbytes:
            raise ValueError(f"Invalid indirect offset {off} for buffer nbytes={indirect_buf.nbytes}")
        self.set_pipeline(pipeline)
        for pos, e in enumerate(buffers):
            self.set_buffer(e, 0, pos) if isinstance(e, MetalBuffer) else (self.set_buffer(e[0], e[1], pos) if len(e) == 2 else self.set_buffer(e[1], e[2], e[0]))
        for idx, raw in const_bindings:
            self.set_bytes(raw, idx)
        self._rt.msg_void_ptr_u64_size(self._ensure_encoder(True), self._sel_disp_ind, indirect_buf.handle, indirect_buf.base_offset + off, MTLSize(*(max(1, int(x)) for x in threads_per_tg)))
    def blit_copy(self, src: MetalBuffer, src_offset: int, dst: MetalBuffer, dst_offset: int, size: int) -> None:
        if size > 0: self._rt.msg_void_blit(self._ensure_encoder(False), self._rt.sel(b"copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:"), src.handle, src.base_offset + int(src_offset), dst.handle, dst.base_offset + int(dst_offset), int(size))
    def _encode_event(self, sel: bytes, event: MetalSharedEvent, value: int) -> None:
        self._end_encoders()
        self._rt.msg_void_ptr_u64(self._cmd_buf, self._rt.sel(sel), event.handle, int(value))
    def encode_signal_event(self, event: MetalSharedEvent, value: int) -> None: self._encode_event(b"encodeSignalEvent:value:", event, value)
    def encode_wait_event(self, event: MetalSharedEvent, value: int) -> None: self._encode_event(b"encodeWaitForEvent:value:", event, value)
    def commit_async(self, event: MetalSharedEvent | None = None, signal_value: int = 0) -> MetalPendingCommandBuffer:
        if self._committed: raise RuntimeError("MetalCommandEncoder already committed")
        try:
            self.encode_signal_event(event, signal_value) if event is not None else self._end_encoders()
            self._rt.p(self._cmd_buf, b"retain")
            self._rt.v(self._cmd_buf, b"commit")
            return MetalPendingCommandBuffer(self._cmd_buf, signal_value)
        finally:
            self._committed = True
            self._pop_pool()
    def commit_and_wait(self) -> None:
        if not self._committed: self.commit_async().wait()


class MetalDevice:
    """Apple Silicon Metal device + serial ``MTLCommandQueue`` + ``ArtifactCache``."""

    _default: MetalDevice | None = None

    def __init__(self, *, cache_dir: str | Path | None = None, enable_disk_cache: bool = True) -> None:
        self._rt = _ObjCRuntime.get()
        self._device_handle = _req(int(self._rt._mtl_default_dev() or 0), "MTLCreateSystemDefaultDevice() returned NULL")
        self._queue_handle = self._rt.p(self._device_handle, b"newCommandQueue")
        if not self._queue_handle:
            self._rt.release(self._device_handle)
            self._device_handle = 0
            raise RuntimeError("Failed to create MTLCommandQueue")
        with self._rt.autorelease_pool():
            self.name = self._rt.nsstring_to_str(self._rt.p(self._device_handle, b"name"))
        self._artifact_cache = ArtifactCache(namespace="metal_metallib", cache_dir=cache_dir, enable_disk=enable_disk_cache)
        self._mesh0: _Mesh0Allocator | None = _Mesh0Allocator.try_attach()
        self._mesh0_runs: weakref.WeakSet[MetalBuffer] = weakref.WeakSet()
        self._mesh0_extents: tuple[MetalBuffer, ...] = ()
        self._mesh0_extent_vas: tuple[int, ...] = ()
        self._mesh0_extent_res: tuple[Any, int] | None = None
        self._mesh0_extent_va_buf: MetalBuffer | None = None
        self._extra_queues: dict[int, int] = {}
        self._pipeline_lock = threading.RLock()
        self._pipeline_sets: OrderedDict[tuple, tuple[_MetalHandle, dict[str, MetalPipeline]]] = OrderedDict()
        self._icb_ctrl_pipes: dict[tuple[str, bytes], dict[str, MetalPipeline]] = {}

    @property
    def is_mesh0_backed(self) -> bool: return self._mesh0 is not None
    @property
    def artifact_cache(self) -> ArtifactCache: return self._artifact_cache
    @property
    def mesh0_extent_resources(self) -> tuple[Any, int] | None:
        handles = [buf.handle for buf in self._mesh0_runs if buf._handle]
        if not handles:
            return self._mesh0_extent_res
        handles.extend(buf.handle for buf in self._mesh0_extents)
        return (ctypes.c_void_p * len(handles))(*handles), len(handles)
    @property
    def device_handle(self) -> int: return _req(self._device_handle, "MetalDevice has been closed")
    @property
    def queue_handle(self) -> int: return _req(self._queue_handle, "MetalDevice queue has been closed")
    def queue_handle_for_stream(self, stream_id: int = 0) -> int:
        sid = int(stream_id)
        if sid <= 0:
            return self.queue_handle
        if (qh := self._extra_queues.get(sid)) is None:
            qh = _req(self._rt.p(self.device_handle, b"newCommandQueue"), f"Failed to create MTLCommandQueue for stream_id={sid}")
            self._extra_queues[sid] = qh
        return qh
    @classmethod
    def system_default(cls) -> MetalDevice:
        if cls._default is None or not cls._default._device_handle: cls._default = cls()
        return cls._default
    def _new_nocopy_handle(self, aligned_ptr: int, map_bytes: int) -> int:
        return int(self._rt.msg_ptr_ptr_u64_u64_ptr(self.device_handle, self._rt.sel(b"newBufferWithBytesNoCopy:length:options:deallocator:"), int(aligned_ptr), int(map_bytes), _MTL_STORAGE_SHARED, None) or 0)
    def wrap_nocopy_view(self, aligned_ptr: int, map_bytes: int) -> MetalBuffer:
        return MetalBuffer(_req(self._new_nocopy_handle(aligned_ptr, map_bytes), f"newBufferWithBytesNoCopy:{map_bytes} failed for /mesh0 view", MemoryError), int(map_bytes), int(aligned_ptr), mesh0_owner=None)

    def ensure_mesh0_extents(self) -> tuple[tuple[MetalBuffer, ...], MetalBuffer, tuple[Any, int]]:
        if self._mesh0 is None:
            raise RuntimeError("ensure_mesh0_extents requires an attached /mesh0 arena")
        if not self._mesh0_extents:
            m_base = int(self._mesh0._ctx.M)
            hdr = struct.unpack_from("<IIIIIIIIQQQQQQQQQQQQQQQQQ", (ctypes.c_ubyte * 200).from_address(m_base))
            data_base, flat_pages = m_base + int(hdr[15]), int(hdr[24])
            ext_bufs = [
                self.wrap_nocopy_view(data_base + e * _MESH0_EXTENT_PAGES * _MESH_PAGE_BYTES, _align_mtl_page(min(_MESH0_EXTENT_PAGES, flat_pages - e * _MESH0_EXTENT_PAGES) * _MESH_PAGE_BYTES))
                for e in range(max(1, (flat_pages + _MESH0_EXTENT_PAGES - 1) // _MESH0_EXTENT_PAGES))
            ]
            self._mesh0_extents, self._mesh0_extent_vas = tuple(ext_bufs), tuple(eb.gpu_address for eb in ext_bufs)
            self._mesh0_extent_res = ((ctypes.c_void_p * len(ext_bufs))(*(eb.handle for eb in ext_bufs)), len(ext_bufs))
        if self._mesh0_extent_va_buf is None:
            va_bytes = struct.pack(f"<{len(self._mesh0_extent_vas)}Q", *self._mesh0_extent_vas)
            vb = self.alloc_buffer(max(64, len(va_bytes)))
            vb.copy_from_bytes(va_bytes, 0)
            self._mesh0_extent_va_buf = vb
        assert self._mesh0_extent_res is not None
        return self._mesh0_extents, self._mesh0_extent_va_buf, self._mesh0_extent_res

    def _wrap_mesh0_run(self, ptr: int, alloc_bytes: int, base_page: int, npages: int) -> MetalBuffer:
        assert self._mesh0 is not None
        ext0, ext1 = base_page >> _MESH0_EXTENT_SHIFT, (base_page + max(1, npages) - 1) >> _MESH0_EXTENT_SHIFT
        if ext0 == ext1 and ext0 < len(self._mesh0_extents):
            return MetalBuffer(self._mesh0_extents[ext0].handle, alloc_bytes, ptr, base_offset=(base_page & _MESH0_EXTENT_MASK) * _MESH_PAGE_BYTES, owns_handle=False, mesh0_owner=(self._mesh0, base_page, npages))
        map_bytes = _align_mtl_page(alloc_bytes)
        if not (h := self._new_nocopy_handle(ptr, map_bytes)):
            self._mesh0.release_run(base_page, npages)
            raise MemoryError(f"newBufferWithBytesNoCopy:{map_bytes} failed for /mesh0 pages [{base_page}, {base_page + npages})")
        buf = MetalBuffer(h, alloc_bytes, ptr, owns_handle=True, mesh0_owner=(self._mesh0, base_page, npages))
        self._mesh0_runs.add(buf)
        return buf

    def alloc_buffer(self, nbytes: int) -> MetalBuffer:
        req = max(16, int(nbytes))
        if self._mesh0 is not None:
            ptr, alloc_bytes, bp, np = self._mesh0.alloc_aligned(req)
            ctypes.memset(ptr, 0, alloc_bytes)
            return self._wrap_mesh0_run(ptr, alloc_bytes, bp, np)
        h = _req(int(self._rt.msg_ptr_u64_u64(self.device_handle, self._rt.sel(b"newBufferWithLength:options:"), req, _MTL_STORAGE_SHARED) or 0), f"newBufferWithLength:{req} failed")
        if not (ptr := self._rt.p(h, b"contents")):
            self._rt.release(h)
            raise RuntimeError("MTLBuffer contents returned NULL")
        ctypes.memset(ptr, 0, req)
        return MetalBuffer(h, req, ptr)

    def defrag_gather_pages(self, src_pages: Sequence[int]) -> MetalBuffer:
        if self._mesh0 is None:
            raise RuntimeError("defrag_gather_pages requires an attached /mesh0 arena")
        if not self._mesh0_extents:
            self.ensure_mesh0_extents()
        return self._wrap_mesh0_run(*self._mesh0.defrag_gather(src_pages))

    def new_shared_event(self) -> MetalSharedEvent:
        return MetalSharedEvent(_req(self._rt.p(self.device_handle, b"newSharedEvent"), "newSharedEvent failed"))

    def compile_metallib_pipelines(self, metallib_bytes: bytes, kernel_names: Sequence[str], *, target_arch: str | None = None, ir_hash: str | None = None, toolchain_hash: str = "metal_air_v4") -> dict[str, MetalPipeline]:
        if not metallib_bytes:
            raise ValueError("Empty metallib_bytes")
        digest = sha256_hex(metallib_bytes)
        arch = target_arch or self.name or "apple_metal"
        names = tuple(dict.fromkeys(kernel_names))
        key = (self.device_handle, digest, True, 0)
        with self._pipeline_lock:
            if key not in self._pipeline_sets:
                artifact = ArtifactKey(arch, digest, toolchain_hash, "metallib", ".metallib")
                blob = self._artifact_cache.get_or_build(artifact, lambda: bytes(metallib_bytes))
                self._pipeline_sets[key] = self._compile_pipeline_set(blob, names)
                if len(self._pipeline_sets) > 64:
                    self._pipeline_sets.popitem(last=False)
            self._pipeline_sets.move_to_end(key)
            library, cached = self._pipeline_sets[key]
            missing = tuple(name for name in names if name not in cached)
            if missing:
                cached.update(self._compile_functions(library.handle, missing))
            return {name: MetalPipeline(self._rt.retain(p.handle), name, p.max_threads_per_tg, p.simd_width)
                    for name in names for p in (cached[name],)}

    def _compile_pipeline_set(self, blob: bytes, kernel_names: tuple[str, ...]) -> tuple[_MetalHandle, dict[str, MetalPipeline]]:
        with self._rt.autorelease_pool():
            ddata, err = _req(self._rt.create_dispatch_data(blob), "dispatch_data_create failed"), ctypes.c_void_p(0)
            try:
                lib = int(self._rt.msg_ptr_ptr_outptr(self.device_handle, self._rt.sel(b"newLibraryWithData:error:"), ddata, ctypes.byref(err)) or 0)
            finally:
                self._rt._dd_release(ddata)
            _req(lib, f"newLibraryWithData:error: failed: {self._rt.nserror_to_str(int(err.value or 0))}")
            library = _MetalHandle(lib)
            return library, self._compile_functions(lib, kernel_names)

    def _compile_functions(self, lib: int, kernel_names: tuple[str, ...]) -> dict[str, MetalPipeline]:
        with self._rt.autorelease_pool():
            pipes: dict[str, MetalPipeline] = {}
            native_lib = _load_metal_graph_exec_lib()
            try:
                for kname in kernel_names:
                    ns = self._rt.make_nsstring(kname)
                    try:
                        fn = _req(int(self._rt.msg_ptr_ptr(lib, self._rt.sel(b"newFunctionWithName:"), ns) or 0), f"Kernel {kname!r} not found in metallib")
                    finally:
                        self._rt.release(ns)
                    perr = ctypes.c_void_p(0)
                    try:
                        pso = int(native_lib.mesh_metal_compile_pso_icb(self.device_handle, fn, ctypes.byref(perr)) or 0)
                        if not pso:
                            emsg = self._rt.nserror_to_str(int(perr.value or 0))
                            if perr.value:
                                self._rt.release(int(perr.value))
                            raise RuntimeError(f"PSO creation failed for {kname!r}: {emsg}")
                    finally:
                        self._rt.release(fn)
                    pipes[kname] = MetalPipeline(pso, kname, self._rt.u(pso, b"maxTotalThreadsPerThreadgroup"), self._rt.u(pso, b"threadExecutionWidth"))
            except Exception:
                for p in pipes.values():
                    p.close()
                raise
            return pipes

    def icb_control_pipelines(self, cap: Any = None) -> dict[str, MetalPipeline]:
        from dataclasses import asdict
        import hashlib
        import json

        if cap is None:
            from .hardware_model import _build_air_capability, load_capabilities_db
            baseline = next(
                rec for rec in load_capabilities_db()["capabilities"].values()
                if rec["target_triple"] == "air64_v28-apple-macosx26.0.0"
                and rec["tensorops_abi"]["version"] == 1
            )
            cap = _build_air_capability("metal4_icb_control", baseline)
        fingerprint = hashlib.sha256(json.dumps(asdict(cap), sort_keys=True).encode()).digest()
        key = cap.key, fingerprint
        if key not in self._icb_ctrl_pipes:
            from .air_emitter import compile_air_icb_control_metallib
            blob = compile_air_icb_control_metallib(cap)
            self._icb_ctrl_pipes[key] = self.compile_metallib_pipelines(
                blob, ("air_icb_wait_step", "air_icb_sig_step", "air_icb_cb_finished", "air_icb_copy_u32", "air_icb_ingest_u32", "air_icb_publish_u32"),
                target_arch=cap.key, toolchain_hash="air_icb_ctrl_v6_" + fingerprint.hex(),
            )
        return self._icb_ctrl_pipes[key]

    def new_command_encoder(self, *, resident_resources: tuple[Any, int] | None = None, stream_id: int = 0, use_autorelease_pool: bool = True) -> MetalCommandEncoder:
        return MetalCommandEncoder(self, resident_resources=resident_resources, queue_handle=self.queue_handle_for_stream(stream_id), use_autorelease_pool=use_autorelease_pool)

    def close(self) -> None:
        for b in (*([self._mesh0_extent_va_buf] if self._mesh0_extent_va_buf else ()), *self._mesh0_extents):
            b.close()
        self._mesh0_extent_va_buf, self._mesh0_extents, self._mesh0_extent_vas, self._mesh0_extent_res = None, (), (), None
        if self._mesh0 is not None:
            self._mesh0.close()
            self._mesh0 = None
        for pm in self._icb_ctrl_pipes.values():
            for p in pm.values():
                p.close()
        self._icb_ctrl_pipes.clear()
        with self._pipeline_lock:
            self._pipeline_sets.clear()
        for qh in self._extra_queues.values():
            if qh:
                self._rt.release(qh)
        self._extra_queues.clear()
        for attr in ("_queue_handle", "_device_handle"):
            if h := getattr(self, attr):
                self._rt.release(h)
                setattr(self, attr, 0)

    def __del__(self) -> None:
        try:
            self.close()
        except (OSError, RuntimeError, AttributeError):
            pass


@dataclass(frozen=True)
class _BufBinding:
    buf: MetalBuffer; offset: int; nbytes: int

@dataclass(frozen=True)
class _MetalBlitStep:
    src_buf: MetalBuffer; src_offset: int; dst_buf: MetalBuffer; dst_offset: int; size: int

@dataclass(frozen=True)
class _MetalKernelDispatch:
    op_id: str; isa: LoweringISA; pipeline: MetalPipeline | None; grid: tuple[int, int, int]; threadgroup: tuple[int, int, int]
    buffer_bindings: tuple[tuple[int, MetalBuffer, int], ...]; const_bindings: tuple[tuple[int, bytes], ...] = ()
    indirect_buffer: MetalBuffer | None = None; indirect_offset_bytes: int = 0; host_fn: Callable[[], None] | None = None
    blit_step: _MetalBlitStep | None = None; label: str = ""; gen_buffer_bindings: tuple[tuple[tuple[int, MetalBuffer, int], ...], ...] = ()
    arg_schema: tuple[tuple[str, str, str], ...] = (); stream_id: int = 0
    needs_barrier_before: bool = False; self_sync_prev: bool = False
    air_ir: str = ""; kernel_name: str = ""
    parent_op_id: str | None = None
    effects: KernelEffects = KernelEffects()
    stream_bindings: tuple[StreamBinding | None, ...] = ()
    high_stratum: bool = False
    dispatch_kind: DispatchKind = DispatchKind.COMPUTE


def _dispatch_indices_by_op(dispatches: Sequence[_MetalKernelDispatch]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for i, d in enumerate(dispatches):
        owner = d.op_id if d.parent_op_id is None else d.parent_op_id
        groups.setdefault(owner, []).append(i)
    return groups


@dataclass
class MetalPendingStep:
    step_gen: int; g_slot: int; cmd: MetalPendingCommandBuffer; extra_cmds: tuple[MetalPendingCommandBuffer, ...] = ()
    phase_channels: int = 0
    phase_owner: Any = None
    phase_inputs: tuple[torch.Tensor, ...] = ()

@dataclass(frozen=True)
class _OutputSpec:
    name: str; binding: _BufBinding; shape: tuple[int, ...]; dtype: torch.dtype


def _copy_block_major_bytes(src: torch.Tensor, dst: torch.Tensor, block: int) -> None:
    rows, k = src.shape
    blocks, tail = divmod(k, block)
    full = blocks * block
    if blocks:
        dst[:rows * full].view(blocks, rows, block).copy_(src[:, :full].reshape(rows, blocks, block).transpose(0, 1))
    if tail:
        dst[rows * full:].view(rows, tail).copy_(src[:, full:])


class _DispatchContext:
    def __init__(self, solved: SolvedTileGraph, device: MetalDevice, edge_bindings: dict[str, _BufBinding], scratch_bindings: dict[str, _BufBinding], owned_extra_bufs: list[MetalBuffer], cleanup_fns: list[Callable[[], None]], packed_weights: Any = None) -> None:
        self.solved, self.device, self.edge_bindings, self.scratch_bindings = solved, device, edge_bindings, scratch_bindings
        self.owned_extra_bufs, self.cleanup_fns, self.packed_weights = owned_extra_bufs, cleanup_fns, packed_weights
        self.seam_src = {op.out_edges[0]: op.in_edges[0] for op in solved.ops if op.is_inserted_seam and op.in_edges and op.out_edges}
        self.weight_tables: dict[str, _BufBinding] = {}
        self._block_major_weights: dict[tuple[str, str], _BufBinding] = {}
        self._scratch_by_id = {sp.scratch_id: sp for sp in solved.scratch_specs}

    def edge_binding(self, name: str) -> _BufBinding:
        if name not in self.edge_bindings:
            raise KeyError(f"Unbound SolvedTileGraph edge {name!r}")
        return self.edge_bindings[name]

    def edge_binding_for_air_ty(self, name: str, air_ty: str) -> _BufBinding:
        edge = self.solved.edges.get(name)
        if air_ty == "float" and edge is not None and edge.state.exec_codomain != ExecCodomain.F32 and name in self.seam_src:
            if (se := self.solved.edges.get(self.seam_src[name])) is not None and se.state.exec_codomain == ExecCodomain.F32:
                return self.edge_binding(self.seam_src[name])
        return self.edge_binding(name)

    def scratch_binding(self, op: SolvedTileOp, purpose: str, nbytes: int) -> _BufBinding:
        for sid in op.scratch_ids:
            sp = self._scratch_by_id.get(sid)
            if (sp is not None and sp.purpose == purpose) and (b := self.scratch_bindings.get(sid)) is not None and b.nbytes >= nbytes:
                return b
        raise KeyError(f"Op {op.op_id!r} workspace demand {purpose!r} ({nbytes} B) missing from global page table (private scratch allocation forbidden; op.scratch_ids={op.scratch_ids!r})")

    def bind_from_arg_schema(self, op: SolvedTileOp, arg_schema: Sequence[tuple[str, str, str]], *, streams: tuple[StreamBinding | None, ...] = (), high_stratum: bool = False, named_overrides: Mapping[str, _BufBinding] | None = None) -> tuple[tuple[int, MetalBuffer, int], ...]:
        ov, op_ad, in_c, out_c, buf_idx = named_overrides or {}, op.attrs, 0, 0, 0
        bound: list[tuple[int, MetalBuffer, int]] = []
        w_edge, w_smap = resolve_weight_stream_map(op, self.packed_weights)
        w_edge_b = self.edge_binding(w_edge) if (w_edge and w_smap) else None
        _ws = lambda suf: (f"s1_{suf}", suf) if high_stratum else (suf, f"s0_{suf}")
        w_lookup: dict[str, tuple[str, ...]] = {
            "W_hi": ("s0_data",), "W_data": _ws("data"), "W_pk": _ws("data"), "W_scale": _ws("scale"),
            "W_gscale": _ws("gscale"), "W_lut": _ws("lut"), "sW": _ws("rscale"), "SW": _ws("rscale"),
            "C": _ws("lut"), "P": _ws("data"),
        }
        w_lookup.update((f"w_{key}", (key,)) for key in w_smap)
        sidebands = {prefix + key: edge for key, edge in (op_ad.act_sideband_edges or ()) for prefix in ("", "act_", "A_", "a_")}
        partial_edge_set = set(dict(op_ad.split_partial_edge_map or ()).values())
        for slot, (ak, aty, anm) in enumerate(arg_schema):
            ref = streams[slot] if streams else None
            if ak not in ("buf_r", "buf_w", "buf_rw", "const_f32"):
                continue
            idx, buf_idx = buf_idx, buf_idx + 1
            if ak == "const_f32" or (anm not in ov and anm in ("pub_ring", "pub_done", "pub_cfg")):
                continue
            if anm in ov:
                b = ov[anm]
            elif ak == "buf_r" and anm == "A_hi":
                if not isinstance(hi_e := (op_ad.act_hi_edge or (op.in_edges[0] if op.in_edges else None)), str):
                    raise ValueError(f"Op {op.op_id!r} arg 'A_hi' missing BF16 activation edge")
                b = self.edge_binding(hi_e)
            elif ak == "buf_r" and anm in ("A_lo", "X"):
                if not op.in_edges:
                    raise ValueError(f"Op {op.op_id!r} arg {anm!r} missing activation edge")
                b, in_c = self.edge_binding(op.in_edges[0]), max(in_c, 1)
            elif ak == "buf_r" and anm in ("sA", "SX", "SX_IN"):
                sa_e = op_ad.act_scale_edge
                if not isinstance(sa_e, str):
                    sb_m = dict(op_ad.act_sideband_edges or ())
                    sa_e = sb_m.get(StreamRole.ROW_SCALE) or sb_m.get(StreamRole.BLK64_SCALE)
                if not isinstance(sa_e, str):
                    raise ValueError(f"Op {op.op_id!r} arg {anm!r} missing per-row activation scale edge (in_edges={op.in_edges!r})")
                b = self.edge_binding(sa_e)
            elif anm == "K_MASK":
                km_e = op_ad.skip_mask_edge
                if not isinstance(km_e, str):
                    if ak == "buf_rw" and out_c < len(op.out_edges):
                        km_e, out_c = op.out_edges[out_c], out_c + 1
                    elif ak == "buf_r" and in_c < len(op.in_edges):
                        km_e, in_c = op.in_edges[in_c], in_c + 1
                    else:
                        raise ValueError(f"Op {op.op_id!r} arg 'K_MASK' missing skip_mask_edge binding")
                b = self.edge_binding(km_e)
            elif ak == "buf_r" and anm == "packed_weight":
                b, in_c = w_edge_b, max(in_c, 2)
            elif ak == "buf_r" and anm == "packed_offsets":
                b = self.weight_tables[op.op_id]
            elif ref is not None and ref.block_shape is not None:
                b, in_c = self._block_major_weights[w_edge, ref], max(in_c, 2)
            elif ak == "buf_r" and w_edge_b is not None and (wk := next((k for k in ((ref.stream,) if ref is not None and ref.side == OperandSide.W else w_lookup.get(anm, ())) if k in w_smap), None)) is not None:
                soff, slen = w_smap[wk]
                b, in_c = _BufBinding(w_edge_b.buf, w_edge_b.offset + soff, max(16, slen)), max(in_c, 2)
            elif ref is not None and ref.side == OperandSide.W:
                raise ValueError(f"Op {op.op_id!r} is missing packed weight stream {ref.stream!r}")
            elif ak == "buf_r" and (sb_e := sidebands.get(anm)) is not None:
                b = self.edge_binding(sb_e)
            elif ak == "buf_r":
                while in_c < len(op.in_edges) and op.in_edges[in_c] in partial_edge_set:
                    in_c += 1
                if in_c >= len(op.in_edges):
                    raise ValueError(f"Op {op.op_id!r} arg {anm!r} needs input #{in_c}, only {len(op.in_edges)} present")
                b, in_c = self.edge_binding_for_air_ty(op.in_edges[in_c], aty), in_c + 1
            else:
                while out_c < len(op.out_edges) and op.out_edges[out_c] in partial_edge_set:
                    out_c += 1
                if out_c < len(op.out_edges):
                    b, out_c = self.edge_binding(op.out_edges[out_c]), out_c + 1
                else:
                    raise ValueError(f"Op {op.op_id!r} arg {anm!r} needs output #{out_c}, only {len(op.out_edges)} declared in SolvedTileGraph (private output allocation forbidden)")
            bound.append((idx, b.buf, b.offset))
        return tuple(bound)


DispatchBuilderFn = Callable[[SolvedTileOp, LoweredDispatchArtifact, TileMonoidProgram, dict[str, MetalPipeline], _DispatchContext], list[_MetalKernelDispatch]]


def _flat_io_bindings(op: SolvedTileOp, ctx: _DispatchContext, *, all_outputs: bool = False) -> tuple[tuple[int, MetalBuffer, int], ...]:
    return tuple((i, ctx.edge_binding(e).buf, ctx.edge_binding(e).offset) for i, e in enumerate((*op.in_edges, *(op.out_edges if all_outputs else (op.out_edges[0],)))))


def _with_pub_ov(schema: Sequence[tuple[str, str, str]], op: SolvedTileOp, ctx: _DispatchContext, base: dict[str, _BufBinding] | None = None) -> dict[str, _BufBinding] | None:
    if not any(anm == "pub_ring" for _, _, anm in schema):
        return base
    out_b = ctx.edge_binding(op.out_edges[0])
    return {**(base or {}), "pub_ring": out_b, "pub_done": out_b, "pub_cfg": out_b}


def _build_contract_dispatches(op: SolvedTileOp, art: LoweredDispatchArtifact, prog: TileMonoidProgram, pipes: dict[str, MetalPipeline], ctx: _DispatchContext) -> list[_MetalKernelDispatch]:
    """Pure contract-driven Metal dispatch builder (zero op-kind/monoid/schema type inference)."""
    if len(art.launch_contracts) != len(art.kernel_names):
        raise RuntimeError(f"Op {op.op_id!r} artifact contract count ({len(art.launch_contracts)}) != kernel count ({len(art.kernel_names)})")
    ind_ov: dict[str, _BufBinding] = {}
    if (ind := prog.indirect_domain) is not None and str(ind.mode) == "grouped_moe":
        if ind.ragged_extent.offsets_buf and ind.ragged_extent.offsets_buf in ctx.edge_bindings:
            ind_ov["EXPERT_OFFSETS"] = ctx.edge_binding(ind.ragged_extent.offsets_buf)
        elif len(op.in_edges) >= 3:
            ind_ov["EXPERT_OFFSETS"] = ctx.edge_binding(op.in_edges[2])
        if ind.gather_indices_buf and ind.gather_indices_buf in ctx.edge_bindings:
            ind_ov["TOKEN_INDICES"] = ctx.edge_binding(ind.gather_indices_buf)
        elif len(op.in_edges) >= 4:
            ind_ov["TOKEN_INDICES"] = ctx.edge_binding(op.in_edges[3])
    out: list[_MetalKernelDispatch] = []
    n_k = len(art.kernel_names)
    for ki, (kname, lc) in enumerate(zip(art.kernel_names, art.launch_contracts)):
        if lc.launch_grid is None:
            raise RuntimeError(f"Op {op.op_id!r} kernel {kname!r} missing emitter-owned launch_grid in KernelLaunchContract")
        tg = lc.required_block_dim or (32, 1, 1)
        ov: dict[str, _BufBinding] = dict(ind_ov)
        pmap_op = dict(op.attrs.split_partial_edge_map or ())
        for arg_nm, sc_purpose, sc_bytes in lc.scratch_overrides:
            if sc_purpose in pmap_op and pmap_op[sc_purpose] in ctx.edge_bindings:
                ov[arg_nm] = ctx.edge_binding(pmap_op[sc_purpose])
            else:
                ov[arg_nm] = ctx.scratch_binding(op, sc_purpose, sc_bytes)
        if lc.arg_schema:
            bindings = ctx.bind_from_arg_schema(op, lc.arg_schema, streams=lc.stream_bindings, high_stratum=lc.high_stratum, named_overrides=_with_pub_ov(lc.arg_schema, op, ctx, ov or None))
        else:
            bindings = _flat_io_bindings(op, ctx, all_outputs=lc.flat_io_all_outputs)
        ind_buf, ind_off = (None, 0)
        if lc.indirect_args_purpose:
            ib = ctx.scratch_binding(op, lc.indirect_args_purpose, 16)
            ind_buf, ind_off = ib.buf, ib.offset
        d_id = op.op_id if (n_k == 1 or ki == n_k - 1 and lc.indirect_args_purpose) else f"{op.op_id}__stage{ki + 1}"
        d_ir = str(art.air_ir_bodies[ki]) if ki < len(art.air_ir_bodies) else ""
        out.append(_MetalKernelDispatch(d_id, art.isa, pipes[kname], lc.launch_grid, tg, bindings, arg_schema=tuple(lc.arg_schema), indirect_buffer=ind_buf, indirect_offset_bytes=ind_off, air_ir=d_ir, kernel_name=kname, parent_op_id=op.op_id, effects=lc.effects, stream_bindings=lc.stream_bindings, high_stratum=lc.high_stratum, dispatch_kind=DispatchKind.FRAME_CAST if isinstance(prog.op, FrameCastOp) else lc.dispatch_kind))
    return out


def _load_native_lib(lib_name: str, avail_sym: str, req_syms: Sequence[str], isa: LoweringISA) -> ctypes.CDLL:
    try:
        lib = load_metal_dylib("", (lib_name,))
    except (FileNotFoundError, OSError) as exc:
        raise RuntimeError(f"Native {isa.value} library {lib_name!r} unavailable ({exc})") from exc
    if (avail := getattr(lib, avail_sym, None)) is None:
        raise RuntimeError(f"{lib_name!r} missing {avail_sym!r}")
    avail.argtypes, avail.restype = [], ctypes.c_int
    if int(avail()) == 0:
        raise RuntimeError(f"Native {isa.value} engine unavailable ({avail_sym}() == 0)")
    for sym in req_syms:
        if getattr(lib, sym, None) is None:
            raise RuntimeError(f"{lib_name!r} missing required symbol {sym!r}")
    return lib


def _build_coprocessor(op: SolvedTileOp, art: LoweredDispatchArtifact, prog: TileMonoidProgram, pipes: dict[str, MetalPipeline], ctx: _DispatchContext) -> list[_MetalKernelDispatch]:
    del pipes
    meta, m, n, k = dict(art.metadata), int(prog.m), int(prog.n), int(prog.k)
    x_b, w_b, y_b = ctx.edge_binding(op.in_edges[0]), ctx.edge_binding(op.in_edges[1]), ctx.edge_binding(op.out_edges[0])
    streams = dict((op.attrs.act_sideband_edges if op.attrs.act_sideband_edges is not None else ()))
    if "a_data" in streams:
        x_b = ctx.edge_binding(streams["a_data"])
    dtype_tag = str(meta.get("dtype_tag", "fp16" if art.isa is LoweringISA.APPLE_ANE else "bf16"))
    vp, ci, cf = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    _bvp = lambda b: vp(b.buf.ptr + b.offset)
    p_x, p_w, p_y = _bvp(x_b), _bvp(w_b), _bvp(y_b)
    scales = ()
    if dtype_tag not in ("fp16", "bf16"):
        if "a_rscale" in streams:
            _, offsets = resolve_weight_stream_map(op, ctx.packed_weights)
            sw_off, _ = offsets["rscale"]
            scales = (_bvp(ctx.edge_binding(streams["a_rscale"])), vp(w_b.buf.ptr + w_b.offset + sw_off))
            p_w = vp(w_b.buf.ptr + w_b.offset + offsets["data"][0])
        else:
            scales = tuple(_bvp(ctx.edge_binding(op.in_edges[i])) for i in (2, 3))
    if art.isa is LoweringISA.APPLE_ANE:
        csym, esym = str(meta.get("create_symbol", "mesh_as4_ane_create_fp16")), str(art.aot_symbol or meta.get("exec_symbol", "mesh_as4_ane_exec_fp16"))
        lib = _load_native_lib(art.aot_library or "libmesh-as4-ane.dylib", "mesh_as4_ane_available", (csym, esym, "mesh_as4_ane_destroy"), art.isa)
        sx, sw = scales[:1], scales[1:]
        destroy_fn = _bind_c(lib, "mesh_as4_ane_destroy", [vp], None)
        plan_ptr = _req(int(_bind_c(lib, csym, [vp, *([vp] if sw else []), ci, ci, ci, ci], vp)(p_w, *sw, m, k, 0, n) or 0), f"APPLE_ANE {csym} returned NULL for {op.op_id!r}")
        exec_fn = _bind_c(lib, esym, [vp, vp, *([vp] if sx else []), vp, ci, ci, cf], ci)
        ctx.cleanup_fns.append(lambda: destroy_fn(vp(plan_ptr)))
        run_args: tuple[Any, ...] = (vp(plan_ptr), p_x, *sx, p_y, n, 0, 0.0)

        def _run_ane() -> None:
            if (rc := int(exec_fn(*run_args))) != 0:
                raise RuntimeError(f"APPLE_ANE {esym} failed rc={rc} for {op.op_id!r}")

        return [_MetalKernelDispatch(op.op_id, art.isa, None, (1, 1, 1), (1, 1, 1), ((0, x_b.buf, x_b.offset), (1, w_b.buf, w_b.offset), (2, y_b.buf, y_b.offset)), host_fn=_run_ane, label=art.kernel_names[0])]
    psym, esym = str(meta.get("pack_symbol", "mesh_sme2_pack_w_bf16")), str(art.aot_symbol or meta.get("exec_symbol", "mesh_sme2_gemm_bf16"))
    pbsym = "mesh_sme2_packed_bf16_bytes" if dtype_tag == "bf16" else "mesh_sme2_packed_i8_bytes"
    lib = _load_native_lib(art.aot_library or "libmesh-sme2.dylib", "mesh_sme2_available", (pbsym, psym, esym), art.isa)
    req_wp = max(ARENA_ALIGN_BYTES, int(_bind_c(lib, pbsym, [ci, ci], ctypes.c_size_t)(n, k)))
    wp_buf = ctx.device.alloc_buffer(req_wp)
    ctx.owned_extra_bufs.append(wp_buf)
    wp_b = _BufBinding(wp_buf, 0, req_wp)
    _bind_c(lib, psym, [vp, vp, ci, ci, ci], None)(p_w, _bvp(wp_b), 0, n, k)
    gemm_fn = _bind_c(lib, esym, [vp, vp, *([vp, vp] if scales else []), vp, ci, ci, ci, ci, ci, ci, cf, ci], None)
    s_args: tuple[Any, ...] = (p_x, _bvp(wp_b), *scales, p_y, m, n, 0, n, k, 0, 0.0, 0)
    return [_MetalKernelDispatch(op.op_id, art.isa, None, (1, 1, 1), (1, 1, 1), ((0, x_b.buf, x_b.offset), (1, wp_b.buf, wp_b.offset), (2, y_b.buf, y_b.offset)), host_fn=lambda: gemm_fn(*s_args), label=art.kernel_names[0])]


_APPLE_DISPATCH_BUILDERS: dict[LoweringISA, DispatchBuilderFn] = {
    LoweringISA.APPLE_NAX: _build_contract_dispatches,
    LoweringISA.APPLE_SIMT: _build_contract_dispatches,
    LoweringISA.APPLE_ANE: _build_coprocessor,
    LoweringISA.APPLE_SME2: _build_coprocessor,
}


class CompiledMetalSolvedGraph(BaseSolvedGraphExecutor):
    """Pure branchless flat Metal 4 command-buffer executor over ``SolvedTileGraph``."""

    _bundle_node_kw = "node_arch"

    def __init__(
        self, graph_or_solved: Any, *, node_arch: NodeArch | None = None,
        param_tensors: Mapping[str, torch.Tensor] | None = None, packed_weights: Any = None,
        input_names: Sequence[str] | None = None, output_names: Sequence[str] | None = None,
        state_pairs: Sequence[tuple[str, str]] = (), persistent_ports: Sequence[PersistentStatePort] = (),
        page_table_plan: CooperativePageTablePlan | None = None, program_id: str | None = None,
        shared_page_table_buf: MetalBuffer | None = None, device: MetalDevice | None = None,
        world_size: int = 1, rank: int = 0, comm_id: str | None = None,
        gen_slots: int = _DEFAULT_GEN_SLOTS,
        weight_codecs: Mapping[str, Any] | None = None,
    ) -> None:
        eff_ws, eff_rank = self._validate_rank_world(rank, world_size)
        eff_node = self._resolve_node_arch(graph_or_solved, node_arch, label="CompiledMetalSolvedGraph")
        self.node_arch, self.world_size, self.rank, self._comm_id = eff_node, eff_ws, eff_rank, comm_id
        self._gen_slots, self.device = max(2, int(gen_slots)), (device if device is not None else MetalDevice.system_default())
        self._direct_ring: Any = None
        solved = (
            validate_solved_graph(graph_or_solved, input_names=input_names, output_names=output_names)
            if isinstance(graph_or_solved, SolvedTileGraph)
            else self._compile_mesh_ir_to_solved(graph_or_solved, eff_node, input_names=input_names, output_names=output_names, state_pairs=state_pairs, persistent_ports=persistent_ports, weight_codecs=weight_codecs)
        )
        if not param_tensors and solved.source_graph is not None and solved.source_graph.source_program is not None:
            param_tensors = solved.source_graph.source_program.parameters()
        self._phase = None
        if solved.scalar_specialization is not None:
            from .phase_execution import PhaseExecution
            device_ref = self.device
            def instantiate(graph: SolvedTileGraph, weights: dict[str, torch.Tensor]) -> CompiledMetalSolvedGraph:
                return CompiledMetalSolvedGraph(graph, node_arch=eff_node, param_tensors=weights,
                    input_names=input_names, output_names=output_names, device=device_ref,
                    gen_slots=gen_slots, world_size=world_size, rank=rank, comm_id=comm_id)
            self._phase = PhaseExecution(solved, param_tensors or {}, instantiate)
            solved, param_tensors = self._phase.physical(self._phase.channels)
        packed_weights = auto_pack_weights(solved, param_tensors, packed_weights)

        self.solved_tile_graph, self.packed_weights = solved, packed_weights
        self.param_tensors = merge_param_tensors(param_tensors, packed_weights, packed_overrides_param=True)
        self.page_table_plan, self.program_id, self.shared_page_table_buf = page_table_plan, program_id, shared_page_table_buf
        self._owned_bufs, self._pipelines, self._cleanup_fns = list[MetalBuffer](), list[MetalPipeline](), list[Callable[[], None]]()
        self._step_event: MetalSharedEvent = self.device.new_shared_event()
        self._stream_events: dict[int, MetalSharedEvent] = {}
        self._has_multi_stream = False
        self._secondary_streams: tuple[int, ...] = ()
        self._stream_wait_before: dict[int, tuple[tuple[int, int], ...]] = {}
        self._stream_signal_after: dict[int, int] = {}
        self._stream_done_ev: dict[int, int] = {}
        self._stream_ev_stride: dict[int, int] = {}
        self._step_gen = self.arena_bytes = 0
        self._inflight, self._input_bindings, self._output_specs = list[MetalPendingStep](), list[tuple[str, _BufBinding]](), list[_OutputSpec]()
        self.user_input_names: tuple[str, ...] = ()
        self.output_names: tuple[str, ...] = ()
        self._gen_input_bufs: tuple[tuple[MetalBuffer, ...], ...] = ()
        self._gen_output_bufs: tuple[tuple[MetalBuffer, ...], ...] = ()
        self._gen_input_views: tuple[tuple[torch.Tensor, ...], ...] = ()
        self._direct_input_views: tuple[torch.Tensor, ...] = ()
        self._direct_output_views: tuple[torch.Tensor, ...] = ()
        self._direct_output_ret: Any = None
        self._gen_output_views: tuple[tuple[torch.Tensor, ...], ...] = ()
        self._gen_output_rets: tuple[Any, ...] = ()
        self._native_lib: ctypes.CDLL | None = None
        self._native_graph: int = 0
        self._native_mtl_ver: int = 0
        self._nocopy_registered: dict[int, tuple[int, Any]] = {}
        self._active_transport: ExecutionTransport = ExecutionTransport.HOST_SEGMENTED
        self._mega_artifact: Any = None
        self._edge_bindings: dict[str, _BufBinding] = {}
        self._layout_slab_offsets: dict[str | BufferRef, int] = {}
        self._layout_writeback_pairs: tuple[tuple[str, str, int], ...] = ()
        self._submit_impl: Callable[[tuple[torch.Tensor, ...]], MetalPendingStep] = self._submit_host_segmented
        self._run_impl: Callable[[tuple[torch.Tensor, ...]], Any] = self._run_via_submit
        self._in_ptrs_arr: Any = None
        self._in_sz_arr: Any = None
        self._out_seq_c = ctypes.c_uint32(0)
        self._out_th_c = ctypes.c_void_p(0)
        self._persistent_port_bindings: dict[str, _BufBinding] = {}
        self._writebacks: tuple[_MetalBlitStep, ...] = ()
        self._dispatches: tuple[_MetalKernelDispatch, ...] = ()
        self._fast_replay: tuple[tuple[Any, ...], ...] = ()
        self._concurrent_overlaps: int = 0
        self.transfer_edges: tuple[TileTransferEdge, ...] = ()
        self._verified_sync_edges: tuple[SyncEdge, ...] = ()
        xp = build_transfer_plan_lookup(solved, world_size=eff_ws, rank=eff_rank)
        self._fused_producer_map, self._chained_transfer_map, self._chain_pub_ops = xp.fused_producer_map, xp.chained_transfer_map, xp.chain_pub_ops
        self.lowered_graph = self._lower_graph_with_transfers(solved, eff_node)
        self.solved_tile_graph, self.solver_artifacts = self.lowered_graph.solved_graph, self.lowered_graph.artifacts
        self.num_ops = len(self.solved_tile_graph.ops)
        self._compile_runtime()

    def _compile_mesh_ir_to_solved(self, graph: Any, eff_node: NodeArch, *, input_names: Sequence[str] | None, output_names: Sequence[str] | None, state_pairs: Sequence[tuple[str, str]], persistent_ports: Sequence[PersistentStatePort], weight_codecs: Mapping[str, Any] | None) -> SolvedTileGraph:
        from .algebra import TransferOp
        from .fx_lower import annotate_mesh_ir_with_tile_programs
        from .numerics_ir import MeshIRGraph
        if not isinstance(graph, MeshIRGraph):
            from .fx_lower import lift_fx_to_mesh_ir
            graph, _ = lift_fx_to_mesh_ir(graph)
        work_graph = graph.derive(
            nodes=[replace(nd, inputs=list(nd.inputs), outputs=list(nd.outputs), u=list(nd.u), f=list(nd.f), attrs=nd.attrs) for nd in graph.nodes],
            values={k: (replace(v, metadata=dict(v.metadata)) if hasattr(v, "metadata") else replace(v)) for k, v in graph.values.items()},
            pass_name="CompiledMetalSolvedGraph.copy",
        )
        annotate_mesh_ir_with_tile_programs(work_graph)
        live_fab = live_caps = live_parts = None
        if self.world_size > 1 and any(isinstance(nd.op, TransferOp) for nd in work_graph.nodes):
            raw_sig = "|".join(f"{i}:{nd.kind}:{nd.inputs}:{nd.outputs}" for i, nd in enumerate(work_graph.nodes))
            live_fab, live_caps, live_parts = self._init_direct_ring(eff_node, raw_sig, max(1, len(work_graph.nodes))).build_live_fabric(eff_node)
        return compile_to_solved_tile_graph(work_graph, eff_node, input_names=input_names, output_names=output_names, state_pairs=state_pairs, persistent_ports=persistent_ports, fabric=live_fab, dma_caps=live_caps, participants=live_parts, world_size=self.world_size, rank=self.rank, weight_codecs=weight_codecs)

    def _lower_graph_with_transfers(self, solved: SolvedTileGraph, node: NodeArch) -> LoweredSolvedGraph:
        solved = inject_outer_fission_metadata(solved)
        if self.world_size == 1:
            solved = replace(solved, ops=tuple(
                replace(op, tile_program=replace(op.tile_program, metadata=tuple((k, v) for k, v in op.tile_program.metadata if k not in ("direct_ring_publish", "publish_wire_codec"))))
                if (op.tile_program is not None and (dict(op.tile_program.metadata).get("direct_ring_publish") or dict(op.tile_program.metadata).get("publish_wire_codec"))) else op for op in solved.ops
            ))
        if not any(is_transfer_solved_op(op) for op in solved.ops):
            return lower_solved_tile_graph(solved, node)
        fused_ids, comp_ops, updated_by_id = set(self._fused_producer_map.values()), list[SolvedTileOp](), dict[str, SolvedTileOp]()
        prod_to_xfer = {pid: xid for xid, pid in self._fused_producer_map.items()}
        for op in solved.ops:
            if is_transfer_solved_op(op):
                continue
            if op.op_id in fused_ids and op.tile_program is not None:
                xid = prod_to_xfer.get(op.op_id, "")
                pub_wc = solved.solver_ledger.get("publish_wire_codec", op.op_id) or (solved.solver_ledger.get("wire_codec", xid) if xid else None) or ATOM_WIRE_BF16
                pub_sax = str(solved.solver_ledger.get("publish_strip_axis", op.op_id) or "row").strip().lower()
                op = replace(op, tile_program=replace(op.tile_program, metadata=tuple((k, v) for k, v in op.tile_program.metadata if k not in ("direct_ring_publish", "publish_wire_codec", "publish_strip_axis")) + (("direct_ring_publish", True), ("publish_wire_codec", pub_wc), ("publish_strip_axis", pub_sax))))
            comp_ops.append(op)
            updated_by_id[op.op_id] = op
        comp = lower_solved_tile_graph(replace(solved, ops=tuple(comp_ops)), node)
        by_id, comp_final = dict(comp.artifacts), {op.op_id: op for op in comp.solved_graph.ops}
        merged, final_ops = list[tuple[str, LoweredDispatchArtifact]](), list[SolvedTileOp]()
        for op in solved.ops:
            if is_transfer_solved_op(op):
                ck, mk, cexpr, edge = extract_transfer_spec(op, solved, rank=self.rank, world_size=self.world_size)
                plan = op.plan or (op.tile_program.selected_plan if op.tile_program is not None else None)
                if plan is None:
                    raise ValueError(f"Transfer op {op.op_id!r} missing solved ParetoTilePlan; refusing synthetic fallback")
                frontier = op.tile_program.pareto_frontier if (op.tile_program is not None and op.tile_program.pareto_frontier) else (plan,)
                merged.append((op.op_id, LoweredDispatchArtifact(op.lowering_isa, plan, node.sku_id, float(op.est_us), 1, (f"metal_transfer_{ck}",), (), frontier=frontier, metadata=(("op_kind", op.op_kind), ("collective_kind", ck), ("monoid_kind", mk), ("wire_codec", solved.solver_ledger.get("wire_codec", op.op_id) or cexpr), ("world_size", self.world_size), ("edge_id", edge.edge_id)))))
                final_ops.append(op if op.plan is not None else replace(op, plan=plan))
            else:
                merged.append((op.op_id, by_id[op.op_id]))
                final_ops.append(comp_final.get(op.op_id, updated_by_id[op.op_id]))
        return replace(comp, solved_graph=replace(solved, ops=tuple(final_ops)), artifacts=tuple(merged))

    def _alloc_owned(self, nbytes: int) -> MetalBuffer:
        buf = self.device.alloc_buffer(max(ARENA_ALIGN_BYTES, int(nbytes)))
        self._owned_bufs.append(buf)
        return buf

    @property
    def resident_weight_bytes(self) -> int:
        other = self._phase.alternate if self._phase is not None else None
        return self._resident_weight_bytes + (other.resident_weight_bytes if other else 0)

    @property
    def packed_stream_bytes(self) -> int:
        other = self._phase.alternate if self._phase is not None else None
        return self._packed_stream_bytes + (other.packed_stream_bytes if other else 0)

    def _compile_runtime(self) -> None:
        solved, edges = self.solved_tile_graph, self.solved_tile_graph.edges
        layout = prepare_graph_memory_layout(solved, param_tensors=self.param_tensors, packed_weights=self.packed_weights, page_table_plan=self.page_table_plan, program_id=self.program_id, min_edge_bytes=16)
        self.program_id = layout.program_id
        self.arena_bytes = layout.total_bytes
        self._layout_slab_offsets = dict(layout.slab_offsets)
        if layout.total_bytes > 0:
            if self.shared_page_table_buf is None:
                self.shared_page_table_buf = self._alloc_owned(layout.total_bytes)
            elif self.shared_page_table_buf.nbytes < layout.total_bytes:
                raise ValueError("shared_page_table_buf smaller than total_page_table_bytes")
        backing = self.shared_page_table_buf

        edge_b, scratch_b = dict[str, _BufBinding](), dict[str, _BufBinding]()
        for p in layout.ports:
            psz = layout.port_sizes[p.port_id]
            if p.port_id not in self._persistent_port_bindings:
                if backing is None:
                    raise KeyError(f"Persistent state port {p.port_id!r} missing from global page table")
                self._persistent_port_bindings[p.port_id] = _BufBinding(backing, layout.resolve_persistent_port_offset(p), psz)
            if p.in_edge in edges or p.out_edge in edges:
                edge_b[p.in_edge if p.in_edge in edges else p.out_edge] = self._persistent_port_bindings[p.port_id]
        layouts = {}
        whole_weight_reads = set()
        tables = {}
        table_ops = {}
        for op, (_, artifact) in zip(solved.ops, self.solver_artifacts):
            weight, stream_map = resolve_weight_stream_map(op, self.packed_weights)
            # A permutation seam reads indices from the packed edge. Only a
            # reader of the same payload can require its canonical layout.
            stream_contract = (op.attrs.permutation_weight_edge == weight
                               or op.plan and op.plan.exec_mode == ExecutionMode.PER_STRATUM_NAX)
            whole_weight_reads.update(edge for edge in op.in_edges if edge != weight or not stream_contract)
            if weight and stream_contract:
                streams = dict(artifact.metadata).get("packed_weight_streams", ())
                if streams:
                    offsets = tuple(stream_map[key][0] for key in streams)
                    tables.setdefault(weight, {})[offsets] = None
                    table_ops[op.op_id] = weight, offsets
                    for key in streams:
                        layouts.setdefault((weight, key), set()).add("canonical")
                for contract in artifact.launch_contracts:
                    for ref in contract.stream_bindings:
                        if ref is not None and ref.side == OperandSide.W:
                            layouts.setdefault((weight, ref.stream), set()).add(ref if ref.block_shape else "canonical")
        transformed = {}
        self._resident_weight_bytes = 0
        self._packed_stream_bytes = 0
        self.extra_weight_layout_bytes = 0
        for nm in (*solved.weight_edges, *self.param_tensors.keys()):
            if nm not in edge_b and nm in self.param_tensors and nm in edges:
                if self.param_tensors[nm].numel() == 0:
                    continue
                sz = resolve_edge_bytes(nm, edges, self.param_tensors, packed_weights=self.packed_weights, min_bytes=16)
                end = sz
                for offsets in tables.get(nm, ()):
                    start = (end + ARENA_ALIGN_BYTES - 1) // ARENA_ALIGN_BYTES * ARENA_ALIGN_BYTES
                    tables[nm][offsets] = start
                    end = start + len(offsets)*8
                wb = self._alloc_owned(end)
                wb.copy_from_tensor(self.param_tensors[nm])
                for offsets, start in tables.get(nm, {}).items():
                    wb.copy_from_bytes(struct.pack(f"<{len(offsets)}Q", *offsets), start)
                edge_b[nm] = _BufBinding(wb, 0, sz)
                self._resident_weight_bytes += wb.nbytes
                entry = getattr(self.packed_weights, "entries", {}).get(nm)
                for stream, offset, size in getattr(entry, "stream_offsets", ()):
                    self._packed_stream_bytes += size
                    requested = layouts.get((nm, stream), set())
                    names = sorted(requested - {"canonical"}, key=lambda ref: ref.block_shape)
                    in_primary = nm not in whole_weight_reads and "canonical" not in requested and not edges[nm].is_output
                    for index, name in enumerate(names):
                        block, k, rows = name.block_shape
                        if size != rows * k:
                            raise ValueError(f"Block-major layout {name} requires {rows*k} bytes, got {size}")
                        shared = in_primary and index == 0
                        dst = wb if shared else self._alloc_owned(max(16, size))
                        dest_off = offset if shared else 0
                        if not shared:
                            self.extra_weight_layout_bytes += dst.nbytes
                            self._resident_weight_bytes += dst.nbytes
                        with allow_frontend("Metal immutable NAX operand layout"):
                            src = self.param_tensors[nm].view(torch.uint8).reshape(-1)[offset:offset+size]
                            _copy_block_major_bytes(src.view(rows, k), dst.as_tensor((size,), torch.uint8, dest_off), block)
                        transformed[nm, name] = _BufBinding(dst, dest_off, size)
        self.user_input_names = layout.user_input_names
        for nm in self.user_input_names:
            if nm not in edge_b:
                sz = max(16, int(edges[nm].nbytes))
                edge_b[nm] = _BufBinding(self._alloc_owned(sz), 0, sz)
        self._input_bindings = [(nm, edge_b[nm]) for nm in self.user_input_names]
        for nm, se in edges.items():
            if se.is_weight and nm in self.param_tensors and self.param_tensors[nm].numel() == 0:
                continue
            if nm not in edge_b:
                if backing is not None and nm in layout.prog_offsets:
                    edge_b[nm] = _BufBinding(backing, layout.prog_offsets[nm], int(se.nbytes))
                elif se.is_output:
                    edge_b[nm] = _BufBinding(self._alloc_owned(max(16, int(se.nbytes))), 0, max(16, int(se.nbytes)))
                else:
                    raise KeyError(f"Transient edge {nm!r} missing from global page table (private arena fallback forbidden)")
        for sid, sp in layout.scratch_spec_by_id.items():
            if backing is None or (BufferRole.SCRATCH, sid) not in layout.role_offsets:
                raise KeyError(f"Workspace demand {sid!r} missing from global page table")
            scratch_b[sid] = _BufBinding(backing, layout.role_offsets[BufferRole.SCRATCH, sid], int(sp.size_bytes))

        self.output_names = tuple(o.name for o in layout.output_layouts)
        self._output_specs = [_OutputSpec(o.name, edge_b[o.name], o.shape, o.dtype) for o in layout.output_layouts]
        self._gen_input_bufs = tuple(tuple(self._alloc_owned(max(16, b.nbytes)) for _nm, b in self._input_bindings) for _ in range(self._gen_slots))
        self._gen_output_bufs = tuple(tuple(self._alloc_owned(max(16, sp.binding.nbytes)) for sp in self._output_specs) for _ in range(self._gen_slots))
        self._gen_input_views = tuple(
            tuple(ib.as_tensor(tuple(int(d) for d in edges[nm].shape) if edges[nm].shape else (b.nbytes,), edge_torch_dtype(edges[nm].state), 0) for (nm, b), ib in zip(self._input_bindings, self._gen_input_bufs[g]))
            for g in range(self._gen_slots)
        )
        self._direct_input_views = tuple(
            b.buf.as_tensor(tuple(int(d) for d in edges[nm].shape) if edges[nm].shape else (b.nbytes,), edge_torch_dtype(edges[nm].state), b.offset)
            for nm, b in self._input_bindings
        )
        self._direct_output_views = tuple(sp.binding.buf.as_tensor(sp.shape, sp.dtype, sp.binding.offset) for sp in self._output_specs)
        self._direct_output_ret = None if not self._direct_output_views else (self._direct_output_views[0] if len(self._direct_output_views) == 1 else self._direct_output_views)
        self._gen_output_views = tuple(tuple(ob.as_tensor(sp.shape, sp.dtype, 0) for sp, ob in zip(self._output_specs, self._gen_output_bufs[g])) for g in range(self._gen_slots))
        self._gen_output_rets = tuple(None if not vs else (vs[0] if len(vs) == 1 else vs) for vs in self._gen_output_views)
        n_in = len(self._input_bindings)
        self._in_ptrs_arr = (ctypes.c_void_p * max(1, n_in))()
        self._in_sz_arr = (ctypes.c_uint64 * max(1, n_in))()
        self._edge_bindings = edge_b
        self._layout_writeback_pairs = layout.writeback_pairs
        self._writebacks = tuple(_MetalBlitStep(edge_b[s].buf, edge_b[s].offset, edge_b[d].buf, edge_b[d].offset, sz) for s, d, sz in layout.writeback_pairs if sz > 0 and (edge_b[s].buf is not edge_b[d].buf or edge_b[s].offset != edge_b[d].offset))

        verify_solved_sync_edges(solved.sync_edges, [op.op_id for op in solved.ops])
        ctx = _DispatchContext(solved, self.device, edge_b, scratch_b, self._owned_bufs, self._cleanup_fns, packed_weights=self.packed_weights)
        ctx._block_major_weights = transformed
        for oid, (weight, offsets) in table_ops.items():
            ctx.weight_tables[oid] = _BufBinding(edge_b[weight].buf, tables[weight][offsets], len(offsets)*8)
        dispatches, xfers = list[_MetalKernelDispatch](), list[TileTransferEdge]()
        op_pos, op_span, op_xfer = dict[str, tuple[int, SolvedTileOp]](), dict[str, tuple[int, int]](), dict[str, bool]()
        with open_execution_receipt(solved, "CompiledMetalSolvedGraph", world_size=self.world_size, acknowledge_single_rank=True) as receipt:
            self._bind_waterfilling(receipt)
            self._waterfill_pipes: dict[int, MetalPipeline] = {}
            sched = resolve_compiled_schedule(solved, receipt, node_arch=self.node_arch, world_size=self.world_size)
            self._execution_schedule: DagExecutionSchedule = sched
            self._concurrent_overlaps = int(sched.concurrent_overlaps)
            ep_fusions, absorbed_ops = sched.crossing_fusions, sched.absorbed_ops
            for op, (art_id, art) in zip(solved.ops, self.solver_artifacts):
                if art_id != op.op_id:
                    raise RuntimeError(f"Artifact order mismatch: {op.op_id!r} != {art_id!r}")
                if op.op_id in absorbed_ops:
                    if (host_xfer_id := absorbed_ops[op.op_id]) in op_span:
                        op_span[op.op_id] = op_span[host_xfer_id]
                        op_pos[op.op_id] = op_pos[host_xfer_id]
                    continue
                if is_transfer_solved_op(op):
                    op_xfer[op.op_id] = True
                    op_d, xe = self._compile_transfer_op(op, ctx, dispatches, op_pos, receipt, epilogue_fusion=ep_fusions.get(op.op_id))
                    xfers.append(xe)
                else:
                    if (builder := _APPLE_DISPATCH_BUILDERS.get(art.isa)) is None:
                        raise RuntimeError(f"Op {op.op_id!r} lowered to non-Apple ISA {art.isa.value!r}")
                    pmap: dict[str, MetalPipeline] = {}
                    if art.isa not in (LoweringISA.APPLE_ANE, LoweringISA.APPLE_SME2):
                        if art.metallib_bytes is None:
                            raise RuntimeError(f"Op {op.op_id!r} ({art.isa.value}) missing metallib_bytes")
                        pmap = self._load_pipelines(art.metallib_bytes, art.kernel_names, art.isa.value)
                    prog = resolve_op_prog(op)
                    op_d = builder(op, art, prog, pmap, ctx)
                    ind, _ = resolve_indirect_grid_binding(op, prog)
                    if ind is not None and op_d:
                        if (ib := ctx.edge_bindings.get(ind.indirect_edge)) is not None:
                            ioff = int(ib.offset) + int(ind.offset_bytes)
                            if ioff < 0 or (ioff % 4) != 0 or ioff + _MTL_INDIRECT_ARGS_BYTES > ib.buf.nbytes:
                                raise ValueError(f"Invalid indirect dispatch range for {op.op_id!r}")
                            op_d[0] = replace(op_d[0], indirect_buffer=ib.buf, indirect_offset_bytes=ioff)
                        else:
                            raise KeyError(f"Unbound indirect grid edge {ind.indirect_edge!r} for {op.op_id!r}")
                if op_d:
                    op_plan = sched.op_plans.get(op.op_id)
                    op_sid = int(op_plan.stream_id) if op_plan is not None else 0
                    bar0 = bool(op_plan.barrier_before and not op_plan.self_sync_prev) if op_plan is not None else False
                    patched_d: list[_MetalKernelDispatch] = []
                    for di, d in enumerate(op_d):
                        nb = (bar0 if di == 0 else (not d.self_sync_prev)) if (d.blit_step is None and d.host_fn is None) else False
                        patched_d.append(replace(d, parent_op_id=op.op_id, stream_id=op_sid, needs_barrier_before=nb))
                    op_d = patched_d
                    s_i, e_i = len(dispatches), len(dispatches) + len(op_d) - 1
                    op_pos[op.op_id], op_span[op.op_id] = (e_i, op), (s_i, e_i)
                    dispatches.extend(op_d)
        self._apply_sync_edges(solved.sync_edges, dispatches, op_span, op_xfer)
        self._plan_multi_stream_schedule(solved, dispatches, op_span)
        self._verified_sync_edges, self._dispatches, self.transfer_edges = tuple(solved.sync_edges), tuple(dispatches), tuple(xfers)
        self._mega_dispatch_ctx = ctx
        if self._direct_ring is not None:
            self._direct_ring.finalize()
        self._build_fast_replay()
        self._compile_native_graph()
        self._bind_execution_ops()

    def _bind_execution_ops(self) -> None:
        mega_run = self._run_native_icb if getattr(self, "_mega_needs_gen_slot", False) else self._run_native
        dispatch_table: dict[ExecutionTransport, tuple[Callable[[tuple[torch.Tensor, ...]], MetalPendingStep], Callable[[tuple[torch.Tensor, ...]], Any]]] = {
            ExecutionTransport.PERSISTENT_MEGAKERNEL: (self._submit_native, mega_run),
            ExecutionTransport.PERSISTENT_ICB: (self._submit_native, self._run_native_icb),
            ExecutionTransport.DIRECT_CB: (self._submit_native, self._run_native),
            ExecutionTransport.HOST_SEGMENTED: (self._submit_host_segmented, self._run_via_submit),
        }
        self._submit_impl, self._run_impl = dispatch_table[self._active_transport]

    def _compile_native_graph(self) -> None:
        from .air_megakernel import compile_persistent_megakernel

        plan = self._execution_schedule.lowering_plan
        if plan is None:
            from .graph_lowering_dp import solve_execution_lowering_plan
            plan = solve_execution_lowering_plan(
                self.solved_tile_graph.ops, self._execution_schedule.op_plans,
                self._execution_schedule.absorbed_ops, self.node_arch,
                final_edges=self.solved_tile_graph.edges, world_size=self.world_size,
                writeback_pairs=self._layout_writeback_pairs,
                persistent_in_edges=tuple(str(p.in_edge) for p in self.solved_tile_graph.persistent_state_ports),
            )
        requested = plan.transport
        win_steps = int(plan.batch_window_steps)
        if requested is ExecutionTransport.HOST_SEGMENTED or any(d.host_fn is not None for d in self._dispatches):
            self._active_transport = ExecutionTransport.HOST_SEGMENTED
            return
        lib = _load_metal_graph_exec_lib()
        mtl_ver = int(lib.mesh_metal_graph_available(self.device.device_handle))
        if mtl_ver <= 0:
            self._active_transport = ExecutionTransport.HOST_SEGMENTED
            return
        all_sids = (0, *self._secondary_streams) if self._has_multi_stream else (0,)
        sid_to_idx = {sid: i for i, sid in enumerate(all_sids)}
        n_streams = len(all_sids)
        vp, ci, u32, u64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint64
        q_arr = (vp * n_streams)(*(self.device.queue_handle_for_stream(sid) for sid in all_sids))
        ev_arr = (vp * n_streams)(*(self._stream_events[sid].handle for sid in all_sids)) if self._has_multi_stream else None
        g_ptr = int(lib.mesh_metal_graph_create(
            self.device.device_handle, self.device.queue_handle, self._gen_slots, n_streams,
            q_arr, ev_arr, self._step_event.handle if self._step_event is not None else None,
        ) or 0)
        if not g_ptr:
            self._active_transport = ExecutionTransport.HOST_SEGMENTED
            return
        try:
            mega_art: Any = None
            mega_in_bufs: tuple[tuple[MetalBuffer, ...], ...] | None = None
            mega_out_bufs: tuple[tuple[MetalBuffer, ...], ...] | None = None
            kplan = plan.persistent_kernel_plan
            can_bound_mtl3_mega = bool(kplan is not None and kplan.domain_binding_recipe != DomainBindingRecipe.NONE and kplan.domain_binding_ids)
            if requested is ExecutionTransport.PERSISTENT_MEGAKERNEL and (mtl_ver >= 4 or can_bound_mtl3_mega):
                live_ops = tuple(op for op in self.solved_tile_graph.ops if op.op_id not in self._execution_schedule.absorbed_ops)
                if kplan is not None and kplan.execution_mode in (KernelExecutionMode.SINGLE_DOMAIN, KernelExecutionMode.DIE_PARTITIONED, KernelExecutionMode.MULTI_DISPATCH_DOMAIN):
                    from .solver_dispatch import _emit_with_split_stage
                    tile_by_op = {oid: (bm, bn, bk) for oid, bm, bn, bk in kplan.op_tile_shapes}
                    mega_dispatches: list[_MetalKernelDispatch] = []
                    disp_by_op = _dispatch_indices_by_op(self._dispatches)
                    mega_ok = True
                    need_coh_out_all = bool(
                        kplan.domain_partitioned
                        and kplan.domain_split_mode == "tile_replicated"
                        and not self.node_arch.die_fabric.intra_dispatch_invalidates_remote_l2()
                    )
                    coh_out_edges = set(kplan.cross_domain_edges) | set(self.output_names) | {s for s, _d, sz in self._layout_writeback_pairs if sz > 0}
                    for op_m in live_ops:
                        cur_ds = [self._dispatches[i] for i in disp_by_op.get(op_m.op_id, ())]
                        t_bm, t_bn, t_bk = tile_by_op.get(op_m.op_id, (0, 0, 0))
                        has_non_gid = any(
                            not any(ak in ("gid_u1", "gid_u2") for ak, _, _ in d_i.arg_schema)
                            for d_i in cur_ds
                        )
                        wg_mismatch = any(
                            (not any(ak in ("gid_u1", "gid_u2") for ak, _, _ in d_i.arg_schema))
                            and (int(d_i.threadgroup[0]) * int(d_i.threadgroup[1]) * int(d_i.threadgroup[2]) != int(kplan.threads_per_tg))
                            for d_i in cur_ds
                        )
                        tile_mismatch = (
                            has_non_gid
                            and op_m.plan is not None
                            and t_bm > 0 and t_bn > 0
                            and (int(op_m.plan.bm) != int(t_bm) or int(op_m.plan.bn) != int(t_bn) or (t_bk > 0 and int(op_m.plan.bk) != int(t_bk)))
                        )
                        split_mismatch = bool(
                            has_non_gid
                            and op_m.plan is not None
                            and int(op_m.plan.split_factor) > 1
                            and op_m.attrs.split_stage != SplitStage.PARTIAL
                            and int(kplan.grid_tgs) < int(op_m.plan.total_tgs)
                        )
                        need_coh_op = need_coh_out_all and (op_m.lowering_isa is LoweringISA.APPLE_NAX) and bool(set(op_m.out_edges) & coh_out_edges)
                        if (
                            (wg_mismatch or tile_mismatch or split_mismatch or need_coh_op)
                            and op_m.plan is not None
                            and op_m.tile_program is not None
                            and not is_transfer_solved_op(op_m)
                            and not any(getattr(d_i, "gen_buffer_bindings", ()) for d_i in cur_ds)
                        ):
                            eff_sf = 1 if split_mismatch else int(op_m.plan.split_factor)
                            eff_tt = max(1, int(op_m.plan.total_tgs) // max(1, int(op_m.plan.split_factor))) if split_mismatch else int(op_m.plan.total_tgs)
                            new_pl = replace(
                                op_m.plan,
                                num_subgroups=int(kplan.num_subgroups),
                                bm=(int(t_bm) if t_bm > 0 else int(op_m.plan.bm)),
                                bn=(int(t_bn) if t_bn > 0 else int(op_m.plan.bn)),
                                bk=(int(t_bk) if t_bk > 0 else int(op_m.plan.bk)),
                                split_factor=eff_sf,
                                total_tgs=eff_tt,
                            )
                            eff_prog = op_m.tile_program
                            if need_coh_op:
                                md_d = dict(eff_prog.metadata)
                                md_d["coherent_out"] = True
                                md_d["coherent_out_volatile"] = bool(kplan.coherent_access_volatile)
                                eff_prog = replace(eff_prog, metadata=tuple(md_d.items()))
                            try:
                                r_art = _emit_with_split_stage(eff_prog, new_pl, self.node_arch)
                                r_pmap: dict[str, Any] = {kn: None for kn in r_art.kernel_names}
                                cur_ds = _APPLE_DISPATCH_BUILDERS.get(op_m.lowering_isa, _build_contract_dispatches)(
                                    op_m, r_art, eff_prog, r_pmap, self._mega_dispatch_ctx
                                )
                            except Exception:
                                mega_ok = False
                                break
                        mega_dispatches.extend(cur_ds)
                    if mega_ok:
                        eb_map = {nm: (b.buf, b.offset, b.nbytes) for nm, b in self._edge_bindings.items()}
                        op_trav_map: dict[str, Any] = {}
                        for sop_t in self.solved_tile_graph.ops:
                            if sop_t.tile_program is None:
                                continue
                            md_t = dict(sop_t.tile_program.metadata)
                            if sop_t.tile_program.cta_traversal is not None:
                                op_trav_map[sop_t.op_id] = sop_t.tile_program.cta_traversal
                            elif int(md_t.get("quotient_gm", 1) or 1) > 1 or int(md_t.get("quotient_gn", 1) or 1) > 1 or int(md_t.get("fission_epochs", 1) or 1) > 1 or md_t.get("fission_m_bounds") or md_t.get("quotient_m_extents") or md_t.get("quotient_n_extents"):
                                from .tile_morphism_ir import solve_cta_swizzle_traversal
                                bm_t = max(1, int(getattr(sop_t.plan, "bm", 64) or 64))
                                bn_t = max(1, int(getattr(sop_t.plan, "bn", 64) or 64))
                                mt_t = max(1, (max(1, int(sop_t.tile_program.m)) + bm_t - 1) // bm_t)
                                nt_t = max(1, (max(1, int(sop_t.tile_program.n)) + bn_t - 1) // bn_t)
                                slc_t = sum(max(int(die.slc_bytes), int(die.l2_bytes)) for die in self.node_arch.dies) or (16 * 1024 * 1024)
                                raw_fb = tuple((int(a), int(b)) for a, b in (md_t.get("fission_m_bounds") or ()))
                                raw_qm = tuple(int(e) for e in (md_t.get("quotient_m_extents") or ()) if int(e) > 0)
                                raw_qn = tuple(int(e) for e in (md_t.get("quotient_n_extents") or ()) if int(e) > 0)
                                op_trav_map[sop_t.op_id] = solve_cta_swizzle_traversal(
                                    mt_t, nt_t, bm=bm_t, bn=bn_t, k_dim=max(1, int(sop_t.tile_program.k)), l2_bytes=slc_t,
                                    quotient_gm=max(1, int(md_t.get("quotient_gm", 1) or 1)),
                                    quotient_gn=max(1, int(md_t.get("quotient_gn", 1) or 1)),
                                    fission_epochs=max(1, int(md_t.get("fission_epochs", 1) or 1)),
                                    fission_m_bounds=raw_fb,
                                    quotient_m_extents=raw_qm,
                                    quotient_n_extents=raw_qn,
                                )
                        mega_art = compile_persistent_megakernel(
                            mega_dispatches, self.node_arch,
                            kernel_plan=kplan,
                            input_names=self.user_input_names, output_names=self.output_names,
                            writeback_pairs=self._layout_writeback_pairs, edge_bindings=eb_map,
                            op_traversals=op_trav_map,
                            gen_slots=self._gen_slots,
                        )
                if mega_art is not None:
                    dom_disps = mega_art.domain_dispatches or ((mega_art.kernel_name, int(mega_art.grid_tgs), 0, False),)
                    pso_names = tuple(dict.fromkeys(kn for kn, _gt, _cg, _ub in dom_disps))
                    mega_psos = self._load_pipelines(mega_art.metallib_bytes, pso_names, "apple_mega")
                    ring_in_buf = self._alloc_owned(max(16, self._gen_slots * mega_art.in_slot_stride)) if self.user_input_names else None
                    ring_out_buf = self._alloc_owned(max(16, self._gen_slots * mega_art.out_slot_stride)) if self.output_names else None
                    if ring_in_buf is not None:
                        in_off_by_nm = {nm: (roff, nb) for nm, roff, nb in mega_art.in_slot_offsets}
                        mega_in_bufs = tuple(
                            tuple(ring_in_buf.slice(s * mega_art.in_slot_stride + in_off_by_nm[nm][0], max(16, in_off_by_nm[nm][1])) for nm, _b in self._input_bindings)
                            for s in range(self._gen_slots)
                        )
                    if ring_out_buf is not None:
                        out_off_by_nm = {nm: (roff, nb) for nm, roff, nb in mega_art.out_slot_offsets}
                        mega_out_bufs = tuple(
                            tuple(ring_out_buf.slice(s * mega_art.out_slot_stride + out_off_by_nm[sp.name][0], max(16, out_off_by_nm[sp.name][1])) for sp in self._output_specs)
                            for s in range(self._gen_slots)
                        )
                    l2_mirrors = {nm: self._alloc_owned(max(16, nb)) for nm, nb in mega_art.l2_mirror_edges}
                    line_al = max(128, int(self.node_arch.die_fabric.coherence_line_bytes))
                    dom_reps: dict[str, MetalBuffer] = {}
                    for rep_id, rep_nb, rep_doms in getattr(mega_art, "domain_replica_edges", ()):
                        aligned_nb = ((max(16, int(rep_nb)) + line_al - 1) // line_al) * line_al
                        for dom_idx in range(int(rep_doms)):
                            dom_reps[f"{rep_id}@{dom_idx}"] = self._alloc_owned(aligned_nb)
                    mb_binds: list[tuple[int, MetalBuffer, int]] = []
                    for binding in mega_art.bindings:
                        if binding.role is MegaBindingRole.RING_IN:
                            assert ring_in_buf is not None
                            mb_binds.append((binding.slot, ring_in_buf, 0))
                        elif binding.role is MegaBindingRole.RING_OUT:
                            assert ring_out_buf is not None
                            mb_binds.append((binding.slot, ring_out_buf, 0))
                        elif binding.role is MegaBindingRole.MIRROR:
                            mb_binds.append((binding.slot, l2_mirrors[binding.symbol], 0))
                        elif binding.role is MegaBindingRole.REPLICA:
                            mb_binds.append((binding.slot, dom_reps[binding.symbol], 0))
                    for pt_sl, mb, mo in mega_art.bound_bufs:
                        mb_binds.append((int(pt_sl), mb, int(mo)))
                    if mega_art.const_slab_slot >= 0 and mega_art.const_slab_bytes:
                        cslab_buf = self._alloc_owned(max(16, len(mega_art.const_slab_bytes)))
                        cslab_buf.copy_from_bytes(mega_art.const_slab_bytes)
                        mb_binds.append((int(mega_art.const_slab_slot), cslab_buf, 0))
                    self._mega_needs_gen_slot = bool(mega_art.has_gen_slot_bufs or self._direct_ring is not None)
                    n_mb = len(mb_binds)
                    mb_ptrs = (vp * max(1, n_mb))(*(b.handle for _sl, b, _off in mb_binds)) if n_mb else None
                    mb_offs = (u64 * max(1, n_mb))(*(b.base_offset + int(off) for _sl, b, off in mb_binds)) if n_mb else None
                    mb_slots = (u32 * max(1, n_mb))(*(int(sl) for sl, _b, _off in mb_binds)) if n_mb else None
                    n_dom = len(dom_disps)
                    u8 = ctypes.c_uint8
                    d_psos = (vp * n_dom)(*(mega_psos[kn].handle for kn, _gt, _cg, _ub in dom_disps))
                    d_grids = (u32 * n_dom)(*(int(gt) for _kn, gt, _cg, _ub in dom_disps))
                    d_tgs = (u32 * n_dom)(*(int(mega_art.threads_per_tg) for _ in dom_disps))
                    d_cgs = (u32 * n_dom)(*(int(cg) for _kn, _gt, cg, _ub in dom_disps))
                    d_binds = (u8 * n_dom)(*(1 if ub else 0 for _kn, _gt, _cg, ub in dom_disps))
                    if lib.mesh_metal_graph_set_megakernel_domains(
                        g_ptr, n_dom, d_psos, d_grids, d_tgs, d_cgs, d_binds,
                        n_mb, mb_ptrs, mb_offs, mb_slots,
                    ) != 0:
                        raise RuntimeError("mesh_metal_graph_set_megakernel_domains failed")
                else:
                    requested = ExecutionTransport.PERSISTENT_ICB
            if requested is ExecutionTransport.PERSISTENT_ICB and mtl_ver >= 4:
                _set_native_icb_controls(lib, g_ptr, self.device, air_capability_for_node(self.node_arch))
            for res_src in (self.device.mesh0_extent_resources, self._direct_ring.rx_resident_resources if self._direct_ring is not None else None):
                if res_src is not None:
                    res_arr, count = res_src
                    for ri in range(int(count)):
                        if h := int(res_arr[ri] or 0):
                            lib.mesh_metal_graph_add_resident(g_ptr, h)
            eff_in_bufs = mega_in_bufs if mega_in_bufs is not None else self._gen_input_bufs
            eff_out_bufs = mega_out_bufs if mega_out_bufs is not None else self._gen_output_bufs
            icb_dispatches: list[_MetalKernelDispatch] = list(self._dispatches)
            direct_out_indices: set[int] = set()
            direct_in_va_specs: list[tuple[int, int, int]] = []
            if (
                requested is ExecutionTransport.PERSISTENT_ICB
                and mtl_ver >= 4
                and self._dispatches
                and not any(d.indirect_buffer is not None for d in self._dispatches)
            ):
                from .solver_dispatch import EMITTERS

                live_ops_icb = tuple(op for op in self.solved_tile_graph.ops if op.op_id not in self._execution_schedule.absorbed_ops)
                consumed_edges: set[str] = {e for op_c in live_ops_icb for e in op_c.in_edges}
                wb_edges: set[str] = {s for s, _d, sz in self._layout_writeback_pairs if sz > 0} | {d for _s, d, sz in self._layout_writeback_pairs if sz > 0}
                in_edge_set = set(self.user_input_names)
                out_edge_set = set(self.output_names)
                disp_idx_by_op = _dispatch_indices_by_op(icb_dispatches)
                op_by_out: dict[str, list[SolvedTileOp]] = {}
                ops_by_in: dict[str, list[SolvedTileOp]] = {}
                for op_c in live_ops_icb:
                    for oe in op_c.out_edges:
                        op_by_out.setdefault(oe, []).append(op_c)
                    for ie in op_c.in_edges:
                        ops_by_in.setdefault(ie, []).append(op_c)
                for in_i, (inm, in_b) in enumerate(self._input_bindings):
                    if in_b.nbytes < 65536 or (in_b.nbytes & 3) != 0 or inm in out_edge_set or inm in wb_edges:
                        continue
                    cons = ops_by_in.get(inm, ())
                    if len(cons) != 1:
                        continue
                    op_c = cons[0]
                    if (
                        not isinstance(getattr(op_c.tile_program, "op", None), FrameCastOp) or op_c.tile_program.op.is_rope
                        or op_c.lowering_isa is not LoweringISA.APPLE_SIMT
                        or op_c.plan is None
                        or op_c.tile_program is None
                        or not op_c.in_state.is_bf16
                        or op_c.in_edges.count(inm) != 1
                    ):
                        continue
                    d_idxs = disp_idx_by_op.get(op_c.op_id, ())
                    if len(d_idxs) != 1:
                        continue
                    di = d_idxs[0]
                    d_orig = icb_dispatches[di]
                    if d_orig.pipeline is None or d_orig.blit_step is not None or d_orig.gen_buffer_bindings:
                        continue
                    # Ensure NO physical-handle alias (including MetalBuffer.slice, blit_step, gen_buffer_bindings,
                    # indirect_buffer, writebacks, outputs, other inputs, or extra slots in d_orig) overlaps in_b!
                    in_h = in_b.buf.handle
                    in_abs_start = in_b.buf.base_offset + int(in_b.offset)
                    in_abs_end = in_abs_start + int(in_b.nbytes)

                    def _overlaps_in(b: MetalBuffer, off: int, sz: int | None = None) -> bool:
                        if b.handle != in_h:
                            return False
                        abs_s = b.base_offset + int(off)
                        abs_e = (abs_s + int(sz)) if sz is not None else (b.base_offset + int(b.nbytes))
                        return abs_s < in_abs_end and abs_e > in_abs_start

                    other_in_alias = any(
                        oi_in != in_i and _overlaps_in(ob_in.buf, ob_in.offset, ob_in.nbytes)
                        for oi_in, (_onm_in, ob_in) in enumerate(self._input_bindings)
                    )
                    out_or_wb_alias = (
                        any(_overlaps_in(sp_o.binding.buf, sp_o.binding.offset, sp_o.binding.nbytes) for sp_o in self._output_specs)
                        or any(
                            _overlaps_in(wb.src_buf, wb.src_offset, wb.size) or _overlaps_in(wb.dst_buf, wb.dst_offset, wb.size)
                            for wb in self._writebacks
                        )
                    )
                    other_readers = False
                    if not (other_in_alias or out_or_wb_alias):
                        for other_di, other_d in enumerate(icb_dispatches):
                            if other_di == di:
                                continue
                            if other_d.blit_step is not None:
                                bs_o = other_d.blit_step
                                if _overlaps_in(bs_o.src_buf, bs_o.src_offset, bs_o.size) or _overlaps_in(bs_o.dst_buf, bs_o.dst_offset, bs_o.size):
                                    other_readers = True
                                    break
                            if other_d.indirect_buffer is not None and _overlaps_in(other_d.indirect_buffer, other_d.indirect_offset_bytes):
                                other_readers = True
                                break
                            if any(_overlaps_in(b, off) for _idx, b, off in other_d.buffer_bindings):
                                other_readers = True
                                break
                            if any(_overlaps_in(b, off) for sb in other_d.gen_buffer_bindings for _idx, b, off in sb):
                                other_readers = True
                                break
                    if other_in_alias or out_or_wb_alias or other_readers:
                        continue
                    if d_orig.indirect_buffer is not None and _overlaps_in(d_orig.indirect_buffer, d_orig.indirect_offset_bytes):
                        continue
                    in_overlap_slots = [idx for idx, b, off in d_orig.buffer_bindings if _overlaps_in(b, off)]
                    in_slots = [idx for idx, b, off in d_orig.buffer_bindings if b.handle == in_h and (b.base_offset + int(off)) == in_abs_start]
                    if len(in_slots) != 1 or in_overlap_slots != in_slots:
                        continue
                    md_in = dict(op_c.tile_program.metadata)
                    md_in["coherent_in_va"] = True
                    eff_in_prog = replace(op_c.tile_program, metadata=tuple(md_in.items()))
                    try:
                        coh_in_art = EMITTERS[op_c.lowering_isa](eff_in_prog, op_c.plan, self.node_arch)
                        if coh_in_art.metallib_bytes is None or not coh_in_art.kernel_names:
                            continue
                        lc0 = coh_in_art.launch_contracts[0]
                        if not lc0.arg_schema or lc0.arg_schema[0] != ("buf_r", "i64", "X"):
                            continue
                        coh_in_pmap = self._load_pipelines(coh_in_art.metallib_bytes, coh_in_art.kernel_names, coh_in_art.isa.value)
                        coh_in_ds = _APPLE_DISPATCH_BUILDERS[op_c.lowering_isa](op_c, coh_in_art, eff_in_prog, coh_in_pmap, self._mega_dispatch_ctx)
                        if len(coh_in_ds) != 1 or coh_in_ds[0].pipeline is None:
                            continue
                        d_ci = coh_in_ds[0]
                        ci_overlap_slots = [idx for idx, b, off in d_ci.buffer_bindings if _overlaps_in(b, off)]
                        ci_slots = [idx for idx, b, off in d_ci.buffer_bindings if b.handle == in_h and (b.base_offset + int(off)) == in_abs_start]
                        if len(ci_slots) != 1 or ci_overlap_slots != ci_slots:
                            continue
                        icb_dispatches[di] = replace(
                            d_ci,
                            stream_id=d_orig.stream_id,
                            needs_barrier_before=d_orig.needs_barrier_before,
                        )
                        direct_in_va_specs.append((in_i, di, ci_slots[0]))
                    except Exception:
                        continue
                for oi, sp in enumerate(self._output_specs):
                    onm = sp.name
                    if sp.binding.nbytes < 4096 or (sp.binding.nbytes & 3) != 0 or sp.dtype != torch.bfloat16:
                        continue
                    if onm in consumed_edges or onm in wb_edges or onm in in_edge_set:
                        continue
                    prods = op_by_out.get(onm, ())
                    if len(prods) != 1:
                        continue
                    op_p = prods[0]
                    if (
                        op_p.lowering_isa is not LoweringISA.APPLE_NAX
                        or op_p.plan is None
                        or op_p.tile_program is None
                        or not op_p.out_state.is_bf16
                        or is_transfer_solved_op(op_p)
                    ):
                        continue
                    d_idxs = disp_idx_by_op.get(op_p.op_id) or []
                    if len(d_idxs) not in (1, 2):
                        continue
                    di = d_idxs[-1]
                    d_orig = icb_dispatches[di]
                    if d_orig.pipeline is None or d_orig.blit_step is not None or d_orig.gen_buffer_bindings:
                        continue
                    target_buf, target_off = sp.binding.buf, sp.binding.offset
                    out_slots = [idx for idx, b, off in d_orig.buffer_bindings if b is target_buf and off == target_off]
                    if len(out_slots) != 1:
                        continue
                    md_d = dict(op_p.tile_program.metadata)
                    md_d["coherent_out"] = True
                    eff_prog = replace(op_p.tile_program, metadata=tuple(md_d.items()))
                    try:
                        coh_art = EMITTERS[op_p.lowering_isa](eff_prog, op_p.plan, self.node_arch)
                        if coh_art.metallib_bytes is None or not coh_art.kernel_names:
                            continue
                        coh_pmap = self._load_pipelines(coh_art.metallib_bytes, coh_art.kernel_names, coh_art.isa.value)
                        coh_ds = _APPLE_DISPATCH_BUILDERS[op_p.lowering_isa](op_p, coh_art, eff_prog, coh_pmap, self._mega_dispatch_ctx)
                        if len(coh_ds) != len(d_idxs) or coh_ds[-1].pipeline is None:
                            continue
                        d_coh = coh_ds[-1]
                        coh_out_slots = [idx for idx, b, off in d_coh.buffer_bindings if b is target_buf and off == target_off]
                        if len(coh_out_slots) != 1:
                            continue
                        c_slot = coh_out_slots[0]
                        gen_binds = tuple(
                            tuple(
                                (idx, eff_out_bufs[s][oi], 0) if idx == c_slot else (idx, b, off)
                                for idx, b, off in d_coh.buffer_bindings
                            )
                            for s in range(self._gen_slots)
                        )
                        icb_dispatches[di] = replace(
                            d_coh,
                            stream_id=d_orig.stream_id,
                            needs_barrier_before=d_orig.needs_barrier_before,
                            buffer_bindings=gen_binds[0],
                            gen_buffer_bindings=gen_binds,
                        )
                        direct_out_indices.add(oi)
                    except Exception:
                        continue
            def _populate_native_graph(
                target_g: int,
                dispatches_in: Sequence[_MetalKernelDispatch],
                dir_in_specs: Sequence[tuple[int, int, int]],
                dir_out_idx: set[int],
            ) -> None:
                for i, (_nm, dst_b) in enumerate(self._input_bindings):
                    rb = (vp * self._gen_slots)(*(eff_in_bufs[s][i].handle for s in range(self._gen_slots)))
                    ro = (u64 * self._gen_slots)(*(eff_in_bufs[s][i].base_offset for s in range(self._gen_slots)))
                    rp = (vp * self._gen_slots)(*(eff_in_bufs[s][i].ptr for s in range(self._gen_slots)))
                    if lib.mesh_metal_graph_add_input_binding(target_g, dst_b.buf.handle, dst_b.buf.base_offset + dst_b.offset, dst_b.buf.ptr + dst_b.offset, dst_b.nbytes, rb, ro, rp) != 0:
                        raise RuntimeError("mesh_metal_graph_add_input_binding failed")
                for i, sp in enumerate(self._output_specs):
                    rb = (vp * self._gen_slots)(*(eff_out_bufs[s][i].handle for s in range(self._gen_slots)))
                    ro = (u64 * self._gen_slots)(*(eff_out_bufs[s][i].base_offset for s in range(self._gen_slots)))
                    out_nb = 0 if i in dir_out_idx else sp.binding.nbytes
                    if lib.mesh_metal_graph_add_output_binding(target_g, sp.binding.buf.handle, sp.binding.buf.base_offset + sp.binding.offset, out_nb, rb, ro) != 0:
                        raise RuntimeError("mesh_metal_graph_add_output_binding failed")
                for wb in self._writebacks:
                    if lib.mesh_metal_graph_add_writeback(target_g, wb.src_buf.handle, wb.src_buf.base_offset + wb.src_offset, wb.dst_buf.handle, wb.dst_buf.base_offset + wb.dst_offset, wb.size) != 0:
                        raise RuntimeError("mesh_metal_graph_add_writeback failed")
                for d_idx, d in enumerate(dispatches_in):
                    s_idx = sid_to_idx[d.stream_id]
                    if d.blit_step is not None:
                        bs = d.blit_step
                        if bs.size <= 0 or (bs.src_buf is bs.dst_buf and bs.src_offset == bs.dst_offset):
                            continue
                        step_i = int(lib.mesh_metal_graph_add_blit_step(target_g, s_idx, bs.src_buf.handle, bs.src_buf.base_offset + bs.src_offset, bs.dst_buf.handle, bs.dst_buf.base_offset + bs.dst_offset, bs.size))
                    else:
                        if d.pipeline is None:
                            raise RuntimeError(f"Dispatch {d.op_id!r} missing pipeline")
                        slot_binds = [d.gen_buffer_bindings[s] if d.gen_buffer_bindings else d.buffer_bindings for s in range(self._gen_slots)]
                        nb = len(slot_binds[0])
                        if any(len(sb) != nb for sb in slot_binds):
                            raise RuntimeError(f"Dispatch {d.op_id!r} has mismatched per-slot binding counts")
                        total_b = self._gen_slots * nb
                        bptrs = (vp * max(1, total_b))(*(b.handle for sb in slot_binds for _idx, b, _off in sb)) if total_b else None
                        boffs = (u64 * max(1, total_b))(*(b.base_offset + int(off) for sb in slot_binds for _idx, b, off in sb)) if total_b else None
                        bslots = (u32 * max(1, total_b))(*(int(idx) for sb in slot_binds for idx, _b, _off in sb)) if total_b else None
                        nc = len(d.const_bindings)
                        c_keep = [ctypes.create_string_buffer(raw, len(raw)) for _idx, raw in d.const_bindings]
                        cptrs = (vp * max(1, nc))(*(ctypes.cast(cb, vp) for cb in c_keep)) if nc else None
                        clens = (u64 * max(1, nc))(*(len(raw) for _idx, raw in d.const_bindings)) if nc else None
                        cslots = (u32 * max(1, nc))(*(int(idx) for idx, _raw in d.const_bindings)) if nc else None
                        is_ind = 1 if d.indirect_buffer is not None else 0
                        ind_h = d.indirect_buffer.handle if d.indirect_buffer is not None else None
                        ind_off = (d.indirect_buffer.base_offset + int(d.indirect_offset_bytes)) if d.indirect_buffer is not None else 0
                        gx, gy, gz = (max(1, int(v)) for v in d.grid)
                        tx, ty, tz = (max(1, int(v)) for v in d.threadgroup)
                        step_i = int(lib.mesh_metal_graph_add_dispatch_step(
                            target_g, s_idx, int(d.needs_barrier_before), d.pipeline.handle,
                            gx, gy, gz, tx, ty, tz, is_ind, ind_h, ind_off,
                            nb, bptrs, boffs, bslots, nc, cptrs, clens, cslots,
                        ))
                    if step_i < 0:
                        raise RuntimeError(f"Failed adding native Metal graph step {d.op_id!r}")
                    for in_i, di_tgt, ci_sl in dir_in_specs:
                        if di_tgt == d_idx:
                            lib.mesh_metal_graph_set_input_direct_va_step(target_g, in_i, step_i, ci_sl)
                    if self._has_multi_stream:
                        waits = self._stream_wait_before.get(d_idx, ())
                        sig = self._stream_signal_after.get(d_idx)
                        if waits or sig is not None:
                            nw = len(waits)
                            ws = (ci * max(1, nw))(*(sid_to_idx[src_sid] for src_sid, _ev in waits)) if nw else None
                            we = (u64 * max(1, nw))(*(int(ev) for _src_sid, ev in waits)) if nw else None
                            if lib.mesh_metal_graph_set_stream_sync(target_g, step_i, nw, ws, we, 1 if sig is not None else 0, int(sig or 0)) != 0:
                                raise RuntimeError(f"mesh_metal_graph_set_stream_sync failed for {d.op_id!r}")
                if self._has_multi_stream:
                    strides = (u64 * n_streams)(*(int(self._stream_ev_stride.get(sid, 0)) for sid in all_sids))
                    dones = (u64 * n_streams)(*(int(self._stream_done_ev.get(sid, 0)) for sid in all_sids))
                    if lib.mesh_metal_graph_set_stream_strides(target_g, strides, dones) != 0:
                        raise RuntimeError("mesh_metal_graph_set_stream_strides failed")

            _populate_native_graph(g_ptr, icb_dispatches, direct_in_va_specs, direct_out_indices)
            req_code = {
                ExecutionTransport.PERSISTENT_ICB: 0,
                ExecutionTransport.DIRECT_CB: 1,
                ExecutionTransport.PERSISTENT_MEGAKERNEL: 2,
            }[requested]
            fin_rc = int(lib.mesh_metal_graph_finalize_with_plan(g_ptr, req_code, win_steps))
            act = int(lib.mesh_metal_graph_active_transport(g_ptr)) if fin_rc == 0 else -1
            if (direct_in_va_specs or direct_out_indices) and (fin_rc != 0 or act != 0):
                # ICB was declined/failed after specializing VA-deref/direct-out steps: rebuild clean DIRECT_CB graph.
                lib.mesh_metal_graph_destroy(g_ptr)
                g_ptr = int(lib.mesh_metal_graph_create(
                    self.device.device_handle, self.device.queue_handle, self._gen_slots, n_streams,
                    q_arr, ev_arr, self._step_event.handle if self._step_event is not None else None,
                ) or 0)
                if not g_ptr:
                    self._active_transport = ExecutionTransport.HOST_SEGMENTED
                    return
                for res_src in (self.device.mesh0_extent_resources, self._direct_ring.rx_resident_resources if self._direct_ring is not None else None):
                    if res_src is not None:
                        res_arr, count = res_src
                        for ri in range(int(count)):
                            if h := int(res_arr[ri] or 0):
                                lib.mesh_metal_graph_add_resident(g_ptr, h)
                _populate_native_graph(g_ptr, self._dispatches, (), set())
                fin_rc = int(lib.mesh_metal_graph_finalize_with_plan(g_ptr, 1, win_steps))
                act = int(lib.mesh_metal_graph_active_transport(g_ptr)) if fin_rc == 0 else -1
            if fin_rc != 0:
                lib.mesh_metal_graph_destroy(g_ptr)
                self._active_transport = ExecutionTransport.HOST_SEGMENTED
                return
            self._active_transport = {
                0: ExecutionTransport.PERSISTENT_ICB,
                1: ExecutionTransport.DIRECT_CB,
                2: ExecutionTransport.PERSISTENT_MEGAKERNEL,
            }[act]
            if self._active_transport is ExecutionTransport.PERSISTENT_MEGAKERNEL and mega_art is not None:
                self._mega_artifact = mega_art
                edges = self.solved_tile_graph.edges
                if mega_in_bufs is not None:
                    self._gen_input_bufs = mega_in_bufs
                    self._gen_input_views = tuple(
                        tuple(ib.as_tensor(tuple(int(d) for d in edges[nm].shape) if edges[nm].shape else (b.nbytes,), edge_torch_dtype(edges[nm].state), 0) for (nm, b), ib in zip(self._input_bindings, mega_in_bufs[g]))
                        for g in range(self._gen_slots)
                    )
                if mega_out_bufs is not None:
                    self._gen_output_bufs = mega_out_bufs
                    self._gen_output_views = tuple(tuple(ob.as_tensor(sp.shape, sp.dtype, 0) for sp, ob in zip(self._output_specs, mega_out_bufs[g])) for g in range(self._gen_slots))
                    self._gen_output_rets = tuple(None if not vs else (vs[0] if len(vs) == 1 else vs) for vs in self._gen_output_views)
            if self._direct_ring is not None and self._active_transport is ExecutionTransport.PERSISTENT_ICB:
                self._direct_ring._register_native_ring_patches(lib, g_ptr)
            self._native_lib, self._native_graph, self._native_mtl_ver = lib, g_ptr, mtl_ver
        except Exception:
            lib.mesh_metal_graph_destroy(g_ptr)
            raise

    def _build_fast_replay(self) -> None:
        """Pre-flatten ObjC handles & `MTLSize` structs per generation for zero-overhead `submit_step` (single & multi-stream)."""
        replay_by_g: list[tuple[Any, ...]] = []
        for g in range(self._gen_slots):
            steps: list[Any] = []
            for d_idx, d in enumerate(self._dispatches):
                if d.blit_step is not None:
                    bs = d.blit_step
                    if bs.size > 0 and (bs.src_buf is not bs.dst_buf or bs.src_offset != bs.dst_offset):
                        steps.append(("blit", d_idx, d.stream_id, bs.src_buf, bs.src_offset, bs.dst_buf, bs.dst_offset, bs.size))
                elif d.host_fn is not None:
                    steps.append(("host", d_idx, d.stream_id, d.host_fn))
                else:
                    if d.pipeline is None:
                        raise RuntimeError(f"Dispatch {d.op_id!r} missing pipeline and host_fn")
                    binds = d.gen_buffer_bindings[g] if d.gen_buffer_bindings else d.buffer_bindings
                    flat_b = tuple((b.handle, b.base_offset + int(off), int(idx)) for idx, b, off in binds)
                    flat_c = tuple((ctypes.cast(ctypes.create_string_buffer(raw, len(raw)), ctypes.c_void_p), len(raw), int(idx), raw) for idx, raw in d.const_bindings)
                    tg_sz = MTLSize(*(max(1, int(x)) for x in d.threadgroup))
                    if d.indirect_buffer is not None:
                        steps.append(("ind", d_idx, d.stream_id, d.needs_barrier_before, d.pipeline.handle, flat_b, flat_c, d.indirect_buffer.handle, d.indirect_buffer.base_offset + int(d.indirect_offset_bytes), tg_sz))
                    else:
                        steps.append(("disp", d_idx, d.stream_id, d.needs_barrier_before, d.pipeline.handle, flat_b, flat_c, MTLSize(*(max(1, int(x)) for x in d.grid)), tg_sz))
            replay_by_g.append(tuple(steps))
        self._fast_replay = tuple(replay_by_g)

    def _apply_sync_edges(self, sync_edges: Sequence[SyncEdge], dispatches: list[_MetalKernelDispatch], op_span: Mapping[str, tuple[int, int]], op_is_xfer: Mapping[str, bool]) -> None:
        for se in sync_edges:
            if se.sync_domain is SyncDomainKind.CUDA_IPC_EVENT:
                raise SyncTypestateError(f"CUDA-only SyncEdge domain {se.sync_domain.value!r} cannot execute on Metal runtime ({se.src_op_id!r} -> {se.dst_op_id!r})")
            if (se.is_cross_rank or se.sync_domain is SyncDomainKind.RDMA_DMA_COMPLETION) and self.world_size > 1 and not (op_is_xfer.get(se.src_op_id, False) or op_is_xfer.get(se.dst_op_id, False)):
                raise SyncTypestateError(f"Cross-rank SyncEdge ({se.src_op_id!r} -> {se.dst_op_id!r}, domain={se.sync_domain.value!r}) has no transfer/RDMA endpoint for world_size={self.world_size}")
            if (ss := op_span.get(se.src_op_id)) is not None and (ds := op_span.get(se.dst_op_id)) is not None:
                if ss[1] >= ds[0]:
                    raise SyncTypestateError(f"SyncEdge ({se.src_op_id!r} -> {se.dst_op_id!r}) violates Metal serial dispatch order ({ss[1]} >= {ds[0]})")
                if (se.is_cross_engine or se.sync_domain is SyncDomainKind.HOST_ENGINE_FENCE) and dispatches[ds[0]].host_fn is None and dispatches[ds[0]].blit_step is None:
                    dispatches[ds[0]] = replace(dispatches[ds[0]], needs_barrier_before=True)

    def _plan_multi_stream_schedule(self, solved: SolvedTileGraph, dispatches: Sequence[_MetalKernelDispatch], op_span: Mapping[str, tuple[int, int]]) -> None:
        sec = sorted({d.stream_id for d in dispatches if d.stream_id > 0})
        if not sec:
            self._has_multi_stream = False
            return
        self._has_multi_stream = True
        self._secondary_streams = tuple(sec)
        all_sids = (0, *sec)
        self._stream_events = {sid: self.device.new_shared_event() for sid in all_sids}
        edge_prod = {oe: op.op_id for op in solved.ops for oe in op.out_edges}
        spans = {owner: (ids[0], ids[-1]) for owner, ids in _dispatch_indices_by_op(dispatches).items()}
        for oid, span in op_span.items():
            spans.setdefault(oid, span)
        q_rel_pairs = {(src_q, dst_q) for dst_q, src_q, _g in (getattr(self._execution_schedule, "quotient_release_deps", ()) or ())}
        cross_pairs: list[tuple[int, int]] = []
        seen_pairs: set[tuple[int, int]] = set()
        def _add_dep(src_op: str, dst_op: str) -> None:
            if (src_op, dst_op) in q_rel_pairs:
                # Quotient-epoch per-group doorbell release handles producer->consumer sync
                # (matches price_quotient_epoch_makespan without blocking on producer's final dispatch).
                return
            if src_op not in spans or dst_op not in spans:
                return
            si, di = spans[src_op][1], spans[dst_op][0]
            if si < di and dispatches[si].stream_id != dispatches[di].stream_id and (si, di) not in seen_pairs:
                seen_pairs.add((si, di))
                cross_pairs.append((si, di))
        for op in solved.ops:
            for ie in op.in_edges:
                if (src_op := edge_prod.get(ie)) is not None:
                    _add_dep(src_op, op.op_id)
        for se in solved.sync_edges:
            _add_dep(se.src_op_id, se.dst_op_id)
        next_ev: dict[int, int] = {0: 2, **{sid: 1 for sid in sec}}
        sig_map: dict[int, int] = {}
        wait_map: dict[int, list[tuple[int, int]]] = {}
        for si, di in cross_pairs:
            src_sid = dispatches[si].stream_id
            if si not in sig_map:
                sig_map[si] = next_ev[src_sid]
                next_ev[src_sid] += 1
            wait_map.setdefault(di, []).append((src_sid, sig_map[si]))
        done_map: dict[int, int] = {}
        for sid in sec:
            done_map[sid] = next_ev[sid]
            next_ev[sid] += 1
        self._stream_signal_after = sig_map
        self._stream_wait_before = {k: tuple(v) for k, v in wait_map.items()}
        self._stream_done_ev = done_map
        self._stream_ev_stride = next_ev

    def _load_pipelines(self, blob: bytes, kernel_names: Sequence[str], toolchain_hash: str) -> dict[str, MetalPipeline]:
        pmap = self.device.compile_metallib_pipelines(blob, kernel_names, target_arch=self.node_arch.sku_id, toolchain_hash=toolchain_hash)
        self._pipelines.extend(pmap.values())
        return pmap

    def _init_direct_ring(self, node: NodeArch, graph_sig: str, total_crossings: int) -> Any:
        from .metal_direct_ring import Mesh0AotSession
        from .page_table_ir import bind_op_slabs
        self._direct_ring = Mesh0AotSession(
            self.device, rank=self.rank, world_size=self.world_size, comm_id=self._comm_id,
            graph_sig=graph_sig, gpu_cores=max(8, int(node.total_cus)), gen_slots=self._gen_slots,
            total_crossings=total_crossings,
            op_slabs=bind_op_slabs(self.solved_tile_graph.slab_lifetimes, self.program_id, self._layout_slab_offsets),
            page_table_buf=self.shared_page_table_buf,
        )
        return self._direct_ring

    def _ensure_direct_ring_session(self) -> Any:
        if self._direct_ring is None:
            sig = "|".join(f"{op.op_id}:{op.op_kind}:{op.in_edges}:{op.out_edges}" for op in self.solved_tile_graph.ops)
            return self._init_direct_ring(self.node_arch, sig, max(1, sum(1 for op in self.solved_tile_graph.ops if is_transfer_solved_op(op))))
        return self._direct_ring

    def _emit_aot_crossing(
        self, session: Any, crossing: Any, *, op_id: str, isa: LoweringISA, role_tag: str, dtype_str: str,
        monoid_kind: MonoidKind, wire_codec: CodecExpr, tx_buf: MetalBuffer, tx_off: int, dst_buf: MetalBuffer, dst_off: int,
        local_cached: bool, sharded_tx: bool, chain_pub: bool, emit_kick: bool, emit_await: bool, await_grid_x: int,
        local_in_buf: MetalBuffer | None = None, local_in_off: int = 0, out_basis: str = "id",
        out_scale_buf: MetalBuffer | None = None, out_scale_off: int = 0,
        wait_local_done: bool = False, fuse_residual: bool = False, fuse_rmsnorm: bool = False,
        rmsnorm_cols: int = 0, rmsnorm_eps: float = 1e-6, has_res_out: bool = False,
        res_in_buf: MetalBuffer | None = None, res_in_off: int = 0,
        norm_gamma_buf: MetalBuffer | None = None, norm_gamma_off: int = 0,
        res_out_buf: MetalBuffer | None = None, res_out_off: int = 0,
        combine_ir: Any = None, carrier_vec_len: int = 0,
    ) -> list[_MetalKernelDispatch]:
        from .abi_schema import is_compressed_wire_codec
        from .algebra import (
            MAX_COMBINE_IR, MIN_COMBINE_IR, OVERWRITE_COMBINE_IR, SUM_COMBINE_IR,
            MonoidCombineIR,
        )
        from .metal_direct_ring import build_transfer_bindings, compile_mesh0_aot_collective_metallib
        cs_rows = int(crossing.rows) if (getattr(crossing, "strip_axis", "row") == "col" and int(getattr(crossing, "rows", 1)) > 1 and int(getattr(crossing, "strip_count", 1)) > 1) else 1
        cs_n = int(crossing.cols) if cs_rows > 1 else 0
        eff_vec_len = int(carrier_vec_len) if int(carrier_vec_len) > 0 else int(getattr(crossing, "cols", 0) or 0)
        is_gen_monoid = (
            (isinstance(combine_ir, MonoidCombineIR) and combine_ir not in (SUM_COMBINE_IR, MAX_COMBINE_IR, MIN_COMBINE_IR, OVERWRITE_COMBINE_IR))
            or monoid_kind not in (MonoidKind.SUM, MonoidKind.MAX, MonoidKind.MIN, MonoidKind.OVERWRITE)
        )
        blob, (kick_nm, fold_nm) = compile_mesh0_aot_collective_metallib(
            air_capability_for_node(self.node_arch), dtype=dtype_str, monoid_kind=monoid_kind,
            await_mode=crossing.await_mode, n_peers=crossing.n_peers, local_cached=local_cached,
            sharded_tx=sharded_tx, chain_pub=chain_pub, wire_codec=wire_codec, out_basis=out_basis,
            sync_contract=getattr(crossing, "sync_contract", None),
            wait_local_done=wait_local_done, fuse_residual=fuse_residual, fuse_rmsnorm=fuse_rmsnorm,
            rmsnorm_cols=rmsnorm_cols, rmsnorm_eps=rmsnorm_eps, has_res_out=has_res_out,
            col_strip_rows=cs_rows, col_strip_n=cs_n,
            combine_ir=combine_ir, carrier_vec_len=eff_vec_len,
        )
        pmap = self._load_pipelines(blob, (kick_nm, fold_nm), "mesh0_aot_v3")
        kick_gen, fold_gen = build_transfer_bindings(
            session, crossing, in_buf=tx_buf, in_off=tx_off, out_buf=dst_buf, out_off=dst_off,
            local_cached=local_cached, chain_pub=chain_pub, local_in_buf=local_in_buf, local_in_off=local_in_off,
            out_scale_buf=out_scale_buf, out_scale_off=out_scale_off, wait_local_done=wait_local_done,
            res_in_buf=res_in_buf, res_in_off=res_in_off, norm_gamma_buf=norm_gamma_buf,
            norm_gamma_off=norm_gamma_off, res_out_buf=res_out_buf, res_out_off=res_out_off,
        )
        kick_tg_x = 256 if is_compressed_wire_codec(wire_codec) else 32
        fold_tg_x = 256 if (is_compressed_wire_codec(wire_codec) or fuse_rmsnorm) else 32
        eff_aw_gx = max(1, int(crossing.rows)) if (fuse_rmsnorm or is_gen_monoid) else await_grid_x
        return [
            *([_MetalKernelDispatch(f"{op_id}__stage_kick", isa, pmap[kick_nm], (crossing.tx_pages, 1, 1), (kick_tg_x, 1, 1), kick_gen[0], label=f"aot_stage_kick_{role_tag}", dispatch_kind=DispatchKind.COLLECTIVE, gen_buffer_bindings=kick_gen)] if emit_kick else ()),
            *([_MetalKernelDispatch(f"{op_id}__await_fold", isa, pmap[fold_nm], (eff_aw_gx, 1, 1), (fold_tg_x, 1, 1), fold_gen[0], label=f"aot_await_{role_tag}{'_norm' if fuse_rmsnorm else ('_res' if fuse_residual else '')}", dispatch_kind=DispatchKind.COLLECTIVE, gen_buffer_bindings=fold_gen, self_sync_prev=bool(wait_local_done and not emit_kick))] if emit_await else ()),
        ]

    def _patch_producer_publish(self, dispatches: list[_MetalKernelDispatch], p_idx: int, p_op: SolvedTileOp, ctx: _DispatchContext, session: Any, crossing: Any, *, is_chained: bool) -> None:
        p_disp = dispatches[p_idx]
        prev_gens = p_disp.gen_buffer_bindings or (p_disp.buffer_bindings,) * self._gen_slots
        gen_binds: list[tuple[tuple[int, MetalBuffer, int], ...]] = []
        for g in range(self._gen_slots):
            if is_chained or not p_disp.arg_schema:
                y_slot, p0 = (2, 6) if is_chained else (len(p_op.in_edges), len(p_op.in_edges) + 1)
                nb = [(i, b, off) for i, b, off in (prev_gens[g] if is_chained else p_disp.buffer_bindings) if i not in (y_slot, p0, p0 + 1, p0 + 2)]
                nb.extend(((y_slot, crossing.tx_bufs[g], 0), (p0, session.gpu_ring_buf, session.gpu_ring_bias), (p0 + 1, crossing.pub_done_bufs[g], 0), (p0 + 2, crossing.pub_cfg_bufs[g], 0)))
                nb.sort(key=lambda t: t[0])
                gb: tuple[tuple[int, MetalBuffer, int], ...] = tuple(nb)
            else:
                ov: dict[str, _BufBinding] = {"Y": _BufBinding(crossing.tx_bufs[g], 0, crossing.tx_bufs[g].nbytes), "O": _BufBinding(crossing.tx_bufs[g], 0, crossing.tx_bufs[g].nbytes), "pub_ring": _BufBinding(session.gpu_ring_buf, session.gpu_ring_bias, session.gpu_ring_buf.nbytes), "pub_done": _BufBinding(crossing.pub_done_bufs[g], 0, crossing.pub_done_bufs[g].nbytes), "pub_cfg": _BufBinding(crossing.pub_cfg_bufs[g], 0, crossing.pub_cfg_bufs[g].nbytes)}
                b_by_idx, slot = {idx: (buf, off) for idx, buf, off in p_disp.buffer_bindings}, 0
                for ak, _aty, anm in p_disp.arg_schema:
                    if ak in ("buf_r", "buf_w", "buf_rw", "const_f32"):
                        if anm == "PARTIAL" and slot in b_by_idx:
                            ov["PARTIAL"] = _BufBinding(b_by_idx[slot][0], b_by_idx[slot][1], b_by_idx[slot][0].nbytes - b_by_idx[slot][1])
                        slot += 1
                gb = ctx.bind_from_arg_schema(p_op, p_disp.arg_schema, streams=p_disp.stream_bindings, high_stratum=p_disp.high_stratum, named_overrides=ov)
            gen_binds.append(gb)
        dispatches[p_idx] = replace(p_disp, buffer_bindings=gen_binds[0], gen_buffer_bindings=tuple(gen_binds))

    def _compile_transfer_op(self, op: SolvedTileOp, ctx: _DispatchContext, dispatches: list[_MetalKernelDispatch], op_pos: dict[str, tuple[int, SolvedTileOp]], receipt: Any, *, epilogue_fusion: CrossingEpilogueFusion | None = None) -> tuple[list[_MetalKernelDispatch], TileTransferEdge]:
        if not op.in_edges or not op.out_edges:
            raise ValueError(f"Transfer op {op.op_id!r} requires input and output edges")
        in_b, out_b = ctx.edge_binding(op.in_edges[0]), ctx.edge_binding(op.out_edges[0])
        ck, mk, _wspec, edge = extract_transfer_spec(op, ctx.solved, rank=self.rank, world_size=self.world_size)
        if self.world_size == 1:
            discharge_transfer_receipt(receipt, op.op_id, world_size=1)
            if in_b.buf is out_b.buf and in_b.offset == out_b.offset:
                return ([], edge)
            return ([_MetalKernelDispatch(op.op_id, op.lowering_isa, None, (1, 1, 1), (1, 1, 1), ((0, in_b.buf, in_b.offset), (1, out_b.buf, out_b.offset)), blit_step=_MetalBlitStep(in_b.buf, in_b.offset, out_b.buf, out_b.offset, min(in_b.nbytes, out_b.nbytes)), label=f"transfer_{ck}_blit")], edge)
        op_attrs = op.attrs
        tp_mon = getattr(getattr(op, "tile_program", None), "monoid", None)
        tx_combine_ir = (
            getattr(edge, "combine_ir", None)
            or op_attrs.combine_ir
            or (getattr(tp_mon, "resolved_combine_ir", None) if tp_mon is not None else None)
        )
        tx_vec_len = int((op_attrs.carrier_vec_len if op_attrs.carrier_vec_len is not None else 0) or 0)
        cexec, raw_wc = discharge_transfer_receipt(receipt, op.op_id, world_size=self.world_size)
        dtype_str = "fp32" if edge_torch_dtype(op.in_state) == torch.float32 else "bf16"
        elem_b = edge_torch_dtype(op.in_state).itemsize
        cexec, active_ranks = apply_discharged_transfer_plans(
            cexec, rank=self.rank, world_size=self.world_size,
            total_rows=max(1, int(getattr(edge, "num_rows", 1) or 1)),
            row_bytes=max(elem_b, int(getattr(edge, "row_elems", 1) or 1) * elem_b),
        )
        if active_ranks is not None and self.rank not in active_ranks:
            if in_b.buf is out_b.buf and in_b.offset == out_b.offset:
                return ([], edge)
            return ([_MetalKernelDispatch(op.op_id, op.lowering_isa, None, (1, 1, 1), (1, 1, 1), ((0, in_b.buf, in_b.offset), (1, out_b.buf, out_b.offset)), blit_step=_MetalBlitStep(in_b.buf, in_b.offset, out_b.buf, out_b.offset, min(in_b.nbytes, out_b.nbytes)), label=f"transfer_{ck}_inactive_rank_blit")], edge)
        dx_tr = getattr(cexec, "discharged_crossing_transport", None)
        dx_mode = str(
            getattr(dx_tr, "transport_kind", None)
            or getattr(dx_tr, "mode", None)
            or (dx_tr if isinstance(dx_tr, str) else "")
            or ""
        ).strip().lower()
        dx_wc = getattr(dx_tr, "wire_codec", None)
        dx_force_staged = dx_mode in ("staged", "ring_staged", "staged_publish", "unfused")
        wire_codec = dx_wc or raw_wc or ATOM_WIRE_BF16
        if not getattr(cexec, "stages", ()):
            raise RuntimeError(f"CollectiveExecutionPlan for {op.op_id!r} has 0 stages")
        session = self._ensure_direct_ring_session()
        out_is_fwht64_i8 = bool(op.out_state.is_fwht64 and op.out_state.is_i8)
        out_is_fwht64_bf16 = bool(op.out_state.is_fwht64 and op.out_state.is_bf16)
        in_se, out_se = ctx.solved.edges.get(op.in_edges[0]), ctx.solved.edges.get(op.out_edges[0])
        logical_elems = max(1, int(out_se.num_elems) if (ck == CollectiveAlgebra.REDUCESCATTER and out_se is not None) else (int(in_se.num_elems) if in_se is not None else (min(in_b.nbytes, out_b.nbytes) // elem_b)))
        out_sc_b: _BufBinding | None = None
        if out_is_fwht64_i8:
            sc_nm = op.out_edges[1] if len(op.out_edges) >= 2 else f"{op.out_edges[0]}__row_scale"
            out_sc_b = ctx.edge_binding(sc_nm)
        from .abi_schema import is_compressed_wire_codec
        def _fwht_exit(wc_s: CodecExpr, allow: bool) -> tuple[bool, str, bool]:
            is_c = is_compressed_wire_codec(wc_s)
            fi8 = bool(allow and out_is_fwht64_i8 and is_c and out_sc_b is not None)
            fbf = bool(allow and out_is_fwht64_bf16 and is_c)
            return is_c, ("fwht64_i8" if fi8 else ("fwht64_bf16" if fbf else "id")), fi8

        ef = epilogue_fusion
        ef_res_in = ctx.edge_binding(ef.res_in_edge) if (ef is not None and ef.res_in_edge) else None
        ef_norm_g = ctx.edge_binding(ef.norm_gamma_edge) if (ef is not None and ef.norm_gamma_edge) else None
        ef_res_out = ctx.edge_binding(ef.res_out_edge) if (ef is not None and ef.emit_res_out and ef.res_out_edge) else None
        ef_dst_b = ctx.edge_binding(ef.out_edge) if ef is not None else out_b

        if len(cexec.stages) > 1:
            row_bytes, out_d = max(elem_b, int(cexec.row_bytes)), list[_MetalKernelDispatch]()
            n_st = len(cexec.stages)
            fused0_id = None if dx_force_staged else (self._fused_producer_map.get(op.op_id) if ck in (CollectiveAlgebra.ALLREDUCE, CollectiveAlgebra.BROADCAST, CollectiveAlgebra.P2P) else None)
            st_crossings: list[Any] = []
            st_meta: list[tuple[Any, str, int, int, int, str, bool]] = []
            for st_i, st in enumerate(cexec.stages):
                st_id, sh_bytes = f"{op.op_id}__s{st.stage_idx}_{st.role}", max(elem_b, int(st.shard_bytes))
                rx_off_b, tx_off_b = int(st.row_offset) * row_bytes, int(st.tx_row_offset) * row_bytes
                st_wc = dx_wc or st.wire_codec or wire_codec
                st_eff = replace(st, wire_codec=st_wc) if (dx_wc and st.wire_codec != st_wc) else st
                use_f0 = bool(st_i == 0 and getattr(st_eff, "producer_fused", False) and fused0_id is not None and fused0_id in op_pos and tx_off_b == 0 and sh_bytes == in_b.nbytes)
                if use_f0 and fused0_id is not None:
                    p_idx0, p_op0 = op_pos[fused0_id]
                    p_d0 = dispatches[p_idx0]
                    rm0 = p_d0.isa in (LoweringISA.APPLE_NAX, LoweringISA.APPLE_SIMT)
                    gx0, gy0 = (int(p_d0.grid[0]), int(p_d0.grid[1])) if rm0 else (int(p_d0.grid[1]), int(p_d0.grid[0]))
                    cr = session.register_crossing(owner_op_id=op.op_id, op_id=st_id, stage_plan=st_eff, fused_producer_op_id=fused0_id, total_elems=max(1, sh_bytes // elem_b), dtype_str=dtype_str, monoid_kind=mk, grid_x=gx0, grid_y=gy0, in_bytes=sh_bytes, out_bytes=sh_bytes, participants=cexec.participants)
                    self._patch_producer_publish(dispatches, p_idx0, p_op0, ctx, session, cr, is_chained=False)
                else:
                    cr = session.register_crossing(owner_op_id=op.op_id, op_id=st_id, stage_plan=st_eff, fused_producer_op_id=None, total_elems=max(1, sh_bytes // elem_b), dtype_str=dtype_str, monoid_kind=mk, grid_x=int(st_eff.shard_pages), grid_y=1, in_bytes=sh_bytes, out_bytes=sh_bytes, participants=cexec.participants)
                st_crossings.append(cr)
                st_meta.append((st, st_id, sh_bytes, rx_off_b, tx_off_b, st_wc, use_f0))
            chain_next = {st_i: int(st.chain_to_stage) for st_i, st in enumerate(cexec.stages) if 0 <= int(getattr(st, "chain_to_stage", -1)) < n_st}
            chained_from = set(chain_next.values())
            for st_i in range(n_st):
                st, st_id, sh_bytes, rx_off_b, tx_off_b, st_wc, use_f0 = st_meta[st_i]
                crossing = st_crossings[st_i]
                if crossing.await_mode == AwaitMode.NOOP and not crossing.has_tx:
                    continue
                is_ag = st.role in (StageRole.ALL_GATHER, StageRole.PACKED_TREE_BCAST) or int(st.skip_own_add) == 2
                tx_src, loc_src = (out_b if (is_ag or int(st.src_stage_idx) >= 0) else in_b), (out_b if (is_ag or int(st.own_stage_idx) >= 0) else in_b)
                tx_buf_s, tx_off_s, loc_buf_s, loc_off_s, dst_buf_s, dst_off_s = tx_src.buf, tx_src.offset + tx_off_b, loc_src.buf, loc_src.offset + rx_off_b, out_b.buf, out_b.offset + rx_off_b
                if crossing.await_mode == AwaitMode.COPY_LOCAL and not crossing.has_tx:
                    if loc_buf_s is not dst_buf_s or loc_off_s != dst_off_s:
                        out_d.append(_MetalKernelDispatch(f"{st_id}__bye_copy", op.lowering_isa, None, (1, 1, 1), (1, 1, 1), ((0, loc_buf_s, loc_off_s), (1, dst_buf_s, dst_off_s)), blit_step=_MetalBlitStep(loc_buf_s, loc_off_s, dst_buf_s, dst_off_s, sh_bytes), label=f"aot_bye_copy_{st.role}"))
                    continue
                is_last_st = (st_i == n_st - 1)
                do_chain = st_i in chain_next
                st_comp, st_ob, st_fwht_i8 = _fwht_exit(st_wc, is_last_st and not do_chain)
                use_ef = bool(is_last_st and ef is not None and (not do_chain) and (not st_comp) and rx_off_b == 0 and sh_bytes == out_b.nbytes)
                emit_k = bool(crossing.has_tx and (not use_f0) and (st_i not in chained_from))
                use_loc_cached = (not use_f0) and (st_i not in chained_from) and ((loc_off_s % (2 if st_comp else 8)) == 0)
                st_disps = self._emit_aot_crossing(
                    session, crossing, op_id=st_id, isa=op.lowering_isa, role_tag=str(st.role), dtype_str=dtype_str,
                    monoid_kind=mk, wire_codec=st_wc, tx_buf=tx_buf_s, tx_off=tx_off_s,
                    dst_buf=(ef_dst_b.buf if use_ef else dst_buf_s),
                    dst_off=(ef_dst_b.offset if use_ef else (dst_off_s if not st_fwht_i8 else (out_b.offset + rx_off_b // elem_b))),
                    local_cached=use_loc_cached, sharded_tx=False, chain_pub=do_chain, emit_kick=emit_k,
                    emit_await=crossing.await_mode != AwaitMode.NOOP, await_grid_x=crossing.pages_per_frame,
                    local_in_buf=loc_buf_s, local_in_off=loc_off_s, out_basis=st_ob,
                    out_scale_buf=(out_sc_b.buf if st_fwht_i8 and out_sc_b is not None else None),
                    out_scale_off=(out_sc_b.offset + (rx_off_b // (elem_b * 64)) * 4 if st_fwht_i8 and out_sc_b is not None else 0),
                    wait_local_done=bool(use_f0 and crossing.strip_count > 1 and crossing.await_mode in (AwaitMode.REDUCE, AwaitMode.REDUCE_RX_ONLY)),
                    fuse_residual=bool(use_ef and ef_res_in is not None),
                    fuse_rmsnorm=bool(use_ef and ef_norm_g is not None),
                    rmsnorm_cols=(int(ef.norm_cols) if (use_ef and ef is not None) else 0),
                    rmsnorm_eps=(float(ef.norm_eps) if (use_ef and ef is not None) else 1e-6),
                    has_res_out=bool(use_ef and ef_res_out is not None),
                    res_in_buf=(ef_res_in.buf if use_ef and ef_res_in is not None else None),
                    res_in_off=(ef_res_in.offset if use_ef and ef_res_in is not None else 0),
                    norm_gamma_buf=(ef_norm_g.buf if use_ef and ef_norm_g is not None else None),
                    norm_gamma_off=(ef_norm_g.offset if use_ef and ef_norm_g is not None else 0),
                    res_out_buf=(ef_res_out.buf if use_ef and ef_res_out is not None else None),
                    res_out_off=(ef_res_out.offset if use_ef and ef_res_out is not None else 0),
                    combine_ir=tx_combine_ir,
                    carrier_vec_len=tx_vec_len,
                )
                if do_chain and st_disps:
                    nxt_cr = st_crossings[chain_next[st_i]]
                    aw_d = st_disps[-1]
                    patched_gens = []
                    for g in range(self._gen_slots):
                        nb = [(i, b, o) for i, b, o in aw_d.gen_buffer_bindings[g] if i not in (2, 6, 7, 8)]
                        nb.extend(((2, nxt_cr.tx_bufs[g], 0), (6, session.gpu_ring_buf, session.gpu_ring_bias), (7, nxt_cr.pub_done_bufs[g], 0), (8, nxt_cr.pub_cfg_bufs[g], 0)))
                        nb.sort(key=lambda t: t[0])
                        patched_gens.append(tuple(nb))
                    st_disps[-1] = replace(aw_d, buffer_bindings=patched_gens[0], gen_buffer_bindings=tuple(patched_gens))
                out_d.extend(st_disps)
            return out_d, edge

        st0, total_elems = cexec.stages[0], logical_elems
        reg_out_bytes = (total_elems * elem_b) if out_is_fwht64_i8 else out_b.nbytes
        pub_ok = ck in (CollectiveAlgebra.ALLREDUCE, CollectiveAlgebra.ALLGATHER, CollectiveAlgebra.BROADCAST, CollectiveAlgebra.P2P)
        fused_id, chain_id = (None if dx_force_staged else (self._fused_producer_map.get(op.op_id) if pub_ok else None)), (self._chained_transfer_map.get(op.op_id) if pub_ok else None)
        patch_info: tuple[int, SolvedTileOp, bool] | None = None
        if fused_id is not None and fused_id in op_pos:
            p_idx, p_op = op_pos[fused_id]
            p_disp = dispatches[p_idx]
            rm = p_disp.isa in (LoweringISA.APPLE_NAX, LoweringISA.APPLE_SIMT)
            gx, gy = (int(p_disp.grid[0]), int(p_disp.grid[1])) if rm else (int(p_disp.grid[1]), int(p_disp.grid[0]))
            patch_info = (p_idx, p_op, False)
        elif chain_id is not None and chain_id in op_pos:
            fused_id, (p_idx, p_op) = chain_id, op_pos[chain_id]
            gx, gy, patch_info = int(dispatches[p_idx].grid[0]), 1, (p_idx, p_op, True)
        else:
            fused_id, gx, gy = None, max(1, int(st0.shard_pages)), 1
        st0_wc, chain_pub = dx_wc or st0.wire_codec or wire_codec, op.op_id in self._chain_pub_ops
        st0_eff = replace(st0, wire_codec=st0_wc) if (dx_wc and st0.wire_codec != st0_wc) else st0
        crossing = session.register_crossing(owner_op_id=op.op_id, op_id=op.op_id, stage_plan=st0_eff, fused_producer_op_id=fused_id, total_elems=total_elems, dtype_str=dtype_str, monoid_kind=mk, grid_x=gx, grid_y=gy, in_bytes=in_b.nbytes, out_bytes=reg_out_bytes, participants=cexec.participants)
        if patch_info is not None:
            self._patch_producer_publish(dispatches, patch_info[0], patch_info[1], ctx, session, crossing, is_chained=patch_info[2])
        local_in_off = (
            int(crossing.rank_byte_offsets[self.rank])
            if (ck in (CollectiveAlgebra.REDUCESCATTER, CollectiveAlgebra.ALL_TO_ALL) and self.rank < len(getattr(crossing, "rank_byte_offsets", ())))
            else ((self.rank * crossing.shard_bytes) if ck in (CollectiveAlgebra.REDUCESCATTER, CollectiveAlgebra.ALL_TO_ALL) else 0)
        )
        st0_comp, out_b_mode, use_fwht_i8 = _fwht_exit(st0_wc, not chain_pub)
        local_cached = False if st0_comp else ((fused_id is None) and (((in_b.offset + local_in_off) % 8) == 0))
        skip_copy = crossing.await_mode == AwaitMode.COPY_LOCAL and not chain_pub and fused_id is None and in_b.buf is out_b.buf and in_b.offset == out_b.offset
        use_ef0 = bool(ef is not None and (not chain_pub) and (not st0_comp) and crossing.await_mode == AwaitMode.REDUCE)
        wld0 = bool(fused_id is not None and crossing.strip_count > 1 and crossing.await_mode == AwaitMode.REDUCE and (not patch_info[2] if patch_info else False))
        return self._emit_aot_crossing(
            session, crossing, op_id=op.op_id, isa=op.lowering_isa, role_tag=ck, dtype_str=dtype_str, monoid_kind=mk,
            wire_codec=st0_wc, tx_buf=in_b.buf, tx_off=in_b.offset,
            dst_buf=(ef_dst_b.buf if use_ef0 else out_b.buf), dst_off=(ef_dst_b.offset if use_ef0 else out_b.offset),
            local_cached=local_cached, sharded_tx=bool(crossing.sharded_tx), chain_pub=chain_pub,
            emit_kick=bool(crossing.has_tx and fused_id is None), emit_await=not skip_copy,
            await_grid_x=(crossing.total_gather_pages if crossing.total_gather_pages > 0 else self.world_size * crossing.pages_per_frame) if crossing.await_mode == AwaitMode.GATHER else crossing.pages_per_frame,
            out_basis=out_b_mode,
            out_scale_buf=(out_sc_b.buf if use_fwht_i8 and out_sc_b is not None else None),
            out_scale_off=(out_sc_b.offset if use_fwht_i8 and out_sc_b is not None else 0),
            wait_local_done=wld0,
            fuse_residual=bool(use_ef0 and ef_res_in is not None),
            fuse_rmsnorm=bool(use_ef0 and ef_norm_g is not None),
            rmsnorm_cols=(int(ef.norm_cols) if (use_ef0 and ef is not None) else 0),
            rmsnorm_eps=(float(ef.norm_eps) if (use_ef0 and ef is not None) else 1e-6),
            has_res_out=bool(use_ef0 and ef_res_out is not None),
            res_in_buf=(ef_res_in.buf if use_ef0 and ef_res_in is not None else None),
            res_in_off=(ef_res_in.offset if use_ef0 and ef_res_in is not None else 0),
            norm_gamma_buf=(ef_norm_g.buf if use_ef0 and ef_norm_g is not None else None),
            norm_gamma_off=(ef_norm_g.offset if use_ef0 and ef_norm_g is not None else 0),
            res_out_buf=(ef_res_out.buf if use_ef0 and ef_res_out is not None else None),
            res_out_off=(ef_res_out.offset if use_ef0 and ef_res_out is not None else 0),
            combine_ir=tx_combine_ir,
            carrier_vec_len=tx_vec_len,
        ), edge

    @property
    def direct_ring_summary(self) -> dict[str, Any]:
        dr, waits = self._direct_ring, sum(1 for d in self._dispatches if d.host_fn is not None)
        if dr is None:
            return {"active": False, "gen_slots": self._gen_slots, "mid_graph_waits": waits, "crossings": []}
        return {"active": True, "is_direct_nhi": dr.caps.is_direct_nhi, "is_aot_nhi": dr.caps.is_aot_nhi, "hop_alpha_us": dr.caps.hop_alpha_us, "doorbell_alpha_us": dr.caps.doorbell_alpha_us, "lane_wr_depth": dr.caps.lane_wr_depth, "gen_slots": dr.gen_slots, "mid_graph_waits": waits, "concurrent_overlaps": self._concurrent_overlaps, "crossings": [{"op_id": c.op_id, "fused_producer": c.fused_producer_op_id, "strip_count": c.strip_count, "strip_axis": c.strip_axis, "pages_per_frame": c.pages_per_frame, "xfer_bytes": c.xfer_bytes, "wire_codec": c.wire_codec} for c in dr.crossings]}

    @property
    def dispatch_count(self) -> int:
        if self._active_transport is ExecutionTransport.PERSISTENT_MEGAKERNEL and self._mega_artifact is not None:
            return 1
        return len(self._dispatches)
    @property
    def kernel_names(self) -> tuple[str, ...]:
        if self._active_transport is ExecutionTransport.PERSISTENT_MEGAKERNEL and self._mega_artifact is not None:
            return (str(self._mega_artifact.kernel_name),)
        return tuple(d.pipeline.kernel_name if d.pipeline is not None else (d.label or d.op_id) for d in self._dispatches)

    def persistent_state_view(self, port_id: str, shape: Sequence[int] | None = None, dtype: torch.dtype | None = None) -> torch.Tensor:
        if port_id not in self._persistent_port_bindings:
            raise KeyError(f"Unknown persistent state port {port_id!r}")
        b = self._persistent_port_bindings[port_id]
        eff_sh, eff_dt = (tuple(int(d) for d in shape) if shape is not None else None), dtype
        if eff_sh is None or eff_dt is None:
            mp = next((p for p in self.solved_tile_graph.persistent_state_ports if p.port_id == port_id), None)
            se = (self.solved_tile_graph.edges.get(mp.in_edge) or self.solved_tile_graph.edges.get(mp.out_edge)) if mp else None
            eff_sh = eff_sh or (tuple(int(d) for d in se.shape) if (se and se.shape) else (b.nbytes,))
            eff_dt = eff_dt or (edge_torch_dtype(se.state) if se else torch.bfloat16)
        return b.buf.as_tensor(eff_sh, eff_dt, b.offset)

    def _blit_step_inputs(self, enc: MetalCommandEncoder, in_ring: tuple[MetalBuffer, ...]) -> bool:
        for (_nm, dst_b), src_ib in zip(self._input_bindings, in_ring):
            enc.blit_copy(src_ib, 0, dst_b.buf, dst_b.offset, dst_b.nbytes)
        return bool(self._input_bindings)

    def _finish_step_encoder(self, enc: MetalCommandEncoder, step_gen: int, g_slot: int, extra_cmds: tuple[MetalPendingCommandBuffer, ...] = ()) -> MetalPendingStep:
        for wb in self._writebacks:
            enc.blit_copy(wb.src_buf, wb.src_offset, wb.dst_buf, wb.dst_offset, wb.size)
        for sp, out_ob in zip(self._output_specs, self._gen_output_bufs[g_slot]):
            enc.blit_copy(sp.binding.buf, sp.binding.offset, out_ob, 0, sp.binding.nbytes)
        pending = MetalPendingStep(step_gen, g_slot, enc.commit_async(self._step_event, step_gen + 1), extra_cmds)
        self._inflight.append(pending)
        return pending

    @staticmethod
    def _evict_nocopy_storage(self_ref: Any, base_ptr: int) -> None:
        inst = self_ref()
        if inst is None:
            return
        inst._nocopy_registered.pop(base_ptr, None)
        if inst._native_graph and inst._native_lib is not None:
            inst._native_lib.mesh_metal_graph_unregister_nocopy(inst._native_graph, base_ptr)

    def _maybe_register_nocopy_input(self, t: torch.Tensor) -> None:
        if (
            self._active_transport is not ExecutionTransport.PERSISTENT_ICB
            or not self._native_graph
            or self._native_lib is None
            or self._inflight
            or t.nbytes < 65536
            or (t.data_ptr() & 3) != 0
        ):
            return
        st = t.untyped_storage()
        bp = int(st.data_ptr())
        snb = int(st.nbytes())
        if (bp & 16383) != 0 or snb < 16384:
            return
        prev = self._nocopy_registered.get(bp)
        if prev is not None and prev[0] >= snb:
            return
        va = int(self._native_lib.mesh_metal_graph_register_nocopy(self._native_graph, bp, snb) or 0)
        if va:
            if prev is not None:
                prev[1].detach()
            fin = weakref.finalize(st, self._evict_nocopy_storage, weakref.ref(self), bp)
            self._nocopy_registered[bp] = (snb, fin)

    def _fill_input_ptrs(self, inputs: tuple[torch.Tensor, ...], *, allow_nocopy: bool = False) -> list[torch.Tensor] | None:
        keep: list[torch.Tensor] | None = None
        ptrs, szs = self._in_ptrs_arr, self._in_sz_arr
        for i, t in enumerate(inputs):
            if t.is_cpu and t.is_contiguous():
                if allow_nocopy:
                    self._maybe_register_nocopy_input(t)
                ptrs[i] = t.data_ptr()
                szs[i] = t.nbytes
            else:
                with allow_frontend("Metal graph input transfer"):
                    c = t.detach().to(device="cpu").contiguous()
                if keep is None:
                    keep = []
                keep.append(c)
                ptrs[i] = c.data_ptr()
                szs[i] = c.nbytes
        return keep

    @property
    def active_transport(self) -> ExecutionTransport: return self._active_transport
    @property
    def lowering_plan(self) -> ExecutionLoweringPlan | None: return self._execution_schedule.lowering_plan
    @property
    def input_views(self) -> tuple[torch.Tensor, ...]:
        return self._gen_input_views[self._step_gen % self._gen_slots] if self._active_transport is ExecutionTransport.PERSISTENT_ICB else self._direct_input_views
    def input_view(self, key: int | str = 0) -> torch.Tensor:
        idx = int(key) if isinstance(key, int) else self.user_input_names.index(key)
        return self.input_views[idx]

    def _submit_native(self, inputs: tuple[torch.Tensor, ...]) -> MetalPendingStep:
        if len(inputs) != len(self._input_bindings):
            raise ValueError(f"Expected {len(self._input_bindings)} inputs ({self.user_input_names}), got {len(inputs)}")
        while len(self._inflight) >= self._gen_slots - 1:
            self.wait_step(self._inflight[0])
        step_gen, self._step_gen = self._step_gen, self._step_gen + 1
        g_slot = step_gen % self._gen_slots
        if self._direct_ring is not None and self._active_transport is not ExecutionTransport.PERSISTENT_ICB:
            self._direct_ring.prepare_step(step_gen)
        keep = self._fill_input_ptrs(inputs)
        has_prev = 1 if self._inflight else 0
        assert self._native_lib is not None
        rc = int(self._native_lib.mesh_metal_graph_submit_with_inputs(
            self._native_graph, g_slot, step_gen, len(inputs),
            self._in_ptrs_arr, self._in_sz_arr,
            has_prev, 1, has_prev, 1,
            ctypes.byref(self._out_seq_c), ctypes.byref(self._out_th_c),
        ))
        if rc != 0:
            raise RuntimeError(f"Native Metal graph submit failed (rc={rc})")
        cmd = MetalPendingCommandBuffer(
            int(self._out_th_c.value or 0), step_gen + 1,
            native_lib=self._native_lib, native_graph=self._native_graph,
            native_seq=int(self._out_seq_c.value), native_slot=g_slot,
        )
        del keep
        pending = MetalPendingStep(step_gen, g_slot, cmd)
        self._inflight.append(pending)
        return pending

    def _submit_host_segmented(self, inputs: tuple[torch.Tensor, ...]) -> MetalPendingStep:
        if len(inputs) != len(self._input_bindings):
            raise ValueError(f"Expected {len(self._input_bindings)} inputs ({self.user_input_names}), got {len(inputs)}")
        while len(self._inflight) >= self._gen_slots - 1:
            self.wait_step(self._inflight[0])
        step_gen, self._step_gen = self._step_gen, self._step_gen + 1
        g_slot = step_gen % self._gen_slots
        in_ring = self._gen_input_bufs[g_slot]
        for t, ib in zip(inputs, in_ring):
            ib.copy_from_tensor(t, 0)
        if self._direct_ring is not None:
            self._direct_ring.prepare_step(step_gen)
        res_ext = self._direct_ring.rx_resident_resources if self._direct_ring is not None else None
        if self._has_multi_stream:
            return self._submit_step_multi_stream(step_gen, g_slot, in_ring, res_ext)
        enc = self.device.new_command_encoder(resident_resources=res_ext)
        if step_gen > 0:
            enc.encode_wait_event(self._step_event, step_gen)
        has_gpu = self._blit_step_inputs(enc, in_ring)
        rt = enc._rt
        m_pso, m_buf, m_disp, m_ind, m_bar = rt.msg_void_ptr, rt.msg_void_ptr_u64_u64, rt.msg_void_size_size, rt.msg_void_ptr_u64_size, rt.msg_void_u64
        s_pso, s_buf, s_bytes, s_disp, s_ind, s_bar = enc._sel_pso, enc._sel_buf, enc._sel_bytes, enc._sel_disp, enc._sel_disp_ind, enc._sel_bar
        c_enc = 0
        for step in self._fast_replay[g_slot]:
            kind = step[0]
            if kind in ("disp", "ind"):
                if not c_enc:
                    c_enc = enc._ensure_encoder(True)
                self._encode_metal_dispatch(c_enc, step, kind == "ind", m_pso, m_buf, m_disp, m_ind, m_bar, s_pso, s_buf, s_bytes, s_disp, s_ind, s_bar)
                has_gpu = True
            elif kind == "blit":
                c_enc = 0
                enc.blit_copy(step[3], step[4], step[5], step[6], step[7])
                has_gpu = True
            else:
                c_enc = 0
                if has_gpu:
                    enc.commit_async().wait()
                    enc, has_gpu = self.device.new_command_encoder(resident_resources=res_ext), False
                step[3]()
        return self._finish_step_encoder(enc, step_gen, g_slot)

    def submit_step(self, *inputs: torch.Tensor) -> MetalPendingStep:
        if self._phase is None:
            return self._submit_impl(inputs)
        alternate, args, channels = self._phase.prepare(inputs)
        pending = (alternate or self)._submit_impl(args)
        pending.phase_channels, pending.phase_owner, pending.phase_inputs = channels, alternate, args
        return pending

    @cached_property
    def _waterfilling_air(self):
        from .codec_micro_ir import emit_waterfilling_dispatch_air_ssa
        table = self.activation_breakpoint_table
        return emit_waterfilling_dispatch_air_ssa(table) if table is not None else ("", ())

    @property
    def waterfilling_air_ir(self):
        return self._waterfilling_air[0]

    def run_online_waterfilling(
        self, x: torch.Tensor, *, lam_scale: float = 1.0, page_bytes: int = 4096,
    ) -> tuple[torch.Tensor, torch.Tensor, bytes]:
        """Execute the fused AIR64 ``WaterfillingBreakpointTable`` select + encode kernel on live Metal GPU.

        Args:
            x: Activation tensor whose total element count is a positive multiple of 64.
            lam_scale: Scalar Lagrangian multiplier scaling live per-block L2 energy ``e_b``.
            page_bytes: Stride in bytes per 64-element encoded activation wire page (default 4096).

        Returns:
            ``(codec_ids[n_blocks]: int32, block_energies[n_blocks]: float32, encoded_pages: bytes)``
            where ``encoded_pages[b*page_bytes : (b+1)*page_bytes]`` holds the GPU-encoded wire page
            produced by the selected breakpoint codec for block ``b``.
        """
        if self.activation_breakpoint_table is None or not self.waterfilling_air_ir:
            raise RuntimeError("CompiledMetalSolvedGraph has no lowered WaterfillingBreakpointTable")
        xf = x.detach().to(device="cpu", dtype=torch.float32).contiguous().reshape(-1)
        n_el = int(xf.numel())
        if n_el <= 0 or (n_el % 64) != 0:
            raise ValueError(f"run_online_waterfilling requires positive multiple-of-64 elements, got {n_el}")
        n_blocks = n_el // 64
        pb = int(page_bytes)
        from .codec_micro_ir import codec_page_layout, emit_waterfilling_dispatch_air_ssa
        min_pb = max(
            (
                max((off + bb for _nm, _dt, bb, off, _al in codec_page_layout(bp.codec, page_bytes=max(1, pb)).stream_specs), default=64)
                for bp in self.activation_breakpoint_table.breakpoints
            ),
            default=64,
        )
        if pb < min_pb:
            raise ValueError(f"run_online_waterfilling page_bytes={pb} smaller than largest breakpoint aligned stream extent={min_pb}")
        wf_pipe = self._waterfill_pipes.get(pb)
        if wf_pipe is None:
            from . import air_emitter as ae
            from .hardware_model import air_capability_for_node
            cap = air_capability_for_node(self.node_arch)
            wf_ir, wf_args = self._waterfilling_air if pb == 4096 else emit_waterfilling_dispatch_air_ssa(self.activation_breakpoint_table, page_bytes=pb)
            mb = ae.AirModuleBuilder(cap, module_name=f"mesh_online_waterfill_p{pb}")
            mb._specs.append(ae.AirKernelSpec(name="mesh_waterfill_dispatch", kind="custom", max_wg_size=32, dyn_args=wf_args))
            mb._bodies.append(wf_ir)
            mlib = ae.compile_air_metallib(mb.build_ir(), cap)
            wf_pipe = self._load_pipelines(mlib, ("mesh_waterfill_dispatch",), "apple_air")["mesh_waterfill_dispatch"]
            self._waterfill_pipes[pb] = wf_pipe
        nb_bp = len(self.activation_breakpoint_table.breakpoints)
        lam_hi_bytes = self.waterfilling_table_bytes[16 : 16 + 4 * nb_bp]
        cid_bytes = self.waterfilling_table_bytes[16 + 4 * nb_bp : 16 + 8 * nb_bp]
        tot_page_b = n_blocks * pb
        bx = self.device.alloc_buffer(max(16, n_el * 4))
        blh = self.device.alloc_buffer(max(16, len(lam_hi_bytes)))
        bcid = self.device.alloc_buffer(max(16, len(cid_bytes)))
        bout_c = self.device.alloc_buffer(max(16, n_blocks * 4))
        bout_e = self.device.alloc_buffer(max(16, n_blocks * 4))
        blam = self.device.alloc_buffer(16)
        bpages = self.device.alloc_buffer(max(16, tot_page_b))
        try:
            bx.copy_from_bytes(struct.pack(f"<{n_el}f", *xf.tolist()), 0)
            blh.copy_from_bytes(lam_hi_bytes, 0)
            bcid.copy_from_bytes(cid_bytes, 0)
            blam.copy_from_bytes(struct.pack("<f", float(lam_scale)), 0)
            bpages.copy_from_bytes(b"\x00" * tot_page_b, 0)
            enc = self.device.new_command_encoder()
            enc.set_pipeline(wf_pipe)
            enc.set_buffer(bx, 0, 0)
            enc.set_buffer(blh, 0, 1)
            enc.set_buffer(bcid, 0, 2)
            enc.set_buffer(bout_c, 0, 3)
            enc.set_buffer(bout_e, 0, 4)
            enc.set_buffer(blam, 0, 5)
            enc.set_buffer(bpages, 0, 6)
            enc.dispatch((n_blocks, 1, 1), (32, 1, 1))
            enc.commit_async().wait()
            cids = torch.tensor(struct.unpack(f"<{n_blocks}i", ctypes.string_at(bout_c.ptr, n_blocks * 4)), dtype=torch.int32)
            energies = torch.tensor(struct.unpack(f"<{n_blocks}f", ctypes.string_at(bout_e.ptr, n_blocks * 4)), dtype=torch.float32)
            pages = ctypes.string_at(bpages.ptr, tot_page_b)
            return cids, energies, pages
        finally:
            for bf in (bx, blh, bcid, bout_c, bout_e, blam, bpages):
                bf.close()

    @staticmethod
    def _encode_metal_dispatch(
        c_enc: Any, step: tuple[Any, ...], is_ind: bool,
        m_pso: Any, m_buf: Any, m_disp: Any, m_ind: Any, m_bar: Any,
        s_pso: Any, s_buf: Any, s_bytes: Any, s_disp: Any, s_ind: Any, s_bar: Any,
    ) -> None:
        if step[3]:
            m_bar(c_enc, s_bar, _MTL_BARRIER_SCOPE_BUFFERS)
        m_pso(c_enc, s_pso, step[4])
        for bh, boff, idx in step[5]:
            m_buf(c_enc, s_buf, bh, boff, idx)
        for cp, clen, idx, _raw in step[6]:
            m_buf(c_enc, s_bytes, cp, clen, idx)
        if is_ind:
            m_ind(c_enc, s_ind, step[7], step[8], step[9])
        else:
            m_disp(c_enc, s_disp, step[7], step[8])

    def _submit_step_multi_stream(self, step_gen: int, g_slot: int, in_ring: tuple[MetalBuffer, ...], res_ext: tuple[Any, int] | None) -> MetalPendingStep:
        ev_base = {sid: step_gen * stride for sid, stride in self._stream_ev_stride.items()}
        ev0, extra_cmds, rt = self._stream_events[0], list[MetalPendingCommandBuffer](), self.device._rt
        m_pso, m_buf, m_disp, m_ind, m_bar = rt.msg_void_ptr, rt.msg_void_ptr_u64_u64, rt.msg_void_size_size, rt.msg_void_ptr_u64_size, rt.msg_void_u64
        with rt.autorelease_pool():
            enc0 = self.device.new_command_encoder(resident_resources=res_ext, stream_id=0, use_autorelease_pool=False)
            if step_gen > 0:
                enc0.encode_wait_event(self._step_event, step_gen)
            self._blit_step_inputs(enc0, in_ring)
            enc0.encode_signal_event(ev0, ev_base[0] + 1)
            encs: dict[int, MetalCommandEncoder] = {0: enc0}
            for sid in self._secondary_streams:
                es = self.device.new_command_encoder(resident_resources=res_ext, stream_id=sid, use_autorelease_pool=False)
                es.encode_wait_event(ev0, ev_base[0] + 1)
                encs[sid] = es
            s_pso, s_buf, s_bytes, s_disp, s_ind, s_bar = enc0._sel_pso, enc0._sel_buf, enc0._sel_bytes, enc0._sel_disp, enc0._sel_disp_ind, enc0._sel_bar
            for step in self._fast_replay[g_slot]:
                kind, d_idx, sid = step[0], step[1], step[2]
                enc = encs[sid]
                for src_sid, wev in self._stream_wait_before.get(d_idx, ()):
                    enc.encode_wait_event(self._stream_events[src_sid], ev_base[src_sid] + wev)
                if kind in ("disp", "ind"):
                    self._encode_metal_dispatch(enc._ensure_encoder(True), step, kind == "ind", m_pso, m_buf, m_disp, m_ind, m_bar, s_pso, s_buf, s_bytes, s_disp, s_ind, s_bar)
                elif kind == "blit":
                    enc.blit_copy(step[3], step[4], step[5], step[6], step[7])
                else:
                    enc.commit_async().wait()
                    encs[sid] = self.device.new_command_encoder(resident_resources=res_ext, stream_id=sid, use_autorelease_pool=False)
                    step[3]()
                    enc = encs[sid]
                if (sev := self._stream_signal_after.get(d_idx)) is not None:
                    enc.encode_signal_event(self._stream_events[sid], ev_base[sid] + sev)
            for sid in self._secondary_streams:
                extra_cmds.append(encs[sid].commit_async(self._stream_events[sid], ev_base[sid] + self._stream_done_ev[sid]))
            enc_fin = encs[0]
            for sid in self._secondary_streams:
                enc_fin.encode_wait_event(self._stream_events[sid], ev_base[sid] + self._stream_done_ev[sid])
            return self._finish_step_encoder(enc_fin, step_gen, g_slot, tuple(extra_cmds))

    def wait_step(self, pending: MetalPendingStep) -> Any:
        owner = pending.phase_owner or self
        pending.cmd.wait()
        for ec in pending.extra_cmds:
            ec.wait()
        if pending in owner._inflight: owner._inflight.remove(pending)
        out = owner._gen_output_rets[pending.g_slot]
        return self._phase.decode(out, pending.phase_channels) if pending.phase_channels else out
    def wait_all(self) -> None:
        if self._phase is not None and self._phase.alternate is not None:
            self._phase.alternate.wait_all()
        while self._inflight:
            p = self._inflight.pop(0)
            p.cmd.wait()
            for ec in p.extra_cmds:
                ec.wait()
    def slot_timing(self, g_slot: int) -> dict[str, float | str]:
        """Return native timing for the last observed persistent ICB step in a generation slot.

        When a hardware sample is unavailable, GPU span is timed between host
        observations of the GPU's coherent start and completion markers.
        Unobserved spans are NaN.
        """
        if self._active_transport is not ExecutionTransport.PERSISTENT_ICB or not self._native_graph:
            raise RuntimeError("slot_timing requires an open persistent ICB graph")
        if not 0 <= g_slot < self._gen_slots:
            raise IndexError(g_slot)
        timing = _MetalStepTiming()
        self._native_lib.mesh_metal_graph_slot_timing(self._native_graph, g_slot, ctypes.byref(timing))
        return timing.as_dict(self._active_transport.value)

    def _run_native_icb(self, inputs: tuple[torch.Tensor, ...]) -> Any:
        if self._inflight:
            return self.wait_step(self._submit_native(inputs))
        if len(inputs) != len(self._input_bindings):
            raise ValueError(f"Expected {len(self._input_bindings)} inputs ({self.user_input_names}), got {len(inputs)}")
        step_gen, self._step_gen = self._step_gen, self._step_gen + 1
        g_slot = step_gen % self._gen_slots
        if self._direct_ring is not None and self._active_transport is not ExecutionTransport.PERSISTENT_ICB:
            self._direct_ring.prepare_step(step_gen)
        keep = self._fill_input_ptrs(inputs, allow_nocopy=True)
        assert self._native_lib is not None
        rc = int(self._native_lib.mesh_metal_graph_run_sync(
            self._native_graph, g_slot, step_gen, len(inputs),
            self._in_ptrs_arr, self._in_sz_arr, 1,
        ))
        del keep
        if rc != 0:
            raise RuntimeError(f"Native Metal graph run_sync failed (rc={rc})")
        return self._gen_output_rets[g_slot]

    def _run_native(self, inputs: tuple[torch.Tensor, ...]) -> Any:
        if self._inflight:
            return self.wait_step(self._submit_native(inputs))
        if len(inputs) != len(self._input_bindings):
            raise ValueError(f"Expected {len(self._input_bindings)} inputs ({self.user_input_names}), got {len(inputs)}")
        step_gen, self._step_gen = self._step_gen, self._step_gen + 1
        g_slot = step_gen % self._gen_slots
        if self._direct_ring is not None:
            self._direct_ring.prepare_step(step_gen)
        keep = self._fill_input_ptrs(inputs)
        assert self._native_lib is not None
        rc = int(self._native_lib.mesh_metal_graph_run_sync(
            self._native_graph, g_slot, step_gen, len(inputs),
            self._in_ptrs_arr, self._in_sz_arr, 0,
        ))
        del keep
        if rc != 0:
            raise RuntimeError(f"Native Metal graph run_sync failed (rc={rc})")
        return self._direct_output_ret

    def _run_via_submit(self, inputs: tuple[torch.Tensor, ...]) -> Any:
        return self.wait_step(self._submit_impl(inputs))

    def run(self, *inputs: torch.Tensor) -> Any:
        if self._phase is None:
            return self._run_impl(inputs)
        alternate, args, channels = self._phase.prepare(inputs)
        return self._phase.decode((alternate or self)._run_impl(args), channels)
    def __call__(self, *inputs: torch.Tensor) -> Any: return self.run(*inputs)
    def run_steps(self, step_inputs: Sequence[torch.Tensor | Sequence[torch.Tensor]], *, max_in_flight: int | None = None) -> Any:
        depth, queue, out = max(1, min(int(max_in_flight) if max_in_flight is not None else (self._gen_slots - 1), self._gen_slots - 1)), list[MetalPendingStep](), None
        for step in step_inputs:
            queue.append(self.submit_step(*((step,) if isinstance(step, torch.Tensor) else tuple(step))))
            if len(queue) >= depth: out = self.wait_step(queue.pop(0))
        while queue: out = self.wait_step(queue.pop(0))
        return out
    def close(self) -> None:
        self.wait_all()
        if self._phase is not None:
            self._phase.close()
        for _aln, fin in self._nocopy_registered.values():
            fin.detach()
        self._nocopy_registered.clear()
        if self._native_graph and self._native_lib is not None:
            if self._native_lib.mesh_metal_graph_drain(self._native_graph) != 0:
                raise RuntimeError("Timed out draining the native Metal graph")
            self._native_lib.mesh_metal_graph_destroy(self._native_graph)
            self._native_graph = 0
        if self._direct_ring is not None:
            self._direct_ring.close()
            self._direct_ring = None
        for fn in self._cleanup_fns: fn()
        for p in self._pipelines: p.close()
        for b in self._owned_bufs: b.close()
        self._cleanup_fns.clear(); self._pipelines.clear(); self._owned_bufs.clear()
        for ev in self._stream_events.values():
            ev.close()
        self._stream_events.clear()
        if self._step_event is not None:
            self._step_event.close()
            self._step_event = None  # type: ignore[assignment]
        self._dispatches, self._writebacks, self._gen_input_bufs, self._gen_output_bufs = (), (), (), ()
        self._gen_input_views, self._direct_input_views, self._direct_output_views, self._direct_output_ret, self._gen_output_views, self._gen_output_rets = (), (), (), None, (), ()
    def __del__(self) -> None:
        try: self.close()
        except (OSError, RuntimeError, AttributeError): pass


__all__ = [
    "CompiledMetalSolvedGraph", "MTLDispatchThreadgroupsIndirectArguments", "MTLSize",
    "MetalBuffer", "MetalCommandEncoder", "MetalDevice", "MetalPendingCommandBuffer",
    "MetalPendingStep", "MetalPipeline", "MetalSharedEvent",
]
