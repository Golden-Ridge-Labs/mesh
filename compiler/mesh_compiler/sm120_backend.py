# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure Branchless SM120 CUDA Graph Executor for SolvedTileGraph.

Single lowering & execution path::

    MeshIRGraph / FX -> fx_lower -> solve_tile_graph -> solver_dispatch
                     -> CompiledSM120MeshGraph (CUDA Graph replay)
"""

from __future__ import annotations

from .node_annotations import SplitStage
from .codec_types import StreamRole

from .physical_types import BufferRef, BufferPurpose, BufferOwnership, BufferRole
from .operation_types import BindingRole, CollectiveAlgebra, TransportKind

from .operation_types import MonoidKind, StageRole, ScanDirection

from functools import cached_property

from collections.abc import Callable, Mapping, Sequence
import contextlib
import ctypes
from dataclasses import dataclass, replace
import hashlib
import math
import struct
import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .sm120_moe_offload import SM120MoEOffloader

import torch

from .codec_algebra import ATOM_FP32, CodecExpr
from .abi_schema import (
    SM120_CU_FUNC_FLAG_BIND_SLOTS, SM120_CU_FUNC_MAX_PARAMS, SM120_GRAPH_MAX_AUX_STREAMS,
    Sm120CuFuncLaunchDesc, Sm120Fa4FnTable, Sm120GraphOpKind, Sm120OpDesc,
    TileFlags, TileIndexMode, TileMonoidOp, TileWireCodec,
    pack_sm120_tile_fold_op_flags, pack_sm120_tile_publish_op_flags,
    resolve_tile_monoid_op, resolve_tile_wire_codec,
)
from .basis_gauge_types import ErrorBudget, IndirectMode, SyncEdge
from .fabric_flow_ir import CrossingEpilogueFusion, DagExecutionSchedule
from .hardware_model import NodeArch, get_node_arch
from .sm120_nvrtc_runtime import CUDA_SUCCESS, CudaDriverBinding, check_cuda_rc, get_libcudart, pack_kernel_args
from .solved_graph_executor import (
    ARENA_ALIGN_BYTES, BaseSolvedGraphExecutor, align_up, allow_frontend,
    apply_discharged_transfer_plans, auto_pack_weights, bind_cdll_symbols as _bind_cdll_symbols,
    discharge_transfer_receipt, extract_transfer_edge, inject_outer_fission_metadata, merge_param_tensors,
    open_execution_receipt, prepare_graph_memory_layout, resolve_compiled_schedule,
    resolve_edge_bytes, resolve_indirect_grid_binding, resolve_transfer_rows_cols,
    resolve_weight_stream_map, torch_dtype_nbytes, validate_error_certificate,
    validate_sample_inputs, verify_solved_sync_edges,
)
from .solver_dispatch import IndirectGridSpec, LoweredSolvedGraph, extract_indirect_grid_spec, lower_solved_tile_graph
from .tile_monoid_ir import resolve_canonical_epilogue, sparse_tile_max_tasks

SM120_GRAPH_OP_CU_FUNCTION = int(Sm120GraphOpKind.CU_FUNCTION)
SM120_GRAPH_OP_STREAM_JOIN = int(Sm120GraphOpKind.STREAM_JOIN)
SM120_GRAPH_OP_TILE_AWAIT_FOLD = int(Sm120GraphOpKind.TILE_AWAIT_FOLD)
SM120_GRAPH_OP_TILE_PUBLISH = int(Sm120GraphOpKind.TILE_PUBLISH)
SM120_TILE_IDX_CONTIG = int(TileIndexMode.CONTIG)
SM120_CU_FUNC_FLAG_INDIRECT_GRID: int = 1 << 1

assert ctypes.sizeof(Sm120OpDesc) == 136, f"Sm120OpDesc ABI mismatch: {ctypes.sizeof(Sm120OpDesc)}"
assert ctypes.sizeof(Sm120CuFuncLaunchDesc) == 48, f"Sm120CuFuncLaunchDesc ABI mismatch: {ctypes.sizeof(Sm120CuFuncLaunchDesc)}"

_CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED, _CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS, _CUDA_IPC_HANDLE_BYTES = 704, 1, 64
_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_GRAPH_EXEC_CU_PATH = _CSRC_DIR / "sm120_graph_exec.cu"
_CACHE_DIR = Path.home() / ".cache" / "mesh" / "sm120"
_LIB_LOCK = threading.Lock()
_EP_IPC_LIB_CACHE: dict[Path, ctypes.CDLL] = {}
_OPS_LIB_CACHE: dict[Path, ctypes.CDLL] = {}
_CUBIN_PARAM_CTYPE = {"u64": "ptr", "u32": "u32", "f32": "f32"}


class UnsupportedMeshIROpError(RuntimeError):
    """Fail-closed compile-time error when an op cannot be lowered to SM120."""


def load_sm120_ep_ipc_lib(lib_path: str | Path | None = None) -> ctypes.CDLL:
    here = Path(__file__).resolve().parent
    cands = [*([Path(lib_path)] if lib_path is not None else ()), *([Path(os.environ["SM120_EP_IPC_LIB"])] if os.environ.get("SM120_EP_IPC_LIB") else ()), here / "libsm120_ep_ipc.so", here / "csrc" / "libsm120_ep_ipc.so", Path("/usr/local/lib/libsm120_ep_ipc.so")]
    if (chosen := next((p.resolve() for p in cands if p.is_file()), None)) is None:
        raise RuntimeError(f"Missing libsm120_ep_ipc.so; searched [{', '.join(str(p) for p in cands)}]")
    with _LIB_LOCK:
        if chosen not in _EP_IPC_LIB_CACHE:
            vp, ci, i32, i64, u32, u64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, ctypes.c_int64, ctypes.c_uint32, ctypes.c_uint64
            _EP_IPC_LIB_CACHE[chosen] = _bind_cdll_symbols(ctypes.CDLL(str(chosen)), {
                "sm120_tile_publish": ([vp, vp], ci), "sm120_tile_await_fold": ([vp, vp], ci),
                "sm120_ep_ipc_compact_peer_mask": ([vp, vp, vp, vp, i64, i32, i32, i32, vp], ci),
                "sm120_nic_rail_create": ([ci, u64, ci, vp, vp, vp, vp, u32, vp], ci),
                "sm120_nic_rail_get_vc_ptrs": ([vp, ci, vp], ci), "sm120_nic_rail_set_vc_bytes": ([vp, ci, u64], ci),
                "sm120_nic_rail_bind_vc_rail": ([vp, ci, ci], ci), "sm120_nic_rail_publish_graph_op": ([vp, vp], ci),
                "sm120_nic_rail_await_fold_graph_op": ([vp, vp], ci), "sm120_nic_rail_destroy": ([vp], ci),
            })
        return _EP_IPC_LIB_CACHE[chosen]

def _nic_handle_addr(h: Any) -> int:
    if h is None:
        return 0
    if isinstance(h, int) and not isinstance(h, bool):
        return int(h)
    if isinstance(h, ctypes.c_void_p):
        return int(h.value or 0)
    for attr in ("handle", "ptr", "value"):
        v = getattr(h, attr, None)
        if isinstance(v, int) and not isinstance(v, bool) and v != 0:
            return int(v)
        if isinstance(v, ctypes.c_void_p) and v.value:
            return int(v.value)
    return 0


def _current_cuda_stream_ptr(device: torch.device) -> int: return int(torch.cuda.current_stream(device).cuda_stream)

def _find_nvcc(nvcc: str = "nvcc") -> str | None:
    return shutil.which(nvcc) or next((c for c in ("/usr/local/cuda/bin/nvcc", "/usr/local/cuda-13.3/bin/nvcc", "/usr/local/cuda-12.8/bin/nvcc") if Path(c).is_file()), None)

def _build_cached_cuda_so(sources: Sequence[Path], name_prefix: str, *, extra_flags: Sequence[str] = (), output_path: str | Path | None = None, arch: str = "sm_120a", nvcc: str = "nvcc", force_rebuild: bool = False) -> Path:
    h = hashlib.sha256(f"{name_prefix}:{arch}:{extra_flags}".encode())
    for p in sources:
        if not p.is_file(): raise FileNotFoundError(f"SM120 CUDA source not found: {p}")
        h.update(p.name.encode()); h.update(p.read_bytes())
    out = Path(output_path).resolve() if output_path is not None else (_CACHE_DIR / f"{name_prefix}_{arch}_{h.hexdigest()[:16]}.so")
    if out.is_file() and not force_rebuild: return out
    if (nvcc_bin := _find_nvcc(nvcc)) is None: raise RuntimeError(f"nvcc not found; cannot build {out.name}")
    out.parent.mkdir(parents=True, exist_ok=True)
    num, tmp = arch.removeprefix("sm_").removeprefix("compute_"), out.with_suffix(f".{os.getpid()}.tmp.so")
    res = subprocess.run([nvcc_bin, "-O3", "--use_fast_math", f"-gencode=arch=compute_{num},code=sm_{num}", "--shared", "-Xcompiler", "-fPIC", *extra_flags, *(str(p) for p in sources), "-o", str(tmp)], capture_output=True, text=True, check=False)
    if res.returncode != 0: tmp.unlink(missing_ok=True); raise RuntimeError(f"nvcc build failed ({res.returncode}):\n{res.stdout}\n{res.stderr}")
    os.replace(tmp, out); return out

def load_sm120_ops_lib(lib_path: str | Path | None = None, *, arch: str = "sm_120a", force_rebuild: bool = False) -> ctypes.CDLL:
    with _LIB_LOCK:
        p = Path(lib_path).resolve() if lib_path is not None else (Path(env_p).resolve() if ((env_p := os.environ.get("SM120_OPS_LIB")) and Path(env_p).is_file()) else _build_cached_cuda_so((_GRAPH_EXEC_CU_PATH,), "libsm120_graph_exec", arch=arch, force_rebuild=force_rebuild))
        if p not in _OPS_LIB_CACHE:
            for soname in ("libcuda.so.1", "libcuda.so"):
                with contextlib.suppress(OSError): ctypes.CDLL(soname, mode=ctypes.RTLD_GLOBAL); break
            vp, i32, rc = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int
            _OPS_LIB_CACHE[p] = _bind_cdll_symbols(ctypes.CDLL(str(p)), {
                "sm120_graph_create": ([vp, i32, vp, i32, i32, vp, vp, ctypes.c_int64, i32, vp, vp, i32, vp, i32], vp),
                "sm120_graph_run": ([vp, vp, i32, vp], rc), "sm120_graph_is_captured": ([vp], i32), "sm120_graph_destroy": ([vp], None),
            })
        return _OPS_LIB_CACHE[p]

def is_sm120_ops_backend_available(device: Any = None) -> bool:
    return bool(torch.cuda.is_available() and torch.cuda.get_device_capability(torch.device(device) if device is not None else torch.device("cuda"))[0] >= 12)

@dataclass(frozen=True)
class SM120CollectiveBinding:
    op_index: int; kind: CollectiveAlgebra; alg_class: int; red_op: int; wire_codec: CodecExpr; native_push_symbol: str; native_wait_symbol: str
    slot_in: int; slot_out: int; rows: int; cols: int; pipeline_tiles: int; est_exposed_comm_us: float
    collective_schedule: tuple[Any, ...] = (); fabric_schedule: Any = None; wire_codec_id: int = 3; monoid_op_id: int = 1; transfer_edge: Any = None
    strip_axis: str = "row"; chain_stages: tuple[tuple[int, int], ...] = (); self_sync_prev: bool = False
    epilogue_fusion: CrossingEpilogueFusion | None = None
    rank_shard_bytes: tuple[int, ...] = (); rank_row_offsets: tuple[int, ...] = (); rank_row_counts: tuple[int, ...] = (); is_relay_switch: bool = False
    monoid_fold_kernel: Any = None; combine_ir: Any = None

@dataclass(frozen=True)
class SM120SyncEventBinding:
    edge_id: str; producer_op: str; consumer_op: str; stream_src: int; stream_dst: int
    event_handle: int = 0; sync_domain: str = ""; is_cross_engine: bool = False; is_cross_rank: bool = False

@dataclass
class _Sm120CuFuncEntry:
    kernel_name: str; launch_desc: Any; arg_storage: tuple[Any, ...]; param_ptrs: Any
    grid: tuple[int, int, int]; block: tuple[int, int, int]; smem_bytes: int
    indirect_grid: IndirectGridSpec | None = None; launch_contract: Any = None
    kernel_source: Any = None; compiled_kernel: Any = None; owned_cubin_module: int = 0; driver: Any = None
    slot_bind_slots_buf: Any = None; slot_bind_params_buf: Any = None

def _make_vc_seq_bump_kernel_source() -> Any:
    """Tiny 1-thread CUDA kernel that advances ``dev_seq[vc_id]`` after a sender-only TILE_PUBLISH."""
    import hashlib
    from .sm120_jit_codegen import Sm120JitKernelSource

    src = (
        'extern "C" __global__ void sm120_vc_seq_bump(\n'
        '    unsigned int* __restrict__ dev_seq,\n'
        '    const void* __restrict__ _keep_out,\n'
        '    int vc_id\n'
        ') {\n'
        '    (void)_keep_out;\n'
        '    if (blockIdx.x == 0 && threadIdx.x == 0) {\n'
        '        dev_seq[vc_id] = dev_seq[vc_id] + 1u;\n'
        '    }\n'
        '}\n'
    )
    return Sm120JitKernelSource(
        kernel_name="sm120_vc_seq_bump",
        cuda_source=src,
        source_sha256=hashlib.sha256(src.encode("utf-8")).hexdigest(),
        program_kind="vc_seq_bump",
        monoid_kind=MonoidKind.OVERWRITE,
        epilogue_ops=(),
        param_names=("dev_seq", "_keep_out", "vc_id"),
        param_ctypes=("ptr", "ptr", "i32"),
        default_block=(1, 1, 1),
        smem_bytes=0,
        features=("vc_seq_bump",),
        stage_role=StageRole.VC_SEQ_BUMP,
    )


def _make_copy_bytes_kernel_source() -> Any:
    """Tiny CUDA kernel copying local auxiliary carrier bytes on sender-only C1/C2 stages (e.g. rank 0 prefix scan)."""
    import hashlib
    from .sm120_jit_codegen import Sm120JitKernelSource

    src = (
        'extern "C" __global__ void sm120_copy_aux_local(\n'
        '    const unsigned char* __restrict__ src,\n'
        '    unsigned char* __restrict__ dst,\n'
        '    int nbytes\n'
        ') {\n'
        '    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);\n'
        '    const int stride = static_cast<int>(gridDim.x * blockDim.x);\n'
        '    for (int i = tid; i < nbytes; i += stride) {\n'
        '        dst[i] = src[i];\n'
        '    }\n'
        '}\n'
    )
    return Sm120JitKernelSource(
        kernel_name="sm120_copy_aux_local",
        cuda_source=src,
        source_sha256=hashlib.sha256(src.encode("utf-8")).hexdigest(),
        program_kind="copy_aux_local",
        monoid_kind=MonoidKind.OVERWRITE,
        epilogue_ops=(),
        param_names=("src", "dst", "nbytes"),
        param_ctypes=("ptr", "ptr", "i32"),
        default_block=(64, 1, 1),
        smem_bytes=0,
        features=("copy_aux_local",),
        stage_role=StageRole.COPY_AUX_LOCAL,
    )


def _make_strided_2d_pack_kernel_source() -> Any:
    """Pack a non-contiguous 2D quotient sub-block [s_rows, s_cols] out of row-major [rows, cols] into contiguous staging."""
    import hashlib
    from .sm120_jit_codegen import Sm120JitKernelSource

    src = (
        'extern "C" __global__ void sm120_strided_2d_pack(\n'
        '    const unsigned char* __restrict__ src,\n'
        '    unsigned char* __restrict__ dst,\n'
        '    int s_rows, int row_stride_b, int sub_row_b, int base_off_b\n'
        ') {\n'
        '    const int total = s_rows * sub_row_b;\n'
        '    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);\n'
        '    const int stride = static_cast<int>(gridDim.x * blockDim.x);\n'
        '    for (int i = tid; i < total; i += stride) {\n'
        '        const int r = i / sub_row_b;\n'
        '        const int c = i - r * sub_row_b;\n'
        '        dst[i] = src[base_off_b + r * row_stride_b + c];\n'
        '    }\n'
        '}\n'
    )
    return Sm120JitKernelSource(
        kernel_name="sm120_strided_2d_pack",
        cuda_source=src,
        source_sha256=hashlib.sha256(src.encode("utf-8")).hexdigest(),
        program_kind="strided_2d_pack",
        monoid_kind=MonoidKind.OVERWRITE,
        epilogue_ops=(),
        param_names=("src", "dst", "s_rows", "row_stride_b", "sub_row_b", "base_off_b"),
        param_ctypes=("ptr", "ptr", "i32", "i32", "i32", "i32"),
        default_block=(128, 1, 1),
        smem_bytes=0,
        features=("strided_2d_pack",),
        stage_role=StageRole.STRIDED_2D_PACK,
    )


def _make_strided_2d_unpack_kernel_source() -> Any:
    """Scatter a contiguous 2D quotient sub-block [s_rows, s_cols] back into row-major [rows, cols] at base_off_b."""
    import hashlib
    from .sm120_jit_codegen import Sm120JitKernelSource

    src = (
        'extern "C" __global__ void sm120_strided_2d_unpack(\n'
        '    const unsigned char* __restrict__ src,\n'
        '    unsigned char* __restrict__ dst,\n'
        '    int s_rows, int row_stride_b, int sub_row_b, int base_off_b\n'
        ') {\n'
        '    const int total = s_rows * sub_row_b;\n'
        '    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);\n'
        '    const int stride = static_cast<int>(gridDim.x * blockDim.x);\n'
        '    for (int i = tid; i < total; i += stride) {\n'
        '        const int r = i / sub_row_b;\n'
        '        const int c = i - r * sub_row_b;\n'
        '        dst[base_off_b + r * row_stride_b + c] = src[i];\n'
        '    }\n'
        '}\n'
    )
    return Sm120JitKernelSource(
        kernel_name="sm120_strided_2d_unpack",
        cuda_source=src,
        source_sha256=hashlib.sha256(src.encode("utf-8")).hexdigest(),
        program_kind="strided_2d_unpack",
        monoid_kind=MonoidKind.OVERWRITE,
        epilogue_ops=(),
        param_names=("src", "dst", "s_rows", "row_stride_b", "sub_row_b", "base_off_b"),
        param_ctypes=("ptr", "ptr", "i32", "i32", "i32", "i32"),
        default_block=(128, 1, 1),
        smem_bytes=0,
        features=("strided_2d_unpack",),
        stage_role=StageRole.STRIDED_2D_UNPACK,
    )


def _make_op_desc(op_kind: int, *, flags: int = 0, in_slots: Sequence[int] = (), out_slots: Sequence[int] = (), u: Sequence[int] = (), f: Sequence[float] = ()) -> Any:
    if int(op_kind) != int(SM120_GRAPH_OP_CU_FUNCTION):
        if len(in_slots) > 8:
            raise ValueError(f"Sm120OpDesc op_kind={op_kind} has {len(in_slots)} in_slots > 8")
        if len(out_slots) > 4:
            raise ValueError(f"Sm120OpDesc op_kind={op_kind} has {len(out_slots)} out_slots > 4")
    if len(u) > 8 or len(f) > 4:
        raise ValueError(f"Sm120OpDesc op_kind={op_kind} exceeds u/f capacity (u={len(u)}/8, f={len(f)}/4)")
    desc = Sm120OpDesc()
    desc.op_kind, desc.flags, desc.num_in, desc.num_out = int(op_kind), int(flags), len(in_slots), len(out_slots)
    for k in range(8): desc.in_slots[k] = int(in_slots[k]) if k < len(in_slots) else -1
    for k in range(4): desc.out_slots[k] = int(out_slots[k]) if k < len(out_slots) else -1
    for k, uv in enumerate(u[:8]): desc.u[k] = int(uv)
    for k, fv in enumerate(f[:4]): desc.f[k] = float(fv)
    return desc

def _pack_cu_func_slot_map(param_indices: Sequence[int], count: int) -> int:
    val = 0
    for k in range(count):
        pidx = 0xFF if (k >= len(param_indices) or int(param_indices[k]) < 0) else int(param_indices[k])
        if pidx != 0xFF and pidx >= SM120_CU_FUNC_MAX_PARAMS: raise ValueError(f"Param index {pidx} exceeds SM120_CU_FUNC_MAX_PARAMS={SM120_CU_FUNC_MAX_PARAMS}")
        val |= (pidx & 0xFF) << (k * 8)
    return val - (1 << 64) if val >= (1 << 63) else val

def _resolve_block_dim(src: Any, launch_contract: Any = None) -> tuple[int, int, int]:
    bd = getattr(launch_contract, "required_block_dim", None) if launch_contract is not None else None
    if bd is None:
        raw_bd = getattr(src, "default_block", None) or getattr(src, "required_block_dim", None)
        bd = raw_bd if (raw_bd is not None and len(raw_bd) == 3) else (128, 1, 1)
    return (max(1, int(bd[0])), max(1, int(bd[1])), max(1, int(bd[2])))

def _infer_grid_for_kernel(src: Any, sop: Any, solved: Any, *, launch_contract: Any = None) -> tuple[int, int, int]:
    """Read emitter-owned launch grid directly from IndirectGridSpec / KernelLaunchContract / src (zero runtime type inference)."""
    del solved
    if (ind := extract_indirect_grid_spec(getattr(sop, "attrs", None), getattr(sop, "tile_program", None))) is not None:
        return ind.max_grid
    lc_grid = getattr(launch_contract, "launch_grid", None) if launch_contract is not None else None
    lg = lc_grid if lc_grid is not None else getattr(src, "launch_grid", None)
    if lg is not None:
        return (max(1, int(lg[0])), max(1, int(lg[1])), max(1, int(lg[2])))
    raise UnsupportedMeshIROpError(f"SM120 kernel {getattr(src, 'kernel_name', '?')!r} missing emitter-owned launch_grid in KernelLaunchContract")

def _infer_kernel_args(src: Any, sop: Any, solved: Any) -> list[Any]:
    pnames, pctypes = tuple(getattr(src, "param_names", ()) or ()), tuple(getattr(src, "param_ctypes", ()) or ())
    if not pctypes and hasattr(src, "param_layout"):
        pctypes, pnames = tuple(_CUBIN_PARAM_CTYPE[p.kind] for p in src.param_layout.params), tuple(p.name for p in src.param_layout.params)
    tp, plan, tcfg = getattr(sop, "tile_program", None), getattr(sop, "plan", None), dict(getattr(src, "tile_config", ()) or ())
    ep_p, meta, attrs = dict(getattr(getattr(tp, "epilogue", None), "params", ()) or ()), dict(getattr(tp, "metadata", ()) or ()), sop.attrs
    role = getattr(src, "stage_role", StageRole.NONE)
    orig_tp = tp.split_original_prog if tp is not None and tp.split_stage == SplitStage.FINAL else None
    dim_tp = orig_tp if orig_tp is not None else tp
    b, m, n, k = max(1, int(getattr(dim_tp, "batch", 1))), max(1, int(getattr(dim_tp, "m", 1))), max(1, int(getattr(dim_tp, "n", 1))), max(1, int(getattr(dim_tp, "k", 1)))
    sk = max(1, int(tcfg.get("split_k", tcfg.get("splits", getattr(plan, "split_factor", 1)))))
    nel = max(1, int(getattr(solved.edges.get(sop.out_edges[0]) if getattr(sop, "out_edges", ()) else None, "num_elems", b * m * n)))
    pn_low = {p.lower() for p in pnames}
    rc_flags = int((attrs.flags if attrs.flags is not None else meta.get("flags", (1 if meta.get("decay_aware", True) else 0) | (4 if meta.get("one_minus_decay", False) else 0))) or 0)
    def _fscalar(key: str, default: float, *aliases: str) -> float:
        return next((float(sm[kc]) for kc in (key, *aliases) for sm in (ep_p, meta) if sm.get(kc) is not None), float(next((getattr(attrs, k) for k in (key, *aliases) if getattr(attrs, k, None) is not None), default)))
    cep = resolve_canonical_epilogue(tp) if tp is not None else None
    in_l: Sequence[Any] = getattr(dim_tp, "inputs", ()) if dim_tp is not None else ()
    in0_s, in1_s = (getattr(in_l[0], "scale", None) if len(in_l) >= 1 else None), (getattr(in_l[1], "scale", None) if len(in_l) >= 2 else None)
    scalars: dict[str, Any] = {
        "b": b, "batch": b, "bh": b, "m": (b * m) if role is StageRole.RECURRENT_CARRY else m,
        "rows": (b * m) if role in (StageRole.REPR_CONVERT, StageRole.RMS_NORM, StageRole.ROPE, StageRole.POINTWISE, StageRole.MONOID_FOLD) else m, "q_len": m, "sq": m, "kv_len": k, "skv": k, "l": k,
        "n": nel if ("m" not in pn_low and "rows" not in pn_low) else n, "n_out": n, "v": n, "cols": n, "dim": n, "h": n,
        "d": k if ("v" in pn_low and "d" in pn_low) else n, "head_dim": n, "dk": int(meta.get("D_k", n)), "dv": int(meta.get("D_v", n)),
        "k": k, "kv": k, "in_dim": k, "out_dim": n, "split_k": sk, "split_kv": int(tcfg.get("split_kv", sk)), "splits": sk, "n_parts": sk, "numel": nel, "total": nel,
        "num_blocks": (nel + 63) // 64,
        "pub_epoch": int(meta.get("pub_epoch", 1) or 1),
        "prng_seed": int(meta.get("prng_seed", getattr(attrs, "prng_seed", 0x9E3779B9) or 0x9E3779B9)) & 0xFFFFFFFF,
        "k_hi": int(meta.get("outlier_split_k", getattr(attrs, "outlier_split_k", 0) or 0)),
        "flags": rc_flags, "eps": _fscalar("eps", 1e-6), "scale": _fscalar("scale", 1.0),
        "temperature": _fscalar("temperature", 1.0),
        "gumbel_window": _fscalar("gumbel_window", 16.0),
        "alpha": float(cep.alpha) if (cep is not None and cep.alpha != 1.0) else _fscalar("alpha", 1.0),
        "beta": float(cep.beta) if (cep is not None and cep.beta != 0.0) else _fscalar("beta", 0.0),
        "softcap": float(cep.softcap) if (cep is not None and cep.softcap != 0.0) else _fscalar("softcap", 0.0),
        "scale_a": _fscalar("scale_a", float(in0_s) if in0_s is not None else 1.0, "a_scale"),
        "scale_b": _fscalar("scale_b", float(in1_s) if in1_s is not None else 1.0, "b_scale"),
        "scale_w": _fscalar("scale_w", float(in1_s) if in1_s is not None else 1.0, "w_scale"),
        "scale_o": _fscalar("scale_o", 1.0, "o_scale"),
    }
    if (idom := getattr(tp, "indirect_domain", None)) is not None:
        imode, gcnt = getattr(idom, "mode", ""), int(getattr(idom, "group_count", 1))
        if imode is IndirectMode.GROUPED_MOE: scalars["num_experts"] = gcnt
        elif imode is IndirectMode.RAGGED_EP: scalars.update({"num_ranks": gcnt, "total_routed": int(m if (tr := (attrs.total_routed if attrs.total_routed is not None else meta.get('total_routed', m))) is None else tr)})
        elif imode is IndirectMode.PAGED_KV:
            scalars["batch_seqs"] = int(b if (bs := (attrs.batch_seqs if attrs.batch_seqs is not None else meta.get('batch_seqs', b))) is None else bs)
            if (mp := (attrs.max_pages if attrs.max_pages is not None else meta.get('max_pages', meta.get('max_pages_per_seq')))) is not None: scalars["max_pages"] = int(mp)
    for ok in ("num_experts", "num_ranks", "total_routed", "batch_seqs", "max_pages", "vc_id", "sf_expert_stride", "slot_div_magic", "dyadic_m", "dyadic_shift"):
        if (value := getattr(attrs, ok, None)) is not None: scalars[ok] = value
        elif ok in meta and meta[ok] is not None and ok not in scalars: scalars[ok] = meta[ok]
    if (tx_e := extract_transfer_edge(sop)) is not None and "vc_id" not in scalars: scalars["vc_id"] = int(getattr(tx_e, "vc_id", 0))
    if len(in_l) >= 2 and getattr(in_l[1], "domain", None) is not None:
        for s_idx, spec in enumerate(getattr(in_l[1].domain, "strata", ()) or ()): scalars[f"k_s{s_idx}"] = int(getattr(spec, "col_extent", 0))
    args: list[Any] = []
    for idx, ct in enumerate(pctypes):
        if ct == "ptr": args.append(0); continue
        raw_nm = pnames[idx] if idx < len(pnames) else ""
        if (nm := raw_nm.lower()) in scalars: val = scalars[nm]
        elif raw_nm in attrs.__dataclass_fields__ and getattr(attrs, raw_nm) is not None: val = getattr(attrs, raw_nm)
        elif raw_nm in meta: val = meta[raw_nm]
        else: raise UnsupportedMeshIROpError(f"Unknown SM120 scalar kernel parameter {raw_nm!r} (ctype={ct!r}) for op {getattr(sop, 'op_id', '?')!r} ({role!r})")
        args.append(float(val) if ct == "f32" else int(val))
    return args


class CompiledSM120MeshGraph(BaseSolvedGraphExecutor):
    """Single canonical branchless SM120 CUDA Graph executor for ``SolvedTileGraph``."""

    _bundle_node_kw = "node"

    def __init__(
        self, graph_or_program: Any, *, min_snr_db: float | None = None,
        sample_inputs: Sequence[torch.Tensor] | None = None, input_names: Sequence[str] | None = None,
        output_names: Sequence[str] | None = None, param_tensors: Mapping[str, torch.Tensor] | None = None,
        packed_weights: Any = None, world_size: int = 1, rank: int = 0,
        page_table_plan: Any = None, program_id: str | None = None, shared_page_table_buf: torch.Tensor | None = None,
        peer_ipc_handles: Sequence[Any] | Mapping[int, Any] | None = None, peer_device_ids: Sequence[int] | None = None,
        peer_ptrs: Sequence[int] | Mapping[int | str, int] | None = None, node: NodeArch | None = None,
        nic_rail_handle: Any = None, moe_offloader: SM120MoEOffloader | None = None,
    ) -> None:
        self.min_snr_db: float | None = float(min_snr_db) if min_snr_db is not None else None
        if self.min_snr_db is not None and not math.isfinite(self.min_snr_db): raise ValueError(f"min_snr_db must be finite, got {min_snr_db!r}")
        self.world_size, self.rank = self._validate_rank_world(rank, world_size)
        self.program_id: str | None = str(program_id) if program_id is not None else None
        self.packed_weights, self.shared_page_table_buf = packed_weights, shared_page_table_buf
        self.param_tensors = merge_param_tensors(param_tensors, packed_weights, packed_overrides_param=False)
        self.peer_ipc_handles, self.peer_ptrs = peer_ipc_handles, peer_ptrs
        self._nic_rail_handle: Any = nic_rail_handle
        self.moe_offloader: SM120MoEOffloader | None = moe_offloader
        self._offloaded_param_slots: list[tuple[int, str]] = []
        self.peer_device_ids: tuple[int, ...] = tuple(int(d) for d in peer_device_ids) if peer_device_ids is not None else ()
        self.node_arch: NodeArch = self._resolve_node_arch(graph_or_program, node, label="CompiledSM120MeshGraph")
        self._explicit_node, self._handle, self._shared_pt_slot = (node is not None), 0, -1
        self._lib: ctypes.CDLL | None = None; self._device: torch.device | None = None; self._io_ptrs_buf: Any = None; self._cu_memcpy_dtod_async: Any = None
        self._device_params: list[tuple[int, torch.Tensor, int]] = []; self._out_bufs: list[torch.Tensor] = []; self._out_views: list[torch.Tensor | None] = []; self._step_stage_bufs: list[torch.Tensor] = []
        self._persistent_dev_bufs: dict[str, torch.Tensor] = {}; self._persistent_port_slots: dict[str, tuple[int, int, int]] = {}; self._persistent_own_bufs: list[tuple[int, str, int]] = []
        self.page_table_slab_offsets: dict[str | BufferRef, int] = {}; self._cu_func_entries: list[_Sm120CuFuncEntry] = []; self._sync_events: list[SM120SyncEventBinding] = []
        self._opened_ipc_ptrs: list[int] = []; self._peer_dev_ptrs: list[int] = []; self._peer_access_enabled: set[tuple[int, int]] = set()
        self.solved_tile_graph: Any = None; self.lowered_graph: LoweredSolvedGraph | None = None
        self.collective_bindings: tuple[SM120CollectiveBinding, ...] = (); self.indirect_bindings: dict[str, IndirectGridSpec] = {}
        self._edge_slots: dict[str, int] = {}
        self.op_descs: tuple[Any, ...] = (); self.slot_names: tuple[str, ...] = (); self.slot_bytes: tuple[int, ...] = ()
        self.slot_alias_base: tuple[int, ...] = (); self.slot_alias_offset: tuple[int, ...] = (); self.aux_i64: tuple[int, ...] = (); self.aux_f32: tuple[float, ...] = ()
        self.user_ph_names: list[str] = []; self.out_names: list[str] = []; self._io_param_slots: list[tuple[int, str]] = []; self._io_output_specs: list[tuple[int, str, tuple[int, ...], torch.dtype]] = []
        self._waterfill_cuda_mods: dict[int, tuple[int, int]] = {}; self._waterfill_driver: Any = None
        self.num_io = self.num_slots = self.num_ops = self.fused_ops = self.arena_bytes = self.scratch_bytes = 0
        solved = self._resolve_to_solved_tile_graph(graph_or_program, sample_inputs=sample_inputs, input_names=input_names, output_names=output_names)
        if not param_tensors and solved.source_graph is not None and solved.source_graph.source_program is not None:
            param_tensors = solved.source_graph.source_program.parameters()
            self.param_tensors = merge_param_tensors(param_tensors, self.packed_weights, packed_overrides_param=False)
        self._phase = None
        if solved.scalar_specialization is not None:
            from .phase_execution import PhaseExecution
            arch = self.node_arch
            def instantiate(graph: Any, weights: dict[str, torch.Tensor]) -> CompiledSM120MeshGraph:
                return CompiledSM120MeshGraph(graph, node=arch, param_tensors=weights, min_snr_db=min_snr_db,
                    input_names=input_names, output_names=output_names, world_size=world_size, rank=rank,
                    peer_ipc_handles=peer_ipc_handles, peer_device_ids=peer_device_ids, peer_ptrs=peer_ptrs,
                    nic_rail_handle=nic_rail_handle, moe_offloader=moe_offloader)
            self._phase = PhaseExecution(solved, param_tensors or {}, instantiate)
            solved, param_tensors = self._phase.physical(self._phase.channels)
            self.param_tensors = param_tensors
        eff_pack_params = param_tensors
        if self.moe_offloader is not None and self.packed_weights is None and param_tensors is not None:
            eff_pack_params = dict(param_tensors)
            for ename in (*(getattr(solved, "input_edges", ()) or ()), *(getattr(solved, "weight_edges", ()) or ())):
                if self.moe_offloader.owns_param(ename) and ename not in eff_pack_params:
                    eff_pack_params[ename] = self.moe_offloader.param_slot_view(ename)
        if (pw := auto_pack_weights(solved, eff_pack_params, self.packed_weights)) is not self.packed_weights:
            self.packed_weights = pw
            self.param_tensors = merge_param_tensors(param_tensors, self.packed_weights, packed_overrides_param=True)
        if self.moe_offloader is not None:
            for ename in (*(getattr(solved, "input_edges", ()) or ()), *(getattr(solved, "weight_edges", ()) or ())):
                if self.moe_offloader.owns_param(ename) and ename not in self.param_tensors:
                    self.param_tensors[ename] = self.moe_offloader.param_slot_view(ename)
        if self.min_snr_db is not None: validate_error_certificate(solved, self.min_snr_db)
        self._compile_solved_tile_graph(solved, page_table_plan=page_table_plan)
        if sample_inputs is not None: validate_sample_inputs(sample_inputs, self.user_ph_names, getattr(solved, "edges", None) or {})

    @property
    def sync_events(self) -> tuple[SM120SyncEventBinding, ...]: return tuple(self._sync_events)

    def _resolve_to_solved_tile_graph(self, graph_or_program: Any, *, sample_inputs: Sequence[torch.Tensor] | None, input_names: Sequence[str] | None, output_names: Sequence[str] | None) -> Any:
        if hasattr(graph_or_program, "ops") and hasattr(graph_or_program, "edges") and hasattr(graph_or_program, "dp_plan"):
            return graph_or_program
        from .fx_lower import lift_fx_to_mesh_ir
        from .graph_lowering_dp import compile_to_solved_tile_graph
        from .numerics_ir import MeshIRGraph
        ir_graph = graph_or_program if isinstance(graph_or_program, MeshIRGraph) else lift_fx_to_mesh_ir(graph_or_program)[0]
        if sample_inputs is not None:
            for idx, t in enumerate(sample_inputs):
                if not isinstance(t, torch.Tensor):
                    raise TypeError(f"sample_inputs[{idx}] must be a torch.Tensor, got {type(t).__name__}")
        eb = ErrorBudget(max_rel_rmse=10.0 ** (-self.min_snr_db / 20.0)) if self.min_snr_db is not None else None
        return compile_to_solved_tile_graph(ir_graph, self.node_arch, input_names=input_names, output_names=output_names, world_size=self.world_size, rank=self.rank, error_budget=eb)

    def _lower_graph_with_transfers(self, solved: Any) -> LoweredSolvedGraph:
        solved = inject_outer_fission_metadata(solved)
        non_tx = tuple(sop for sop in solved.ops if extract_transfer_edge(sop) is None)
        if len(non_tx) == len(solved.ops):
            return lower_solved_tile_graph(solved, self.node_arch)
        if not non_tx:
            return LoweredSolvedGraph(solved, (), float(getattr(getattr(solved, "dp_plan", None), "total_est_us", 0.0)), solver_ledger=solved.solver_ledger)
        return replace(lower_solved_tile_graph(replace(solved, ops=non_tx), self.node_arch), solved_graph=solved)

    def _bind_stage_ptr_slots(self, k_src: Any, sop: Any, s_in: list[int], s_out: list[int], s_ep_in: Sequence[int], ensure_slot: Callable[..., int], slot_bytes: list[int], *, op_idx: int = 0, resolve_scratch: Callable[..., int] | None = None, alloc_staging_slot: Callable[..., int] | None = None) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        pnames = tuple(getattr(k_src, "param_names", ()) or ())
        pctypes = tuple(getattr(k_src, "param_ctypes", ()) or ())
        if pbinds := tuple(getattr(k_src, "ptr_bindings", ()) or ()):
            in_sp_b, out_sp_b = list[tuple[int, int]](), list[tuple[int, int]]()
            op_attrs = sop.attrs
            partial_edge_map = dict(op_attrs.split_partial_edge_map or ())
            ep_in_edges = tuple(op_attrs.epilogue_in_edges or ())
            w_edge, smap = resolve_weight_stream_map(sop, self.packed_weights)
            if self.moe_offloader is not None:
                if w_edge is None and len(sop.in_edges) >= 2 and self.moe_offloader.owns_param(sop.in_edges[1]):
                    w_edge = sop.in_edges[1]
                if w_edge is not None and self.moe_offloader.owns_param(w_edge):
                    if off_smap := self.moe_offloader.param_stream_map(w_edge):
                        smap = off_smap
            pidx_of = {nm: i for i, nm in enumerate(pnames)}
            max_in_idx = max((int(k) for _, r, k in pbinds if r == BindingRole.IN_EDGE), default=-1)
            base_in_cnt = max(max_in_idx + 1, 2 if w_edge is not None else 0)
            for pnm, role, key in pbinds:
                if pnm not in pidx_of or (pidx_of[pnm] < len(pctypes) and pctypes[pidx_of[pnm]] != "ptr"):
                    raise UnsupportedMeshIROpError(f"Op {getattr(sop, 'op_id', '?')!r} explicit ptr_binding ({pnm!r}, {role!r}, {key!r}) not a ptr param in {pnames!r}")
                pi = pidx_of[pnm]
                if role == BindingRole.IN_EDGE:
                    idx = int(key)
                    if idx >= len(s_in): raise UnsupportedMeshIROpError(f"Op {sop.op_id!r} ptr_binding {pnm!r} needs in_edge[{idx}], only {len(s_in)} present")
                    in_sp_b.append((s_in[idx], pi))
                elif role == BindingRole.OUT_EDGE:
                    idx = int(key)
                    if idx >= len(s_out): raise UnsupportedMeshIROpError(f"Op {sop.op_id!r} ptr_binding {pnm!r} needs out_edge[{idx}], only {len(s_out)} present")
                    out_sp_b.append((s_out[idx], pi))
                elif role in (BindingRole.SCRATCH_IN, BindingRole.SCRATCH_OUT):
                    if key in partial_edge_map:
                        sc_slot = ensure_slot(str(partial_edge_map[key]))
                    elif resolve_scratch is not None:
                        sc_slot = resolve_scratch(sop, op_idx, BufferPurpose(key))
                    else:
                        raise UnsupportedMeshIROpError(f"Op {sop.op_id!r} ptr_binding {pnm!r} needs scratch {key!r} but no resolve_scratch provided")
                    (in_sp_b if role == BindingRole.SCRATCH_IN else out_sp_b).append((sc_slot, pi))
                elif role in (BindingRole.ACT_SCALE, BindingRole.ACT_SIDEBAND):
                    sb_map = dict(op_attrs.act_sideband_edges or ())
                    sa_e = sb_map.get(key)
                    if not isinstance(sa_e, str) or not sa_e:
                        if key in ("act_scale_edge", StreamRole.ROW_SCALE):
                            sa_e = op_attrs.act_scale_edge or sb_map.get(StreamRole.ROW_SCALE) or sb_map.get(StreamRole.BLK64_SCALE)
                        elif key in ("act_hi_edge", StreamRole.HI_DATA):
                            sa_e = op_attrs.act_hi_edge or sb_map.get(StreamRole.HI_DATA)
                    if not isinstance(sa_e, str) or not sa_e:
                        raise UnsupportedMeshIROpError(f"Op {sop.op_id!r} ptr_binding {pnm!r} missing required sideband {key!r}")
                    in_sp_b.append((ensure_slot(sa_e), pi))
                elif role == BindingRole.WEIGHT_STREAM:
                    if (w_edge is None or key not in smap) and key == "data" and not smap and len(s_in) >= 2:
                        in_sp_b.append((s_in[1], pi))
                    elif w_edge is None or key not in smap:
                        raise UnsupportedMeshIROpError(f"Op {sop.op_id!r} ptr_binding {pnm!r} missing packed weight stream {key!r} (available={sorted(smap)})")
                    else:
                        soff, slen = smap[key]
                        st_slot = ensure_slot(w_edge, role=BufferRole.WEIGHT_PACKED, stream=key, alias_base=s_in[1], alias_off=soff)
                        slot_bytes[st_slot] = max(4, slen)
                        in_sp_b.append((st_slot, pi))
                elif role == BindingRole.EP_IN:
                    idx = int(key)
                    if ep_in_edges:
                        if idx >= len(ep_in_edges): raise UnsupportedMeshIROpError(f"Op {sop.op_id!r} ptr_binding {pnm!r} needs ep_in[{idx}], only {len(ep_in_edges)} present")
                        in_sp_b.append((ensure_slot(str(ep_in_edges[idx])), pi))
                    else:
                        eff_i = base_in_cnt + idx
                        if eff_i >= len(s_in): raise UnsupportedMeshIROpError(f"Op {sop.op_id!r} ptr_binding {pnm!r} needs ep_in[{idx}] (in_edge[{eff_i}]), only {len(s_in)} present")
                        in_sp_b.append((s_in[eff_i], pi))
                elif role in (BindingRole.PUB_GROUP_DONE, BindingRole.PUB_DOORBELL):
                    if alloc_staging_slot is not None:
                        pub_slot = alloc_staging_slot(f"{sop.op_id}__{role}", 1024, role=BufferRole.PUBLISH)
                    else:
                        pub_slot = ensure_slot(f"{sop.op_id}__{role}", role=BufferRole.PUBLISH, nbytes=1024)
                    out_sp_b.append((pub_slot, pi))
                else:
                    raise UnsupportedMeshIROpError(f"Op {sop.op_id!r} unsupported ptr_binding role={role!r}")
            return in_sp_b[:8], out_sp_b[:4]
        ptr_idx = [i for i, ct in enumerate(pctypes) if ct == "ptr"] or list(range(len(s_in) + len(s_out)))
        out_p, weight_p = frozenset(getattr(k_src, "output_param_names", ()) or ()), frozenset(getattr(k_src, "weight_param_names", ()) or ())
        w_edge, smap = resolve_weight_stream_map(sop, self.packed_weights)
        if self.moe_offloader is not None:
            if w_edge is None and len(sop.in_edges) >= 2 and self.moe_offloader.owns_param(sop.in_edges[1]):
                w_edge = sop.in_edges[1]
            if w_edge is not None and self.moe_offloader.owns_param(w_edge):
                if off_smap := self.moe_offloader.param_stream_map(w_edge):
                    smap = off_smap
        w_cands: dict[str, str] = {}
        for stream in smap:
            for cand in (f"w_{stream}", f"W_{stream}"):
                if not weight_p or cand in weight_p:
                    w_cands[cand] = stream
        if w_edge is not None and w_cands and (smap or self.packed_weights is not None):
            in_sp_l, out_sp_l, ic, oc = list[tuple[int, int]](), list[tuple[int, int]](), 0, 0
            for pi in ptr_idx:
                pnm = pnames[pi] if pi < len(pnames) else ""
                is_out = (pnm in out_p) if out_p else (pnm in ("O", "Y", "partial", "out", "out_base", "out_carry_q", "out_carry_sc"))
                if pnm in w_cands and w_cands[pnm] in smap:
                    soff, slen = smap[w_cands[pnm]]
                    st_slot = ensure_slot(w_edge, role=BufferRole.WEIGHT_PACKED, stream=w_cands[pnm], alias_base=s_in[1], alias_off=soff)
                    slot_bytes[st_slot] = max(4, slen)
                    in_sp_l.append((st_slot, pi))
                    ic = max(ic, 2)
                elif is_out and oc < len(s_out):
                    out_sp_l.append((s_out[oc], pi))
                    oc += 1
                elif ic < len(s_in):
                    in_sp_l.append((s_in[ic], pi))
                    ic += 1
                elif oc < len(s_out):
                    out_sp_l.append((s_out[oc], pi))
                    oc += 1
            return in_sp_l[:8], out_sp_l[:4]
        if out_p and pnames:
            in_ptrs = [pi for pi in ptr_idx if pi < len(pnames) and pnames[pi] not in out_p]
            out_ptrs = [pi for pi in ptr_idx if pi < len(pnames) and pnames[pi] in out_p]
            return [(s, in_ptrs[i]) for i, s in enumerate(s_in[: min(8, len(in_ptrs))])], [(s, out_ptrs[i]) for i, s in enumerate(s_out[: min(4, len(out_ptrs))])]
        in_sp = [(s, ptr_idx[i]) for i, s in enumerate(s_in[: min(8, len(ptr_idx))])]
        rem = ptr_idx[len(in_sp):]
        out_sp = [(s, rem[i]) for i, s in enumerate(s_out[: min(4, len(rem))])]
        return in_sp[:8], out_sp

    def _emit_transfer_op(self, sop: Any, op_idx: int, tx: Any, solved: Any, receipt: Any, ensure_slot: Callable[..., int], alloc_staging_slot: Callable[..., int], alloc_peer_ipc_slot: Callable[..., tuple[dict[int, tuple[int, int]], int, int]], active_lanes: dict[int, int], op_lane: dict[str, int], join_mask: int, emit_join: Callable[[int], None], descs: list[Any], colls: list[SM120CollectiveBinding], *, op_plan: Any = None, epilogue_fusion: CrossingEpilogueFusion | None = None) -> None:
        attrs = sop.attrs
        cex, solved_wc = discharge_transfer_receipt(receipt, sop.op_id, world_size=self.world_size)
        in_s = ensure_slot(sop.in_edges[0]) if sop.in_edges else 0
        out_s = ensure_slot(sop.out_edges[0]) if sop.out_edges else in_s
        self_sync = bool(getattr(op_plan, "self_sync_prev", False)) if op_plan is not None else False
        if not self_sync:
            emit_join(join_mask | ((1 << (active_lanes[in_s] - 1)) if in_s in active_lanes else 0))
        wc = solved_wc if solved_wc is not None else (getattr(tx, "codec", None) or attrs.wire_codec_expr or attrs.wire_codec)
        if wc is None:
            raise UnsupportedMeshIROpError(f"Transfer op {sop.op_id!r} missing solved wire_codec (got {wc!r}; silent bf16 fallback forbidden)")
        tp_tx = getattr(sop, "tile_program", None)
        pm_tx = tp_tx.page_map if tp_tx is not None else None
        tx_page = (pm_tx.output or next((p for _, _, p in pm_tx.inputs if p is not None), None)) if (pm_tx is not None and pm_tx.has_int8_page) else None
        in_st_tx, out_st_tx = getattr(sop, "in_state", None), getattr(sop, "out_state", None)
        is_i8_wc = False
        if isinstance(wc, CodecExpr):
            from .codec_algebra import AtomKind, SparseOutlierSplit, primary_codec_leaf
            _wc_core = wc.unwrap_transforms().core
            if isinstance(_wc_core, SparseOutlierSplit):
                _wc_core = _wc_core.bulk.unwrap_transforms().core
            is_i8_wc = getattr(primary_codec_leaf(_wc_core), "kind", None) == AtomKind.INT8
        elif isinstance(wc, str):
            is_i8_wc = wc.strip().lower() in ("int8", "i8", "had8", "int8_sym", "had8_i8")
        is_i8_transfer = bool(
            tx_page is not None
            or is_i8_wc
            or (in_st_tx is not None and getattr(in_st_tx, "is_i8", False))
            or (out_st_tx is not None and getattr(out_st_tx, "is_i8", False))
        )
        rows_pre, cols_pre = resolve_transfer_rows_cols(sop, solved, tx)
        tx_page_bytes = int(tx_page.layout.extent(max(1, rows_pre * cols_pre))) if tx_page is not None else 0
        elem_b_pre = 1 if is_i8_transfer else (4 if wc == ATOM_FP32 else 2)
        cex, active_ranks = apply_discharged_transfer_plans(
            cex, rank=self.rank, world_size=self.world_size,
            total_rows=1 if tx_page is not None else max(1, rows_pre),
            row_bytes=max(4, tx_page_bytes) if tx_page is not None else max(elem_b_pre, cols_pre * elem_b_pre),
        )
        if active_ranks is not None and self.rank not in active_ranks:
            if in_s != out_s:
                cp_nb = max(4, tx_page_bytes if tx_page is not None else (rows_pre * cols_pre * elem_b_pre))
                descs.append(self._build_cu_func_op_desc(_make_copy_bytes_kernel_source(), grid=(max(1, (cp_nb + 63) // 64), 1, 1), block=(64, 1, 1), args=[0, 0, int(cp_nb)], in_slot_params=[(in_s, 0)], out_slot_params=[(out_s, 1)], stream_lane=0))
            return
        transfer = sop.tile_program.op
        raw_mon = transfer.reduction(attrs.monoid_kind)
        tp_mon = getattr(getattr(sop, "tile_program", None), "monoid", None)
        combine_ir = transfer.combine or getattr(tx, "combine_ir", None) or attrs.combine_ir or (getattr(tp_mon, "resolved_combine_ir", None) if tp_mon is not None else None)
        from .algebra import (
            AFFINE_SCAN_COMBINE_IR, MATRIX_SCAN_COMBINE_IR, MAX_COMBINE_IR, MIN_COMBINE_IR,
            ONLINE_LSE_COMBINE_IR, ONLINE_SOFTMAX_COMBINE_IR, OVERWRITE_COMBINE_IR,
            SUM_COMBINE_IR, WELFORD_COMBINE_IR,
        )
        rows, cols = resolve_transfer_rows_cols(sop, solved, tx)
        orig_rows, orig_cols = rows, cols
        is_matrix_scan_ir = (combine_ir == MATRIX_SCAN_COMBINE_IR) or raw_mon is MonoidKind.MATRIX_SCAN
        builtin_hw_irs = (SUM_COMBINE_IR, MAX_COMBINE_IR, MIN_COMBINE_IR, OVERWRITE_COMBINE_IR, ONLINE_SOFTMAX_COMBINE_IR, ONLINE_LSE_COMBINE_IR, WELFORD_COMBINE_IR, AFFINE_SCAN_COMBINE_IR)
        is_custom_or_matrix_ir = bool(is_matrix_scan_ir or (combine_ir is not None and combine_ir not in builtin_hw_irs))
        monoid_fold_ksrc: Any = None
        i8_fold_ksrc: Any = None
        i8_fold_has_sb: bool = False
        i8_fold_is_blk64: bool = False
        i8_fold_has_tail: bool = False
        fold_row_f32: int = 0
        aux_in_s = ensure_slot(sop.in_edges[1]) if len(sop.in_edges) > 1 else -1
        aux_out_s = ensure_slot(sop.out_edges[1]) if len(sop.out_edges) > 1 else aux_in_s
        if is_i8_transfer and not is_custom_or_matrix_ir:
            from .algebra import monoid_of_combine
            mid = monoid_of_combine(combine_ir) if combine_ir is not None else raw_mon
            if mid not in (MonoidKind.OVERWRITE, MonoidKind.SUM, MonoidKind.C0_ADD, MonoidKind.C0_MAX, MonoidKind.C0_MIN):
                raise NotImplementedError(f"TODO: SM120 Tier-2 4x_i8 SWAR TransferOp fold for monoid={mid!r} (op={sop.op_id!r})")
            cid = int(TileWireCodec.RAW_U8)
            i8_fold_has_sb = (tx_page is None and aux_in_s >= 0)
            i8_fold_is_blk64 = bool(in_st_tx is not None and getattr(in_st_tx, "has_blk64_scale", False))
            i8_fold_has_tail = bool(tx_page is None and aux_in_s < 0 and (i8_fold_is_blk64 or bool(dict(getattr(tp_tx, "metadata", ()) or ()).get("has_tail_scale", False))))
            if tx_page is not None:
                tx_kind_pre = transfer.collective_kind.canonical
                if tx_kind_pre in (CollectiveAlgebra.ALL_TO_ALL, CollectiveAlgebra.ALLGATHER, CollectiveAlgebra.ALL_GATHER) and self.world_size > 1 and (tx_page_bytes % self.world_size) == 0:
                    rows, cols = self.world_size, tx_page_bytes // self.world_size
                else:
                    rows, cols = 1, tx_page_bytes
            elif i8_fold_has_tail:
                from .abi_schema import tail_scale_offset_bytes
                tot_el_i8 = max(1, rows * cols)
                tail_tot_b = tail_scale_offset_bytes(tot_el_i8, elem_bytes=1) + ((tot_el_i8 + 63) // 64) * 4
                rows, cols = 1, tail_tot_b
            if mid != MonoidKind.OVERWRITE and transfer.collective_kind.canonical not in (CollectiveAlgebra.ALL_TO_ALL, CollectiveAlgebra.ALLGATHER, CollectiveAlgebra.ALL_GATHER):
                from .sm120_jit_codegen import emit_sm120_i8_transfer_fold_cuda
                i8_fold_ksrc = emit_sm120_i8_transfer_fold_cuda(
                    monoid_kind=mid, page=tx_page,
                    has_sideband_scale=i8_fold_has_sb, is_blk64_scale=i8_fold_is_blk64, has_tail_scale=i8_fold_has_tail,
                )
        elif is_custom_or_matrix_ir:
            from .sm120_jit_codegen import emit_sm120_monoid_fold_cuda
            eff_cir = combine_ir if combine_ir is not None else MATRIX_SCAN_COMBINE_IR
            mat_k_v = max(2, int(attrs.mat_k or attrs.D_k or rows)) if is_matrix_scan_ir else 0
            if attrs.carrier_vec_len is not None:
                cvec_v = int(attrs.carrier_vec_len)
            elif is_matrix_scan_ir and attrs.D_v is not None:
                cvec_v = int(attrs.D_v)
            elif is_matrix_scan_ir and cols > mat_k_v * mat_k_v and ((cols - mat_k_v * mat_k_v) % mat_k_v) == 0:
                cvec_v = (cols - mat_k_v * mat_k_v) // mat_k_v
            else:
                cvec_v = int(cols) if (is_matrix_scan_ir or bool(getattr(eff_cir, "has_vector_carrier", False))) else 0
            fold_row_f32 = (mat_k_v * mat_k_v + mat_k_v * max(1, cvec_v)) if (is_matrix_scan_ir and mat_k_v >= 2) else (len(eff_cir.scalar_carriers) + (cvec_v if bool(getattr(eff_cir, "has_vector_carrier", False)) else 0))
            monoid_fold_ksrc = emit_sm120_monoid_fold_cuda(eff_cir, carrier_vec_len=cvec_v, mat_k=mat_k_v, two_input=True)
            cid = int(resolve_tile_wire_codec(wc))
            mid = MonoidKind.OVERWRITE
        else:
            from .algebra import monoid_of_combine
            mid = monoid_of_combine(combine_ir) if combine_ir is not None else raw_mon
            cid = int(resolve_tile_wire_codec(wc))
        # Wire C1/C2 auxiliary carrier slots & monoid flags (online_softmax/LSE/welford/affine_scan) into SM120 tile descriptors
        aux_row_bytes = int(getattr(tp_mon, "aux_bytes_per_row", 0) or (getattr(combine_ir, "scalar_carrier_bytes", 0) if combine_ir is not None else 0))
        if is_i8_transfer and aux_in_s >= 0:
            aux_row_bytes = max(4, ((orig_cols + 63) // 64) * 4 if i8_fold_is_blk64 else 4)
        elif aux_in_s >= 0 and aux_row_bytes <= 0:
            aux_row_bytes = 4
        if mid == MonoidKind.AFFINE_SCAN and not bool((attrs.is_block_scalar_gain if attrs.is_block_scalar_gain is not None else True)):
            aux_row_bytes = max(aux_row_bytes, int(cols) * 4)
        is_fwd_scan = str((attrs.scan_direction if attrs.scan_direction is not None else 'forward')).lower() != ScanDirection.REVERSE
        base_tile_flags = 0
        if mid == MonoidKind.AFFINE_SCAN:
            if not bool((attrs.is_block_scalar_gain if attrs.is_block_scalar_gain is not None else True)):
                base_tile_flags |= int(TileFlags.C2_DIAG_GAIN)
        elif mid in (MonoidKind.ONLINE_SOFTMAX, MonoidKind.ONLINE_LSE):
            if bool((attrs.lse_base_e if attrs.lse_base_e is not None else True)):
                base_tile_flags |= int(TileFlags.LSE_BASE_E)
        vc = int(getattr(tx, "vc_id", (attrs.vc_id if attrs.vc_id is not None else op_idx)) or 0)
        plan_sid = int(getattr(op_plan, "stream_id", 0) or 0) if op_plan is not None else 0
        lane = ((plan_sid - 1) % SM120_GRAPH_MAX_AUX_STREAMS) + 1 if plan_sid > 0 else ((vc % SM120_GRAPH_MAX_AUX_STREAMS) + 1)
        tx_kind = transfer.collective_kind.canonical
        stages = tuple(getattr(cex, "stages", ()) or ()) if cex is not None else ()
        st0 = stages[0] if stages else None
        st_axis = str(getattr(st0, "strip_axis", "row") or "row") if st0 is not None else "row"
        r_shard_bytes = tuple(int(b) for b in (getattr(st0, "rank_shard_bytes", ()) or ())) if st0 is not None else ()
        r_row_offsets = tuple(int(o) for o in (getattr(st0, "rank_row_offsets", ()) or ())) if st0 is not None else ()
        r_row_counts = tuple(int(c) for c in (getattr(st0, "rank_row_counts", ()) or ())) if st0 is not None else ()
        is_relay_switch = bool(r_row_counts and self.rank < len(r_row_counts) and r_row_counts[self.rank] == 0)
        eff_rows = int(r_row_counts[self.rank]) if (st0 is not None and st0.role == StageRole.V_RAGGED and r_row_counts and self.rank < len(r_row_counts) and r_row_counts[self.rank] > 0) else rows
        ch_pairs = tuple((int(st.stage_idx), int(st.chain_to_stage)) for st in stages if int(getattr(st, "chain_to_stage", -1)) >= 0)
        strip_cnt = max(1, int(getattr(cex, "strip_count", getattr(tx, "pipeline_tiles", 1)) or 1))
        first_desc_idx = len(descs)
        raw_nic_h = getattr(self, "_nic_rail_handle", None)
        nic_peer_map: dict[int, int] | None = None
        nic_ptr = 0
        if isinstance(raw_nic_h, Mapping):
            nic_peer_map = {}
            for pk, pv in raw_nic_h.items():
                addr = _nic_handle_addr(pv)
                if addr == 0:
                    raise ValueError(f"SM120 transfer {sop.op_id!r} received null/invalid nic_rail_handle for peer {pk!r}: {pv!r}")
                nic_peer_map[int(pk)] = addr
        else:
            nic_ptr = _nic_handle_addr(raw_nic_h)
            if raw_nic_h is not None and nic_ptr == 0:
                raise ValueError(f"SM120 transfer {sop.op_id!r} received null/invalid nic_rail_handle={raw_nic_h!r}")
        has_any_nic_handle = (nic_ptr != 0) or (nic_peer_map is not None)
        def _nic_u4_for_peer(peer: int) -> int:
            if nic_peer_map is not None:
                if int(peer) not in nic_peer_map:
                    raise ValueError(f"SM120 transfer {sop.op_id!r} missing nic_rail_handle for NIC peer rank {peer} (have {sorted(nic_peer_map)})")
                p_addr = nic_peer_map[int(peer)]
            else:
                p_addr = nic_ptr
            return p_addr - (1 << 64) if p_addr >= (1 << 63) else p_addr
        _nic_transports = (TransportKind.RDMA_ROCE, TransportKind.ROCE, TransportKind.NIC_RAIL)
        _p2p_transports = ("pcie_p2p", "pcie", "nvlink", "cuda_ipc", "p2p")
        discharged_xport = getattr(cex, "discharged_crossing_transport", None) if cex is not None else None
        dx_kind = str(
            getattr(discharged_xport, "transport_kind", None)
            or getattr(discharged_xport, "mode", None)
            or (discharged_xport if isinstance(discharged_xport, str) else "")
            or ""
        ).strip().lower()
        sop_attrs_d = sop.attrs
        fab_links = tuple(getattr(getattr(solved, "fabric", None), "links", ()) or ())
        solved_parts = tuple(getattr(solved, "participants", ()) or ())
        def _rank_nd(r: int) -> tuple[int, int]:
            if 0 <= r < len(solved_parts):
                p_o = solved_parts[r]
                return (int(getattr(p_o, "node_id", r)), int(getattr(p_o, "device_id", 0)))
            return (int(r), 0)
        def _hop_transport_is_nic(u: int, v: int) -> bool | None:
            if not fab_links:
                return None
            un, ud = _rank_nd(u)
            vn, vd = _rank_nd(v)
            matched = [
                lk for lk in fab_links
                if int(getattr(lk, "src_node", -1)) == un and int(getattr(lk, "src_device", 0)) == ud
                and int(getattr(lk, "dst_node", -1)) == vn and int(getattr(lk, "dst_device", 0)) == vd
            ]
            if not matched:
                matched = [lk for lk in fab_links if int(getattr(lk, "src_node", -1)) == u and int(getattr(lk, "dst_node", -1)) == v]
            if matched:
                return all(lk.transport in _nic_transports for lk in matched)
            # Multi-hop pair with no direct link: BFS shortest path on fabric so both sender u and receiver v agree symmetrically.
            adj: dict[tuple[int, int], list[tuple[tuple[int, int], bool]]] = {}
            for lk in fab_links:
                s_ep = (int(getattr(lk, "src_node", -1)), int(getattr(lk, "src_device", 0)))
                d_ep = (int(getattr(lk, "dst_node", -1)), int(getattr(lk, "dst_device", 0)))
                adj.setdefault(s_ep, []).append((d_ep, lk.transport in _nic_transports))
            q_bfs: list[tuple[tuple[int, int], bool]] = [((un, ud), False)]
            vis = {(un, ud)}
            head = 0
            while head < len(q_bfs):
                cur_ep, used_nic_path = q_bfs[head]
                head += 1
                for nxt_ep, edge_nic in adj.get(cur_ep, ()):
                    if nxt_ep == (vn, vd):
                        return used_nic_path or edge_nic
                    if nxt_ep not in vis:
                        vis.add(nxt_ep)
                        q_bfs.append((nxt_ep, used_nic_path or edge_nic))
            return None
        explicit_op_nic = bool(
            TransportKind(getattr(tx, "transport_kind", "")) in _nic_transports
            or TransportKind((sop_attrs_d.transport_kind if sop_attrs_d.transport_kind is not None else '')) in _nic_transports
            or TransportKind(dx_kind) in _nic_transports
        )
        any_stage_used_nic = False
        n_stages = max(1, len(stages))
        last_lane = lane
        elem_b_sm = 1 if is_i8_transfer else (4 if (is_custom_or_matrix_ir or wc == ATOM_FP32) else 2)
        row_b_sm = max(1, int(cols) * elem_b_sm)
        in_edge_obj = solved.edges.get(sop.in_edges[0]) if sop.in_edges else None
        out_edge_obj = solved.edges.get(sop.out_edges[0]) if sop.out_edges else None
        in_total_rows = rows if (tx_page is not None or i8_fold_has_tail) else max(1, int(getattr(in_edge_obj, "num_elems", rows * cols) or (rows * cols)) // max(1, cols))
        out_total_rows = rows if (tx_page is not None or i8_fold_has_tail) else max(1, int(getattr(out_edge_obj, "num_elems", rows * cols) or (rows * cols)) // max(1, cols))
        out_edge_bytes = max(1, tx_page_bytes if tx_page is not None else (rows * cols if i8_fold_has_tail else (int(getattr(out_edge_obj, "num_elems", rows * cols) or (rows * cols)) * elem_b_sm)))
        is_sharded_coll = tx_kind in (CollectiveAlgebra.REDUCESCATTER, CollectiveAlgebra.REDUCE_SCATTER, CollectiveAlgebra.ALL_TO_ALL)
        is_gather_coll = tx_kind in (CollectiveAlgebra.ALLGATHER, CollectiveAlgebra.ALL_GATHER)
        prev_stage_mask = 0
        for st_idx in range(n_stages):
            st_obj = stages[st_idx] if st_idx < len(stages) else None
            if st_idx > 0 and prev_stage_mask:
                emit_join(prev_stage_mask)
                prev_stage_mask = 0
            st_role = st_obj.role if st_obj is not None else StageRole.FLAT
            st_cur_axis = str(getattr(st_obj, "strip_axis", st_axis) or st_axis) if st_obj is not None else st_axis
            st_strip_cnt = max(1, int(getattr(st_obj, "strip_count", strip_cnt if st_idx == 0 else 1) or 1)) if st_obj is not None else strip_cnt
            st_r_offs = tuple(int(o) for o in (getattr(st_obj, "rank_row_offsets", ()) or ())) if st_obj is not None else r_row_offsets
            st_r_cnts = tuple(int(c) for c in (getattr(st_obj, "rank_row_counts", ()) or ())) if st_obj is not None else r_row_counts
            st_is_relay = bool(st_r_cnts and self.rank < len(st_r_cnts) and st_r_cnts[self.rank] == 0)
            st_row_count = int(getattr(st_obj, "row_count", 0) or 0) if st_obj is not None else 0
            # Only override stage row_count with rank_row_counts on ragged vcoll stages; cut_exchange / broadcast / multi-stage plans already set exact per-stage row_count.
            use_rank_rcnt = bool(st_role == StageRole.V_RAGGED and st_r_cnts and self.rank < len(st_r_cnts) and st_r_cnts[self.rank] > 0)
            st_eff_rows = (
                int(st_r_cnts[self.rank])
                if use_rank_rcnt
                else (st_row_count if st_row_count > 0 else eff_rows)
            )
            st_tx_roff = int(getattr(st_obj, "tx_row_offset", 0) or 0) if st_obj is not None else 0
            st_rx_roff = int(getattr(st_obj, "row_offset", 0) or 0) if st_obj is not None else 0
            if st_tx_roff == 0 and st_rx_roff == 0 and st_r_offs and self.rank < len(st_r_offs):
                st_my_off = int(st_r_offs[self.rank])
                st_tx_roff = st_my_off if is_sharded_coll else 0
                st_rx_roff = st_my_off if is_gather_coll else 0
            all_tx_offs = tuple(int(o) for o in (getattr(st_obj, "all_tx_row_offsets", ()) or ())) if st_obj is not None else ()
            st_peer_mask = int(getattr(st_obj, "peer_mask", 0) or 0) if st_obj is not None else 0
            st_flows = tuple(getattr(st_obj, "flow_slices", ()) or ()) if st_obj is not None else ()
            st_rhg = getattr(st_obj, "routing_hypergraph", None) if st_obj is not None else None
            st_qplan = getattr(st_obj, "quotient_plan", None) if st_obj is not None else None
            # Reserve deterministic per-stage RX & flag offsets inside __sm120_page_table__ across ALL ranks
            # so rank u's peer_tx_s (aliasing peer v's IPC page table at rx_off) lands directly in rank v's peer_rx_s!
            # Exact (node_id, device_id) -> rank lookup so multi-GPU nodes preserve device-level RoutingHypergraph hops.
            locus_to_rank: dict[tuple[int, int], int] = {}
            for p_idx, p_obj in enumerate(getattr(solved, "participants", ()) or ()):
                if hasattr(p_obj, "node_id"):
                    locus_to_rank[(int(p_obj.node_id), int(getattr(p_obj, "device_id", 0) or 0))] = p_idx
            cex_parts_sm = tuple(int(x) for x in (getattr(cex, "participants", None) or ()))
            if not locus_to_rank and cex_parts_sm:
                for p_idx, nid_p in enumerate(cex_parts_sm):
                    locus_to_rank[(nid_p, 0)] = p_idx
            def _hop_locus_rank(loc_obj: Any) -> int:
                key_l = (int(loc_obj.node_id), int(getattr(loc_obj, "device_id", 0) or 0))
                if key_l in locus_to_rank:
                    return locus_to_rank[key_l]
                if not locus_to_rank and 0 <= key_l[0] < self.world_size:
                    return key_l[0]
                return -1
            # Prefer physical RoutingHypergraph hops (honoring intermediate relays!) when single-stage
            # or stage-specific; for multi-stage collectives sharing a whole-collective hypergraph,
            # expand each stage's flow_slices along its physical path_ranks so relays are never bypassed.
            rhg_edges: list[tuple[int, int]] = []
            if st_rhg is not None and tuple(getattr(st_rhg, "hops", None) or ()):
                for hop in st_rhg.hops:
                    su_h, dv_h = _hop_locus_rank(hop.src), _hop_locus_rank(hop.dst)
                    if su_h >= 0 and dv_h >= 0 and su_h != dv_h and (active_ranks is None or (su_h in active_ranks and dv_h in active_ranks)):
                        rhg_edges.append((su_h, dv_h))
            slice_edges: list[tuple[int, int]] = [
                (int(fs.src_rank), int(fs.dst_rank)) for fs in st_flows
                if int(fs.src_rank) != int(fs.dst_rank)
            ]
            parent_rhg = getattr(cex, "routing_hypergraph", None) if cex is not None else None
            use_rhg = bool(rhg_edges) and (
                not slice_edges
                or st_rhg is not parent_rhg
                or (n_stages <= 1 and len(set(rhg_edges)) > len(set(slice_edges)))
            )
            flow_edges: list[tuple[int, int]] = rhg_edges if use_rhg else slice_edges
            # General SyncGroup quotient block emission (1D row, 1D col, 2D (gm, gn), and exact rank-local ragged)
            # Computed BEFORE RX slot reservation so stage_buf_bytes covers disjoint 2D packed peer spans!
            q_axis = str(getattr(st_qplan, "axis", None) or st_cur_axis or "row").strip().lower()
            q_rg = max(1, int(getattr(st_qplan, "row_groups", 1) or 1)) if st_qplan is not None else 1
            q_cg = max(1, int(getattr(st_qplan, "col_groups", 1) or 1)) if st_qplan is not None else 1
            if monoid_fold_ksrc is not None and fold_row_f32 > 0:
                if q_cg > 1 and (int(cols) % (q_cg * fold_row_f32)) != 0:
                    q_cg = 1
                    if q_axis in ("col", "2d"):
                        q_axis = "row"
            q_blocks: list[tuple[int, int, int, int]] = []  # element-space (r0, r_cnt, c0, c_cnt)
            if st_qplan is not None and q_axis == "ragged" and tuple(getattr(st_qplan, "ragged_group_extents", None) or ()):
                r_exts = tuple(int(e) for e in getattr(st_qplan, "ragged_group_extents") if int(e) > 0)
                if sum(r_exts) == st_eff_rows:
                    cur_r = 0
                    for re_i in r_exts:
                        q_blocks.append((cur_r, re_i, 0, int(cols)))
                        cur_r += re_i
                elif len(r_exts) == self.world_size and 0 <= self.rank < len(r_exts) and r_exts[self.rank] > 0:
                    st_eff_rows = int(r_exts[self.rank])
                    q_blocks.append((0, st_eff_rows, 0, int(cols)))
            if not q_blocks:
                from .tile_morphism_ir import _balanced_bounds
                if q_axis == "2d" and (q_rg > 1 or q_cg > 1 or st_strip_cnt > 1) and st_eff_rows > 1 and int(cols) > 1:
                    rg_q = min(st_eff_rows, q_rg if q_rg > 1 else 2)
                    cg_q = min(int(cols), q_cg if q_cg > 1 else max(1, st_strip_cnt // rg_q))
                    for r0_b, r1_b in _balanced_bounds(st_eff_rows, rg_q):
                        for c0_b, c1_b in _balanced_bounds(int(cols), cg_q):
                            q_blocks.append((r0_b, r1_b - r0_b, c0_b, c1_b - c0_b))
                elif q_axis == "col" and max(q_cg, st_strip_cnt) > 1 and int(cols) >= max(q_cg, st_strip_cnt):
                    n_c = min(max(q_cg, st_strip_cnt), max(1, int(cols)))
                    for c0_b, c1_b in _balanced_bounds(int(cols), n_c):
                        q_blocks.append((0, st_eff_rows, c0_b, c1_b - c0_b))
                else:
                    n_r_req = max(q_rg, st_strip_cnt)
                    n_r = min(n_r_req, max(1, st_eff_rows)) if (n_r_req > 1 and st_eff_rows >= n_r_req) else 1
                    for r0_b, r1_b in _balanced_bounds(st_eff_rows, n_r):
                        q_blocks.append((r0_b, r1_b - r0_b, 0, int(cols)))
            # Precompute disjoint 16B-aligned peer buffer offsets for strided 2D/multi-row-col sub-blocks!
            blk_peer_offsets: list[int] = []
            cur_2d_peer_off = 0
            for _sr0, _srows, _sc0, _scols in q_blocks:
                if _srows > 1 and _scols < int(cols):
                    blk_peer_offsets.append(cur_2d_peer_off)
                    cur_2d_peer_off += ((max(4, _srows * _scols * elem_b_sm) + 15) // 16) * 16
                else:
                    blk_peer_offsets.append(-1)
            stage_buf_bytes = max(4, max(rows, st_eff_rows) * row_b_sm, cur_2d_peer_off)
            tx_peers = list(dict.fromkeys(dv for su, dv in flow_edges if su == self.rank))
            rx_peers = list(dict.fromkeys(su for su, dv in flow_edges if dv == self.rank))
            # Build deterministic per-receiver sender index table so every (src -> dst) pair lands in a non-colliding
            # symmetric RX slot k in 0..max_in_deg-1 across ALL ranks (handles 1-to-1, 1-to-N broadcast, and N-to-N flat stages!).
            senders_by_dst: dict[int, list[int]] = {}
            for sr_f, dr_f in flow_edges:
                lst_f = senders_by_dst.setdefault(dr_f, [])
                if sr_f not in lst_f:
                    lst_f.append(sr_f)
            for lst_f in senders_by_dst.values():
                lst_f.sort()
            max_in_deg = max((len(v) for v in senders_by_dst.values()), default=1)
            first_peer_rank = next((r for r in range(max(self.world_size, len(all_tx_offs))) if r != self.rank and (st_peer_mask & (1 << r))), -1)
            fallback_peer = first_peer_rank if first_peer_rank >= 0 else (1 if self.rank == 0 else 0)
            # Determine exact directed participation from flow_edges (and peer_mask when flow_edges is empty)
            if flow_edges:
                is_stage_sender = bool(tx_peers)
                is_stage_receiver = bool(rx_peers)
            elif st_obj is not None and st_peer_mask != 0 and (st_peer_mask & ~(1 << self.rank)) == 0:
                is_stage_sender = False
                is_stage_receiver = False
            else:
                is_stage_sender = True
                is_stage_receiver = True
                if not tx_peers:
                    tx_peers = [fallback_peer]
                if not rx_peers:
                    rx_peers = [fallback_peer]
            # Always reserve symmetric per-stage RX slots (0..max_in_deg-1) in shared page table on ALL ranks,
            # carving strictly inside this op's colored CooperativePageTablePlan slab when bound.
            tx_peer_slot_map: dict[int, tuple[int, int]] = {}
            rx_peer_slot_map: dict[int, tuple[int, int]] = {}
            tx_aux_slot_map: dict[int, int] = {}
            rx_aux_slot_map: dict[int, int] = {}
            rx_seq_slots: dict[int, int] = {}
            tx_seq_slot = alloc_staging_slot(f"{sop.op_id}__st{st_idx}__tx_seq", 1024, slab_op_id=str(sop.op_id))
            tx_done_slot = alloc_staging_slot(f"{sop.op_id}__st{st_idx}__tx_done", 1024, slab_op_id=str(sop.op_id))
            my_senders = senders_by_dst.get(self.rank, rx_peers)
            for k_rx in range(max_in_deg):
                tx_peers_for_k = [tp for tp in tx_peers if (senders_by_dst.get(tp, [self.rank]).index(self.rank) if self.rank in senders_by_dst.get(tp, [self.rank]) else 0) == k_rx]
                rx_peer_k = my_senders[k_rx] if k_rx < len(my_senders) else fallback_peer
                tag_k = f"{sop.op_id}__st{st_idx}" if k_rx == 0 else f"{sop.op_id}__st{st_idx}__rx{k_rx}"
                tx_map_k, prx_k, lfg_k = alloc_peer_ipc_slot(tag_k, stage_buf_bytes, tx_peers_for_k, rx_peer_k, slab_op_id=str(sop.op_id))
                tx_peer_slot_map.update(tx_map_k)
                if k_rx < len(my_senders):
                    rx_peer_slot_map[my_senders[k_rx]] = (prx_k, lfg_k)
                if aux_in_s >= 0:
                    aux_stage_bytes = max(64, max(rows, st_eff_rows) * max(4, aux_row_bytes))
                    aux_tag_k = f"{sop.op_id}__st{st_idx}__aux" if k_rx == 0 else f"{sop.op_id}__st{st_idx}__rx{k_rx}__aux"
                    tx_aux_k, aux_prx_k, _ = alloc_peer_ipc_slot(aux_tag_k, aux_stage_bytes, tx_peers_for_k, rx_peer_k, slab_op_id=str(sop.op_id))
                    for tp_k, (aptx_k, _) in tx_aux_k.items():
                        tx_aux_slot_map[tp_k] = aptx_k
                    if k_rx < len(my_senders):
                        rx_aux_slot_map[my_senders[k_rx]] = aux_prx_k
            # Reserve rx_seq slots symmetrically across ALL ranks so subsequent stages keep identical page-table offsets
            for k_rx in range(max_in_deg):
                rx_seq_k = alloc_staging_slot(f"{sop.op_id}__st{st_idx}__rx{k_rx}_seq", 1024, slab_op_id=str(sop.op_id))
                if k_rx < len(my_senders):
                    rx_seq_slots[my_senders[k_rx]] = tx_seq_slot if (is_stage_sender and is_stage_receiver and len(tx_peers) == 1 and len(rx_peers) == 1) else rx_seq_k
            if not is_stage_sender and not is_stage_receiver:
                continue
            # Detect acyclic RoutingHypergraph relay hops (e.g. 0->1->2) where an intermediate rank
            # must await/receive upstream payload BEFORE forwarding it downstream from its updated buffer.
            rhg_source_ranks: set[int] = set()
            if st_rhg is not None:
                for _s_occ, s_loc in (getattr(st_rhg, "sources", ()) or ()):
                    sr_l = _hop_locus_rank(s_loc)
                    if sr_l >= 0:
                        rhg_source_ranks.add(sr_l)
            _fe_dag = False
            if use_rhg and is_stage_sender and is_stage_receiver and flow_edges:
                _adj_fe: dict[int, set[int]] = {}
                _ind_fe: dict[int, int] = {}
                for su_d, dv_d in flow_edges:
                    _adj_fe.setdefault(su_d, set())
                    _adj_fe.setdefault(dv_d, set())
                    _ind_fe.setdefault(su_d, 0)
                    _ind_fe.setdefault(dv_d, 0)
                    if dv_d not in _adj_fe[su_d]:
                        _adj_fe[su_d].add(dv_d)
                        _ind_fe[dv_d] += 1
                _q_fe = [n_d for n_d, deg_d in _ind_fe.items() if deg_d == 0]
                _vis_fe = 0
                while _q_fe:
                    cur_d = _q_fe.pop()
                    _vis_fe += 1
                    for nxt_d in _adj_fe[cur_d]:
                        _ind_fe[nxt_d] -= 1
                        if _ind_fe[nxt_d] == 0:
                            _q_fe.append(nxt_d)
                _fe_dag = (_vis_fe == len(_ind_fe))
            relay_rx_before_tx = bool(_fe_dag)
            is_pure_relay_rank = bool(relay_rx_before_tx and rhg_source_ranks and (self.rank not in rhg_source_ranks))
            st_skip_own = int(getattr(st_obj, "skip_own_add", 0) or 0) if st_obj is not None else 0
            st_mid = MonoidKind.OVERWRITE if (st_role == StageRole.ALL_GATHER or st_skip_own == 2 or is_pure_relay_rank) else mid
            st_explicit_tr = str(getattr(st_obj, "transport_kind", "") or "").strip().lower() if st_obj is not None else ""
            def _peer_hop_uses_nic(u: int, v: int) -> bool:
                if not has_any_nic_handle:
                    return False
                if st_explicit_tr:
                    return TransportKind(st_explicit_tr) in _nic_transports
                if TransportKind(dx_kind) in _nic_transports:
                    return True
                if dx_kind in _p2p_transports:
                    return False
                direct_or_path = _hop_transport_is_nic(u, v)
                if direct_or_path is not None:
                    return direct_or_path
                return explicit_op_nic
            # Map each sender u -> sorted NIC destinations in this stage so a single multi-rail NIC handle
            # assigns a distinct (vc_id, rail_idx) per (u -> v) peer hop symmetrically on sender u and receiver v.
            nic_dsts_by_src: dict[int, list[int]] = {}
            if has_any_nic_handle and nic_peer_map is None:
                for su_f, dv_f in flow_edges:
                    if su_f != dv_f and _peer_hop_uses_nic(su_f, dv_f):
                        lst_n = nic_dsts_by_src.setdefault(su_f, [])
                        if dv_f not in lst_n:
                            lst_n.append(dv_f)
                for lst_n in nic_dsts_by_src.values():
                    lst_n.sort()
            def _nic_hop_vc_rail(u: int, v: int, base_vc: int, strip_i: int) -> tuple[int, int]:
                if nic_peer_map is not None:
                    return (base_vc & 0xFF, strip_i & 1)
                dsts_u = nic_dsts_by_src.get(int(u), ())
                if len(dsts_u) > 1 and int(v) in dsts_u:
                    k_p = dsts_u.index(int(v))
                    return ((base_vc + k_p) & 0xFF, k_p)
                return (base_vc & 0xFF, strip_i & 1)
            st_src_stage = int(getattr(st_obj, "src_stage_idx", -1)) if st_obj is not None else (-1 if st_idx == 0 else st_idx - 1)
            st_in_s = in_s if (st_idx == 0 or st_src_stage < 0) else out_s
            st_aux_in_s = aux_in_s if (st_idx == 0 or st_src_stage < 0 or aux_out_s < 0) else aux_out_s
            is_col_axis = (q_axis in ("col", "2d"))
            n_emit_strips = max(1, len(q_blocks))
            need_tx_seq_bump = is_stage_sender and not (is_stage_receiver and len(tx_peers) == 1 and len(rx_peers) == 1)
            for s_i, (s_r0, s_rows, s_c0, s_cols) in enumerate(q_blocks):
                elem_bo = s_c0 * elem_b_sm
                is_strided_subblock = (s_rows > 1 and s_cols < int(cols))
                if is_strided_subblock:
                    # Non-contiguous 2D / multi-row-col sub-block: pack into contiguous [s_rows, s_cols] staging
                    # and publish to a DISJOINT peer byte offset blk_peer_offsets[s_i] inside ptx_p / prx_p!
                    sub_row_b = s_cols * elem_b_sm
                    sub_nb = max(4, s_rows * sub_row_b)
                    blk_in_base_bo = (st_tx_roff + s_r0) * row_b_sm + elem_bo
                    blk_out_base_bo = (st_rx_roff + s_r0) * row_b_sm + elem_bo
                    blk_tx_stage_s = alloc_staging_slot(f"{sop.op_id}__st{st_idx}_s{s_i}__2d_tx_pack", sub_nb, slab_op_id=str(sop.op_id))
                    blk_rx_stage_s = alloc_staging_slot(f"{sop.op_id}__st{st_idx}_s{s_i}__2d_rx_out", sub_nb, slab_op_id=str(sop.op_id))
                    s_lane_pack = ((lane - 1 + s_i) % SM120_GRAPH_MAX_AUX_STREAMS) + 1
                    if not relay_rx_before_tx:
                        descs.append(self._build_cu_func_op_desc(
                            _make_strided_2d_pack_kernel_source(),
                            grid=(max(1, (sub_nb + 127) // 128), 1, 1), block=(128, 1, 1),
                            args=[0, 0, int(s_rows), int(row_b_sm), int(sub_row_b), int(blk_in_base_bo)],
                            in_slot_params=[(st_in_s, 0)], out_slot_params=[(blk_tx_stage_s, 1)], stream_lane=s_lane_pack,
                        ))
                    eff_blk_in_s = blk_tx_stage_s
                    eff_blk_out_s = blk_rx_stage_s
                    src_bo = 0
                    dst_bo = int(blk_peer_offsets[s_i])
                    aux_src_bo = (st_tx_roff + s_r0) * aux_row_bytes
                    aux_dst_bo = (st_rx_roff + s_r0) * aux_row_bytes
                else:
                    eff_blk_in_s = st_in_s
                    eff_blk_out_s = out_s
                    blk_out_base_bo = (st_rx_roff + s_r0) * row_b_sm + elem_bo
                    src_bo = (st_tx_roff + s_r0) * row_b_sm + elem_bo
                    dst_bo = (st_rx_roff + s_r0) * row_b_sm + elem_bo
                    aux_src_bo = 0 if (s_cols < int(cols)) else ((st_tx_roff + s_r0) * aux_row_bytes)
                    aux_dst_bo = 0 if (s_cols < int(cols)) else ((st_rx_roff + s_r0) * aux_row_bytes)
                s_aux_bytes = max(4, s_rows * max(4, aux_row_bytes))
                s_aux_in = -1
                s_aux_out = aux_out_s
                if st_aux_in_s >= 0:
                    s_aux_in = st_aux_in_s if aux_src_bo == 0 else ensure_slot(f"{sop.op_id}__st{st_idx}_s{s_i}__aux_in", role=BufferRole.AUX_IN, alias_base=st_aux_in_s, alias_off=aux_src_bo, nbytes=s_aux_bytes)
                    s_aux_out = aux_out_s if (aux_out_s < 0 or aux_dst_bo == 0) else ensure_slot(f"{sop.op_id}__st{st_idx}_s{s_i}__aux_out", role=BufferRole.AUX_OUT, alias_base=aux_out_s, alias_off=aux_dst_bo, nbytes=s_aux_bytes)
                s_lane = ((lane - 1 + s_i) % SM120_GRAPH_MAX_AUX_STREAMS) + 1
                last_lane = s_lane
                prev_stage_mask |= 1 << (s_lane - 1)
                st_vc_key = int(getattr(st_obj, "stage_idx", st_idx)) if (st_obj is not None and st_role == StageRole.STRATUM_LEADER_MERGE) else st_idx
                vc_eff = (vc + st_vc_key * n_emit_strips + s_i) & 0xFF
                wire_row_elems = (s_cols * elem_b_sm) if cid == int(TileWireCodec.RAW_U8) else s_cols

                def _emit_stage_sender(pub_in_slot: int, pub_aux_slot: int, *, relay_fwd: bool = False) -> None:
                    nonlocal any_stage_used_nic
                    pub_aux_bytes = (s_rows * aux_row_bytes) if (pub_aux_slot >= 0 and aux_row_bytes > 0) else 0
                    is_scatter_flat = (st_role == StageRole.FLAT and tx_kind in (CollectiveAlgebra.ALL_TO_ALL, CollectiveAlgebra.REDUCESCATTER, CollectiveAlgebra.REDUCE_SCATTER) and self.world_size > 1)
                    is_allgather_flat = (st_role == StageRole.FLAT and tx_kind in (CollectiveAlgebra.ALLGATHER, CollectiveAlgebra.ALL_GATHER) and self.world_size > 1)
                    ws_eff = max(1, self.world_size)
                    valid_st_cnts_in = (len(st_r_cnts) == ws_eff and all(c > 0 for c in st_r_cnts) and sum(st_r_cnts) == in_total_rows)
                    valid_st_cnts_out = (len(st_r_cnts) == ws_eff and all(c > 0 for c in st_r_cnts) and sum(st_r_cnts) == out_total_rows)
                    valid_st_offs_in = (valid_st_cnts_in and len(st_r_offs) == ws_eff and (ws_eff <= 1 or len(set(st_r_offs)) > 1))
                    valid_st_offs_out = (valid_st_cnts_out and len(st_r_offs) == ws_eff and (ws_eff <= 1 or len(set(st_r_offs)) > 1))
                    ag_shard_rows = in_total_rows if (out_total_rows >= ws_eff * in_total_rows) else max(1, out_total_rows // ws_eff)
                    any_ipc_tx_emitted = False
                    for tp_idx, tx_p in enumerate(tx_peers):
                        local_is_left_tx = (self.rank < tx_p) if is_fwd_scan else (self.rank > tx_p)
                        tflags_tx = base_tile_flags | (int(TileFlags.C2_LOCAL_LEFT) if (st_mid == MonoidKind.AFFINE_SCAN and not local_is_left_tx) else 0)
                        if is_scatter_flat and not is_col_axis:
                            p_rcnt = int(st_r_cnts[tx_p]) if valid_st_cnts_in else max(1, in_total_rows // ws_eff)
                            p_roff = int(st_r_offs[tx_p]) if valid_st_offs_in else (tx_p * p_rcnt)
                            tx_s_rows = max(1, (p_rcnt + n_emit_strips - 1) // n_emit_strips)
                            tx_r0 = s_i * tx_s_rows
                            tx_rows = min(tx_s_rows, max(0, p_rcnt - tx_r0))
                            if tx_rows <= 0:
                                continue
                            tx_src_bo = (p_roff + tx_r0) * row_b_sm
                            tx_dst_bo = tx_r0 * row_b_sm
                            tx_loc_out = -1
                        elif is_allgather_flat and not is_col_axis:
                            my_rcnt = int(st_r_cnts[self.rank]) if valid_st_cnts_out else ag_shard_rows
                            tx_s_rows = max(1, (my_rcnt + n_emit_strips - 1) // n_emit_strips)
                            tx_r0 = s_i * tx_s_rows
                            tx_rows = min(tx_s_rows, max(0, my_rcnt - tx_r0))
                            if tx_rows <= 0:
                                continue
                            tx_src_bo = tx_r0 * row_b_sm
                            tx_dst_bo = tx_r0 * row_b_sm
                            tx_loc_out = -1
                        else:
                            tx_rows = s_rows
                            tx_src_bo = (0 if is_strided_subblock else dst_bo) if relay_fwd else src_bo
                            tx_dst_bo = dst_bo
                            tx_loc_out = -1 if relay_fwd else (eff_blk_out_s if tp_idx == 0 else -1)
                        if _peer_hop_uses_nic(self.rank, tx_p):
                            any_stage_used_nic = True
                            tx_nic_u4 = _nic_u4_for_peer(tx_p)
                            tx_nic_vc, tx_nic_rail = _nic_hop_vc_rail(self.rank, tx_p, vc_eff, s_i)
                            nic_strip_bytes = max(4, tx_rows * s_cols * elem_b_sm)
                            nic_in_s = pub_in_slot if tx_src_bo == 0 else ensure_slot(f"{sop.op_id}__nic_in_st{st_idx}_s{s_i}_p{tx_p}", role=BufferRole.NIC_IN, alias_base=pub_in_slot, alias_off=tx_src_bo, nbytes=nic_strip_bytes)
                            nic_out_s = eff_blk_out_s if tx_dst_bo == 0 else ensure_slot(f"{sop.op_id}__nic_out_st{st_idx}_s{s_i}_p{tx_p}", role=BufferRole.NIC_OUT, alias_base=eff_blk_out_s, alias_off=tx_dst_bo, nbytes=nic_strip_bytes)
                            st_fold_out = [nic_out_s, s_aux_out] if s_aux_out >= 0 else [nic_out_s]
                            descs.append(_make_op_desc(int(Sm120GraphOpKind.NIC_PUBLISH), flags=pack_sm120_tile_fold_op_flags(wire_codec=cid, index_mode=SM120_TILE_IDX_CONTIG, monoid_op=int(resolve_tile_monoid_op(st_mid)), vc_id=tx_nic_vc, tile_flags=tflags_tx, stream_lane=s_lane, explicit_join=False), in_slots=[nic_in_s, pub_aux_slot, -1] if pub_aux_slot >= 0 else [nic_in_s, -1, -1], out_slots=st_fold_out, u=[tx_rows, wire_row_elems, aux_row_bytes, tx_nic_rail, tx_nic_u4, cid, s_lane]))
                        else:
                            any_ipc_tx_emitted = True
                            ptx_p, pfg_p = tx_peer_slot_map[tx_p]
                            if pub_aux_slot >= 0:
                                aptx_base = tx_aux_slot_map[tx_p]
                                s_aux_ptx = aptx_base if aux_dst_bo == 0 else ensure_slot(f"{sop.op_id}__st{st_idx}_s{s_i}__aux_ptx_r{tx_p}", role=BufferRole.AUX_PTX, alias_base=aptx_base, alias_off=aux_dst_bo, nbytes=s_aux_bytes)
                                pub_in_p = [pub_in_slot, -1, -1, tx_seq_slot, tx_done_slot, pub_aux_slot]
                                pub_out_p = [tx_loc_out, ptx_p, pfg_p, s_aux_ptx]
                            else:
                                pub_in_p = [pub_in_slot, -1, -1, tx_seq_slot, tx_done_slot]
                                pub_out_p = [tx_loc_out, ptx_p, pfg_p]
                            descs.append(_make_op_desc(SM120_GRAPH_OP_TILE_PUBLISH, flags=pack_sm120_tile_publish_op_flags(wire_codec=cid, index_mode=SM120_TILE_IDX_CONTIG, vc_id=vc_eff, tile_flags=tflags_tx, stream_lane=s_lane, explicit_join=False), in_slots=pub_in_p, out_slots=pub_out_p, u=[tx_rows, wire_row_elems, st_eff_rows, pub_aux_bytes, tx_src_bo, tx_dst_bo, s_lane]))
                    if ((is_scatter_flat and tx_kind == CollectiveAlgebra.ALL_TO_ALL) or is_allgather_flat) and not is_col_axis and st_in_s != out_s:
                        # Copy self.rank's own shard into out_s at self.rank's output offset
                        my_rcnt = int(st_r_cnts[self.rank]) if (valid_st_cnts_out if is_allgather_flat else valid_st_cnts_in) else (ag_shard_rows if is_allgather_flat else max(1, in_total_rows // ws_eff))
                        my_roff = int(st_r_offs[self.rank]) if (valid_st_offs_out if is_allgather_flat else valid_st_offs_in) else (self.rank * my_rcnt)
                        my_s_rows = max(1, (my_rcnt + n_emit_strips - 1) // n_emit_strips)
                        my_r0 = s_i * my_s_rows
                        my_rows = min(my_s_rows, max(0, my_rcnt - my_r0))
                        if my_rows > 0:
                            my_in_bo = (my_r0 if is_allgather_flat else (my_roff + my_r0)) * row_b_sm
                            my_out_bo = (my_roff + my_r0) * row_b_sm
                            my_nb = my_rows * row_b_sm
                            my_in_s = st_in_s if my_in_bo == 0 else ensure_slot(f"{sop.op_id}__st{st_idx}_s{s_i}__self_shard_in", role=BufferRole.SELF_SHARD_IN, alias_base=st_in_s, alias_off=my_in_bo, nbytes=my_nb)
                            my_out_s = out_s if my_out_bo == 0 else ensure_slot(f"{sop.op_id}__st{st_idx}_s{s_i}__self_shard_out", role=BufferRole.SELF_SHARD_OUT, alias_base=out_s, alias_off=my_out_bo, nbytes=my_nb)
                            descs.append(self._build_cu_func_op_desc(_make_copy_bytes_kernel_source(), grid=(max(1, (my_nb + 63) // 64), 1, 1), block=(64, 1, 1), args=[0, 0, int(my_nb)], in_slot_params=[(my_in_s, 0)], out_slot_params=[(my_out_s, 1)], stream_lane=s_lane))
                    if not is_stage_receiver and pub_aux_slot >= 0 and s_aux_out >= 0 and s_aux_out != pub_aux_slot and pub_aux_bytes > 0:
                        # Copy local auxiliary carrier into rank's own aux output (e.g. rank 0 inclusive prefix scan returns its own gain a)
                        descs.append(self._build_cu_func_op_desc(_make_copy_bytes_kernel_source(), grid=(max(1, (pub_aux_bytes + 63) // 64), 1, 1), block=(64, 1, 1), args=[0, 0, int(pub_aux_bytes)], in_slot_params=[(pub_aux_slot, 0)], out_slot_params=[(s_aux_out, 1)], stream_lane=s_lane))
                    if need_tx_seq_bump and any_ipc_tx_emitted:
                        # Advance tx_seq_slot[vc_eff] once after publishing to all IPC tx_peers so graph replays increment 1, 2, ...
                        descs.append(self._build_cu_func_op_desc(_make_vc_seq_bump_kernel_source(), grid=(1, 1, 1), block=(1, 1, 1), args=[0, 0, int(vc_eff)], in_slot_params=[(tx_seq_slot, 0)], out_slot_params=[(out_s, 1)], stream_lane=s_lane))

                def _emit_stage_receiver(*, defer_unpack: bool = False) -> None:
                    nonlocal any_stage_used_nic
                    eff_relay_rx = bool(st_is_relay or is_pure_relay_rank)
                    is_scatter_rx = (st_role == StageRole.FLAT and tx_kind in (CollectiveAlgebra.ALL_TO_ALL, CollectiveAlgebra.REDUCESCATTER, CollectiveAlgebra.REDUCE_SCATTER, CollectiveAlgebra.ALLGATHER, CollectiveAlgebra.ALL_GATHER) and self.world_size > 1)
                    ws_eff = max(1, self.world_size)
                    valid_st_cnts_in_rx = (len(st_r_cnts) == ws_eff and all(c > 0 for c in st_r_cnts) and sum(st_r_cnts) == in_total_rows)
                    valid_st_cnts_out_rx = (len(st_r_cnts) == ws_eff and all(c > 0 for c in st_r_cnts) and sum(st_r_cnts) == out_total_rows)
                    valid_st_offs_in_rx = (valid_st_cnts_in_rx and len(st_r_offs) == ws_eff and (ws_eff <= 1 or len(set(st_r_offs)) > 1))
                    valid_st_offs_out_rx = (valid_st_cnts_out_rx and len(st_r_offs) == ws_eff and (ws_eff <= 1 or len(set(st_r_offs)) > 1))
                    ag_shard_rows_rx = in_total_rows if (out_total_rows >= ws_eff * in_total_rows) else max(1, out_total_rows // ws_eff)
                    rs_shard_rows_rx = out_total_rows if (in_total_rows >= ws_eff * out_total_rows) else max(1, in_total_rows // ws_eff)
                    for rp_idx, rx_p in enumerate(rx_peers):
                        st_peer_roff_p = int(all_tx_offs[rx_p]) if (0 <= rx_p < len(all_tx_offs)) else st_rx_roff
                        if is_scatter_rx and not is_col_axis:
                            if tx_kind in (CollectiveAlgebra.REDUCESCATTER, CollectiveAlgebra.REDUCE_SCATTER):
                                r_rcnt = int(st_r_cnts[self.rank]) if valid_st_cnts_in_rx else rs_shard_rows_rx
                                r_s_rows = max(1, (r_rcnt + n_emit_strips - 1) // n_emit_strips)
                                rx_r0 = s_i * r_s_rows
                                rx_rows = min(r_s_rows, max(0, r_rcnt - rx_r0))
                                if rx_rows <= 0:
                                    continue
                                my_roff_rs = int(st_r_offs[self.rank]) if valid_st_offs_in_rx else (self.rank * r_rcnt)
                                rx_src_bo = ((my_roff_rs + rx_r0) if rp_idx == 0 else rx_r0) * row_b_sm
                                rx_dst_bo = rx_r0 * row_b_sm
                                peer_bo = rx_r0 * row_b_sm
                            elif tx_kind in (CollectiveAlgebra.ALLGATHER, CollectiveAlgebra.ALL_GATHER):
                                r_rcnt = int(st_r_cnts[rx_p]) if valid_st_cnts_out_rx else ag_shard_rows_rx
                                r_roff = int(st_r_offs[rx_p]) if valid_st_offs_out_rx else (rx_p * r_rcnt)
                                r_s_rows = max(1, (r_rcnt + n_emit_strips - 1) // n_emit_strips)
                                rx_r0 = s_i * r_s_rows
                                rx_rows = min(r_s_rows, max(0, r_rcnt - rx_r0))
                                if rx_rows <= 0:
                                    continue
                                rx_src_bo = (r_roff + rx_r0) * row_b_sm
                                rx_dst_bo = (r_roff + rx_r0) * row_b_sm
                                peer_bo = rx_r0 * row_b_sm
                            else:
                                r_rcnt = int(st_r_cnts[rx_p]) if valid_st_cnts_out_rx else max(1, max(in_total_rows, out_total_rows) // ws_eff)
                                r_roff = int(st_r_offs[rx_p]) if valid_st_offs_out_rx else (rx_p * r_rcnt)
                                r_s_rows = max(1, (r_rcnt + n_emit_strips - 1) // n_emit_strips)
                                rx_r0 = s_i * r_s_rows
                                rx_rows = min(r_s_rows, max(0, r_rcnt - rx_r0))
                                if rx_rows <= 0:
                                    continue
                                rx_src_bo = (r_roff + rx_r0) * row_b_sm
                                rx_dst_bo = (r_roff + rx_r0) * row_b_sm
                                peer_bo = rx_r0 * row_b_sm
                            aux_peer_bo = 0
                        else:
                            rx_rows, rx_src_bo = s_rows, src_bo
                            rx_dst_bo = 0 if is_strided_subblock else dst_bo
                            peer_bo = int(blk_peer_offsets[s_i]) if is_strided_subblock else ((st_peer_roff_p * row_b_sm + elem_bo) if is_col_axis else ((st_peer_roff_p + s_r0) * row_b_sm))
                            aux_peer_bo = 0 if (s_cols < int(cols)) else ((st_peer_roff_p + s_r0) * aux_row_bytes)
                        local_is_left_rx = (self.rank < rx_p) if is_fwd_scan else (self.rank > rx_p)
                        tflags_rx = base_tile_flags | (int(TileFlags.C2_LOCAL_LEFT) if (st_mid == MonoidKind.AFFINE_SCAN and not local_is_left_rx) else 0)
                        cur_fold_in_s = eff_blk_in_s if rp_idx == 0 else eff_blk_out_s
                        cur_fold_aux_in = s_aux_in if (rp_idx == 0 or s_aux_out < 0) else s_aux_out
                        rx_hop_nic = _peer_hop_uses_nic(rx_p, self.rank)
                        if rx_hop_nic:
                            any_stage_used_nic = True
                        if i8_fold_ksrc is not None:
                            strip_nb = max(4, rx_rows * max(1, s_cols) * elem_b_sm)
                            peer_unpacked_s = alloc_staging_slot(f"{sop.op_id}__i8_peer_rx_st{st_idx}_s{s_i}_p{rx_p}", strip_nb, slab_op_id=str(sop.op_id))
                            peer_aux_s = -1
                            if i8_fold_has_sb and cur_fold_aux_in >= 0:
                                peer_aux_s = alloc_staging_slot(f"{sop.op_id}__i8_peer_aux_st{st_idx}_s{s_i}_p{rx_p}", max(4, s_aux_bytes), slab_op_id=str(sop.op_id))
                            if rx_hop_nic:
                                rx_nic_u4 = _nic_u4_for_peer(rx_p)
                                rx_nic_vc, rx_nic_rail = _nic_hop_vc_rail(rx_p, self.rank, vc_eff, s_i)
                                nic_out_l = [peer_unpacked_s, peer_aux_s] if peer_aux_s >= 0 else [peer_unpacked_s]
                                descs.append(_make_op_desc(int(Sm120GraphOpKind.NIC_AWAIT_FOLD), flags=pack_sm120_tile_fold_op_flags(wire_codec=cid, index_mode=SM120_TILE_IDX_CONTIG, monoid_op=int(TileMonoidOp.OVERWRITE), vc_id=rx_nic_vc, tile_flags=tflags_rx, stream_lane=s_lane, explicit_join=False), in_slots=[-1, -1, -1], out_slots=nic_out_l, u=[rx_rows, wire_row_elems, aux_row_bytes, rx_nic_rail, rx_nic_u4, int(TileMonoidOp.OVERWRITE), s_lane]))
                            else:
                                prx_p, lfg_p = rx_peer_slot_map[rx_p]
                                rseq_p = rx_seq_slots[rx_p]
                                if peer_aux_s >= 0:
                                    aprx_base = rx_aux_slot_map[rx_p]
                                    s_aux_prx = aprx_base if aux_peer_bo == 0 else ensure_slot(f"{sop.op_id}__st{st_idx}_s{s_i}__i8_aux_prx_r{rx_p}", role=BufferRole.AUX_PRX, alias_base=aprx_base, alias_off=aux_peer_bo, nbytes=s_aux_bytes)
                                    descs.append(_make_op_desc(SM120_GRAPH_OP_TILE_AWAIT_FOLD, flags=pack_sm120_tile_fold_op_flags(wire_codec=cid, index_mode=SM120_TILE_IDX_CONTIG, monoid_op=int(TileMonoidOp.OVERWRITE), vc_id=vc_eff, tile_flags=tflags_rx, stream_lane=s_lane, explicit_join=False), in_slots=[-1, prx_p, -1, s_aux_prx, -1, lfg_p, rseq_p], out_slots=[peer_unpacked_s, peer_aux_s], u=[rx_rows, wire_row_elems, rx_src_bo, 0, peer_bo, int(TileMonoidOp.OVERWRITE), s_lane]))
                                else:
                                    descs.append(_make_op_desc(SM120_GRAPH_OP_TILE_AWAIT_FOLD, flags=pack_sm120_tile_fold_op_flags(wire_codec=cid, index_mode=SM120_TILE_IDX_CONTIG, monoid_op=int(TileMonoidOp.OVERWRITE), vc_id=vc_eff, tile_flags=tflags_rx, stream_lane=s_lane, explicit_join=False), in_slots=[-1, prx_p, -1, -1, -1, lfg_p, rseq_p], out_slots=[peer_unpacked_s], u=[rx_rows, wire_row_elems, rx_src_bo, 0, peer_bo, int(TileMonoidOp.OVERWRITE), s_lane]))
                            fold_in_strip = cur_fold_in_s if rx_src_bo == 0 else ensure_slot(f"{sop.op_id}__i8_in_st{st_idx}_s{s_i}_p{rx_p}", role=BufferRole.MONOID_IN, alias_base=cur_fold_in_s, alias_off=rx_src_bo, nbytes=strip_nb)
                            fold_out_strip = eff_blk_out_s if rx_dst_bo == 0 else ensure_slot(f"{sop.op_id}__i8_out_st{st_idx}_s{s_i}_p{rx_p}", role=BufferRole.MONOID_OUT, alias_base=eff_blk_out_s, alias_off=rx_dst_bo, nbytes=strip_nb)
                            tx_seed = (int(getattr(attrs, "prng_seed", 0x9E3779B9) or 0x9E3779B9) ^ (st_idx * 0x9E3779B9 + rp_idx * 0x85EBCA6B)) & 0xFFFFFFFF
                            if tx_page is not None:
                                n_blks_pg = max(1, (orig_rows * orig_cols + 63) // 64)
                                descs.append(self._build_cu_func_op_desc(i8_fold_ksrc, grid=(n_blks_pg, 1, 1), args=[0, 0, 0, n_blks_pg, tx_seed], in_slot_params=[(fold_in_strip, 0), (peer_unpacked_s, 1)], out_slot_params=[(fold_out_strip, 2)], stream_lane=s_lane))
                            elif i8_fold_has_sb and peer_aux_s >= 0:
                                grid_x = (rx_rows * max(1, s_cols) + 63) // 64 if i8_fold_is_blk64 else max(1, rx_rows)
                                descs.append(self._build_cu_func_op_desc(i8_fold_ksrc, grid=(grid_x, 1, 1), args=[0, 0, 0, 0, 0, 0, rx_rows, max(1, s_cols), tx_seed], in_slot_params=[(fold_in_strip, 0), (cur_fold_aux_in, 1), (peer_unpacked_s, 2), (peer_aux_s, 3)], out_slot_params=[(fold_out_strip, 4), (s_aux_out, 5)], stream_lane=s_lane))
                            else:
                                f_r, f_c = (orig_rows, orig_cols) if i8_fold_has_tail else (rx_rows, max(1, s_cols))
                                n_blks_i8 = max(1, (f_r * f_c + 63) // 64)
                                descs.append(self._build_cu_func_op_desc(i8_fold_ksrc, grid=(n_blks_i8, 1, 1), args=[0, 0, 0, f_r, f_c, tx_seed], in_slot_params=[(fold_in_strip, 0), (peer_unpacked_s, 1)], out_slot_params=[(fold_out_strip, 2)], stream_lane=s_lane))
                        elif monoid_fold_ksrc is not None:
                            total_strip_f32 = rx_rows * max(1, s_cols)
                            if fold_row_f32 <= 0 or (total_strip_f32 % fold_row_f32) != 0:
                                raise ValueError(
                                    f"SM120 custom/matrix monoid fold {sop.op_id!r} strip ({rx_rows}x{s_cols}={total_strip_f32} f32) "
                                    f"is not an exact multiple of carrier tuple width row_f32={fold_row_f32}"
                                )
                            n_fold_items = total_strip_f32 // fold_row_f32
                            strip_nb = n_fold_items * fold_row_f32 * 4
                            if not is_strided_subblock and rx_dst_bo + strip_nb > out_edge_bytes:
                                raise ValueError(
                                    f"SM120 custom/matrix monoid fold {sop.op_id!r} strip write [{rx_dst_bo}..{rx_dst_bo + strip_nb}) "
                                    f"exceeds output edge size {out_edge_bytes}B"
                                )
                            peer_unpacked_s = alloc_staging_slot(f"{sop.op_id}__monoid_peer_unpacked_st{st_idx}_s{s_i}_p{rx_p}", max(4, strip_nb), slab_op_id=str(sop.op_id))
                            if rx_hop_nic:
                                rx_nic_u4 = _nic_u4_for_peer(rx_p)
                                rx_nic_vc, rx_nic_rail = _nic_hop_vc_rail(rx_p, self.rank, vc_eff, s_i)
                                descs.append(_make_op_desc(int(Sm120GraphOpKind.NIC_AWAIT_FOLD), flags=pack_sm120_tile_fold_op_flags(wire_codec=cid, index_mode=SM120_TILE_IDX_CONTIG, monoid_op=int(TileMonoidOp.OVERWRITE), vc_id=rx_nic_vc, tile_flags=tflags_rx, stream_lane=s_lane, explicit_join=False), in_slots=[-1, -1, -1], out_slots=[peer_unpacked_s], u=[rx_rows, wire_row_elems, aux_row_bytes, rx_nic_rail, rx_nic_u4, int(TileMonoidOp.OVERWRITE), s_lane]))
                            else:
                                prx_p, lfg_p = rx_peer_slot_map[rx_p]
                                rseq_p = rx_seq_slots[rx_p]
                                descs.append(_make_op_desc(SM120_GRAPH_OP_TILE_AWAIT_FOLD, flags=pack_sm120_tile_fold_op_flags(wire_codec=cid, index_mode=SM120_TILE_IDX_CONTIG, monoid_op=int(TileMonoidOp.OVERWRITE), vc_id=vc_eff, tile_flags=tflags_rx, stream_lane=s_lane, explicit_join=False), in_slots=[-1, prx_p, -1, -1, -1, lfg_p, rseq_p], out_slots=[peer_unpacked_s], u=[rx_rows, wire_row_elems, rx_src_bo, 0, peer_bo, int(TileMonoidOp.OVERWRITE), s_lane]))
                            fold_in_strip = cur_fold_in_s if rx_src_bo == 0 else ensure_slot(f"{sop.op_id}__monoid_in_st{st_idx}_s{s_i}_p{rx_p}", role=BufferRole.MONOID_IN, alias_base=cur_fold_in_s, alias_off=rx_src_bo, nbytes=strip_nb)
                            fold_out_strip = eff_blk_out_s if rx_dst_bo == 0 else ensure_slot(f"{sop.op_id}__monoid_out_st{st_idx}_s{s_i}_p{rx_p}", role=BufferRole.MONOID_OUT, alias_base=eff_blk_out_s, alias_off=rx_dst_bo, nbytes=strip_nb)
                            descs.append(self._build_cu_func_op_desc(monoid_fold_ksrc, grid=(n_fold_items, 1, 1), args=[0, 0, 0, n_fold_items, 1 if local_is_left_rx else 0], in_slot_params=[(fold_in_strip, 0), (peer_unpacked_s, 1)], out_slot_params=[(fold_out_strip, 2)], stream_lane=s_lane))
                        elif rx_hop_nic:
                            rx_nic_u4 = _nic_u4_for_peer(rx_p)
                            rx_nic_vc, rx_nic_rail = _nic_hop_vc_rail(rx_p, self.rank, vc_eff, s_i)
                            nic_strip_bytes = max(4, rx_rows * s_cols * elem_b_sm)
                            nic_in_s = cur_fold_in_s if rx_src_bo == 0 else ensure_slot(f"{sop.op_id}__nic_rx_in_st{st_idx}_s{s_i}_p{rx_p}", role=BufferRole.NIC_RX_IN, alias_base=cur_fold_in_s, alias_off=rx_src_bo, nbytes=nic_strip_bytes)
                            nic_out_s = eff_blk_out_s if rx_dst_bo == 0 else ensure_slot(f"{sop.op_id}__nic_rx_out_st{st_idx}_s{s_i}_p{rx_p}", role=BufferRole.NIC_RX_OUT, alias_base=eff_blk_out_s, alias_off=rx_dst_bo, nbytes=nic_strip_bytes)
                            st_fold_out = [nic_out_s, s_aux_out] if s_aux_out >= 0 else [nic_out_s]
                            descs.append(_make_op_desc(int(Sm120GraphOpKind.NIC_AWAIT_FOLD), flags=pack_sm120_tile_fold_op_flags(wire_codec=cid, index_mode=SM120_TILE_IDX_CONTIG, monoid_op=int(resolve_tile_monoid_op(st_mid)), vc_id=rx_nic_vc, tile_flags=tflags_rx, stream_lane=s_lane, explicit_join=False), in_slots=[(-1 if (eff_relay_rx and rp_idx == 0) else nic_in_s), cur_fold_aux_in, -1] if cur_fold_aux_in >= 0 else [(-1 if (eff_relay_rx and rp_idx == 0) else nic_in_s), -1, -1], out_slots=st_fold_out, u=[rx_rows, wire_row_elems, aux_row_bytes, rx_nic_rail, rx_nic_u4, st_mid, s_lane]))
                        else:
                            prx_p, lfg_p = rx_peer_slot_map[rx_p]
                            rseq_p = rx_seq_slots[rx_p]
                            if cur_fold_aux_in >= 0:
                                aprx_base = rx_aux_slot_map[rx_p]
                                s_aux_prx = aprx_base if aux_peer_bo == 0 else ensure_slot(f"{sop.op_id}__st{st_idx}_s{s_i}__aux_prx_r{rx_p}", role=BufferRole.AUX_PRX, alias_base=aprx_base, alias_off=aux_peer_bo, nbytes=s_aux_bytes)
                                fold_in_p = [-1 if (eff_relay_rx and rp_idx == 0) else cur_fold_in_s, prx_p, cur_fold_aux_in, s_aux_prx, -1, lfg_p, rseq_p]
                                fold_out_p = [eff_blk_out_s, s_aux_out] if s_aux_out >= 0 else [eff_blk_out_s]
                            else:
                                fold_in_p = [-1 if (eff_relay_rx and rp_idx == 0) else cur_fold_in_s, prx_p, -1, -1, -1, lfg_p, rseq_p]
                                fold_out_p = [eff_blk_out_s, aux_out_s] if aux_out_s >= 0 else [eff_blk_out_s]
                            descs.append(_make_op_desc(SM120_GRAPH_OP_TILE_AWAIT_FOLD, flags=pack_sm120_tile_fold_op_flags(wire_codec=cid, index_mode=SM120_TILE_IDX_CONTIG, monoid_op=int(resolve_tile_monoid_op(st_mid)), vc_id=vc_eff, tile_flags=tflags_rx, stream_lane=s_lane, explicit_join=False), in_slots=fold_in_p, out_slots=fold_out_p, u=[rx_rows, wire_row_elems, rx_src_bo, rx_dst_bo, peer_bo, st_mid, s_lane]))
                    if is_strided_subblock and not defer_unpack:
                        sub_row_b = s_cols * elem_b_sm
                        sub_nb = max(4, s_rows * sub_row_b)
                        descs.append(self._build_cu_func_op_desc(
                            _make_strided_2d_unpack_kernel_source(),
                            grid=(max(1, (sub_nb + 127) // 128), 1, 1), block=(128, 1, 1),
                            args=[0, 0, int(s_rows), int(row_b_sm), int(sub_row_b), int(blk_out_base_bo)],
                            in_slot_params=[(eff_blk_out_s, 0)], out_slot_params=[(out_s, 1)], stream_lane=s_lane,
                        ))

                if relay_rx_before_tx:
                    _emit_stage_receiver(defer_unpack=is_strided_subblock)
                    _emit_stage_sender(eff_blk_out_s, s_aux_out if s_aux_out >= 0 else s_aux_in, relay_fwd=True)
                    if is_strided_subblock:
                        sub_row_b = s_cols * elem_b_sm
                        sub_nb = max(4, s_rows * sub_row_b)
                        descs.append(self._build_cu_func_op_desc(
                            _make_strided_2d_unpack_kernel_source(),
                            grid=(max(1, (sub_nb + 127) // 128), 1, 1), block=(128, 1, 1),
                            args=[0, 0, int(s_rows), int(row_b_sm), int(sub_row_b), int(blk_out_base_bo)],
                            in_slot_params=[(eff_blk_out_s, 0)], out_slot_params=[(out_s, 1)], stream_lane=s_lane,
                        ))
                else:
                    if is_stage_sender:
                        _emit_stage_sender(eff_blk_in_s, s_aux_in)
                    if is_stage_receiver:
                        _emit_stage_receiver()
        active_lanes[out_s] = op_lane[str(sop.op_id)] = last_lane
        colls.append(SM120CollectiveBinding(first_desc_idx, tx_kind, int(getattr(tx, "alg_class", getattr(getattr(tx, "alg_op", None), "alg_class", 0)) or 0), int(getattr(tx, "red_op", getattr(getattr(tx, "alg_op", None), "red_op", 0)) or 0), wc, "sm120_nic_rail_publish" if any_stage_used_nic else "sm120_tile_publish", "sm120_nic_rail_await_fold" if any_stage_used_nic else "sm120_tile_await_fold", in_s, out_s, eff_rows, cols, strip_cnt, float(getattr(cex, "est_us", getattr(tx, "est_comm_us", 0.0)) or 0.0), collective_schedule=stages, wire_codec_id=cid, monoid_op_id=mid, transfer_edge=tx, strip_axis=st_axis, chain_stages=ch_pairs, self_sync_prev=self_sync, epilogue_fusion=epilogue_fusion, rank_shard_bytes=r_shard_bytes, rank_row_offsets=r_row_offsets, rank_row_counts=r_row_counts, is_relay_switch=is_relay_switch, monoid_fold_kernel=monoid_fold_ksrc, combine_ir=combine_ir))

    def _compile_solved_tile_graph(self, solved: Any, *, page_table_plan: Any = None) -> None:
        self.solved_tile_graph = solved
        if not self._explicit_node and isinstance(sku := getattr(solved, "node_sku", None), str) and sku.strip() and sku.strip() != self.node_arch.sku_id:
            self.node_arch = get_node_arch(sku.strip())
        self.lowered_graph = lowered = self._lower_graph_with_transfers(solved)
        layout = prepare_graph_memory_layout(solved, param_tensors=self.param_tensors, packed_weights=self.packed_weights, page_table_plan=page_table_plan, program_id=self.program_id, min_edge_bytes=4, prefer_param_bytes=True, missing_codomain_exc=UnsupportedMeshIROpError)
        self.program_id, self.page_table_slab_offsets = layout.program_id, dict(layout.slab_offsets)
        if self.shared_page_table_buf is not None:
            if (bb := int(self.shared_page_table_buf.numel() * self.shared_page_table_buf.element_size())) < layout.total_bytes:
                raise ValueError(f"shared_page_table_buf ({bb}B) smaller than total_page_table_bytes ({layout.total_bytes}B)")

        edges = getattr(solved, "edges", None) or {}
        slot_names, slot_bytes, slot_ab, slot_ao, slot_of = list[str](), list[int](), list[int](), list[int](), dict[str, int]()

        slots_by_ref: dict[BufferRef, int] = {}
        self._edge_slots = slot_of

        user_edges = set(getattr(solved, "input_edges", ()) or ()) | set(getattr(solved, "output_edges", ()) or ())

        def _edge_role(name: str) -> BufferRole:
            if name in self.param_tensors:
                return BufferRole.PARAM
            return BufferRole.USER_EDGE if name in user_edges else BufferRole.TEMPORARY

        def _ensure_slot(name: str, *, alias_base: int = -1, alias_off: int = 0, nbytes: int | None = None,
                         role: BufferRole | None = None, stream: str | None = None) -> int:
            sid = len(slot_names)
            edge_role = _edge_role(name)
            if role is None:
                role = edge_role
            ref = BufferRef(BufferOwnership.PROGRAM, self.program_id, name, role, stream=stream)
            bound = slots_by_ref.setdefault(ref, sid)
            if bound != sid:
                return bound
            if role == edge_role:
                slot_of.setdefault(name, sid)
            slot_names.append(name if stream is None else f"{name}__stream__{stream}")
            if nbytes is None and stream is None and self.moe_offloader is not None and self.moe_offloader.owns_param(name):
                nbytes = self.moe_offloader.param_vram_nbytes(name)
            slot_bytes.append(nbytes if nbytes is not None else resolve_edge_bytes(name, edges, self.param_tensors, min_bytes=4, prefer_param_bytes=True))
            slot_ab.append(alias_base)
            slot_ao.append(alias_off)
            return sid

        self.user_ph_names = list(layout.user_input_names)
        for nm in self.user_ph_names:
            _ensure_slot(nm, role=BufferRole.USER_EDGE)
        for nm in (*(getattr(solved, "input_edges", ()) or ()), *self.param_tensors.keys()):
            if nm in self.param_tensors and nm not in slot_of:
                self._io_param_slots.append((_ensure_slot(nm, role=BufferRole.PARAM), nm))

        pt_off = dict(layout.prog_offsets)
        has_transfers = any(extract_transfer_edge(sop) is not None for sop in (getattr(solved, "ops", ()) or ()))
        has_pub_db = any(
            bool(dict(getattr(getattr(sop, "tile_program", None), "metadata", None) or ()).get("emit_group_publish_doorbell", False))
            for sop in (getattr(solved, "ops", ()) or ())
        )
        self._peer_ipc_io_slots: dict[int, int] = {}
        if layout.total_bytes > 0 or has_transfers or has_pub_db:
            self._shared_pt_slot = _ensure_slot("__sm120_page_table__", role=BufferRole.PAGE_TABLE, nbytes=align_up(max(64, int(layout.total_bytes))))
            if has_transfers and self.world_size > 1:
                for p_rank in range(self.world_size):
                    if p_rank != self.rank:
                        self._peer_ipc_io_slots[p_rank] = _ensure_slot(f"__sm120_peer_ipc_r{p_rank}__", role=BufferRole.PEER_IPC, nbytes=64)
            for port in layout.ports:
                pid, off = str(port.port_id), layout.resolve_persistent_port_offset(port)
                sz = max(int(getattr(port, "size_bytes", 0)), resolve_edge_bytes(port.in_edge, edges, self.param_tensors, min_bytes=4, prefer_param_bytes=True), resolve_edge_bytes(port.out_edge, edges, self.param_tensors, min_bytes=4, prefer_param_bytes=True))
                self._persistent_port_slots[pid] = (self._shared_pt_slot, off, sz)
                pt_off.setdefault(str(port.in_edge), off)
                if port.in_edge == port.out_edge:
                    pt_off.setdefault(str(port.out_edge), off)
            for port in layout.ports:
                if port.in_edge in edges and port.in_edge not in slot_of:
                    _ensure_slot(str(port.in_edge), alias_base=self._shared_pt_slot, alias_off=int(self._persistent_port_slots[str(port.port_id)][1]))

        self._bound_ipc_slab_offsets: dict[str, int] = {}
        self._op_slab_cursors: dict[str | BufferRef, int] = {}
        from .page_table_ir import bind_op_slabs
        op_slabs = bind_op_slabs(solved.slab_lifetimes, self.program_id, self.page_table_slab_offsets)

        def _carve_from_op_slab(slab_op_id: str | None, nbytes: int) -> int | None:
            if slab_op_id is None or (slab := op_slabs.get(slab_op_id)) is None:
                return None
            slab_key, base_off, slab_sz = slab.slab_id, slab.offset, slab.size_bytes
            sz = max(64, align_up(int(nbytes)))
            cur_off = align_up(self._op_slab_cursors.get(slab_key, base_off))
            end_off = cur_off + sz
            if slab_sz <= 0 or end_off > base_off + slab_sz:
                raise RuntimeError(
                    f"SM120 colored slab {slab_key!r} overflow for {slab_op_id!r}: "
                    f"[{cur_off}, {end_off}) exceeds [{base_off}, {base_off + slab_sz}) ({slab_sz}B)"
                )
            self._op_slab_cursors[slab_key] = end_off
            if slab_op_id not in self._bound_ipc_slab_offsets:
                self._bound_ipc_slab_offsets[slab_op_id] = base_off
            slot_bytes[self._shared_pt_slot] = max(slot_bytes[self._shared_pt_slot], end_off)
            return cur_off

        def _alloc_pt_staging_slot(name: str, nbytes: int, *, slab_op_id: str | None = None, role: BufferRole = BufferRole.STAGING) -> int:
            ref = BufferRef(BufferOwnership.PROGRAM, self.program_id, name, role)
            if ref in slots_by_ref:
                return slots_by_ref[ref]
            sz = max(64, align_up(int(nbytes)))
            carved = layout.role_offsets.get((role, name))
            if carved is None:
                carved = _carve_from_op_slab(slab_op_id, sz)
            if carved is not None:
                off = carved
            else:
                off = align_up(slot_bytes[self._shared_pt_slot])
                slot_bytes[self._shared_pt_slot] = off + sz
            return _ensure_slot(name, role=role, alias_base=self._shared_pt_slot, alias_off=off, nbytes=sz)

        def _alloc_peer_ipc_slot(tag: str, nbytes: int, tx_peers_for_slot: Sequence[int], rx_peer: int, *, slab_op_id: str | None = None) -> tuple[dict[int, tuple[int, int]], int, int]:
            # Reserve symmetric (rx_off, flag_off) strictly inside the op's pre-colored
            # CooperativePageTablePlan slab across ALL stages and RX peers (zero out-of-band extension).
            sz = max(64, align_up(int(nbytes)))
            flag_sz = 1024  # 256 VCs * sizeof(uint32_t)
            carved_rx = _carve_from_op_slab(slab_op_id, sz)
            if carved_rx is not None:
                rx_off = carved_rx
                carved_fg = _carve_from_op_slab(slab_op_id, flag_sz)
                assert carved_fg is not None
                flag_off = carved_fg
            else:
                rx_off = align_up(slot_bytes[self._shared_pt_slot])
                flag_off = align_up(rx_off + sz)
                slot_bytes[self._shared_pt_slot] = flag_off + flag_sz
            tx_map: dict[int, tuple[int, int]] = {}
            for tp in tx_peers_for_slot:
                tp_i = int(tp)
                tx_base = self._peer_ipc_io_slots.get(tp_i, self._shared_pt_slot)
                if tx_base in self._peer_ipc_io_slots.values():
                    slot_bytes[tx_base] = max(slot_bytes[tx_base], max(rx_off + sz, flag_off + flag_sz))
                ptx = _ensure_slot(f"{tag}__peer_tx_r{tp_i}", role=BufferRole.PEER_TX, alias_base=tx_base, alias_off=rx_off, nbytes=sz)
                pfg = _ensure_slot(f"{tag}__peer_flag_r{tp_i}", role=BufferRole.PEER_FLAG, alias_base=tx_base, alias_off=flag_off, nbytes=flag_sz)
                tx_map[tp_i] = (ptx, pfg)
            prx = _ensure_slot(f"{tag}__peer_rx_r{int(rx_peer)}", role=BufferRole.PEER_RX, alias_base=self._shared_pt_slot, alias_off=rx_off, nbytes=sz)
            lfg = _ensure_slot(f"{tag}__local_flag_r{int(rx_peer)}", role=BufferRole.LOCAL_FLAG, alias_base=self._shared_pt_slot, alias_off=flag_off, nbytes=flag_sz)
            return tx_map, prx, lfg

        def _pt_alias(nm: str) -> tuple[int, int]:
            return (self._shared_pt_slot, int(pt_off[nm])) if (self._shared_pt_slot >= 0 and nm in pt_off) else (-1, 0)

        self.out_names = [o.name for o in layout.output_layouts]
        for o in layout.output_layouts:
            ab, ao = _pt_alias(o.name)
            self._io_output_specs.append((_ensure_slot(o.name, alias_base=ab, alias_off=ao), o.name, o.shape, o.dtype))
        self.num_io = len(slot_names)
        for ename, se in edges.items():
            if ename not in slot_of:
                ab, ao = _pt_alias(ename)
                if ab < 0:
                    raise KeyError(f"Transient edge {ename!r} missing from global page table (private bump-allocated arena forbidden)")
                _ensure_slot(ename, role=_edge_role(ename), alias_base=ab, alias_off=ao)
        sc_slots: dict[str, int] = {}
        for sc_id, sp in layout.scratch_spec_by_id.items():
            ab, ao = self._shared_pt_slot, layout.role_offsets.get((BufferRole.SCRATCH, sc_id))
            if ab < 0 or ao is None:
                raise KeyError(f"Workspace demand {sc_id!r} missing from global page table")
            sc_slots[sc_id] = _ensure_slot(sc_id, role=BufferRole.SCRATCH, alias_base=ab, alias_off=ao, nbytes=max(16, int(getattr(sp, "aligned_size_bytes", getattr(sp, "size_bytes", 16)))))

        def _resolve_scratch(sop_obj: Any, step_idx: int, purpose: BufferPurpose) -> int:
            if (sid := layout.resolve_scratch_id(sop_obj, purpose, step_idx=step_idx)) is not None and sid in sc_slots:
                return sc_slots[sid]
            raise KeyError(f"Op {getattr(sop_obj, 'op_id', '?')!r} workspace demand {purpose!r} missing from global page table (private bump-allocated scratch forbidden)")

        raw_syncs = tuple(getattr(solved, "sync_edges", ()) or ())
        if raw_syncs and all(isinstance(se, SyncEdge) for se in raw_syncs):
            verify_solved_sync_edges(raw_syncs, [op.op_id for op in solved.ops])
        sync_before: dict[str, list[Any]] = {}
        for se in raw_syncs:
            if dst_id := str(getattr(se, "dst_op_id", "") or getattr(se, "consumer_op", "")):
                sync_before.setdefault(dst_id, []).append(se)

        descs, colls, art_by_id = list[Any](), list[SM120CollectiveBinding](), dict(lowered.artifacts)
        active_lanes, op_lane = dict[int, int](), dict[str, int]()

        def _emit_join(mask: int) -> None:
            if mask:
                descs.append(_make_op_desc(SM120_GRAPH_OP_STREAM_JOIN, u=[mask]))
                for sk in [s for s, ln in active_lanes.items() if mask & (1 << (ln - 1))]:
                    del active_lanes[sk]

        with open_execution_receipt(solved, "CompiledSM120MeshGraph", world_size=self.world_size, acknowledge_single_rank=False) as receipt:
            self._bind_waterfilling(receipt)
            sched = resolve_compiled_schedule(solved, receipt, node_arch=self.node_arch, world_size=self.world_size)
            self._execution_schedule: DagExecutionSchedule = sched
            self._concurrent_overlaps: int = int(sched.concurrent_overlaps)
            for op_idx, sop in enumerate(solved.ops):
                tx, op_attrs = extract_transfer_edge(sop), sop.attrs
                op_plan = sched.op_plans.get(str(sop.op_id))
                plan_sid = int(getattr(op_plan, "stream_id", 0) or 0) if op_plan is not None else 0
                dst_lane = (((plan_sid - 1) % SM120_GRAPH_MAX_AUX_STREAMS) + 1 if plan_sid > 0 else ((int(getattr(tx, "vc_id", (op_attrs.vc_id if op_attrs.vc_id is not None else op_idx)) or 0) % SM120_GRAPH_MAX_AUX_STREAMS) + 1)) if tx is not None else ((((plan_sid - 1) % SM120_GRAPH_MAX_AUX_STREAMS) + 1) if plan_sid > 0 else 0)
                join_mask = 0
                if op_plan is not None:
                    for ws_id in op_plan.wait_streams:
                        if 1 <= ws_id <= SM120_GRAPH_MAX_AUX_STREAMS and any(ln == ws_id for ln in active_lanes.values()):
                            join_mask |= 1 << (ws_id - 1)
                for se in sync_before.get(str(sop.op_id), ()):
                    src_id = str(getattr(se, "src_op_id", "") or getattr(se, "producer_op", ""))
                    e_nm = str(getattr(se, "edge_name", "") or getattr(se, "edge_id", f"sync_{op_idx}"))
                    sdom = getattr(se, "sync_domain", None)
                    src_ln = op_lane.get(src_id, 0) or active_lanes.get(slot_of.get(e_nm, -1), 0)
                    bind = SM120SyncEventBinding(e_nm, src_id, str(sop.op_id), src_ln, dst_lane, sync_domain=str(getattr(sdom, "value", sdom) or ""), is_cross_engine=bool(getattr(se, "is_cross_engine", False)), is_cross_rank=bool(getattr(se, "is_cross_rank", False)))
                    self._sync_events.append(bind)
                    if 1 <= bind.stream_src <= SM120_GRAPH_MAX_AUX_STREAMS and any(ln == bind.stream_src for ln in active_lanes.values()):
                        join_mask |= 1 << (bind.stream_src - 1)

                ind, _ = resolve_indirect_grid_binding(sop)
                ind_slot = pred_slot = rag_slot = -1
                if ind is not None:
                    self.indirect_bindings[str(sop.op_id)] = ind
                    ind_slot, pred_slot, rag_slot = _ensure_slot(ind.indirect_edge), (_ensure_slot(ind.predicate_edge) if ind.predicate_edge else -1), (_ensure_slot(ind.ragged_offsets_edge) if ind.ragged_offsets_edge else -1)

                if tx is not None:
                    self._emit_transfer_op(sop, op_idx, tx, solved, receipt, _ensure_slot, _alloc_pt_staging_slot, _alloc_peer_ipc_slot, active_lanes, op_lane, join_mask, _emit_join, descs, colls, op_plan=op_plan, epilogue_fusion=sched.crossing_fusions.get(str(sop.op_id)))
                    continue

                op_lane[str(sop.op_id)] = dst_lane
                in_slots, out_slots = [_ensure_slot(e) for e in sop.in_edges], [_ensure_slot(e) for e in sop.out_edges]
                for s in in_slots:
                    if s in active_lanes:
                        join_mask |= 1 << (active_lanes[s] - 1)
                _emit_join(join_mask)

                art = art_by_id.get(sop.op_id)
                srcs = tuple(getattr(art, "cuda_sources", ()) or ()) if art is not None else ()
                if art is None or not srcs:
                    isa_lbl = getattr(getattr(art, "lowering_isa", getattr(sop, "lowering_isa", None)), "value", getattr(sop, "lowering_isa", "?"))
                    raise UnsupportedMeshIROpError(f"SolvedTileOp {sop.op_id!r} ({sop.op_kind!r}, isa={isa_lbl!r}, aot_symbol={getattr(art, 'aot_symbol', None)!r}) produced empty cuda_sources; fail-closed (no cubin/source available)")
                for k_idx, kc in enumerate(srcs):
                    if not (int(getattr(kc, "function_handle", 0) or 0) or str(getattr(kc, "cuda_source", "")).strip() or bool(getattr(kc, "cubin", b""))):
                        raise UnsupportedMeshIROpError(f"SolvedTileOp {sop.op_id!r} stage {k_idx} has empty CUDA source/cubin payload")

                art_contracts, tp_op = tuple(getattr(art, "launch_contracts", ()) or ()), getattr(sop, "tile_program", None)
                base_dims: dict[str, int] = {}
                if tp_op is not None:
                    base_dims.update({"B": int(tp_op.batch), "batch": int(tp_op.batch), "M": int(tp_op.m), "m": int(tp_op.m), "N": int(tp_op.n), "n": int(tp_op.n), "K": int(tp_op.k), "k": int(tp_op.k)})
                    base_dims.update({dk: int(dv) for dk, dv in (getattr(tp_op, "metadata", ()) or ()) if dk in ("head_dim", "D", "D_k", "D_v", "rows", "cols", "dim", "Q_len", "KV_len") and isinstance(dv, (int, float)) and not isinstance(dv, bool)})
                for stg_idx, k_src in enumerate(srcs):
                    stg_contract = art_contracts[stg_idx] if stg_idx < len(art_contracts) else getattr(k_src, "launch_contract", None)
                    in_sp, out_sp = self._bind_stage_ptr_slots(k_src, sop, in_slots, out_slots, (), _ensure_slot, slot_bytes, op_idx=op_idx, resolve_scratch=_resolve_scratch, alloc_staging_slot=_alloc_pt_staging_slot)
                    stg_dims = dict(base_dims)
                    for tk, tv in (getattr(k_src, "tile_config", ()) or ()):
                        if tk in ("head_dim", "bm", "bn", "bk", "bq", "bkv", "split_k", "split_kv", "splits") and isinstance(tv, (int, float)) and not isinstance(tv, bool):
                            stg_dims.setdefault(tk, int(tv))
                    k_args = _infer_kernel_args(k_src, sop, solved)
                    if self.moe_offloader is not None and len(sop.in_edges) >= 2 and self.moe_offloader.owns_param(sop.in_edges[1]):
                        if (vram_ne := self.moe_offloader.param_vram_num_experts(sop.in_edges[1])) is not None:
                            for pi_k, pnm_k in enumerate(tuple(getattr(k_src, "param_names", ()) or ())):
                                if pnm_k.lower() == "num_experts" and pi_k < len(k_args):
                                    k_args[pi_k] = int(vram_ne)
                    descs.append(self._build_cu_func_op_desc(k_src, grid=_infer_grid_for_kernel(k_src, sop, solved, launch_contract=stg_contract), args=k_args, in_slot_params=in_sp, out_slot_params=out_sp, shape_dims=stg_dims, launch_contract=stg_contract, indirect_grid=ind, indirect_slot=ind_slot, predicate_slot=pred_slot, ragged_offsets_slot=rag_slot, stream_lane=dst_lane))
                if dst_lane > 0:
                    for os_i in out_slots:
                        active_lanes[os_i] = dst_lane

        self.op_descs, self.collective_bindings = tuple(descs), tuple(colls)
        self.slot_names, self.slot_bytes, self.slot_alias_base, self.slot_alias_offset = tuple(slot_names), tuple(slot_bytes), tuple(slot_ab), tuple(slot_ao)
        self.num_slots, self.num_ops, self.fused_ops = len(slot_names), len(descs), len(descs)
        self.arena_bytes = align_up(slot_bytes[self._shared_pt_slot]) if self._shared_pt_slot >= 0 else 0

    def slot_index(self, name: str) -> int:
        try: return self._edge_slots[name]
        except KeyError as exc: raise KeyError(f"Unknown CompiledSM120MeshGraph slot {name!r}") from exc

    def _build_cu_func_op_desc(
        self, kernel: Any, *, grid: tuple[int, int, int], args: Sequence[Any] = (), block: tuple[int, int, int] | None = None,
        smem_bytes: int | None = None, param_ctypes: Sequence[str] | None = None, in_slot_params: Sequence[tuple[int, int]] = (),
        out_slot_params: Sequence[tuple[int, int]] = (), shape_dims: Mapping[str, int] | None = None, launch_contract: Any = None,
        indirect_grid: IndirectGridSpec | None = None, indirect_slot: int = -1, predicate_slot: int = -1, ragged_offsets_slot: int = -1,
        stream_lane: int = 0,
    ) -> Any:
        cu_func, ksrc, ckern = 0, None, None
        eff_block, eff_smem, eff_ctypes, eff_contract = block, smem_bytes, (tuple(param_ctypes) if param_ctypes else None), launch_contract
        if isinstance(kernel, int) and not isinstance(kernel, bool):
            cu_func, kname = int(kernel), f"cu_func_0x{int(kernel):x}"
        elif hasattr(kernel, "function_handle") and hasattr(kernel, "source"):
            cu_func, ckern, s = int(kernel.function_handle), kernel, kernel.source
            kname, eff_block, eff_smem, eff_ctypes, eff_contract = str(s.kernel_name), eff_block or tuple(s.default_block), (int(s.smem_bytes) if eff_smem is None else eff_smem), eff_ctypes or tuple(s.param_ctypes), eff_contract or getattr(s, "launch_contract", None)
        elif hasattr(kernel, "cuda_source") and hasattr(kernel, "kernel_name"):
            ksrc, kname = kernel, str(kernel.kernel_name)
            eff_block, eff_smem, eff_ctypes, eff_contract = eff_block or tuple(kernel.default_block), (int(kernel.smem_bytes) if eff_smem is None else eff_smem), eff_ctypes or tuple(kernel.param_ctypes), eff_contract or getattr(kernel, "launch_contract", None)
        elif hasattr(kernel, "cubin") and hasattr(kernel, "param_layout"):
            ksrc, kname = kernel, str(kernel.name)
            eff_block, eff_smem = eff_block or tuple(kernel.required_block_dim or (128, 1, 1)), (int(getattr(kernel, "smem_bytes", 0)) if eff_smem is None else eff_smem)
            eff_ctypes, eff_contract = eff_ctypes or tuple(_CUBIN_PARAM_CTYPE[p.kind] for p in kernel.param_layout.params), eff_contract or getattr(kernel, "launch_contract", None)
        else:
            raise TypeError(f"Unsupported kernel object for CUfunction op: {type(kernel).__name__}")
        if eff_block is None:
            raise ValueError(f"Kernel {kname!r} requires explicit block_dim")
        gx, gy, gz, bx, by, bz, smem = int(grid[0]), int(grid[1]), int(grid[2]), int(eff_block[0]), int(eff_block[1]), int(eff_block[2]), max(0, int(eff_smem or 0))
        packed = tuple(pack_kernel_args(eff_ctypes or ("u32",) * len(args), args, label=kname))
        if eff_contract is not None:
            eff_contract.validate_launch(block_dim=(bx, by, bz), smem_bytes=smem, shape_dims=shape_dims)
        if (n_p := len(packed)) > SM120_CU_FUNC_MAX_PARAMS:
            raise ValueError(f"Kernel {kname!r} has {n_p} params > {SM120_CU_FUNC_MAX_PARAMS}")
        pptrs = (ctypes.c_void_p * n_p)(*(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in packed)) if n_p > 0 else None
        all_binds = [(int(s), int(p)) for s, p in (*in_slot_params, *out_slot_params)]
        n_b = len(all_binds)
        if n_b > SM120_CU_FUNC_MAX_PARAMS:
            raise ValueError(f"Kernel {kname!r} has {n_b} slot bindings > SM120_CU_FUNC_MAX_PARAMS={SM120_CU_FUNC_MAX_PARAMS}")
        for s_idx, p_idx in all_binds:
            if p_idx < 0 or p_idx >= n_p:
                raise ValueError(f"Kernel {kname!r} slot binding param index {p_idx} out of range [0, {n_p})")
            if s_idx < 0:
                raise ValueError(f"Kernel {kname!r} slot binding has invalid negative slot index {s_idx}")
        b_slots_buf = (ctypes.c_int32 * n_b)(*(s for s, _ in all_binds)) if n_b > 0 else None
        b_params_buf = (ctypes.c_uint32 * n_b)(*(p for _, p in all_binds)) if n_b > 0 else None
        ld = Sm120CuFuncLaunchDesc(
            cu_func=cu_func, kernel_params=ctypes.addressof(pptrs) if pptrs else 0,
            grid_x=gx, grid_y=gy, grid_z=gz, block_x=bx, block_y=by, block_z=bz, smem_bytes=smem,
            num_slot_bindings=n_b,
            slot_bind_slots=ctypes.addressof(b_slots_buf) if b_slots_buf else 0,
            slot_bind_params=ctypes.addressof(b_params_buf) if b_params_buf else 0,
        )
        self._cu_func_entries.append(_Sm120CuFuncEntry(kname, ld, packed, pptrs, (gx, gy, gz), (bx, by, bz), smem, indirect_grid, eff_contract, ksrc, ckern, slot_bind_slots_buf=b_slots_buf, slot_bind_params_buf=b_params_buf))
        flags = SM120_CU_FUNC_FLAG_BIND_SLOTS if n_b > 0 else 0
        u_fields = [
            ctypes.addressof(ld),
            _pack_cu_func_slot_map([p for _, p in in_slot_params], 8) if (flags and len(in_slot_params) <= 8) else 0,
            _pack_cu_func_slot_map([p for _, p in out_slot_params], 4) if (flags and len(out_slot_params) <= 4) else 0,
            n_p,
        ]
        if indirect_grid is not None:
            flags |= SM120_CU_FUNC_FLAG_INDIRECT_GRID
            u_fields.extend([
                indirect_slot if indirect_slot >= 0 else self.slot_index(indirect_grid.indirect_edge), int(indirect_grid.offset_bytes),
                predicate_slot if predicate_slot >= 0 else (self.slot_index(indirect_grid.predicate_edge) if indirect_grid.predicate_edge else -1),
                ragged_offsets_slot if ragged_offsets_slot >= 0 else (self.slot_index(indirect_grid.ragged_offsets_edge) if indirect_grid.ragged_offsets_edge else -1),
            ])
        elif int(stream_lane) > 0:
            u_fields.append(int(stream_lane))
        return _make_op_desc(SM120_GRAPH_OP_CU_FUNCTION, flags=flags, in_slots=[int(s) for s, _ in in_slot_params], out_slots=[int(s) for s, _ in out_slot_params], u=u_fields)

    def append_cu_function_op(self, kernel: Any, **kwargs: Any) -> int:
        self.op_descs = (*self.op_descs, self._build_cu_func_op_desc(kernel, **kwargs))
        self.fused_ops = self.num_ops = len(self.op_descs)
        if self._handle != 0:
            self.close()
        return len(self.op_descs) - 1

    def _resolve_cu_func_entries(self, device: torch.device) -> None:
        dev_idx = 0 if device.index is None else int(device.index)
        for e in self._cu_func_entries:
            if e.launch_desc.cu_func != 0: continue
            if (src := e.kernel_source) is None: raise RuntimeError(f"CUfunction entry {e.kernel_name!r} has null handle and no source")
            with torch.cuda.device(device):
                if hasattr(src, "cubin") and hasattr(src, "param_layout"):
                    drv = CudaDriverBinding(); drv.ensure_context(device=dev_idx)
                    mod_h, fn_h = drv.load_module_data(src.cubin, src.name, smem_bytes=e.smem_bytes, use_ex=False)
                    e.owned_cubin_module, e.driver, e.launch_desc.cu_func = int(mod_h), drv, int(fn_h)
                else:
                    from .sm120_jit_codegen import get_default_sm120_jit_cache
                    e.compiled_kernel = get_default_sm120_jit_cache().get_or_compile(src, device=dev_idx)
                    e.launch_desc.cu_func = int(e.compiled_kernel.function_handle)

    def _prepare_peer_ipc_table(self, device: torch.device) -> tuple[tuple[int, ...], tuple[float, ...]]:
        if self.world_size <= 1: return self.aux_i64, self.aux_f32
        dev_idx, cudart = (0 if device.index is None else int(device.index)), get_libcudart()
        peers = self.peer_device_ids or tuple(d for d in range(torch.cuda.device_count()) if d != dev_idx)
        for pdev in peers:
            if pdev == dev_idx or (dev_idx, pdev) in self._peer_access_enabled: continue
            can = ctypes.c_int(0)
            if cudart.cudaDeviceCanAccessPeer(ctypes.byref(can), dev_idx, int(pdev)) == CUDA_SUCCESS and can.value:
                rc = cudart.cudaDeviceEnablePeerAccess(int(pdev), 0)
                if rc == _CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED: cudart.cudaGetLastError()
                elif rc != CUDA_SUCCESS: check_cuda_rc(rc, f"cudaDeviceEnablePeerAccess({dev_idx}->{pdev})", lib=cudart)
                self._peer_access_enabled.add((dev_idx, pdev))
        resolved_by_rank: dict[int, int] = {}
        peer_ranks_ordered = [r for r in range(self.world_size) if r != self.rank]
        if isinstance(self.peer_ipc_handles, Mapping):
            raw_items: list[tuple[int, Any]] = [(int(k), v) for k, v in self.peer_ipc_handles.items()]
        else:
            raw_items = [(peer_ranks_ordered[i] if i < len(peer_ranks_ordered) else i, v) for i, v in enumerate(tuple(self.peer_ipc_handles or ()))]
        resolved: list[int] = []
        if raw_items and hasattr(cudart, "cudaIpcOpenMemHandle"):
            class _CudaIpcMemHandle(ctypes.Structure):
                _fields_ = [("reserved", ctypes.c_char * _CUDA_IPC_HANDLE_BYTES)]
            open_fn = cudart.cudaIpcOpenMemHandle; open_fn.argtypes, open_fn.restype = [ctypes.POINTER(ctypes.c_void_p), _CudaIpcMemHandle, ctypes.c_uint], ctypes.c_int
            for pr, h in raw_items:
                if isinstance(h, (bytes, bytearray, memoryview)) and len(h) == _CUDA_IPC_HANDLE_BYTES:
                    dp = ctypes.c_void_p(0)
                    check_cuda_rc(open_fn(ctypes.byref(dp), _CudaIpcMemHandle.from_buffer_copy(bytes(h)), _CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS), "cudaIpcOpenMemHandle", lib=cudart)
                    ptr_v = int(dp.value or 0)
                    self._opened_ipc_ptrs.append(ptr_v); resolved.append(ptr_v); resolved_by_rank[pr] = ptr_v
                elif hasattr(h, "data_ptr") or isinstance(h, int):
                    ptr_v = int(h.data_ptr()) if hasattr(h, "data_ptr") else int(h)
                    resolved.append(ptr_v); resolved_by_rank[pr] = ptr_v
        elif raw_items:
            for pr, h in raw_items:
                ptr_v = int(h.data_ptr()) if hasattr(h, "data_ptr") else int(h)
                resolved.append(ptr_v); resolved_by_rank[pr] = ptr_v
        if self.peer_ptrs is not None:
            if isinstance(self.peer_ptrs, Mapping):
                for pr_k, pv in self.peer_ptrs.items():
                    ptr_v = int(pv.data_ptr()) if hasattr(pv, "data_ptr") else int(pv)
                    resolved.append(ptr_v); resolved_by_rank[int(pr_k)] = ptr_v
            else:
                for i, pv in enumerate(self.peer_ptrs):
                    ptr_v = int(pv.data_ptr()) if hasattr(pv, "data_ptr") else int(pv)
                    pr_i = peer_ranks_ordered[i] if i < len(peer_ranks_ordered) else i
                    resolved.append(ptr_v); resolved_by_rank[pr_i] = ptr_v
        self._peer_dev_ptrs = resolved
        self._peer_dev_ptrs_by_rank = resolved_by_rank
        return ((*self.aux_i64, self.world_size, self.rank, len(resolved), *resolved), self.aux_f32) if (resolved or peers) else (self.aux_i64, self.aux_f32)

    def _ensure_native_handle(self, device: torch.device) -> None:
        if self._handle != 0 and self._device == device: return
        if self._handle != 0: self.close()
        self._resolve_cu_func_entries(device)
        lib, fa4_tbl = load_sm120_ops_lib(), None
        if any(d.op_kind in (SM120_GRAPH_OP_TILE_PUBLISH, SM120_GRAPH_OP_TILE_AWAIT_FOLD, int(Sm120GraphOpKind.NIC_PUBLISH), int(Sm120GraphOpKind.NIC_AWAIT_FOLD)) for d in self.op_descs):
            ep = load_sm120_ep_ipc_lib()
            fa4_tbl = Sm120Fa4FnTable(tile_publish=int(ctypes.cast(ep.sm120_tile_publish, ctypes.c_void_p).value or 0), tile_await_fold=int(ctypes.cast(ep.sm120_tile_await_fold, ctypes.c_void_p).value or 0))
        n_ops = len(self.op_descs)
        ops_a = (Sm120OpDesc * max(1, n_ops))(*self.op_descs) if n_ops else None
        sb_a = (ctypes.c_int64 * max(1, self.num_slots))(*self.slot_bytes) if self.num_slots else None
        ab_a = (ctypes.c_int32 * max(1, self.num_slots))(*self.slot_alias_base) if self.num_slots else None
        ao_a = (ctypes.c_int64 * max(1, self.num_slots))(*self.slot_alias_offset) if self.num_slots else None
        with torch.cuda.device(device):
            eff_i64, eff_f32 = self._prepare_peer_ipc_table(device)
            i64_a, f32_a = ((ctypes.c_int64 * len(eff_i64))(*eff_i64) if eff_i64 else None), ((ctypes.c_float * len(eff_f32))(*eff_f32) if eff_f32 else None)
            h = lib.sm120_graph_create(ctypes.byref(ops_a) if ops_a else None, n_ops, ctypes.byref(sb_a) if sb_a else None, self.num_slots, self.num_io, ctypes.byref(ab_a) if ab_a else None, ctypes.byref(ao_a) if ao_a else None, int(self.scratch_bytes), 1, ctypes.byref(fa4_tbl) if fa4_tbl else None, ctypes.byref(i64_a) if i64_a else None, len(eff_i64), ctypes.byref(f32_a) if f32_a else None, len(eff_f32))
        if not h: raise RuntimeError(f"sm120_graph_create failed (ops={n_ops}, slots={self.num_slots})")
        self._lib, self._handle, self._device = lib, int(h), device
        self._handle_vp = ctypes.c_void_p(self._handle)
        self._io_ptrs_buf = (ctypes.c_void_p * max(1, self.num_io))()
        self._io_ptrs_ref = ctypes.byref(self._io_ptrs_buf)
        self._device_params, self._offloaded_param_slots, self._out_bufs, self._out_views = [], [], [], []
        with allow_frontend("sm120_backend_buffer_alloc"):
            for sid, nm in self._io_param_slots:
                if self.moe_offloader is not None and self.moe_offloader.owns_param(nm):
                    self._offloaded_param_slots.append((sid, nm))
                    self._io_ptrs_buf[sid] = int(self.moe_offloader.param_device_ptr(nm, allow_initial=True))
                    continue
                pt = self.param_tensors[nm]; td = pt if (pt.device == device and pt.is_contiguous()) else pt.detach().to(device=device).contiguous()
                self._device_params.append((sid, td, int(td.data_ptr()))); self._io_ptrs_buf[sid] = int(td.data_ptr())
            if self._shared_pt_slot >= 0:
                if self.shared_page_table_buf is None:
                    self.shared_page_table_buf = torch.zeros((int(self.slot_bytes[self._shared_pt_slot]),), dtype=torch.uint8, device=device)
                    if self.world_size > 1:
                        torch.cuda.synchronize(device)
                self._io_ptrs_buf[self._shared_pt_slot] = int(self.shared_page_table_buf.data_ptr())
            for pr_k, psid in getattr(self, "_peer_ipc_io_slots", {}).items():
                p_ptr = getattr(self, "_peer_dev_ptrs_by_rank", {}).get(pr_k, 0)
                if p_ptr:
                    self._io_ptrs_buf[psid] = int(p_ptr)
                elif self.shared_page_table_buf is not None:
                    self._io_ptrs_buf[psid] = int(self.shared_page_table_buf.data_ptr())
            param_sids = {psid for psid, _ in self._io_param_slots}
            for sid, _nm, sh, dt in self._io_output_specs:
                if sid < len(self.user_ph_names) or sid in param_sids:
                    self._out_bufs.append(torch.empty((0,), dtype=torch.uint8, device=device)); self._out_views.append(None); continue
                nb = (math.prod(sh) if sh else 1) * torch_dtype_nbytes(dt)
                if self.slot_alias_base[sid] >= 0 and self.shared_page_table_buf is not None:
                    off_b = int(self.slot_alias_offset[sid])
                    flat_pt = self.shared_page_table_buf.view(torch.uint8).reshape(-1)
                    if off_b < 0 or off_b + nb > int(flat_pt.numel()):
                        raise ValueError(
                            f"SM120 output edge {_nm!r} (slot={sid}, shape={sh}, dtype={dt}, nbytes={nb}) "
                            f"exceeds shared_page_table_buf bounds (offset={off_b}, total={int(flat_pt.numel())})"
                        )
                    raw = flat_pt[off_b : off_b + nb].view(dt)
                    self._out_bufs.append(torch.empty((0,), dtype=torch.uint8, device=device)); self._out_views.append(raw.view(sh) if sh else raw.reshape(()))
                else:
                    buf = torch.empty((max(self.slot_bytes[sid], nb),), dtype=torch.uint8, device=device)
                    self._out_bufs.append(buf); self._out_views.append(buf[:nb].view(dt).view(sh) if sh else buf[:nb].view(dt).reshape(())); self._io_ptrs_buf[sid] = int(buf.data_ptr())

    @property
    def is_cuda_graph_captured(self) -> bool: return bool(self._lib is not None and self._handle != 0 and self._lib.sm120_graph_is_captured(ctypes.c_void_p(self._handle)))
    def persistent_state_view(self, port_id: str, shape: Sequence[int] | None = None, dtype: torch.dtype | None = None) -> torch.Tensor:
        _, off, sz = self._persistent_port_slots[port_id]
        if self.shared_page_table_buf is None: self._ensure_native_handle(next((t.device for t in self.param_tensors.values() if t.is_cuda), torch.device("cuda")))
        assert self.shared_page_table_buf is not None
        sh, dt = (tuple(int(x) for x in shape) if shape is not None else (sz,)), (dtype or torch.bfloat16)
        return self.shared_page_table_buf.view(torch.uint8).reshape(-1)[off : off + (math.prod(sh) if sh else 1) * torch_dtype_nbytes(dt)].view(dt).view(sh)
    def capture(self, *sample_inputs: torch.Tensor) -> None:
        _ = self(*sample_inputs)

    @cached_property
    def waterfilling_cuda_src(self):
        from .codec_micro_ir import emit_waterfilling_dispatch_cuda
        table = self.activation_breakpoint_table
        return emit_waterfilling_dispatch_cuda(table) if table is not None else ""

    def run_online_waterfilling(
        self, x: torch.Tensor, *, lam_scale: float = 1.0, page_bytes: int = 4096,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compile and execute the fused SM120 CUDA ``WaterfillingBreakpointTable`` select + encode kernel."""
        if self.activation_breakpoint_table is None or not self.waterfilling_cuda_src:
            raise RuntimeError("CompiledSM120MeshGraph has no lowered WaterfillingBreakpointTable")
        xf = x.detach().to(dtype=torch.float32).contiguous().reshape(-1)
        n_el = int(xf.numel())
        if n_el <= 0 or (n_el % 64) != 0:
            raise ValueError(f"run_online_waterfilling requires positive multiple-of-64 elements, got {n_el}")
        n_blocks = n_el // 64
        pb = int(page_bytes)
        from .codec_micro_ir import codec_page_layout, emit_waterfilling_dispatch_cuda
        min_pb = max(
            (
                max((off + bb for _nm, _dt, bb, off, _al in codec_page_layout(bp.codec, page_bytes=max(1, pb)).stream_specs), default=64)
                for bp in self.activation_breakpoint_table.breakpoints
            ),
            default=64,
        )
        if pb < min_pb:
            raise ValueError(f"run_online_waterfilling page_bytes={pb} smaller than largest breakpoint aligned stream extent={min_pb}")
        dev = xf.device
        dev_idx = 0 if dev.index is None else int(dev.index)
        from .sm120_nvrtc_runtime import NvrtcBinding, SM120_COMMON_INCLUDE, pack_kernel_args
        if pb not in self._waterfill_cuda_mods:
            cu_src = self.waterfilling_cuda_src if pb == 4096 else emit_waterfilling_dispatch_cuda(self.activation_breakpoint_table, page_bytes=pb)
            full_src = SM120_COMMON_INCLUDE + "\n" + cu_src
            ptx = NvrtcBinding().compile_to_ptx(full_src, program_name=f"sm120_waterfill_dispatch_p{pb}.cu")
            drv = self._waterfill_driver or CudaDriverBinding()
            drv.ensure_context(device=dev_idx)
            mod_h, fn_h = drv.load_ptx_module(ptx, "sm120_waterfill_dispatch")
            self._waterfill_driver = drv
            self._waterfill_cuda_mods[pb] = (int(mod_h), int(fn_h))
        _mod_h, fn_h = self._waterfill_cuda_mods[pb]
        nb_bp = len(self.activation_breakpoint_table.breakpoints)
        lam_hi_t = torch.tensor(
            list(struct.unpack(f"<{nb_bp}f", self.waterfilling_table_bytes[16 : 16 + 4 * nb_bp])),
            dtype=torch.float32, device=dev,
        )
        cid_t = torch.tensor(
            list(struct.unpack(f"<{nb_bp}i", self.waterfilling_table_bytes[16 + 4 * nb_bp : 16 + 8 * nb_bp])),
            dtype=torch.int32, device=dev,
        )
        out_c = torch.empty((n_blocks,), dtype=torch.int32, device=dev)
        out_e = torch.empty((n_blocks,), dtype=torch.float32, device=dev)
        out_p = torch.zeros((n_blocks, pb), dtype=torch.uint8, device=dev)
        ct_args = pack_kernel_args(
            ("ptr", "ptr", "ptr", "ptr", "ptr", "ptr", "f32", "i32"),
            [xf.data_ptr(), lam_hi_t.data_ptr(), cid_t.data_ptr(), out_c.data_ptr(), out_e.data_ptr(), out_p.data_ptr(), float(lam_scale), int(n_blocks)],
            label="sm120_waterfill_dispatch",
        )
        self._waterfill_driver.launch_kernel(fn_h, (n_blocks, 1, 1), (32, 1, 1), ct_args)
        return out_c, out_e, out_p

    def _sync_and_bind_moe_offloader(self, dev: torch.device, stream_ptr: int | None = None) -> torch.cuda.Stream | None:
        if self.moe_offloader is None:
            return None
        c_stream = (
            torch.cuda.ExternalStream(int(stream_ptr), device=dev)
            if stream_ptr is not None
            else torch.cuda.current_stream(dev)
        )
        self.moe_offloader.wait_on_stream(c_stream)
        for sid, nm in self._offloaded_param_slots:
            self._io_ptrs_buf[sid] = int(self.moe_offloader.param_device_ptr(nm))
        return c_stream

    def replay_captured(self, stream_ptr: int | None = None, *, n_reps: int = 1) -> Any:
        assert self._lib is not None and self._handle != 0 and self._device is not None
        with torch.cuda.device(self._device):
            c_stream = self._sync_and_bind_moe_offloader(self._device, stream_ptr)
            st_vp = ctypes.c_void_p(_current_cuda_stream_ptr(self._device) if stream_ptr is None else int(stream_ptr))
            run_fn, h_vp, io_ref, n_io = self._lib.sm120_graph_run, self._handle_vp, self._io_ptrs_ref, self.num_io
            for _ in range(max(1, int(n_reps))):
                check_cuda_rc(run_fn(h_vp, io_ref, n_io, st_vp), "sm120_graph_run")
            if self.moe_offloader is not None:
                self.moe_offloader.mark_compute_submitted(c_stream)
        return self._out_views[0] if len(self._out_views) == 1 else tuple(self._out_views)

    def __call__(self, *inputs: torch.Tensor) -> Any:
        if self._phase is None:
            return self._run_physical(inputs)
        alternate, args, readout = self._phase.prepare(inputs)
        return self._phase.decode((alternate or self)._run_physical(args), readout)

    def _run_physical(self, inputs: tuple[torch.Tensor, ...]) -> Any:
        if len(inputs) != len(self.user_ph_names): raise ValueError(f"Expected {len(self.user_ph_names)} inputs ({self.user_ph_names}), got {len(inputs)}")
        dev = inputs[0].device if inputs else (self.shared_page_table_buf.device if self.shared_page_table_buf is not None else torch.device("cuda"))
        if dev.type != "cuda": raise RuntimeError(f"CompiledSM120MeshGraph requires CUDA tensors; got {dev}")
        self._ensure_native_handle(dev); assert self._lib is not None and self._handle != 0
        keep: list[torch.Tensor] = []
        with torch.cuda.device(dev):
            for i, t in enumerate(inputs):
                if not t.is_contiguous(): t = t.contiguous(); keep.append(t)
                self._io_ptrs_buf[i] = int(t.data_ptr())
            if self._shared_pt_slot >= 0 and self.shared_page_table_buf is not None: self._io_ptrs_buf[self._shared_pt_slot] = int(self.shared_page_table_buf.data_ptr())
            c_stream = self._sync_and_bind_moe_offloader(dev)
            check_cuda_rc(self._lib.sm120_graph_run(ctypes.c_void_p(self._handle), ctypes.byref(self._io_ptrs_buf), self.num_io, ctypes.c_void_p(_current_cuda_stream_ptr(dev))), "sm120_graph_run")
            if self.moe_offloader is not None:
                self.moe_offloader.mark_compute_submitted(c_stream)
        _ = keep
        outs = [inputs[sid].view(sh) if (sid < len(self.user_ph_names) and sh) else (inputs[sid] if sid < len(self.user_ph_names) else self._out_views[idx]) for idx, (sid, _nm, sh, _dt) in enumerate(self._io_output_specs)]
        return outs[0] if len(outs) == 1 else tuple(outs)

    def run_steps(self, step_inputs: Sequence[torch.Tensor | Sequence[torch.Tensor]]) -> Any:
        if not step_inputs: return None
        steps = [((s,) if isinstance(s, torch.Tensor) else tuple(s)) for s in step_inputs]
        if self._phase is not None or len(steps) <= 1 or not self.user_ph_names:
            out: Any = None
            for args in steps: out = self(*args)
            return out
        dev = steps[0][0].device; self._ensure_native_handle(dev); assert self._lib is not None and self._handle != 0
        with torch.cuda.device(dev):
            if len(self._step_stage_bufs) != len(self.user_ph_names):
                self._step_stage_bufs = [torch.empty((max(1, int(self.slot_bytes[i]), t.numel() * t.element_size()),), dtype=torch.uint8, device=dev) for i, t in enumerate(steps[0])]
            if self._cu_memcpy_dtod_async is None:
                fn = CudaDriverBinding().lib.cuMemcpyDtoDAsync_v2; fn.argtypes, fn.restype = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p], ctypes.c_int; self._cu_memcpy_dtod_async = fn
            st_ptr, stage_ptrs = _current_cuda_stream_ptr(dev), [int(b.data_ptr()) for b in self._step_stage_bufs]
            for i, ptr in enumerate(stage_ptrs): self._io_ptrs_buf[i] = ptr
            c_stream = self._sync_and_bind_moe_offloader(dev)
            for args in steps:
                for i, t in enumerate(args):
                    if not t.is_contiguous(): raise RuntimeError("run_steps requires contiguous CUDA tensors")
                    if (rc_cp := self._cu_memcpy_dtod_async(stage_ptrs[i], int(t.data_ptr()), int(t.numel() * t.element_size()), ctypes.c_void_p(st_ptr))) != CUDA_SUCCESS:
                        raise RuntimeError(f"cuMemcpyDtoDAsync_v2 failed (CUresult={rc_cp})")
                check_cuda_rc(self._lib.sm120_graph_run(ctypes.c_void_p(self._handle), ctypes.byref(self._io_ptrs_buf), self.num_io, ctypes.c_void_p(st_ptr)), "sm120_graph_run")
            if self.moe_offloader is not None:
                self.moe_offloader.mark_compute_submitted(c_stream)
        outs = [self._out_views[idx] for idx in range(len(self._io_output_specs))]
        return outs[0] if len(outs) == 1 else tuple(outs)

    def close(self) -> None:
        if getattr(self, "_phase", None) is not None:
            self._phase.close()
        if (lib := getattr(self, "_lib", None)) is not None and (handle := getattr(self, "_handle", 0)) != 0:
            with contextlib.suppress(OSError, ctypes.ArgumentError): lib.sm120_graph_destroy(ctypes.c_void_p(handle))
        self._handle, self._device, self._io_ptrs_buf = 0, None, None
        if getattr(self, "_waterfill_cuda_mods", None) and getattr(self, "_waterfill_driver", None) is not None:
            for mod_h, _fn_h in list(self._waterfill_cuda_mods.values()):
                if mod_h:
                    with contextlib.suppress(RuntimeError, OSError): self._waterfill_driver.unload_module(mod_h)
            self._waterfill_cuda_mods.clear()
        for entry in getattr(self, "_cu_func_entries", ()):
            if entry.owned_cubin_module and entry.driver is not None:
                with contextlib.suppress(RuntimeError, OSError): entry.driver.unload_module(entry.owned_cubin_module)
                entry.owned_cubin_module = 0
                if entry.kernel_source is not None: entry.launch_desc.cu_func = 0
        if opened_ipc := getattr(self, "_opened_ipc_ptrs", None):
            with contextlib.suppress(RuntimeError, OSError):
                if hasattr(cudart := get_libcudart(), "cudaIpcCloseMemHandle"):
                    cf = cudart.cudaIpcCloseMemHandle; cf.argtypes, cf.restype = [ctypes.c_void_p], ctypes.c_int
                    for ptr_i in opened_ipc:
                        if ptr_i: cf(ctypes.c_void_p(ptr_i))
            opened_ipc.clear()
        for attr in ("_device_params", "_offloaded_param_slots", "_out_bufs", "_step_stage_bufs", "_peer_dev_ptrs"):
            if hasattr(self, attr): getattr(self, attr).clear()

    def __del__(self) -> None: self.close()


__all__ = [
    "CompiledSM120MeshGraph", "SM120CollectiveBinding", "SM120SyncEventBinding",
    "UnsupportedMeshIROpError", "is_sm120_ops_backend_available", "load_sm120_ops_lib",
]
