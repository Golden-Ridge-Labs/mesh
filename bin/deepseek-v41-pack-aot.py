#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multi-GPU SM 120 AOT Sub-4 / MXFP4 flat binary expert packer for DeepSeek-V4.1-Flash-1214.

Pre-packs all 40 routed MoE layers (384 experts/layer) and optional DSpark MTP stages
(``mtp.0..2``, 128 experts/stage) from ``/mnt/data/DeepSeek-V4.1-Flash-1214`` into
4096-byte page-aligned per-layer flat binary files + atomic ``manifest.json`` so
``Safetensors1214MoECache`` and Wave 2 ``RemoteSafetensorsWeightServer`` stream
pre-packed sub-4 blobs directly into Pinned DDR5 / VRAM with ZERO runtime GPU
quantization (``sub4_quant_s == 0``).

Targets CUDA SM 120 exclusively; never inserts silent fallbacks and never redirects
large AOT caches to ``/`` or ``/tmp``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
import shutil
import sys
import threading
import time
from typing import Any, Literal, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
_COMPILER_DIR = _REPO_ROOT / "compiler"
if str(_COMPILER_DIR) not in sys.path:
    sys.path.insert(0, str(_COMPILER_DIR))

import torch

from mesh_compiler.basis_gauge_types import RAD_FWHT64_BASIS
from mesh_compiler.eager_guard import allow_compiler_frontend
from mesh_compiler.sm120_moe_offload import (
    COPACKED_64X64_LAYOUT_ID,
    DEFAULT_AOT_CACHE_DIR,
    DEFAULT_SALIENCE_CLAMP,
    DEFAULT_SALIENCE_POWER,
    DEFAULT_SALIENCE_W2_MODE,
    DEFAULT_SALIENCE_W2_PRIOR_TOKENS,
    Fwht64BasisKind,
    Layer0ProtectMode,
    MoEIoBackendKind,
    MoESalienceTable,
    MoEWeightMode,
    SEPARATE_STREAMS_LAYOUT_ID,
    SalienceW2ModeKind,
    Sub4CodecKind,
    _ALIGN_BYTES,
    _AOT_FLAT_FORMAT,
    _AOT_FLAT_KIND_MAIN,
    _AOT_FLAT_KIND_MTP,
    _AOT_FLAT_VERSION,
    _AOT_PAGE_ALIGN,
    _EXPERT_1214_PROJS,
    _FP4_E2M1_LUT_VALS,
    _MASK64,
    _MoEIoUringBackend,
    _MoEPreadBackend,
    _Mxfp4SlotLayout,
    _Safetensors1214ExpertIndex,
    _Sub4SlotLayout,
    _VALID_FWHT64_BASES,
    _VALID_LAYER0_MODES,
    _VALID_SALIENCE_W2_MODES,
    _VALID_SUB4_CODECS,
    _align_up,
    _alloc_pinned_u8,
    _get_fwht64_matrix,
    _mxfp4_layout_digest,
    _probe_sub4_slot_layout,
    _validate_aot_flat_header_fd,
    decode_mxfp4_tensor,
    extract_codec_fwht64_mask,
    load_aot_manifest,
    load_moe_salience_table,
    normalize_fwht64_basis,
    normalize_salience_w2_mode,
    normalize_sub4_codec_name,
    pack_aot_flat_layer_header,
    pack_phase3_sub4_tensor,
    parse_salience_clamp,
    require_sm120_cuda,
    resolve_fwht64_basis,
    resolve_phase3_sub4_codec_expr,
)

DEFAULT_CHECKPOINT_DIR = Path("/mnt/data/DeepSeek-V4.1-Flash-1214")
_PROJ_PAIRS: tuple[tuple[str, int, int], ...] = (("w1", 0, 1), ("w3", 2, 3), ("w2", 4, 5))


def _parse_int_spec(spec: str, *, allow_empty: bool = False) -> list[int]:
    raw = str(spec).strip()
    if not raw:
        if allow_empty:
            return []
        raise ValueError("Empty integer range specification")
    out: list[int] = []
    seen: set[int] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            a_s, b_s = tok.split("-", 1)
            a, b = int(a_s.strip()), int(b_s.strip())
            if b < a:
                raise ValueError(f"Invalid descending range {tok!r} in {spec!r}")
            for v in range(a, b + 1):
                if v not in seen:
                    seen.add(v)
                    out.append(v)
        else:
            v = int(tok)
            if v not in seen:
                seen.add(v)
                out.append(v)
    if not out and not allow_empty:
        raise ValueError(f"Parsed empty list from {spec!r}")
    return out


def _resolve_sm120_devices(devices_spec: str) -> list[torch.device]:
    if not torch.cuda.is_available():
        raise NotImplementedError(
            "TODO: deepseek-v41-pack-aot.py targets CUDA SM 120 only; CUDA is unavailable on this host."
        )
    spec = str(devices_spec).strip().lower()
    if spec in ("", "auto", "all"):
        count = int(torch.cuda.device_count())
        if count <= 0:
            raise NotImplementedError("TODO: No CUDA SM 120 GPUs visible for AOT packing.")
        devs = [require_sm120_cuda(i) for i in range(count)]
        return devs
    idxs = _parse_int_spec(devices_spec)
    return [require_sm120_cuda(i) for i in idxs]


def _mxfp4_layout_to_dict(lay: _Mxfp4SlotLayout, dig_hex: str) -> dict[str, Any]:
    return {
        "tensor_offsets": list(lay.tensor_offsets),
        "tensor_nbytes": list(lay.tensor_nbytes),
        "tensor_shapes": [list(s) for s in lay.tensor_shapes],
        "w1_shape": list(lay.w1_shape),
        "w3_shape": list(lay.w3_shape),
        "w2_shape": list(lay.w2_shape),
        "payload_bytes": int(lay.payload_bytes),
        "slot_bytes": int(lay.slot_bytes),
        "digest_hex": dig_hex,
    }


def _sub4_layout_to_dict(slay: _Sub4SlotLayout, sparse_k: int) -> dict[str, Any]:
    return {
        "layout": slay.layout_id,
        "copacked": bool(slay.copacked),
        "sub4_codec_name": slay.sub4_codec_name,
        "uses_fwht64": bool(slay.uses_fwht64),
        "sparse_k": int(sparse_k) if "sparse" in slay.sub4_codec_name else 0,
        "proj_offsets": {k: int(v) for k, v in slay.proj_offsets.items()},
        "proj_nbytes": {k: int(v) for k, v in slay.proj_nbytes.items()},
        "proj_stream_offsets": {
            k: [[str(sn), int(so), int(sl)] for sn, so, sl in offs]
            for k, offs in slay.proj_stream_offsets.items()
        },
        "tile_offsets": (
            {k: sp.to_manifest_dict() for k, sp in slay.proj_copack_specs.items()}
            if slay.proj_copack_specs is not None
            else None
        ),
        "w1_shape": list(slay.w1_shape),
        "w3_shape": list(slay.w3_shape),
        "w2_shape": list(slay.w2_shape),
        "payload_bytes_unaligned": int(slay.payload_bytes_unaligned),
        "realized_bpe": float(slay.realized_bpe),
        "slot_bytes": int(slay.slot_bytes),
        "codec_digest_hex": slay.codec_digest_hex,
    }


def _mxfp4_realized_bpe(lay: _Mxfp4SlotLayout) -> float:
    tot_el = (
        lay.w1_shape[0] * lay.w1_shape[1]
        + lay.w3_shape[0] * lay.w3_shape[1]
        + lay.w2_shape[0] * lay.w2_shape[1]
    )
    return (8.0 * float(lay.payload_bytes)) / float(max(1, tot_el))


def _atomic_write_json(path: Path, obj: Mapping[str, Any] | dict[str, Any]) -> None:
    tmp = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    data = json.dumps(obj, indent=2, sort_keys=False).encode("utf-8") + b"\n"
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _check_existing_layer_valid(
    fpath: Path,
    *,
    kind: int,
    layer_id: int,
    num_experts: int,
    weight_mode: MoEWeightMode,
    slot_bytes: int,
    record_stride: int,
    data_offset: int,
    codec_digest: bytes,
) -> int | None:
    if not fpath.is_file():
        return None
    fd = os.open(str(fpath), os.O_RDONLY)
    try:
        return _validate_aot_flat_header_fd(
            fd,
            fpath,
            expected_kind=kind,
            expected_layer=layer_id,
            expected_num_experts=num_experts,
            expected_weight_mode=weight_mode,
            expected_slot_bytes=slot_bytes,
            expected_record_stride=record_stride,
            expected_data_offset=data_offset,
            expected_codec_digest=codec_digest,
        )
    except (ValueError, OSError):
        return None
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _build_layer_manifest_entry(
    *,
    rel_file: str,
    weight_mode: MoEWeightMode,
    layout: str,
    codec_name: str,
    fwht64: bool,
    sparse_k: int,
    num_experts: int,
    slot_bytes: int,
    record_stride_bytes: int,
    data_offset_bytes: int,
    file_size_bytes: int,
    codec_digest_hex: str,
    realized_bpe: float,
) -> dict[str, Any]:
    return {
        "file": rel_file,
        "weight_mode": weight_mode,
        "layout": layout,
        "codec": codec_name,
        "fwht64": bool(fwht64),
        "sparse_k": int(sparse_k),
        "num_experts": int(num_experts),
        "slot_bytes": int(slot_bytes),
        "record_stride_bytes": int(record_stride_bytes),
        "data_offset_bytes": int(data_offset_bytes),
        "file_size_bytes": int(file_size_bytes),
        "codec_digest_hex": codec_digest_hex,
        "realized_bpe": float(realized_bpe),
        "experts": [
            {
                "expert_id": eid,
                "offset": int(data_offset_bytes + eid * record_stride_bytes),
                "size": int(slot_bytes),
            }
            for eid in range(num_experts)
        ],
    }


def _pack_single_layer_on_device(
    *,
    device: torch.device,
    index: _Safetensors1214ExpertIndex,
    io_backend: _MoEIoUringBackend | _MoEPreadBackend,
    kind: int,
    layer_id: int,
    out_path: Path,
    weight_mode: MoEWeightMode,
    sub4_layout: _Sub4SlotLayout | None,
    mxfp4_digest: bytes,
    mxfp4_digest_hex: str,
    sparse_k: int,
    batch_experts: int,
    verify_sample: int,
    salience_table: MoESalienceTable | None = None,
    salience_power: float = DEFAULT_SALIENCE_POWER,
    salience_clamp: tuple[float, float] = DEFAULT_SALIENCE_CLAMP,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Pack one full layer (384 main or 128 MTP experts) with double-buffered async read/GPU/write."""
    t0 = time.perf_counter()
    mlay = index.mxfp4_layout
    n_exp = int(index.num_experts)
    data_offset = _AOT_PAGE_ALIGN

    if weight_mode == "mxfp4_native":
        slot_bytes = int(mlay.slot_bytes)
        record_stride = _align_up(slot_bytes, _AOT_PAGE_ALIGN)
        codec_digest = mxfp4_digest
        codec_digest_hex = mxfp4_digest_hex
        codec_name = "mxfp4_native"
        layer_layout = "mxfp4_native"
        uses_fwht64 = False
        eff_sparse_k = 0
        realized_bpe = _mxfp4_realized_bpe(mlay)
    else:
        assert sub4_layout is not None
        slot_bytes = int(sub4_layout.slot_bytes)
        record_stride = _align_up(slot_bytes, _AOT_PAGE_ALIGN)
        codec_digest = sub4_layout.codec_digest
        codec_digest_hex = sub4_layout.codec_digest_hex
        codec_name = sub4_layout.sub4_codec_name
        layer_layout = sub4_layout.layout_id
        uses_fwht64 = bool(sub4_layout.uses_fwht64)
        eff_sparse_k = int(sparse_k) if "sparse" in codec_name else 0
        realized_bpe = float(sub4_layout.realized_bpe)

    hdr_bytes = pack_aot_flat_layer_header(
        kind=kind,
        layer_id=layer_id,
        num_experts=n_exp,
        weight_mode=weight_mode,
        slot_bytes=slot_bytes,
        record_stride_bytes=record_stride,
        data_offset_bytes=data_offset,
        codec_digest=codec_digest,
    )

    bsz = max(1, min(int(batch_experts), n_exp))
    pad_len = record_stride - slot_bytes
    pad_zeros = bytes(pad_len)

    # Double-buffered pinned host staging for overlapped SSD read -> GPU pack -> async disk write.
    in_bufs = [_alloc_pinned_u8(bsz * mlay.slot_bytes) for _ in range(2)]
    out_bufs = (
        [_alloc_pinned_u8(bsz * record_stride) for _ in range(2)]
        if weight_mode == "sm120_sub4"
        else []
    )
    if out_bufs:
        with allow_compiler_frontend("deepseek_v41_pack_aot.zero_out"):
            for ob in out_bufs:
                ob.zero_()

    tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    read_s = 0.0
    gpu_s = 0.0
    write_s = 0.0
    input_bytes = 0

    def _read_batch_into(eids: Sequence[int], buf_idx: int) -> tuple[int, float]:
        tr0 = time.perf_counter()
        base_ptr = int(in_bufs[buf_idx].data_ptr())
        io_reqs: list[tuple[int, int, int, int]] = []
        nbytes_tot = 0
        for j, eid in enumerate(eids):
            slot_off = j * mlay.slot_bytes
            recs = index.entries[(layer_id, eid)]
            for idx_t in range(6):
                _s_idx, fd, abs_off, nb = recs[idx_t]
                io_reqs.append((fd, abs_off, nb, slot_off + mlay.tensor_offsets[idx_t]))
                nbytes_tot += nb
        io_backend.read_batch(io_reqs, base_ptr)
        return nbytes_tot, (time.perf_counter() - tr0)

    def _write_records_mxfp4(fh: Any, count: int, buf_idx: int) -> float:
        tw0 = time.perf_counter()
        base_ptr = int(in_bufs[buf_idx].data_ptr())
        for j in range(count):
            arr = (ctypes.c_ubyte * slot_bytes).from_address(base_ptr + j * mlay.slot_bytes)
            fh.write(memoryview(arr).cast("B"))
            if pad_len > 0:
                fh.write(pad_zeros)
        return time.perf_counter() - tw0

    def _write_records_sub4(fh: Any, count: int, buf_idx: int) -> float:
        tw0 = time.perf_counter()
        nbytes_w = count * record_stride
        arr = (ctypes.c_ubyte * nbytes_w).from_address(int(out_bufs[buf_idx].data_ptr()))
        fh.write(memoryview(arr).cast("B"))
        return time.perf_counter() - tw0

    batches = [list(range(e0, min(n_exp, e0 + bsz))) for e0 in range(0, n_exp, bsz)]

    try:
        with (
            tmp_path.open("wb") as fh,
            ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"aot-rd-l{layer_id}") as rd_pool,
            ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"aot-wr-l{layer_id}") as wr_pool,
        ):
            fh.write(hdr_bytes)

            if weight_mode == "mxfp4_native":
                # Zero GPU work needed: stream page-aligned MXFP4 slots directly from safetensors -> flat file.
                with allow_compiler_frontend("deepseek_v41_pack_aot.zero_in"):
                    for ib in in_bufs:
                        ib.zero_()
                next_rd_fut: Future[tuple[int, float]] | None = rd_pool.submit(_read_batch_into, batches[0], 0)
                wr_futs: list[Future[float] | None] = [None, None]
                for b_idx, cur_eids in enumerate(batches):
                    cur_slot = b_idx & 1
                    assert next_rd_fut is not None
                    nb_r, dt_r = next_rd_fut.result()
                    input_bytes += nb_r
                    read_s += dt_r

                    nxt_idx = b_idx + 1
                    if nxt_idx < len(batches):
                        nxt_slot = nxt_idx & 1
                        if wr_futs[nxt_slot] is not None:
                            write_s += wr_futs[nxt_slot].result()  # type: ignore[union-attr]
                            wr_futs[nxt_slot] = None
                        next_rd_fut = rd_pool.submit(_read_batch_into, batches[nxt_idx], nxt_slot)
                    else:
                        next_rd_fut = None

                    wr_futs[cur_slot] = wr_pool.submit(_write_records_mxfp4, fh, len(cur_eids), cur_slot)

                for wf in wr_futs:
                    if wf is not None:
                        write_s += wf.result()
            else:
                assert sub4_layout is not None
                slay = sub4_layout
                with torch.cuda.device(device), allow_compiler_frontend("deepseek_v41_pack_aot.gpu_setup"):
                    pack_stream = torch.cuda.Stream(device=device)
                    fp4_lut_gpu = torch.tensor(_FP4_E2M1_LUT_VALS, dtype=torch.float32, device=device)
                    fwht_mat_gpu = (
                        _get_fwht64_matrix(device, extract_codec_fwht64_mask(slay.codec_expr), inverse=False)
                        if slay.uses_fwht64
                        else None
                    )
                    mxfp4_gpu_buf = torch.empty((mlay.slot_bytes,), dtype=torch.uint8, device=device)
                    sub4_gpu_buf = torch.zeros((slot_bytes,), dtype=torch.uint8, device=device)
                    use_layer_salience = salience_table is not None and kind == _AOT_FLAT_KIND_MAIN
                    layer_w13_d_gpu = (
                        salience_table.get_layer_w13_d(layer_id, device) if use_layer_salience else None
                    )
                    layer_w2_d_gpu = (
                        salience_table.get_layer_w2_d(layer_id, device) if use_layer_salience else None
                    )

                next_rd_fut = rd_pool.submit(_read_batch_into, batches[0], 0)
                wr_futs = [None, None]
                for b_idx, cur_eids in enumerate(batches):
                    cur_slot = b_idx & 1
                    assert next_rd_fut is not None
                    nb_r, dt_r = next_rd_fut.result()
                    input_bytes += nb_r
                    read_s += dt_r

                    # Immediately overlap next SSD batch read into the opposite input buffer!
                    nxt_idx = b_idx + 1
                    if nxt_idx < len(batches):
                        nxt_slot = nxt_idx & 1
                        next_rd_fut = rd_pool.submit(_read_batch_into, batches[nxt_idx], nxt_slot)
                    else:
                        next_rd_fut = None

                    # Wait only for previous write using out_bufs[cur_slot] before overwriting it.
                    if wr_futs[cur_slot] is not None:
                        write_s += wr_futs[cur_slot].result()  # type: ignore[union-attr]
                        wr_futs[cur_slot] = None

                    tg0 = time.perf_counter()
                    with (
                        torch.cuda.device(device),
                        torch.cuda.stream(pack_stream),
                        allow_compiler_frontend("deepseek_v41_pack_aot.gpu_pack"),
                    ):
                        in_flat = in_bufs[cur_slot]
                        out_flat = out_bufs[cur_slot]
                        for j, eid in enumerate(cur_eids):
                            in_row = in_flat[j * mlay.slot_bytes : (j + 1) * mlay.slot_bytes]
                            mxfp4_gpu_buf.copy_(in_row, non_blocking=True)
                            sub4_gpu_buf.zero_()
                            for proj_nm, w_idx, s_idx in _PROJ_PAIRS:
                                w_off, w_nb, w_sh = (
                                    mlay.tensor_offsets[w_idx],
                                    mlay.tensor_nbytes[w_idx],
                                    mlay.tensor_shapes[w_idx],
                                )
                                s_off, s_nb, s_sh = (
                                    mlay.tensor_offsets[s_idx],
                                    mlay.tensor_nbytes[s_idx],
                                    mlay.tensor_shapes[s_idx],
                                )
                                w_gpu = mxfp4_gpu_buf[w_off : w_off + w_nb].view(w_sh)
                                s_gpu = mxfp4_gpu_buf[s_off : s_off + s_nb].view(s_sh)
                                w_f32 = decode_mxfp4_tensor(
                                    w_gpu, s_gpu, out_dtype=torch.float32, lut_f32=fp4_lut_gpu
                                )
                                sal_d = (
                                    (layer_w13_d_gpu if proj_nm in ("w1", "w3") else layer_w2_d_gpu[eid])
                                    if (layer_w13_d_gpu is not None and layer_w2_d_gpu is not None)
                                    else None
                                )
                                blob, s_offs = pack_phase3_sub4_tensor(
                                    w_f32,
                                    slay.codec_expr,
                                    align_bytes=_ALIGN_BYTES,
                                    fwht64_mat=fwht_mat_gpu,
                                    copacked=slay.copacked,
                                    salience_d=sal_d,
                                    salience_power=salience_power,
                                    salience_clamp=salience_clamp,
                                )
                                del w_f32
                                exp_nb = slay.proj_nbytes[proj_nm]
                                if int(blob.numel()) != exp_nb or tuple(s_offs) != slay.proj_stream_offsets[proj_nm]:
                                    raise RuntimeError(
                                        f"Packed sub4 layout mismatch for (kind={kind}, layer={layer_id}, "
                                        f"expert={eid}, proj={proj_nm}): got nbytes={int(blob.numel())} "
                                        f"offsets={s_offs}, expected nbytes={exp_nb} "
                                        f"offsets={slay.proj_stream_offsets[proj_nm]}"
                                    )
                                poff = slay.proj_offsets[proj_nm]
                                sub4_gpu_buf[poff : poff + exp_nb].copy_(blob, non_blocking=True)
                                del blob
                            out_slice = out_flat[j * record_stride : j * record_stride + slot_bytes]
                            out_slice.copy_(sub4_gpu_buf, non_blocking=True)
                        pack_stream.synchronize()
                    gpu_s += time.perf_counter() - tg0

                    wr_futs[cur_slot] = wr_pool.submit(_write_records_sub4, fh, len(cur_eids), cur_slot)

                for wf in wr_futs:
                    if wf is not None:
                        write_s += wf.result()

                del mxfp4_gpu_buf, sub4_gpu_buf, fp4_lut_gpu, fwht_mat_gpu, layer_w13_d_gpu, layer_w2_d_gpu

            fh.flush()
            os.fsync(fh.fileno())

        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    finally:
        del in_bufs, out_bufs

    fsize = int(out_path.stat().st_size)
    expected_fsize = data_offset + n_exp * record_stride
    if fsize != expected_fsize:
        raise RuntimeError(
            f"Final flat AOT file size mismatch for {out_path}: got {fsize}, expected {expected_fsize}"
        )

    # Optional bit-exact verification against fresh live safetensors read + GPU pack.
    if verify_sample > 0:
        step = max(1, n_exp // min(n_exp, int(verify_sample)))
        sample_eids = list(range(0, n_exp, step))[: int(verify_sample)]
        _verify_packed_samples(
            device=device,
            index=index,
            io_backend=io_backend,
            kind=kind,
            layer_id=layer_id,
            out_path=out_path,
            weight_mode=weight_mode,
            sub4_layout=sub4_layout,
            slot_bytes=slot_bytes,
            record_stride=record_stride,
            data_offset=data_offset,
            sample_eids=sample_eids,
            salience_table=salience_table,
            salience_power=salience_power,
            salience_clamp=salience_clamp,
        )

    entry = _build_layer_manifest_entry(
        rel_file=out_path.name,
        weight_mode=weight_mode,
        layout=layer_layout,
        codec_name=codec_name,
        fwht64=uses_fwht64,
        sparse_k=eff_sparse_k,
        num_experts=n_exp,
        slot_bytes=slot_bytes,
        record_stride_bytes=record_stride,
        data_offset_bytes=data_offset,
        file_size_bytes=fsize,
        codec_digest_hex=codec_digest_hex,
        realized_bpe=realized_bpe,
    )
    elapsed_s = time.perf_counter() - t0
    metrics = {
        "elapsed_s": elapsed_s,
        "read_s": read_s,
        "gpu_s": gpu_s,
        "write_s": write_s,
        "input_bytes": float(input_bytes),
        "output_bytes": float(fsize),
    }
    return entry, metrics


def _verify_packed_samples(
    *,
    device: torch.device,
    index: _Safetensors1214ExpertIndex,
    io_backend: _MoEIoUringBackend | _MoEPreadBackend,
    kind: int,
    layer_id: int,
    out_path: Path,
    weight_mode: MoEWeightMode,
    sub4_layout: _Sub4SlotLayout | None,
    slot_bytes: int,
    record_stride: int,
    data_offset: int,
    sample_eids: Sequence[int],
    salience_table: MoESalienceTable | None = None,
    salience_power: float = DEFAULT_SALIENCE_POWER,
    salience_clamp: tuple[float, float] = DEFAULT_SALIENCE_CLAMP,
) -> None:
    mlay = index.mxfp4_layout
    host_in = _alloc_pinned_u8(mlay.slot_bytes)
    with torch.cuda.device(device), allow_compiler_frontend("deepseek_v41_pack_aot.verify"):
        fp4_lut = torch.tensor(_FP4_E2M1_LUT_VALS, dtype=torch.float32, device=device)
        fwht_mat = (
            _get_fwht64_matrix(device, extract_codec_fwht64_mask(sub4_layout.codec_expr), inverse=False)
            if (sub4_layout is not None and sub4_layout.uses_fwht64)
            else None
        )
        use_sal = salience_table is not None and kind == _AOT_FLAT_KIND_MAIN and weight_mode == "sm120_sub4"
        layer_w13_d = salience_table.get_layer_w13_d(layer_id, device) if use_sal else None
        layer_w2_d = salience_table.get_layer_w2_d(layer_id, device) if use_sal else None
        with out_path.open("rb") as fh:
            for eid in sample_eids:
                host_in.zero_()
                recs = index.entries[(layer_id, eid)]
                io_reqs = [
                    (recs[i][1], recs[i][2], recs[i][3], mlay.tensor_offsets[i]) for i in range(6)
                ]
                io_backend.read_batch(io_reqs, int(host_in.data_ptr()))
                if weight_mode == "mxfp4_native":
                    expected = bytes(host_in[:slot_bytes].numpy().tobytes())
                else:
                    assert sub4_layout is not None
                    gpu_in = host_in.to(device=device)
                    gpu_out = torch.zeros((slot_bytes,), dtype=torch.uint8, device=device)
                    for proj_nm, w_idx, s_idx in _PROJ_PAIRS:
                        w_gpu = gpu_in[
                            mlay.tensor_offsets[w_idx] : mlay.tensor_offsets[w_idx] + mlay.tensor_nbytes[w_idx]
                        ].view(mlay.tensor_shapes[w_idx])
                        s_gpu = gpu_in[
                            mlay.tensor_offsets[s_idx] : mlay.tensor_offsets[s_idx] + mlay.tensor_nbytes[s_idx]
                        ].view(mlay.tensor_shapes[s_idx])
                        w_f32 = decode_mxfp4_tensor(w_gpu, s_gpu, out_dtype=torch.float32, lut_f32=fp4_lut)
                        sal_d = (
                            (layer_w13_d if proj_nm in ("w1", "w3") else layer_w2_d[eid])
                            if (layer_w13_d is not None and layer_w2_d is not None)
                            else None
                        )
                        blob, _ = pack_phase3_sub4_tensor(
                            w_f32,
                            sub4_layout.codec_expr,
                            align_bytes=_ALIGN_BYTES,
                            fwht64_mat=fwht_mat,
                            copacked=sub4_layout.copacked,
                            salience_d=sal_d,
                            salience_power=salience_power,
                            salience_clamp=salience_clamp,
                        )
                        poff = sub4_layout.proj_offsets[proj_nm]
                        pnb = sub4_layout.proj_nbytes[proj_nm]
                        gpu_out[poff : poff + pnb].copy_(blob)
                    expected = bytes(gpu_out.cpu().numpy().tobytes())
                fh.seek(data_offset + eid * record_stride)
                actual = fh.read(slot_bytes)
                if actual != expected:
                    raise RuntimeError(
                        f"Bit-exact verification FAILED for {out_path} layer={layer_id} expert={eid}: "
                        f"actual {len(actual)}B != expected {len(expected)}B"
                    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pre-pack DeepSeek-V4.1-Flash-1214 routed MoE experts into page-aligned flat AOT binary files on SM 120."
    )
    p.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=DEFAULT_CHECKPOINT_DIR,
        help="Path to DeepSeek-V4.1-Flash-1214 safetensors checkpoint (default: /mnt/data/DeepSeek-V4.1-Flash-1214).",
    )
    p.add_argument(
        "--aot-cache-dir",
        type=Path,
        default=DEFAULT_AOT_CACHE_DIR,
        help="Output flat AOT cache directory (default: /mnt/data/deepseek_v41_aot_sub4; NEVER use / or /tmp for full 40L!).",
    )
    p.add_argument(
        "--codec",
        type=str,
        default="trit5_sparse_outlier",
        choices=list(_VALID_SUB4_CODECS),
        help=(
            "Phase-3 sub-4 codec for bulk layers "
            "(default: trit5_sparse_outlier; supports zero-LUT tq1_0_sparse_outlier, tq1_0, bitplane_ternary_sparse_outlier, and bitplane_ternary)."
        ),
    )
    p.add_argument(
        "--sub4-sparse-k",
        type=int,
        default=2,
        help="Sparse outlier count k per 64-weight block for *_sparse_outlier codecs (default: 2).",
    )
    p.add_argument(
        "--fwht64",
        dest="fwht64",
        action="store_true",
        default=True,
        help="Enable Rademacher FWHT64 orthogonal rotation before sub-4 packing (default: enabled).",
    )
    p.add_argument(
        "--no-fwht64",
        dest="fwht64",
        action="store_false",
        help="Disable FWHT64 orthogonal rotation.",
    )
    p.add_argument(
        "--fwht64-basis",
        type=str,
        choices=list(_VALID_FWHT64_BASES),
        default="rad",
        help="FWHT64 sign mask basis when --fwht64 is enabled: 'rad' (legacy) or 'bent' (flat Walsh spectrum) (default: rad).",
    )
    p.add_argument(
        "--salience-path",
        type=Path,
        default=None,
        help=(
            "Optional offline salience (imatrix) safetensors file produced by deepseek-v41-collect-salience.py; "
            "validates fwht64 & rad_mask metadata against packing flags and records salience_sha256 in manifest.json."
        ),
    )
    p.add_argument(
        "--salience-power",
        type=float,
        default=DEFAULT_SALIENCE_POWER,
        help=f"Damping exponent for salience weights v = d^(2*power) (default: {DEFAULT_SALIENCE_POWER:g}).",
    )
    p.add_argument(
        "--salience-clamp",
        type=str,
        default=f"{DEFAULT_SALIENCE_CLAMP[0]:g},{DEFAULT_SALIENCE_CLAMP[1]:g}",
        help=f"Per-64-block normalized salience weight clamp 'min,max' (default: {DEFAULT_SALIENCE_CLAMP[0]:g},{DEFAULT_SALIENCE_CLAMP[1]:g}).",
    )
    p.add_argument(
        "--salience-w2-mode",
        type=str,
        choices=list(_VALID_SALIENCE_W2_MODES),
        default=DEFAULT_SALIENCE_W2_MODE,
        help=f"w2 salience pooling mode: 'expert_shrunk' or 'layer_mean' (default: {DEFAULT_SALIENCE_W2_MODE}).",
    )
    p.add_argument(
        "--salience-w2-prior-tokens",
        type=float,
        default=DEFAULT_SALIENCE_W2_PRIOR_TOKENS,
        help=f"Load-time Bayesian shrinkage prior tokens for w2 in expert_shrunk mode (default: {DEFAULT_SALIENCE_W2_PRIOR_TOKENS:g}).",
    )
    p.add_argument(
        "--copacked",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            f"Store Sub-4 experts in K-tile-major {COPACKED_64X64_LAYOUT_ID} layout "
            "(default: enabled whenever N,K divisible by 64 and codec supports copacking; "
            "pass --no-copacked for legacy separate streams)."
        ),
    )
    p.add_argument(
        "--layer0-mode",
        type=str,
        default="mxfp4_native",
        choices=list(_VALID_LAYER0_MODES),
        help="Sensitivity-floor mode for protected layers (default: mxfp4_native).",
    )
    p.add_argument(
        "--protected-layers",
        type=str,
        default="0",
        help="Comma/range list of protected layers using --layer0-mode (default: '0'; pass '' for none).",
    )
    p.add_argument(
        "--layers",
        type=str,
        default="0-39",
        help="Layer range/list to pack, e.g. '0-39' or '0-1' (default: '0-39').",
    )
    p.add_argument(
        "--include-mtp",
        action="store_true",
        default=False,
        help="Also pre-pack DSpark MTP routed experts (mtp.0..2, 3x128 experts).",
    )
    p.add_argument(
        "--mtp-mode",
        type=str,
        default="sub4",
        choices=["sub4", "mxfp4_native"],
        help="Storage mode for --include-mtp stages (default: sub4).",
    )
    p.add_argument(
        "--devices",
        type=str,
        default="auto",
        help="Comma/range CUDA SM 120 device indices or 'auto' for all visible RTX 5090s (default: auto).",
    )
    p.add_argument(
        "--io-backend",
        type=str,
        default="io_uring",
        choices=["io_uring", "pread"],
        help="Safetensors SSD read backend (default: io_uring).",
    )
    p.add_argument(
        "--io-threads",
        type=int,
        default=4,
        help="Thread count when --io-backend pread (default: 4).",
    )
    p.add_argument(
        "--batch-experts",
        type=int,
        default=8,
        help="Experts per overlapped async read/pack/write batch per GPU (default: 8).",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Re-pack layers even if valid flat binary files already exist.",
    )
    p.add_argument(
        "--verify-sample",
        type=int,
        default=0,
        help="Optionally verify N sampled experts per packed layer bit-for-bit against live GPU pack.",
    )
    p.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit final summary as JSON on stdout.",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    devices = _resolve_sm120_devices(args.devices)
    codec_name: Sub4CodecKind = normalize_sub4_codec_name(args.codec)
    layer0_mode: Layer0ProtectMode = str(args.layer0_mode).strip().lower()  # type: ignore[assignment]
    if layer0_mode not in _VALID_LAYER0_MODES:
        raise ValueError(f"Unsupported --layer0-mode {layer0_mode!r}")
    sparse_k = int(args.sub4_sparse_k)
    use_fwht64 = bool(args.fwht64)
    fwht64_basis: Fwht64BasisKind = normalize_fwht64_basis(args.fwht64_basis)
    salience_power = float(args.salience_power)
    salience_clamp = parse_salience_clamp(args.salience_clamp)
    salience_w2_mode: SalienceW2ModeKind = normalize_salience_w2_mode(args.salience_w2_mode)
    salience_w2_prior_tokens = float(args.salience_w2_prior_tokens)
    target_layers = _parse_int_spec(args.layers)
    protected_layers = tuple(sorted(_parse_int_spec(args.protected_layers, allow_empty=True)))
    protected_set = frozenset(protected_layers) if layer0_mode != "same" else frozenset()

    ckpt_dir = Path(args.checkpoint_dir).expanduser().resolve()
    aot_dir = Path(args.aot_cache_dir).expanduser().resolve()
    try:
        aot_dir.mkdir(parents=True, exist_ok=True)
    except PermissionError as exc:
        raise PermissionError(
            f"Cannot create --aot-cache-dir {aot_dir}: {exc}. "
            f"Create and chown it first (e.g. `sudo mkdir -p {aot_dir} && sudo chown $USER:$USER {aot_dir}`). "
            "Refusing silent fallback to / or /tmp."
        ) from exc

    io_backend_kind: MoEIoBackendKind = args.io_backend

    main_index = _Safetensors1214ExpertIndex.open(ckpt_dir, layers=target_layers, key_prefix="layers")
    mtp_index: _Safetensors1214ExpertIndex | None = None
    if args.include_mtp:
        mtp_index = _Safetensors1214ExpertIndex.open(ckpt_dir, layers=None, key_prefix="mtp")

    try:
        mlay = main_index.mxfp4_layout
        mxfp4_dig, mxfp4_dig_hex = _mxfp4_layout_digest(mlay)

        exp_rad_mask = (int(resolve_fwht64_basis(fwht64_basis).rad_sign_mask) & _MASK64) if use_fwht64 else 0
        salience_table: MoESalienceTable | None = None
        if args.salience_path is not None:
            salience_table = load_moe_salience_table(
                args.salience_path,
                expected_fwht64=use_fwht64,
                expected_rad_mask=exp_rad_mask,
                expected_hidden_dim=mlay.w1_shape[1],
                expected_inter_dim=mlay.w2_shape[1],
                expected_num_experts=main_index.num_experts,
                expected_layers=target_layers,
                w2_mode=salience_w2_mode,
                w2_prior_tokens=salience_w2_prior_tokens,
            )
        cur_salience_sha256 = salience_table.sha256 if salience_table is not None else None

        req_copacked: bool | None = args.copacked
        sub4_expr = resolve_phase3_sub4_codec_expr(
            codec_name,
            use_fwht64=use_fwht64,
            fwht64_basis=fwht64_basis,
            sparse_k=sparse_k,
        )
        sub4_layout = _probe_sub4_slot_layout(
            mlay,
            sub4_expr,
            codec_name=codec_name,
            uses_fwht64=use_fwht64,
            device=devices[0],
            copacked=req_copacked,
        )

        prot_sub4_layout: _Sub4SlotLayout | None = None
        if layer0_mode == "lut3b":
            prot_expr = resolve_phase3_sub4_codec_expr(
                "lut3b",
                sub4_bits=3,
                use_fwht64=use_fwht64,
                fwht64_basis=fwht64_basis,
                sparse_k=sparse_k,
            )
            prot_sub4_layout = _probe_sub4_slot_layout(
                mlay,
                prot_expr,
                codec_name="lut3b",
                uses_fwht64=use_fwht64,
                device=devices[0],
                copacked=req_copacked,
            )

        manifest_path = aot_dir / "manifest.json"
        existing_layers: dict[str, Any] = {}
        existing_mtp: dict[str, Any] = {}
        if manifest_path.is_file() and not args.overwrite:
            old_m = load_aot_manifest(aot_dir)
            old_sub4 = old_m.get("sub4_layout") or {}
            old_dig = str(old_sub4.get("codec_digest_hex", ""))
            old_lay = str(old_m.get("layout") or old_sub4.get("layout") or SEPARATE_STREAMS_LAYOUT_ID)
            exp_tile_offsets = (
                {k: sp.to_manifest_dict() for k, sp in sub4_layout.proj_copack_specs.items()}
                if sub4_layout.proj_copack_specs is not None
                else None
            )
            old_tile_offsets = old_m.get("tile_offsets")
            tile_offsets_mismatch = (
                exp_tile_offsets is not None
                and old_tile_offsets is not None
                and old_tile_offsets != exp_tile_offsets
            )
            old_sal_sha = old_m.get("salience_sha256") or None
            if (
                old_lay != sub4_layout.layout_id
                or old_m.get("codec") != codec_name
                or int(old_m.get("sub4_sparse_k", -1)) != (sparse_k if "sparse" in codec_name else 0)
                or bool(old_m.get("fwht64")) != use_fwht64
                or str(old_m.get("layer0_mode")) != layer0_mode
                or (old_dig and old_dig != sub4_layout.codec_digest_hex)
                or tile_offsets_mismatch
                or old_sal_sha != cur_salience_sha256
            ):
                raise ValueError(
                    f"Existing manifest at {manifest_path} has incompatible config "
                    f"(layout={old_lay!r}, codec={old_m.get('codec')!r}, sparse_k={old_m.get('sub4_sparse_k')}, "
                    f"fwht64={old_m.get('fwht64')}, layer0_mode={old_m.get('layer0_mode')!r}, "
                    f"salience_sha256={old_sal_sha!r} vs requested {cur_salience_sha256!r}); "
                    "pass --overwrite or choose a fresh --aot-cache-dir."
                )
            if isinstance(old_m.get("layers"), dict):
                existing_layers = dict(old_m["layers"])
            if isinstance(old_m.get("mtp_layers"), dict):
                existing_mtp = dict(old_m["mtp_layers"])

        # Plan jobs: (kind, layer_id, index_obj, out_path, weight_mode, sub4_layout, sparse_k)
        JobSpec = tuple[int, int, _Safetensors1214ExpertIndex, Path, MoEWeightMode, _Sub4SlotLayout | None, int]
        jobs: list[JobSpec] = []
        skipped_layers: list[str] = []
        estimated_new_bytes = 0

        for lid in target_layers:
            if lid in protected_set and layer0_mode == "mxfp4_native":
                wm: MoEWeightMode = "mxfp4_native"
                slay_use: _Sub4SlotLayout | None = None
                slot_b = mlay.slot_bytes
                dig = mxfp4_dig
                dig_hex = mxfp4_dig_hex
                c_name = "mxfp4_native"
                c_lay = "mxfp4_native"
                c_fwht = False
                c_spk = 0
                c_bpe = _mxfp4_realized_bpe(mlay)
            elif lid in protected_set and layer0_mode == "lut3b":
                assert prot_sub4_layout is not None
                wm = "sm120_sub4"
                slay_use = prot_sub4_layout
                slot_b = prot_sub4_layout.slot_bytes
                dig = prot_sub4_layout.codec_digest
                dig_hex = prot_sub4_layout.codec_digest_hex
                c_name = "lut3b"
                c_lay = prot_sub4_layout.layout_id
                c_fwht = use_fwht64
                c_spk = 0
                c_bpe = prot_sub4_layout.realized_bpe
            else:
                wm = "sm120_sub4"
                slay_use = sub4_layout
                slot_b = sub4_layout.slot_bytes
                dig = sub4_layout.codec_digest
                dig_hex = sub4_layout.codec_digest_hex
                c_name = codec_name
                c_lay = sub4_layout.layout_id
                c_fwht = use_fwht64
                c_spk = sparse_k if "sparse" in codec_name else 0
                c_bpe = sub4_layout.realized_bpe

            out_path = aot_dir / f"layer_{lid:02d}.bin"
            rstride = _align_up(slot_b, _AOT_PAGE_ALIGN)
            valid_sz = (
                None
                if args.overwrite
                else _check_existing_layer_valid(
                    out_path,
                    kind=_AOT_FLAT_KIND_MAIN,
                    layer_id=lid,
                    num_experts=main_index.num_experts,
                    weight_mode=wm,
                    slot_bytes=slot_b,
                    record_stride=rstride,
                    data_offset=_AOT_PAGE_ALIGN,
                    codec_digest=dig,
                )
            )
            if valid_sz is not None:
                skipped_layers.append(f"layer_{lid:02d}")
                existing_layers[str(lid)] = _build_layer_manifest_entry(
                    rel_file=out_path.name,
                    weight_mode=wm,
                    layout=c_lay,
                    codec_name=c_name,
                    fwht64=c_fwht,
                    sparse_k=c_spk,
                    num_experts=main_index.num_experts,
                    slot_bytes=slot_b,
                    record_stride_bytes=rstride,
                    data_offset_bytes=_AOT_PAGE_ALIGN,
                    file_size_bytes=valid_sz,
                    codec_digest_hex=dig_hex,
                    realized_bpe=c_bpe,
                )
            else:
                jobs.append((_AOT_FLAT_KIND_MAIN, lid, main_index, out_path, wm, slay_use, c_spk))
                estimated_new_bytes += _AOT_PAGE_ALIGN + main_index.num_experts * rstride

        if mtp_index is not None:
            for sid in mtp_index.layers:
                if args.mtp_mode == "mxfp4_native":
                    wm_m: MoEWeightMode = "mxfp4_native"
                    slay_m: _Sub4SlotLayout | None = None
                    slot_b_m = mtp_index.mxfp4_layout.slot_bytes
                    dig_m, dig_hex_m = _mxfp4_layout_digest(mtp_index.mxfp4_layout)
                    c_name_m = "mxfp4_native"
                    c_lay_m = "mxfp4_native"
                    c_fwht_m = False
                    c_spk_m = 0
                    c_bpe_m = _mxfp4_realized_bpe(mtp_index.mxfp4_layout)
                else:
                    if mtp_index.mxfp4_layout.w1_shape != mlay.w1_shape or mtp_index.mxfp4_layout.w2_shape != mlay.w2_shape:
                        slay_m = _probe_sub4_slot_layout(
                            mtp_index.mxfp4_layout,
                            sub4_expr,
                            codec_name=codec_name,
                            uses_fwht64=use_fwht64,
                            device=devices[0],
                            copacked=req_copacked,
                        )
                    else:
                        slay_m = sub4_layout
                    wm_m = "sm120_sub4"
                    slot_b_m = slay_m.slot_bytes
                    dig_m = slay_m.codec_digest
                    dig_hex_m = slay_m.codec_digest_hex
                    c_name_m = codec_name
                    c_lay_m = slay_m.layout_id
                    c_fwht_m = use_fwht64
                    c_spk_m = sparse_k if "sparse" in codec_name else 0
                    c_bpe_m = slay_m.realized_bpe

                out_path_m = aot_dir / f"mtp_{sid:02d}.bin"
                rstride_m = _align_up(slot_b_m, _AOT_PAGE_ALIGN)
                valid_sz_m = (
                    None
                    if args.overwrite
                    else _check_existing_layer_valid(
                        out_path_m,
                        kind=_AOT_FLAT_KIND_MTP,
                        layer_id=sid,
                        num_experts=mtp_index.num_experts,
                        weight_mode=wm_m,
                        slot_bytes=slot_b_m,
                        record_stride=rstride_m,
                        data_offset=_AOT_PAGE_ALIGN,
                        codec_digest=dig_m,
                    )
                )
                if valid_sz_m is not None:
                    skipped_layers.append(f"mtp_{sid:02d}")
                    existing_mtp[str(sid)] = _build_layer_manifest_entry(
                        rel_file=out_path_m.name,
                        weight_mode=wm_m,
                        layout=c_lay_m,
                        codec_name=c_name_m,
                        fwht64=c_fwht_m,
                        sparse_k=c_spk_m,
                        num_experts=mtp_index.num_experts,
                        slot_bytes=slot_b_m,
                        record_stride_bytes=rstride_m,
                        data_offset_bytes=_AOT_PAGE_ALIGN,
                        file_size_bytes=valid_sz_m,
                        codec_digest_hex=dig_hex_m,
                        realized_bpe=c_bpe_m,
                    )
                else:
                    jobs.append((_AOT_FLAT_KIND_MTP, sid, mtp_index, out_path_m, wm_m, slay_m, c_spk_m))
                    estimated_new_bytes += _AOT_PAGE_ALIGN + mtp_index.num_experts * rstride_m

        free_bytes = int(shutil.disk_usage(aot_dir).free)
        if estimated_new_bytes > 0 and free_bytes < estimated_new_bytes + (256 * 1024 * 1024):
            raise OSError(
                f"Insufficient free disk space in {aot_dir}: need ~{estimated_new_bytes / (1024**3):.2f} GiB, "
                f"only {free_bytes / (1024**3):.2f} GiB free. Use /mnt/data (3.0 TB free)!"
            )

        manifest_obj: dict[str, Any] = {
            "format": _AOT_FLAT_FORMAT,
            "version": _AOT_FLAT_VERSION,
            "layout": sub4_layout.layout_id,
            "copacked": bool(sub4_layout.copacked),
            "page_align_bytes": _AOT_PAGE_ALIGN,
            "slot_align_bytes": _ALIGN_BYTES,
            "checkpoint_dir": str(ckpt_dir),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "codec": codec_name,
            "sub4_codec": codec_name,
            "sub4_sparse_k": sparse_k if "sparse" in codec_name else 0,
            "fwht64": use_fwht64,
            "fwht64_basis": fwht64_basis if use_fwht64 else "none",
            "fwht64_rad_mask": f"0x{exp_rad_mask:016x}",
            "salience_path": (str(salience_table.path) if salience_table is not None else None),
            "salience_sha256": cur_salience_sha256,
            "salience_power": (salience_power if salience_table is not None else None),
            "salience_clamp": (list(salience_clamp) if salience_table is not None else None),
            "salience_w2_mode": (salience_w2_mode if salience_table is not None else None),
            "salience_w2_prior_tokens": (salience_w2_prior_tokens if salience_table is not None else None),
            "layer0_mode": layer0_mode,
            "protected_layers": list(protected_layers),
            "num_layers_total": 40,
            "num_routed_experts": int(main_index.num_experts),
            "include_mtp": bool(args.include_mtp or existing_mtp),
            "mtp_mode": str(args.mtp_mode),
            "mtp_num_layers": int(len(mtp_index.layers)) if mtp_index is not None else len(existing_mtp),
            "mtp_num_experts": int(mtp_index.num_experts) if mtp_index is not None else 128,
            "tile_offsets": (
                {k: sp.to_manifest_dict() for k, sp in sub4_layout.proj_copack_specs.items()}
                if sub4_layout.proj_copack_specs is not None
                else None
            ),
            "mxfp4_layout": _mxfp4_layout_to_dict(mlay, mxfp4_dig_hex),
            "sub4_layout": _sub4_layout_to_dict(sub4_layout, sparse_k),
            "protected_sub4_layout": (
                _sub4_layout_to_dict(prot_sub4_layout, 0) if prot_sub4_layout is not None else None
            ),
            "layers": existing_layers,
            "mtp_layers": existing_mtp,
        }
        manifest_lock = threading.Lock()
        _atomic_write_json(manifest_path, manifest_obj)

        t_all0 = time.perf_counter()
        job_q: queue.Queue[JobSpec | None] = queue.Queue()
        for j in jobs:
            job_q.put(j)
        active_devs = devices[: max(1, min(len(devices), len(jobs)))] if jobs else devices[:1]
        for _ in active_devs:
            job_q.put(None)

        packed_results: list[dict[str, Any]] = []
        errors: list[BaseException] = []
        print_lock = threading.Lock()

        def _worker(dev: torch.device) -> None:
            io_be: _MoEIoUringBackend | _MoEPreadBackend = (
                _MoEIoUringBackend(queue_depth=256)
                if io_backend_kind == "io_uring"
                else _MoEPreadBackend(num_threads=int(args.io_threads))
            )
            try:
                while True:
                    item = job_q.get()
                    if item is None:
                        return
                    kind, lid, idx_obj, out_p, wm_j, slay_j, spk_j = item
                    m_dig, m_dig_hex = _mxfp4_layout_digest(idx_obj.mxfp4_layout)
                    entry, metrics = _pack_single_layer_on_device(
                        device=dev,
                        index=idx_obj,
                        io_backend=io_be,
                        kind=kind,
                        layer_id=lid,
                        out_path=out_p,
                        weight_mode=wm_j,
                        sub4_layout=slay_j,
                        mxfp4_digest=m_dig,
                        mxfp4_digest_hex=m_dig_hex,
                        sparse_k=spk_j,
                        batch_experts=int(args.batch_experts),
                        verify_sample=int(args.verify_sample),
                        salience_table=salience_table,
                        salience_power=salience_power,
                        salience_clamp=salience_clamp,
                    )
                    tag = f"layer_{lid:02d}" if kind == _AOT_FLAT_KIND_MAIN else f"mtp_{lid:02d}"
                    with manifest_lock:
                        if kind == _AOT_FLAT_KIND_MAIN:
                            manifest_obj["layers"][str(lid)] = entry
                        else:
                            manifest_obj["mtp_layers"][str(lid)] = entry
                        manifest_obj["created_at_utc"] = datetime.now(timezone.utc).isoformat()
                        _atomic_write_json(manifest_path, manifest_obj)
                        packed_results.append({"tag": tag, "device": str(dev), **metrics})
                    if not args.json:
                        with print_lock:
                            gb_in = metrics["input_bytes"] / (1024**3)
                            gb_out = metrics["output_bytes"] / (1024**3)
                            print(
                                f"[{dev}] packed {tag} ({entry['codec']}, {entry['num_experts']} experts, "
                                f"{entry['realized_bpe']:.3f} bpw): "
                                f"{gb_in:.2f} GiB -> {gb_out:.2f} GiB in {metrics['elapsed_s']:.2f}s "
                                f"(rd={metrics['read_s']:.2f}s gpu={metrics['gpu_s']:.2f}s wr={metrics['write_s']:.2f}s)",
                                flush=True,
                            )
            except BaseException as exc:
                errors.append(exc)
            finally:
                io_be.close()

        if jobs:
            threads = [
                threading.Thread(target=_worker, args=(d,), name=f"aot-pack-{d.index}", daemon=False)
                for d in active_devs
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            if errors:
                raise errors[0]

        total_elapsed_s = time.perf_counter() - t_all0
        total_out_bytes = sum(int(e["file_size_bytes"]) for e in manifest_obj["layers"].values()) + sum(
            int(e["file_size_bytes"]) for e in manifest_obj["mtp_layers"].values()
        )
        summary = {
            "aot_cache_dir": str(aot_dir),
            "manifest_path": str(manifest_path),
            "layout": sub4_layout.layout_id,
            "copacked": bool(sub4_layout.copacked),
            "codec": codec_name,
            "sub4_sparse_k": manifest_obj["sub4_sparse_k"],
            "fwht64": use_fwht64,
            "salience_path": manifest_obj["salience_path"],
            "salience_sha256": manifest_obj["salience_sha256"],
            "layer0_mode": layer0_mode,
            "devices": [str(d) for d in active_devs],
            "packed_count": len(packed_results),
            "skipped_count": len(skipped_layers),
            "skipped": skipped_layers,
            "total_layers_in_manifest": len(manifest_obj["layers"]),
            "total_mtp_in_manifest": len(manifest_obj["mtp_layers"]),
            "total_output_gib": round(total_out_bytes / (1024**3), 3),
            "elapsed_s": round(total_elapsed_s, 3),
            "sub4_realized_bpe": round(sub4_layout.realized_bpe, 4),
            "sub4_slot_bytes": int(sub4_layout.slot_bytes),
            "mxfp4_slot_bytes": int(mlay.slot_bytes),
        }
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(
                f"AOT pack complete: {summary['packed_count']} packed, {summary['skipped_count']} skipped "
                f"({summary['total_layers_in_manifest']} layers, {summary['total_mtp_in_manifest']} mtp, "
                f"{summary['total_output_gib']:.2f} GiB total, {summary['elapsed_s']:.2f}s) -> {manifest_path}",
                flush=True,
            )
        return 0
    finally:
        if mtp_index is not None:
            mtp_index.close()
        main_index.close()


if __name__ == "__main__":
    raise SystemExit(main())
