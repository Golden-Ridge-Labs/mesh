#!/usr/bin/env python3
"""Live multi-node RDMA (/mesh0) and multi-GPU CUDA P2P IPC distributed collective anchors for Pareto certification.

Enforces Point 3 permanently inside the ridgeline suite:
  1. Multi-stage packed_tree_allreduce with an active s_r = 0 streaming-reduction switch relay
     (poison-pill verified: the switch rank fills its own LOCAL_IN with +9999.0 so any non-RX-only
     add immediately collapses SNR on all computing ranks and fails the gate loudly).
  2. Irregular ragged v-collectives (AllGatherV & ReduceScatterV) with strictly non-uniform,
     non-divisible rank_shard_rows (e.g. (59,59,59,59,20) on 5-node TB5; (47,81) on 2-rank M6/SM120),
     verified against exact integer wire algebra on every rank over real hardware transport.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes
from dataclasses import asdict, dataclass
from enum import StrEnum
from hashlib import sha256
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shlex
import socket
import struct
import subprocess
import sys
import time
from uuid import uuid4
from typing import Any, Callable, Mapping, Sequence

_BIN_DIR = Path(__file__).resolve().parent
if str(_BIN_DIR) not in sys.path:
    sys.path.insert(0, str(_BIN_DIR))

from mesh_pareto_stats import DEFAULT_AXES, KVectorMoments, ProgramCertEntry, scheduled_work  # noqa: E402



class DistMode(StrEnum):
    PACKED_TREE_RELAY = "packed_tree_relay"
    VCOLL_ALLGATHERV = "vcoll_allgatherv"
    VCOLL_REDUCESCATTERV = "vcoll_reducescatterv"
    TP_LINEAR = "tp_linear"


class PoolKind(StrEnum):
    CTRL = "ctrl"
    TB5 = "tb5"
    M6 = "m6"
    SM120 = "sm120"


class TopologyKind(StrEnum):
    LINEAR = "linear"
    CHAIN = "chain"
    RMS_LINEAR = "rms_linear"
    SWIGLU_MLP = "swiglu_mlp"
    RES_DIAMOND = "res_diamond"
    GATED_BRANCH = "gated_branch"
    NORM_LIN_CHAIN = "norm_lin_chain"
    TP_LINEAR = "tp_linear"
    SLICE_LINEAR = "slice_linear"
    TRANSPOSE_LINEAR = "transpose_linear"
    SHARED_W_DUAL = "shared_w_dual"
    EGRAPH_ORTHO_BYPASS = "egraph_ortho_bypass"
    AD_LINEAR_BWD = "ad_linear_bwd"
    AD_GATE_UP_BWD = "ad_gate_up_bwd"


@dataclass(frozen=True, slots=True)
class ProgramPorts:
    input_ports: tuple[str, ...]
    weight_ports: tuple[str, ...]
    output_ports: tuple[str, ...]


_POISON_VAL = 9999.0
# Metal owners close in __del__; keep them alive when a worker returns with GPU work outstanding.
_undrained_metal_resources: list[tuple[Any, ...]] = []


def _collective_score(out, mode, rank, shards, relays, rows, cols, relay_seed):
    import torch
    from mesh_compiler.dyadic_refinement import digits, measure

    if mode == DistMode.VCOLL_ALLGATHERV:
        offset = 0
        for r, size in enumerate(shards):
            part = _det_bf16(2000 + r, size, cols)
            if not torch.equal(out[offset:offset+size].view(torch.int16), part.view(torch.int16)):
                raise ArithmeticError(f"gather bit mismatch in rank {r}")
            offset += size
        if offset != out.shape[0]:
            raise ValueError("gather length mismatch")
        return dict(snr_db=None, distortion_mse=0.0, certified_rel_rmse_bound=0.0,
                    coordinates=out.numel(), exact_gather=True)

    relay = mode == DistMode.PACKED_TREE_RELAY
    start = 0 if relay else sum(shards[:rank])
    count = rows if relay else shards[rank]
    expected = torch.zeros((count, cols), dtype=torch.int64)
    magnitude = torch.zeros_like(expected)
    contributors = 0
    for r in range(len(shards)):
        if relay and r in relays:
            continue
        src = _det_bf16((relay_seed if relay else 3000) + r, rows, cols)
        q = digits(src[start:start+count], 42)
        if int(q.abs().max()) >= (1 << 62) // len(shards):
            raise OverflowError("reduction lattice")
        expected += q
        magnitude += q.abs()
        contributors += 1
    actual = digits(out, 42)
    score = measure(actual, expected)
    # |fl(sum x) - sum x| <= d*u/(1-d*u) * sum |x|, d <= p-1.
    depth = contributors - 1
    denominator = int(2 / torch.finfo(out.dtype).eps) - depth
    if denominator <= 0 or int(magnitude.max()) * depth >= 1 << 63:
        raise ArithmeticError("invalid reduction envelope")
    limit = torch.div(magnitude * depth, denominator, rounding_mode="floor")
    valid = bool(torch.all((actual - expected).abs() <= limit))
    return dict(score, reduction_verified=valid, poison_pill_clean=valid if relay else None)


def _rank_accounting(ranks, budget=None):
    measured = [r for r in ranks if r.get("distortion_mse") is not None]
    worst = max(measured, key=lambda r: r["distortion_mse"], default={})
    bound = max((r["certified_rel_rmse_bound"] for r in measured), default=None)
    return dict(snr_db=worst.get("snr_db"), distortion_mse=worst.get("distortion_mse"),
                certified_rel_rmse_bound=bound, requested_max_rel_rmse=budget,
                budget_satisfied=None if budget is None else bound is not None and bound <= budget,
                cold_synthesis_ms=max((r["compile_ms"] for r in ranks if "compile_ms" in r), default=None),
                calibration_ms=0.0, warm_compile_ms=None)


def _det_bf16(seed: int, rows: int, cols: int) -> Any:
    import torch

    g = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.empty((int(rows), int(cols)), dtype=torch.bfloat16).uniform_(-0.5, 0.5, generator=g)


def _parse_int_csv(spec: str) -> tuple[int, ...]:
    return tuple(int(x.strip()) for x in str(spec or "").split(",") if x.strip())


def _compile_metal_tp_shard(dev: Any, node: Any, gen_slots: int, shard: tuple[Any, ...]) -> tuple[Any, list[Any], Any, Any]:
    from mesh_compiler.metal_direct_ring import MetalCollectiveStage
    from mesh_compiler.metal_solved_exec import CompiledMetalSolvedGraph

    class MetalShardBindings(CompiledMetalSolvedGraph):
        def _compile_native_graph(self) -> None:
            # Its dispatches become the prefix of the collective's native graph.
            pass

    solved, params, x, operands, ports = shard
    bindings = MetalShardBindings(solved, node_arch=node, param_tensors=params, device=dev, gen_slots=gen_slots)
    try:
        input_binding = bindings._edge_bindings[ports.input_ports[0]]
        input_binding.buf.copy_from_tensor(x, input_binding.offset)
        output = bindings._output_specs[0].binding
        stages = []
        for dispatch in bindings._dispatches:
            if dispatch.pipeline is None or dispatch.indirect_buffer is not None or dispatch.const_bindings:
                raise RuntimeError(f"TP shard dispatch {dispatch.op_id} requires bindings outside MetalCollectiveStage")
            stages.append(MetalCollectiveStage(
                dispatch.pipeline, dispatch.grid, dispatch.threadgroup,
                (dispatch.buffer_bindings,) * gen_slots, dispatch.needs_barrier_before,
            ))
        return bindings, stages, output, (solved, ports, *operands)
    except BaseException:
        bindings.close()
        raise


def run_metal_tp_worker(
    *, rank: int, comm_id: str, rows: int, cols: int, candidate: Any, requested_world_size: int,
    candidates: Sequence[Any] = (),
    build_shard: Callable[[Any, int, int], tuple[Any, ...]], trials: int = 8, timeout_ms: int = 30000,
) -> dict[str, Any]:
    """Replay one rank of an already solved heterogeneous TP assignment."""
    return run_metal_dist_worker(
        mode=DistMode.TP_LINEAR, rank=rank, world_size=len(candidate.participants), comm_id=comm_id,
        rows=rows, cols=cols, shard_rows=(),
        relay_ranks=tuple(candidate.participants.index(nid) for nid in candidate.relay_ranks),
        trials=trials, timeout_ms=timeout_ms, tp=(candidate, requested_world_size, candidates, build_shard),
    )


def run_metal_dist_worker(
    *,
    mode: DistMode,
    rank: int,
    world_size: int,
    comm_id: str,
    rows: int,
    cols: int,
    shard_rows: Sequence[int],
    relay_ranks: Sequence[int],
    wire_codec: str = "bf16",
    trials: int = 8,
    timeout_ms: int = 30000,
    tp: tuple[Any, int, Sequence[Any], Callable[[Any, int, int], tuple[Any, ...]]] | None = None,
) -> dict[str, Any]:
    from mesh_compiler.operation_types import AwaitMode, CollectiveAlgebra, MonoidKind, StageRole, TransportKind
    """Execute one real `/mesh0` AOT RDMA rank for packed_tree_relay / vcoll_allgatherv / vcoll_reducescatterv."""
    import torch
    from mesh_compiler.eager_guard import allow_compiler_frontend
    from mesh_compiler.fabric_flow_ir import Placement, solve_collective_execution_plan
    from mesh_compiler.hardware_model import air_capability_for_node, resolve_node_arch_from_model
    from mesh_compiler.metal_direct_ring import (
        Mesh0AotSession,
        MetalCollectiveStage,
        NativeMetalCollectiveExecutor,
        build_transfer_bindings,
        compile_mesh0_aot_collective_metallib,
    )
    from mesh_compiler.metal_solved_exec import MetalDevice
    from mesh_compiler.codec_algebra import parse_codec_expr
    from mesh_compiler.abi_schema import is_compressed_wire_codec
    wire_expr = parse_codec_expr(wire_codec)

    ws, my_r = int(world_size), int(rank)
    relays = tuple(sorted({int(r) for r in relay_ranks if 0 <= int(r) < ws}))
    is_relay = my_r in relays
    sh_rows = tuple(int(x) for x in shard_rows) if shard_rows else ()
    if mode in (DistMode.PACKED_TREE_RELAY, DistMode.TP_LINEAR):
        ck = CollectiveAlgebra.ALLREDUCE
        eff_rows = int(rows)
        plan_sh_rows = None
    elif mode == DistMode.VCOLL_ALLGATHERV:
        ck = CollectiveAlgebra.ALLGATHER
        if len(sh_rows) != ws or sum(sh_rows) <= 0:
            raise ValueError(f"vcoll_allgatherv requires len(shard_rows)=={ws}, got {sh_rows}")
        eff_rows = sum(sh_rows)
        plan_sh_rows = sh_rows
    elif mode == DistMode.VCOLL_REDUCESCATTERV:
        ck = CollectiveAlgebra.REDUCESCATTER
        if len(sh_rows) != ws or sum(sh_rows) <= 0:
            raise ValueError(f"vcoll_reducescatterv requires len(shard_rows)=={ws}, got {sh_rows}")
        eff_rows = sum(sh_rows)
        plan_sh_rows = sh_rows
    else:
        raise ValueError(f"Unknown dist-worker mode={mode!r}")

    dev = MetalDevice()
    session: Mesh0AotSession | None = None
    executor: NativeMetalCollectiveExecutor | None = None
    in_buf = None
    out_buf = None
    gemm = None
    result = {"ok": False, "mode": mode, "rank": my_r, "world_size": ws, "is_relay": is_relay}
    try:
        hw_model = subprocess.run(["sysctl", "-n", "hw.model"], capture_output=True, text=True, check=False).stdout.strip()
        node = resolve_node_arch_from_model(hw_model)
        cap = air_capability_for_node(node)
        session = Mesh0AotSession(
            dev,
            rank=my_r,
            world_size=ws,
            comm_id=comm_id,
            gpu_cores=int(node.total_cus),
            gen_slots=4,
            total_crossings=2 * (ws - 1) if tp else 8,
            timeout_ms=timeout_ms,
        )
        fab, live_caps, rank_nodes = session.build_live_fabric(node)
        t_compile = time.perf_counter()
        parts = tuple(Placement(int(nid), 0) for nid in rank_nodes)
        elem_b = 2
        row_b = int(cols) * elem_b
        if mode == DistMode.VCOLL_ALLGATHERV:
            in_b_n = max(16, sh_rows[my_r] * row_b)
            out_b_n = max(16, eff_rows * row_b)
        elif mode == DistMode.VCOLL_REDUCESCATTERV:
            in_b_n = max(16, eff_rows * row_b)
            out_b_n = max(16, sh_rows[my_r] * row_b)
        else:
            in_b_n = max(16, eff_rows * row_b)
            out_b_n = max(16, eff_rows * row_b)

        stage_exec_ops: list[MetalCollectiveStage] = []
        in_off = 0
        out_buf = dev.alloc_buffer(out_b_n)
        if tp:
            from mesh_compiler.graph_lowering_dp import lower_full_tensor_tp_collective

            candidate, requested_width, candidates, build_shard = tp
            if tuple(rank_nodes) != candidate.participants or not session.caps.is_direct_nhi:
                raise RuntimeError(f"Expected direct-NHI rank order {candidate.participants}, got {tuple(rank_nodes)}")
            cexec = lower_full_tensor_tp_collective(
                rows=rows, cols=cols, fabric=fab, candidate=candidate, rank=my_r,
                requested_world_size=requested_width, candidates=candidates,
            )
            schedule = tuple(st.flow_slices for st in cexec.stages)
            digest = struct.unpack("<8I", sha256(repr(schedule).encode()).digest())
            if any(tuple(peer_digest) != digest for peer_digest in session._allgather_u32(digest)):
                raise RuntimeError("TP ranks solved different live crossing schedules")
            k_r = cexec.rank_shard_counts[my_r]
            if is_relay:
                in_buf = dev.alloc_buffer(in_b_n)
                with allow_compiler_frontend():
                    in_buf.copy_from_tensor(torch.full((rows, cols), _POISON_VAL, dtype=torch.bfloat16))
            else:
                gemm, stage_exec_ops, output, global_operands = _compile_metal_tp_shard(
                    dev, node, session.gen_slots, build_shard(node, sum(cexec.rank_shard_counts[:my_r]), k_r),
                )
                in_buf, in_off = output.buf, output.offset
        else:
            cexec = solve_collective_execution_plan(
                rows=eff_rows,
                cols=int(cols),
                elem_bytes=elem_b,
                wire_ratio=float(elem_b),
                is_packed_wire=False,
                grid_row=max(1, eff_rows // 16),
                producer_compute_us=0.0,
                fabric=fab,
                participants=parts,
                rank=my_r,
                dma_caps=live_caps,
                collective_kind=ck,
                in_bytes=in_b_n,
                out_bytes=out_b_n,
                wire_codec=wire_expr,
                rank_shard_rows=plan_sh_rows,
                relay_ranks=relays,
            )
            in_buf = dev.alloc_buffer(in_b_n)

            with allow_compiler_frontend():
                if mode == DistMode.PACKED_TREE_RELAY:
                    if is_relay:
                        x_local = torch.full((eff_rows, int(cols)), _POISON_VAL, dtype=torch.bfloat16).contiguous()
                    else:
                        x_local = _det_bf16(1000 + my_r, eff_rows, int(cols))
                elif mode == DistMode.VCOLL_ALLGATHERV:
                    x_local = _det_bf16(2000 + my_r, sh_rows[my_r], int(cols)) if sh_rows[my_r] > 0 else torch.zeros((1, int(cols)), dtype=torch.bfloat16)
                else:
                    x_local = _det_bf16(3000 + my_r, eff_rows, int(cols))
            in_buf.copy_from_tensor(x_local)
        out_buf.copy_from_bytes(bytes(out_b_n))

        n_st = len(cexec.stages)
        crossings: list[Any] = []
        chain_next = {i: int(st.chain_to_stage) for i, st in enumerate(cexec.stages) if 0 <= int(getattr(st, "chain_to_stage", -1)) < n_st}
        chained_from = set(chain_next.values())
        for st_i, st in enumerate(cexec.stages):
            st_elems = max(1, int(st.shard_bytes) // elem_b)
            cr = session.register_crossing(
                owner_op_id=str(mode),
                op_id=f"{mode}__s{st_i}_{st.role}",
                stage_plan=st,
                fused_producer_op_id=None,
                total_elems=st_elems,
                dtype_str="bf16",
                monoid_kind=MonoidKind.SUM,
                grid_x=max(1, int(st.shard_pages)),
                grid_y=1,
                in_bytes=in_b_n if st_i == 0 else int(st.shard_bytes),
                out_bytes=out_b_n if st_i == n_st - 1 else int(st.shard_bytes),
                participants=cexec.participants,
            )
            crossings.append(cr)

        for st_i, st in enumerate(cexec.stages):
            cr = crossings[st_i]
            if cr.await_mode == AwaitMode.NOOP and not cr.has_tx:
                continue
            is_ag_stage = st.role in (StageRole.ALL_GATHER, StageRole.PACKED_TREE_BCAST) or int(st.skip_own_add) == 2
            tx_b = out_buf if (is_ag_stage or int(st.src_stage_idx) >= 0) else in_buf
            loc_b = out_buf if (is_ag_stage or int(st.own_stage_idx) >= 0) else in_buf
            do_chain = st_i in chain_next
            emit_kick = bool(cr.has_tx and (st_i not in chained_from))
            emit_await = cr.await_mode != AwaitMode.NOOP
            if tp and is_relay and (
                (emit_kick and tx_b is in_buf) or (cr.await_mode in (AwaitMode.REDUCE, AwaitMode.COPY_LOCAL) and loc_b is in_buf)
            ):
                raise RuntimeError("Relay schedule reads the poisoned local contribution")
            loc_cached = (st_i not in chained_from) and (ck not in (CollectiveAlgebra.REDUCESCATTER, CollectiveAlgebra.ALL_TO_ALL) or ((int(cr.rank_byte_offsets[my_r]) if my_r < len(cr.rank_byte_offsets) else 0) % 8) == 0)
            mtlib, (k_name, f_name) = compile_mesh0_aot_collective_metallib(
                cap,
                dtype="bf16",
                monoid_kind=MonoidKind.SUM,
                await_mode=cr.await_mode if emit_await else AwaitMode.COPY_LOCAL,
                n_peers=max(1, cr.n_peers),
                local_cached=loc_cached,
                sharded_tx=bool(cr.sharded_tx),
                chain_pub=do_chain,
                wire_codec=st.wire_codec or wire_expr,
                sync_contract=cr.sync_contract,
            )
            psos = dev.compile_metallib_pipelines(mtlib, (k_name, f_name))
            k_gen, f_gen = build_transfer_bindings(
                session,
                cr,
                in_buf=tx_b,
                in_off=in_off if tx_b is in_buf else 0,
                out_buf=out_buf,
                out_off=0,
                local_cached=loc_cached,
                chain_pub=do_chain,
                local_in_buf=loc_b,
                local_in_off=(in_off if loc_b is in_buf else 0) + (int(cr.rank_byte_offsets[my_r]) if (ck in (CollectiveAlgebra.REDUCESCATTER, CollectiveAlgebra.ALL_TO_ALL) and my_r < len(cr.rank_byte_offsets)) else 0),
            )
            if do_chain:
                nxt_cr = crossings[chain_next[st_i]]
                patched = []
                for g in range(session.gen_slots):
                    nb = [(i, b, o) for i, b, o in f_gen[g] if i not in (2, 6, 7, 8)]
                    nb.extend(((2, nxt_cr.tx_bufs[g], 0), (6, session.gpu_ring_buf, session.gpu_ring_bias), (7, nxt_cr.pub_done_bufs[g], 0), (8, nxt_cr.pub_cfg_bufs[g], 0)))
                    nb.sort(key=lambda t: t[0])
                    patched.append(tuple(nb))
                f_gen = tuple(patched)
            aw_gx = cr.total_gather_pages if (cr.await_mode == AwaitMode.GATHER and cr.total_gather_pages > 0) else cr.pages_per_frame
            tg = (256 if is_compressed_wire_codec(cr.wire_codec) else 32, 1, 1)
            if emit_kick:
                stage_exec_ops.append(MetalCollectiveStage(
                    psos[k_name], (max(1, cr.tx_pages), 1, 1), tg, k_gen,
                    barrier_before=bool(stage_exec_ops),
                ))
            if emit_await:
                stage_exec_ops.append(MetalCollectiveStage(
                    psos[f_name], (max(1, aw_gx), 1, 1), tg, f_gen,
                    barrier_before=bool(stage_exec_ops),
                ))

        session.finalize()
        executor = NativeMetalCollectiveExecutor(dev, session, tuple(stage_exec_ops), requested_transport="persistent_icb")
        compile_ms = (time.perf_counter() - t_compile) * 1e3
        if executor.active_transport != TransportKind.PERSISTENT_ICB:
            raise RuntimeError(f"{mode} measurement requires persistent_icb, got {executor.active_transport}")
        session.barrier()
        executor.run_steps(0, 2)
        timings = executor.run_steps(2, max(1, int(trials)))

        with allow_compiler_frontend():
            if mode == DistMode.VCOLL_REDUCESCATTERV:
                out_t = out_buf.as_tensor((sh_rows[my_r], int(cols)), torch.bfloat16).clone()
            else:
                out_t = out_buf.as_tensor((eff_rows, int(cols)), torch.bfloat16).clone()
            if is_relay:
                score = {}
            elif tp:
                from mesh_compiler.dyadic_refinement import compare, refine
                plan, ports, global_x, global_w = global_operands
                witness = refine(plan, global_x, {ports.weight_ports[0]: global_w}, ports.output_ports)
                score = compare(out_t, witness[ports.output_ports[0]])
            else:
                score = _collective_score(out_t, mode, my_r, sh_rows or (rows,)*ws, relays, eff_rows, cols, 1000)

        await_modes = [cr.await_mode for cr in crossings]
        relay_rx_bytes = sum(
            int(cr.n_peers) * int(cr.shard_bytes)
            for cr in crossings
            if cr.await_mode in (AwaitMode.REDUCE_RX_ONLY, AwaitMode.COPY_RX)
        ) + sum(int(rb.nbytes) for cr in crossings for rb in cr.relay_bufs)
        relay_active = bool(is_relay and relay_rx_bytes > 0 and (
            any(cr.has_tx for cr in crossings) if tp else
            any(m == AwaitMode.REDUCE_RX_ONLY or bool(cr.relay_bufs) for m, cr in zip(await_modes, crossings))
        ))
        ok = relay_active if is_relay else score.get("reduction_verified", True)
        result = {
            "ok": bool(ok),
            "mode": mode,
            "rank": my_r,
            "world_size": ws,
            "node_id": int(session.self_node),
            "rank_nodes": list(rank_nodes),
            "is_relay": bool(is_relay),
            "relay_active": bool(relay_active),
            "relay_rx_bytes": int(relay_rx_bytes),
            "local_compute_rows": 0 if is_relay else (sh_rows[my_r] if sh_rows else eff_rows),
            "await_modes": await_modes,
            "stage_roles": [str(st.role) for st in cexec.stages],
            "num_stages": n_st,
            "dispatch_count": len(stage_exec_ops),
            **({
                "K_r": k_r,
                "transient_bytes": out_b_n + (gemm.arena_bytes if gemm is not None else in_b_n),
                **({"encoded_act_bpe": 0.0} if is_relay else scheduled_work(gemm.solved_tile_graph, node)),
                "weight_bytes": 0 if is_relay else gemm.resident_weight_bytes,
                "payload_bytes": (gemm.resident_weight_bytes
                                  + rows * (k_r + cols) * elem_b) if gemm is not None else 0,
            } if tp else {}),
            "est_comm_us": float(cexec.est_us),
            "compile_ms": compile_ms,
            **score,
            **{key: [sample[key] for sample in timings] for key in (
                "gpu_us", "wall_us", "host_overhead_us", "prepare_us", "kick_to_gpu_us", "timing_source",
            )},
            "active_transport": executor.active_transport,
            "total_wire_bytes": int(eff_rows * row_b),
            "error": "" if ok else "relay inactive or reduction outside rounding envelope",
        }
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        resources = (session, gemm if gemm is not None else in_buf, out_buf, dev)
        executor_drained = True
        if executor is not None:
            try:
                executor.close()
            except Exception as exc:
                executor_drained = False
                _undrained_metal_resources.append((executor, *resources))
                if result["ok"]:
                    result.update(ok=False, error=f"{type(exc).__name__}: {exc}")
        if executor_drained:
            for resource in resources:
                if resource is None:
                    continue
                try:
                    resource.close()
                except Exception as exc:
                    if result["ok"]:
                        result.update(ok=False, error=f"{type(exc).__name__}: {exc}")
    return result


def _sm120_ipc_rank_proc(rank: int, mode: DistMode, rows: int, cols: int, shard_rows: tuple[int, int], trials: int, q_out: Any, q_in: Any, q_res: Any) -> None:
    """Real 2-GPU RTX 5090 CUDA P2P IPC worker calling libsm120_ep_ipc.so directly."""
    try:
        import torch
        from mesh_compiler.abi_schema import (
            SM120_TILE_CODEC_BF16,
            SM120_TILE_IDX_CONTIG,
            SM120_TILE_MONOID_C0_ADD,
            SM120_TILE_MONOID_OVERWRITE,
            Sm120TileAwaitFoldDesc,
            Sm120TilePublishDesc,
        )
        from mesh_compiler.eager_guard import allow_compiler_frontend
        from mesh_compiler.sm120_backend import get_libcudart, load_sm120_ep_ipc_lib

        torch.cuda.set_device(rank)
        dev = torch.device(f"cuda:{rank}")
        cudart = get_libcudart()
        ep = load_sm120_ep_ipc_lib()
        peer = 1 - rank

        can = ctypes.c_int(0)
        if cudart.cudaDeviceCanAccessPeer(ctypes.byref(can), rank, peer) == 0 and can.value:
            rc = cudart.cudaDeviceEnablePeerAccess(peer, 0)
            if rc != 0:
                cudart.cudaGetLastError()

        class _CudaIpcMemHandle(ctypes.Structure):
            _fields_ = [("reserved", ctypes.c_char * 64)]

        get_h = cudart.cudaIpcGetMemHandle
        get_h.argtypes = [ctypes.POINTER(_CudaIpcMemHandle), ctypes.c_void_p]
        get_h.restype = ctypes.c_int
        open_h = cudart.cudaIpcOpenMemHandle
        open_h.argtypes = [ctypes.POINTER(ctypes.c_void_p), _CudaIpcMemHandle, ctypes.c_uint]
        open_h.restype = ctypes.c_int
        close_h = cudart.cudaIpcCloseMemHandle
        close_h.argtypes = [ctypes.c_void_p]
        close_h.restype = ctypes.c_int

        r0, r1 = int(shard_rows[0]), int(shard_rows[1])
        tot_r = r0 + r1 if mode != DistMode.PACKED_TREE_RELAY else int(rows)
        row_b = int(cols) * 2
        rx_bytes = ((tot_r * row_b + 4095) // 4096) * 4096
        slab_bytes = rx_bytes + 4096
        cmalloc = cudart.cudaMalloc
        cmalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        cmalloc.restype = ctypes.c_int
        cmemset = cudart.cudaMemset
        cmemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
        cmemset.restype = ctypes.c_int
        cfree = cudart.cudaFree
        cfree.argtypes = [ctypes.c_void_p]
        cfree.restype = ctypes.c_int
        local_slab_p = ctypes.c_void_p(0)
        rc_m = int(cmalloc(ctypes.byref(local_slab_p), slab_bytes))
        if rc_m != 0:
            raise RuntimeError(f"cudaMalloc({slab_bytes}) failed rc={rc_m}")
        assert int(cmemset(local_slab_p, 0, slab_bytes)) == 0
        rx_ptr = int(local_slab_p.value or 0)
        flag_ptr = rx_ptr + rx_bytes
        with allow_compiler_frontend():
            seq_buf = torch.zeros((8,), dtype=torch.int32, device=dev)
            done_buf = torch.zeros((8,), dtype=torch.int32, device=dev)
        torch.cuda.synchronize(dev)

        h_slab = _CudaIpcMemHandle()
        rc_g = int(get_h(ctypes.byref(h_slab), local_slab_p))
        if rc_g != 0:
            raise RuntimeError(f"cudaIpcGetMemHandle failed rc={rc_g}")
        q_out.put(bytes(h_slab))
        peer_slab_b = q_in.get(timeout=20.0)

        peer_slab_p = ctypes.c_void_p(0)
        rc_o = int(open_h(ctypes.byref(peer_slab_p), _CudaIpcMemHandle.from_buffer_copy(peer_slab_b), 1))
        if rc_o != 0:
            raise RuntimeError(f"cudaIpcOpenMemHandle failed rc={rc_o}")
        peer_rx_ptr = int(peer_slab_p.value or 0)
        peer_fl_ptr = peer_rx_ptr + rx_bytes
        pub_fn = ep.sm120_tile_publish
        pub_fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        pub_fn.restype = ctypes.c_int
        fld_fn = ep.sm120_tile_await_fold
        fld_fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        fld_fn.restype = ctypes.c_int

        with allow_compiler_frontend():
            if mode == DistMode.VCOLL_ALLGATHERV:
                my_r_cnt = r0 if rank == 0 else r1
                peer_r_cnt = r1 if rank == 0 else r0
                my_off_b = 0 if rank == 0 else r0 * row_b
                peer_off_b = r0 * row_b if rank == 0 else 0
                x_in = _det_bf16(2000 + rank, my_r_cnt, int(cols)).to(dev)
                out_buf = torch.zeros((tot_r, int(cols)), dtype=torch.bfloat16, device=dev)
            elif mode == DistMode.VCOLL_REDUCESCATTERV:
                my_r_cnt = r0 if rank == 0 else r1
                peer_r_cnt = r1 if rank == 0 else r0
                my_off_b = 0 if rank == 0 else r0 * row_b
                peer_off_b = r0 * row_b if rank == 0 else 0
                x_in = _det_bf16(3000 + rank, tot_r, int(cols)).to(dev)
                out_buf = torch.zeros((my_r_cnt, int(cols)), dtype=torch.bfloat16, device=dev)
            else:
                x_in = (torch.full((tot_r, int(cols)), _POISON_VAL, dtype=torch.bfloat16, device=dev) if rank == 1 else _det_bf16(4000, tot_r, int(cols)).to(dev))
                out_buf = torch.zeros((tot_r, int(cols)), dtype=torch.bfloat16, device=dev)

        st_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)

        def _run_step() -> tuple[float, float]:
            q_out.put("go")
            q_in.get(timeout=15.0)
            tw0 = time.perf_counter()
            ev_s.record()
            if mode == DistMode.VCOLL_ALLGATHERV:
                pub = Sm120TilePublishDesc(
                    src=int(x_in.data_ptr()),
                    local_dst=int(out_buf.data_ptr()) + my_off_b,
                    peer_dst=peer_rx_ptr,
                    num_rows=my_r_cnt,
                    row_elems=int(cols),
                    src_row_limit=my_r_cnt,
                    wire_codec=SM120_TILE_CODEC_BF16,
                    index_mode=SM120_TILE_IDX_CONTIG,
                    vc_id=0,
                    dev_seq=int(seq_buf.data_ptr()),
                    dev_done=int(done_buf.data_ptr()),
                    peer_flag=peer_fl_ptr,
                )
                assert int(pub_fn(ctypes.byref(pub), st_ptr)) == 0
                fld = Sm120TileAwaitFoldDesc(
                    out=int(out_buf.data_ptr()) + peer_off_b,
                    local_src=0,
                    peer_src=rx_ptr,
                    num_rows=peer_r_cnt,
                    row_elems=int(cols),
                    wire_codec=SM120_TILE_CODEC_BF16,
                    index_mode=SM120_TILE_IDX_CONTIG,
                    monoid_op=SM120_TILE_MONOID_OVERWRITE,
                    vc_id=0,
                    local_flag=flag_ptr,
                    dev_seq=int(seq_buf.data_ptr()),
                )
                assert int(fld_fn(ctypes.byref(fld), st_ptr)) == 0
            elif mode == DistMode.VCOLL_REDUCESCATTERV:
                pub = Sm120TilePublishDesc(
                    src=int(x_in.data_ptr()) + peer_off_b,
                    local_dst=0,
                    peer_dst=peer_rx_ptr,
                    num_rows=peer_r_cnt,
                    row_elems=int(cols),
                    src_row_limit=peer_r_cnt,
                    wire_codec=SM120_TILE_CODEC_BF16,
                    index_mode=SM120_TILE_IDX_CONTIG,
                    vc_id=0,
                    dev_seq=int(seq_buf.data_ptr()),
                    dev_done=int(done_buf.data_ptr()),
                    peer_flag=peer_fl_ptr,
                )
                assert int(pub_fn(ctypes.byref(pub), st_ptr)) == 0
                fld = Sm120TileAwaitFoldDesc(
                    out=int(out_buf.data_ptr()),
                    local_src=int(x_in.data_ptr()) + my_off_b,
                    peer_src=rx_ptr,
                    num_rows=my_r_cnt,
                    row_elems=int(cols),
                    wire_codec=SM120_TILE_CODEC_BF16,
                    index_mode=SM120_TILE_IDX_CONTIG,
                    monoid_op=SM120_TILE_MONOID_C0_ADD,
                    vc_id=0,
                    local_flag=flag_ptr,
                    dev_seq=int(seq_buf.data_ptr()),
                )
                assert int(fld_fn(ctypes.byref(fld), st_ptr)) == 0
            else:
                if rank == 0:
                    pub = Sm120TilePublishDesc(
                        src=int(x_in.data_ptr()),
                        local_dst=0,
                        peer_dst=peer_rx_ptr,
                        num_rows=tot_r,
                        row_elems=int(cols),
                        src_row_limit=tot_r,
                        wire_codec=SM120_TILE_CODEC_BF16,
                        index_mode=SM120_TILE_IDX_CONTIG,
                        vc_id=0,
                        dev_seq=int(seq_buf.data_ptr()),
                        dev_done=int(done_buf.data_ptr()),
                        peer_flag=peer_fl_ptr,
                    )
                    assert int(pub_fn(ctypes.byref(pub), st_ptr)) == 0
                    fld = Sm120TileAwaitFoldDesc(
                        out=int(out_buf.data_ptr()),
                        local_src=0,
                        peer_src=rx_ptr,
                        num_rows=tot_r,
                        row_elems=int(cols),
                        wire_codec=SM120_TILE_CODEC_BF16,
                        index_mode=SM120_TILE_IDX_CONTIG,
                        monoid_op=SM120_TILE_MONOID_OVERWRITE,
                        vc_id=0,
                        local_flag=flag_ptr,
                        dev_seq=int(seq_buf.data_ptr()),
                    )
                    assert int(fld_fn(ctypes.byref(fld), st_ptr)) == 0
                else:
                    fld = Sm120TileAwaitFoldDesc(
                        out=int(out_buf.data_ptr()),
                        local_src=0,
                        peer_src=rx_ptr,
                        num_rows=tot_r,
                        row_elems=int(cols),
                        wire_codec=SM120_TILE_CODEC_BF16,
                        index_mode=SM120_TILE_IDX_CONTIG,
                        monoid_op=SM120_TILE_MONOID_C0_ADD,
                        vc_id=0,
                        local_flag=flag_ptr,
                        dev_seq=int(seq_buf.data_ptr()),
                    )
                    assert int(fld_fn(ctypes.byref(fld), st_ptr)) == 0
                    pub = Sm120TilePublishDesc(
                        src=int(out_buf.data_ptr()),
                        local_dst=0,
                        peer_dst=peer_rx_ptr,
                        num_rows=tot_r,
                        row_elems=int(cols),
                        src_row_limit=tot_r,
                        wire_codec=SM120_TILE_CODEC_BF16,
                        index_mode=SM120_TILE_IDX_CONTIG,
                        vc_id=0,
                        dev_seq=int(seq_buf.data_ptr()),
                        dev_done=int(done_buf.data_ptr()),
                        peer_flag=peer_fl_ptr,
                    )
                    assert int(pub_fn(ctypes.byref(pub), st_ptr)) == 0
            ev_e.record()
            torch.cuda.synchronize(dev)
            return float(ev_s.elapsed_time(ev_e)) * 1e3, (time.perf_counter() - tw0) * 1e6

        for _ in range(2):
            _run_step()
        g_us, w_us = [], []
        for _ in range(max(1, int(trials))):
            gu, wu = _run_step()
            g_us.append(gu)
            w_us.append(wu)
        with allow_compiler_frontend():
            score = _collective_score(out_buf.cpu(), mode, rank, shard_rows, (1,), tot_r, cols, 4000)
        close_h(peer_slab_p)
        cfree(local_slab_p)
        ok = score.get("reduction_verified", True)
        q_res.put({
            "ok": bool(ok),
            "mode": mode,
            "rank": rank,
            "world_size": 2,
            "is_relay": bool(mode == DistMode.PACKED_TREE_RELAY and rank == 1),
            "relay_active": bool(mode == DistMode.PACKED_TREE_RELAY and rank == 1 and ok),
            "relay_rx_bytes": int(tot_r * row_b) if (mode == DistMode.PACKED_TREE_RELAY and rank == 1) else 0,
            "local_compute_rows": 0 if (mode == DistMode.PACKED_TREE_RELAY and rank == 1) else (r0 if rank == 0 else r1),
            **score,
            "gpu_us": [round(x, 3) for x in g_us],
            "wall_us": [round(x, 3) for x in w_us],
            "total_wire_bytes": int(tot_r * row_b),
            "error": "" if ok else "relay inactive or reduction outside rounding envelope",
        })
    except Exception as exc:
        q_res.put({"ok": False, "mode": mode, "rank": rank, "world_size": 2, "error": f"{type(exc).__name__}: {exc}"})


def run_sm120_dist_worker(*, mode: DistMode, rows: int, cols: int, shard_rows: Sequence[int], trials: int = 8) -> dict[str, Any]:
    """Run both RTX 5090 GPUs via real CUDA P2P IPC and return aggregated distributed result."""
    ctx = mp.get_context("spawn")
    q01, q10, qr = ctx.Queue(), ctx.Queue(), ctx.Queue()
    sh = (int(shard_rows[0]), int(shard_rows[1])) if len(shard_rows) >= 2 else (47, 81)
    p0 = ctx.Process(target=_sm120_ipc_rank_proc, args=(0, mode, int(rows), int(cols), sh, int(trials), q01, q10, qr))
    p1 = ctx.Process(target=_sm120_ipc_rank_proc, args=(1, mode, int(rows), int(cols), sh, int(trials), q10, q01, qr))
    p0.start()
    p1.start()
    r_a = qr.get(timeout=45.0)
    r_b = qr.get(timeout=45.0)
    p0.join(timeout=10.0)
    p1.join(timeout=10.0)
    ranks = sorted([r_a, r_b], key=lambda d: int(d.get("rank", 0)))
    ok = all(bool(r.get("ok")) for r in ranks)
    return {
        "ok": ok,
        "mode": mode,
        "world_size": 2,
        "ranks": ranks,
        "error": "; ".join(str(r.get("error")) for r in ranks if r.get("error")),
    }


class _Sm120NicRailGraphOpDesc(ctypes.Structure):
    _fields_ = [
        ("nic_handle", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("local_src", ctypes.c_void_p),
        ("local_aux", ctypes.c_void_p),
        ("out_aux", ctypes.c_void_p),
        ("row_indices", ctypes.c_void_p),
        ("num_rows", ctypes.c_int64),
        ("row_elems", ctypes.c_int64),
        ("aux_row_bytes", ctypes.c_int64),
        ("wire_codec", ctypes.c_int32),
        ("index_mode", ctypes.c_int32),
        ("monoid_op", ctypes.c_int32),
        ("flags", ctypes.c_int32),
        ("vc_id", ctypes.c_int32),
        ("rail_idx", ctypes.c_int32),
    ]


def _sm120_4gpu_rank_proc(
    host_idx: int,
    local_gpu: int,
    mode: DistMode,
    rows: int,
    cols: int,
    shard_rows: tuple[int, int, int, int],
    relay_ranks: tuple[int, ...],
    local_ips: tuple[str, ...],
    peer_ips: tuple[str, ...],
    base_port: int,
    trials: int,
    q_out: Any,
    q_in: Any,
    q_res: Any,
) -> None:
    """One RTX 5090 rank in a live 4-GPU (ws-1 + ws-2) collective: intra-host PCIe P2P IPC + inter-host dual NIC rails."""
    rank = host_idx * 2 + local_gpu
    try:
        import torch
        from mesh_compiler.abi_schema import (
            SM120_TILE_CODEC_BF16,
            SM120_TILE_IDX_CONTIG,
            SM120_TILE_MONOID_C0_ADD,
            SM120_TILE_MONOID_OVERWRITE,
            Sm120TileAwaitFoldDesc,
            Sm120TilePublishDesc,
        )
        from mesh_compiler.eager_guard import allow_compiler_frontend
        from mesh_compiler.sm120_backend import get_libcudart, load_sm120_ep_ipc_lib

        torch.cuda.set_device(local_gpu)
        dev = torch.device(f"cuda:{local_gpu}")
        ep = load_sm120_ep_ipc_lib()
        cudart = get_libcudart()
        peer_gpu = 1 - local_gpu
        with torch.cuda.device(dev):
            rc_p2p = int(cudart.cudaDeviceEnablePeerAccess(peer_gpu, 0))
            if rc_p2p not in (0, 704):
                cudart.cudaGetLastError()

        class _CudaIpcMemHandle(ctypes.Structure):
            _fields_ = [("reserved", ctypes.c_char * 64)]

        get_h = cudart.cudaIpcGetMemHandle
        get_h.argtypes = [ctypes.POINTER(_CudaIpcMemHandle), ctypes.c_void_p]
        get_h.restype = ctypes.c_int
        open_h = cudart.cudaIpcOpenMemHandle
        open_h.argtypes = [ctypes.POINTER(ctypes.c_void_p), _CudaIpcMemHandle, ctypes.c_uint]
        open_h.restype = ctypes.c_int
        close_h = cudart.cudaIpcCloseMemHandle
        close_h.argtypes = [ctypes.c_void_p]
        close_h.restype = ctypes.c_int
        cmalloc = cudart.cudaMalloc
        cmalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        cmalloc.restype = ctypes.c_int
        cmemset = cudart.cudaMemset
        cmemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
        cmemset.restype = ctypes.c_int
        cfree = cudart.cudaFree
        cfree.argtypes = [ctypes.c_void_p]
        cfree.restype = ctypes.c_int

        r0, r1, r2, r3 = shard_rows
        h0_rows, h1_rows = r0 + r1, r2 + r3
        tot_r = (r0 + r1 + r2 + r3) if mode != DistMode.PACKED_TREE_RELAY else int(rows)
        row_b = int(cols) * 2
        rx_bytes = ((tot_r * row_b + 4095) // 4096) * 4096
        slab_bytes = rx_bytes * 2 + 4096

        local_slab_p = ctypes.c_void_p(0)
        rc_m = int(cmalloc(ctypes.byref(local_slab_p), slab_bytes))
        if rc_m != 0:
            raise RuntimeError(f"cudaMalloc({slab_bytes}) failed rc={rc_m}")
        assert int(cmemset(local_slab_p, 0, slab_bytes)) == 0
        rx_ptr0 = int(local_slab_p.value or 0)
        rx_ptr1 = rx_ptr0 + rx_bytes
        flag_ptr = rx_ptr0 + rx_bytes * 2
        with allow_compiler_frontend():
            seq_buf = torch.zeros((8,), dtype=torch.int32, device=dev)
            done_buf = torch.zeros((8,), dtype=torch.int32, device=dev)
            dummy_tx = torch.zeros((1, int(cols)), dtype=torch.bfloat16, device=dev)
            dummy_rx = torch.zeros((1, int(cols)), dtype=torch.bfloat16, device=dev)
        torch.cuda.synchronize(dev)

        h_slab = _CudaIpcMemHandle()
        assert int(get_h(ctypes.byref(h_slab), local_slab_p)) == 0
        q_out.put(bytes(h_slab))
        peer_slab_b = q_in.get(timeout=20.0)
        peer_slab_p = ctypes.c_void_p(0)
        assert int(open_h(ctypes.byref(peer_slab_p), _CudaIpcMemHandle.from_buffer_copy(peer_slab_b), 1)) == 0
        peer_rx_ptr0 = int(peer_slab_p.value or 0)
        peer_rx_ptr1 = peer_rx_ptr0 + rx_bytes
        peer_fl_ptr = peer_rx_ptr0 + rx_bytes * 2

        pub_fn = ep.sm120_tile_publish
        pub_fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        pub_fn.restype = ctypes.c_int
        fld_fn = ep.sm120_tile_await_fold
        fld_fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        fld_fn.restype = ctypes.c_int

        nic_create = ep.sm120_nic_rail_create
        nic_create.argtypes = [
            ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_int),
            ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p),
        ]
        nic_create.restype = ctypes.c_int
        nic_pub = ep.sm120_nic_rail_publish_graph_op
        nic_pub.argtypes = [ctypes.POINTER(_Sm120NicRailGraphOpDesc), ctypes.c_void_p]
        nic_pub.restype = ctypes.c_int
        nic_fld = ep.sm120_nic_rail_await_fold_graph_op
        nic_fld.argtypes = [ctypes.POINTER(_Sm120NicRailGraphOpDesc), ctypes.c_void_p]
        nic_fld.restype = ctypes.c_int
        nic_destroy = ep.sm120_nic_rail_destroy
        nic_destroy.argtypes = [ctypes.c_void_p]
        nic_destroy.restype = ctypes.c_int

        # Establish real inter-host NIC rail context (rank 0 <-> rank 2, rank 1 <-> rank 3)
        n_rails = max(1, min(len(local_ips), len(peer_ips)))
        nic_h = ctypes.c_void_p(0)
        need_nic = (mode != DistMode.PACKED_TREE_RELAY) or (local_gpu == 1)
        if need_nic:
            l_arr = (ctypes.c_char_p * n_rails)(*(ip.encode("utf-8") for ip in local_ips[:n_rails]))
            p_arr = (ctypes.c_char_p * n_rails)(*(ip.encode("utf-8") for ip in peer_ips[:n_rails]))
            ports = [int(base_port) + local_gpu * 4 + ri for ri in range(n_rails)]
            lp_arr = (ctypes.c_int * n_rails)(*ports)
            pp_arr = (ctypes.c_int * n_rails)(*ports)
            srv_mask = ((1 << n_rails) - 1) if host_idx == 0 else 0
            rc_nc = int(nic_create(4, max(4096, rx_bytes), n_rails, l_arr, lp_arr, p_arr, pp_arr, srv_mask, ctypes.byref(nic_h)))
            if rc_nc != 0 or not nic_h.value:
                raise RuntimeError(f"sm120_nic_rail_create failed on rank={rank} rc={rc_nc} ports={ports}")

        is_relay = rank in relay_ranks
        offs = (0, r0, r0 + r1, r0 + r1 + r2)
        my_rc = shard_rows[rank]
        partner_rank = host_idx * 2 + (1 - local_gpu)
        partner_rc = shard_rows[partner_rank]

        with allow_compiler_frontend():
            if mode == DistMode.VCOLL_ALLGATHERV:
                x_in = _det_bf16(2000 + rank, my_rc, int(cols)).to(dev)
                out_buf = torch.zeros((tot_r, int(cols)), dtype=torch.bfloat16, device=dev)
                tmp_buf = torch.zeros((tot_r, int(cols)), dtype=torch.bfloat16, device=dev)
            elif mode == DistMode.VCOLL_REDUCESCATTERV:
                x_in = _det_bf16(3000 + rank, tot_r, int(cols)).to(dev)
                out_buf = torch.zeros((my_rc, int(cols)), dtype=torch.bfloat16, device=dev)
                my_host_rows = h0_rows if host_idx == 0 else h1_rows
                tmp_buf = torch.zeros((my_host_rows, int(cols)), dtype=torch.bfloat16, device=dev)
            else:
                x_in = (
                    torch.full((tot_r, int(cols)), _POISON_VAL, dtype=torch.bfloat16, device=dev)
                    if is_relay
                    else _det_bf16(4000 + rank, tot_r, int(cols)).to(dev)
                )
                tmp_buf = torch.zeros((tot_r, int(cols)), dtype=torch.bfloat16, device=dev)
                out_buf = torch.zeros((tot_r, int(cols)), dtype=torch.bfloat16, device=dev)

        st_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)

        def _ipc_pub(src_p: int, loc_dst_p: int, peer_dst_p: int, nrows: int, vc: int) -> None:
            d = Sm120TilePublishDesc(
                src=src_p, local_dst=loc_dst_p, peer_dst=peer_dst_p,
                num_rows=nrows, row_elems=int(cols), src_row_limit=nrows,
                wire_codec=SM120_TILE_CODEC_BF16, index_mode=SM120_TILE_IDX_CONTIG,
                vc_id=vc, dev_seq=int(seq_buf.data_ptr()), dev_done=int(done_buf.data_ptr()), peer_flag=peer_fl_ptr,
            )
            assert int(pub_fn(ctypes.byref(d), st_ptr)) == 0

        def _ipc_fld(out_p: int, loc_src_p: int, peer_src_p: int, nrows: int, mop: int, vc: int) -> None:
            d = Sm120TileAwaitFoldDesc(
                out=out_p, local_src=loc_src_p, peer_src=peer_src_p,
                num_rows=nrows, row_elems=int(cols),
                wire_codec=SM120_TILE_CODEC_BF16, index_mode=SM120_TILE_IDX_CONTIG,
                monoid_op=mop, vc_id=vc, local_flag=flag_ptr, dev_seq=int(seq_buf.data_ptr()),
            )
            assert int(fld_fn(ctypes.byref(d), st_ptr)) == 0

        def _nic_pub(src_p: int, nrows: int, vc: int, rail: int = 0) -> None:
            d = _Sm120NicRailGraphOpDesc(
                nic_handle=nic_h, out=None, local_src=ctypes.c_void_p(src_p),
                local_aux=None, out_aux=None, row_indices=None,
                num_rows=nrows, row_elems=int(cols), aux_row_bytes=0,
                wire_codec=SM120_TILE_CODEC_BF16, index_mode=SM120_TILE_IDX_CONTIG,
                monoid_op=SM120_TILE_MONOID_OVERWRITE, flags=0, vc_id=vc, rail_idx=rail % n_rails,
            )
            assert int(nic_pub(ctypes.byref(d), st_ptr)) == 0

        def _nic_fld(out_p: int, loc_src_p: int, nrows: int, mop: int, vc: int, rail: int = 0) -> None:
            d = _Sm120NicRailGraphOpDesc(
                nic_handle=nic_h, out=ctypes.c_void_p(out_p),
                local_src=(ctypes.c_void_p(loc_src_p) if loc_src_p else None),
                local_aux=None, out_aux=None, row_indices=None,
                num_rows=nrows, row_elems=int(cols), aux_row_bytes=0,
                wire_codec=SM120_TILE_CODEC_BF16, index_mode=SM120_TILE_IDX_CONTIG,
                monoid_op=mop, flags=0, vc_id=vc, rail_idx=rail % n_rails,
            )
            assert int(nic_fld(ctypes.byref(d), st_ptr)) == 0

        def _run_step() -> tuple[float, float]:
            q_out.put("go")
            q_in.get(timeout=20.0)
            tw0 = time.perf_counter()
            ev_s.record()
            if mode == DistMode.VCOLL_ALLGATHERV:
                # Stage 1: intra-host PCIe P2P gather into out_buf[host_block]
                _ipc_pub(int(x_in.data_ptr()), int(out_buf.data_ptr()) + offs[rank] * row_b, peer_rx_ptr0, my_rc, 0)
                _ipc_fld(int(out_buf.data_ptr()) + offs[partner_rank] * row_b, 0, rx_ptr0, partner_rc, SM120_TILE_MONOID_OVERWRITE, 0)
                # Stage 2: inter-host dual NIC rail exchange of complete 2-GPU host blocks
                if host_idx == 0:
                    _nic_pub(int(out_buf.data_ptr()), h0_rows, 0, local_gpu)
                    _nic_fld(int(out_buf.data_ptr()) + h0_rows * row_b, 0, h1_rows, SM120_TILE_MONOID_OVERWRITE, 0, local_gpu)
                else:
                    _nic_pub(int(out_buf.data_ptr()) + h0_rows * row_b, h1_rows, 0, local_gpu)
                    _nic_fld(int(out_buf.data_ptr()), 0, h0_rows, SM120_TILE_MONOID_OVERWRITE, 0, local_gpu)
            elif mode == DistMode.VCOLL_REDUCESCATTERV:
                # Stage 1: inter-host dual NIC rail exchange & fold of peer host's block into tmp_buf
                if host_idx == 0:
                    _nic_pub(int(x_in.data_ptr()) + h0_rows * row_b, h1_rows, 0, local_gpu)
                    _nic_fld(int(tmp_buf.data_ptr()), int(x_in.data_ptr()), h0_rows, SM120_TILE_MONOID_C0_ADD, 0, local_gpu)
                    my_loc_off = 0 if local_gpu == 0 else r0 * row_b
                    partner_loc_off = r0 * row_b if local_gpu == 0 else 0
                else:
                    _nic_pub(int(x_in.data_ptr()), h0_rows, 0, local_gpu)
                    _nic_fld(int(tmp_buf.data_ptr()), int(x_in.data_ptr()) + h0_rows * row_b, h1_rows, SM120_TILE_MONOID_C0_ADD, 0, local_gpu)
                    my_loc_off = 0 if local_gpu == 0 else r2 * row_b
                    partner_loc_off = r2 * row_b if local_gpu == 0 else 0
                # Stage 2: intra-host PCIe P2P exchange & fold into each rank's ragged output slice
                _ipc_pub(int(tmp_buf.data_ptr()) + partner_loc_off, 0, peer_rx_ptr0, partner_rc, 0)
                _ipc_fld(int(out_buf.data_ptr()), int(tmp_buf.data_ptr()) + my_loc_off, rx_ptr0, my_rc, SM120_TILE_MONOID_C0_ADD, 0)
            else:
                # Packed tree relay (rank 1 = s_r=0 poison-pill switch on ws-1 GPU1!)
                # Stage 1 (vc=0): intra-host upward reduce (0 -> 1 RX-only OVERWRITE; 2 -> 3 C0_ADD)
                if local_gpu == 0:
                    _ipc_pub(int(x_in.data_ptr()), 0, peer_rx_ptr0, tot_r, 0)
                    _ipc_fld(int(dummy_rx.data_ptr()), 0, rx_ptr0, 1, SM120_TILE_MONOID_OVERWRITE, 0)
                else:
                    _ipc_pub(int(dummy_tx.data_ptr()), 0, peer_rx_ptr0, 1, 0)
                    if is_relay:
                        # RX-only switch: NEVER touch x_in (+9999.0)!
                        _ipc_fld(int(tmp_buf.data_ptr()), 0, rx_ptr0, tot_r, SM120_TILE_MONOID_OVERWRITE, 0)
                    else:
                        _ipc_fld(int(tmp_buf.data_ptr()), int(x_in.data_ptr()), rx_ptr0, tot_r, SM120_TILE_MONOID_C0_ADD, 0)
                    # Stage 2 (NIC vc=0): symmetric inter-host reduce between rank 1 (holds x0) and rank 3 (holds x2+x3)
                    _nic_pub(int(tmp_buf.data_ptr()), tot_r, 0, 0)
                    _nic_fld(int(out_buf.data_ptr()), int(tmp_buf.data_ptr()), tot_r, SM120_TILE_MONOID_C0_ADD, 0, 0)
                # Stage 3 (vc=1): intra-host downward broadcast (1 -> 0; 3 -> 2)
                if local_gpu == 1:
                    _ipc_pub(int(out_buf.data_ptr()), 0, peer_rx_ptr1, tot_r, 1)
                    _ipc_fld(int(dummy_rx.data_ptr()), 0, rx_ptr1, 1, SM120_TILE_MONOID_OVERWRITE, 1)
                else:
                    _ipc_pub(int(dummy_tx.data_ptr()), 0, peer_rx_ptr1, 1, 1)
                    _ipc_fld(int(out_buf.data_ptr()), 0, rx_ptr1, tot_r, SM120_TILE_MONOID_OVERWRITE, 1)
            ev_e.record()
            torch.cuda.synchronize(dev)
            return float(ev_s.elapsed_time(ev_e)) * 1e3, (time.perf_counter() - tw0) * 1e6

        for _ in range(2):
            _run_step()
        g_us, w_us = [], []
        for _ in range(max(1, int(trials))):
            gu, wu = _run_step()
            g_us.append(gu)
            w_us.append(wu)
        with allow_compiler_frontend():
            score = _collective_score(out_buf.cpu(), mode, rank, shard_rows, relay_ranks, tot_r, cols, 4000)
        if nic_h.value:
            nic_destroy(nic_h)
        close_h(peer_slab_p)
        cfree(local_slab_p)
        ok = score.get("reduction_verified", True)
        q_res.put({
            "ok": bool(ok),
            "mode": mode,
            "rank": rank,
            "world_size": 4,
            "is_relay": bool(mode == DistMode.PACKED_TREE_RELAY and is_relay),
            "relay_active": bool(mode == DistMode.PACKED_TREE_RELAY and is_relay and ok),
            "relay_rx_bytes": int(tot_r * row_b) if (mode == DistMode.PACKED_TREE_RELAY and is_relay) else 0,
            "local_compute_rows": 0 if (mode == DistMode.PACKED_TREE_RELAY and is_relay) else int(my_rc if mode != DistMode.PACKED_TREE_RELAY else tot_r),
            **score,
            "gpu_us": [round(x, 3) for x in g_us],
            "wall_us": [round(x, 3) for x in w_us],
            "total_wire_bytes": int(tot_r * row_b),
            "error": "" if ok else "relay inactive or reduction outside rounding envelope",
        })
    except Exception as exc:
        q_res.put({"ok": False, "mode": mode, "rank": rank, "world_size": 4, "error": f"{type(exc).__name__}: {exc}"})


def run_sm120_host_4gpu_worker(
    *,
    mode: DistMode,
    host_idx: int,
    rows: int,
    cols: int,
    shard_rows: Sequence[int],
    relay_ranks: Sequence[int],
    local_ips: Sequence[str],
    peer_ips: Sequence[str],
    base_port: int = 29100,
    trials: int = 6,
) -> dict[str, Any]:
    """Run one 2-GPU host half of a real 4-GPU (ws-1 + ws-2) SM120 distributed collective."""
    ctx = mp.get_context("spawn")
    q01, q10, qr = ctx.Queue(), ctx.Queue(), ctx.Queue()
    sh4 = (int(shard_rows[0]), int(shard_rows[1]), int(shard_rows[2]), int(shard_rows[3])) if len(shard_rows) >= 4 else (23, 41, 19, 45)
    rel = tuple(int(r) for r in relay_ranks)
    lips = tuple(str(x) for x in local_ips) or (("10.77.12.1", "10.77.20.1") if host_idx == 0 else ("10.77.12.2", "10.77.20.2"))
    pips = tuple(str(x) for x in peer_ips) or (("10.77.12.2", "10.77.20.2") if host_idx == 0 else ("10.77.12.1", "10.77.20.1"))
    p0 = ctx.Process(target=_sm120_4gpu_rank_proc, args=(host_idx, 0, mode, int(rows), int(cols), sh4, rel, lips, pips, int(base_port), int(trials), q01, q10, qr))
    p1 = ctx.Process(target=_sm120_4gpu_rank_proc, args=(host_idx, 1, mode, int(rows), int(cols), sh4, rel, lips, pips, int(base_port), int(trials), q10, q01, qr))
    p0.start()
    p1.start()
    r_a = qr.get(timeout=60.0)
    r_b = qr.get(timeout=60.0)
    p0.join(timeout=10.0)
    p1.join(timeout=10.0)
    ranks = sorted([r_a, r_b], key=lambda d: int(d.get("rank", 0)))
    ok = all(bool(r.get("ok")) for r in ranks)
    return {
        "ok": ok,
        "mode": mode,
        "world_size": 4,
        "ranks": ranks,
        "error": "; ".join(str(r.get("error")) for r in ranks if r.get("error")),
    }


def _tcp_send_all(sock: socket.socket, data: memoryview | bytes) -> None:
    view = memoryview(data)
    sent = 0
    while sent < len(view):
        n = sock.send(view[sent:])
        if n <= 0:
            raise ConnectionError("TCP send EOF")
        sent += n


def _tcp_recv_into(sock: socket.socket, buf: bytearray | memoryview) -> None:
    view = memoryview(buf)
    got = 0
    while got < len(view):
        n = sock.recv_into(view[got:])
        if n <= 0:
            raise ConnectionError("TCP recv EOF")
        got += n


def _tcp_connect_pair(my_rank: int, peer_rank: int, peer_ip: str, port: int, timeout_s: float = 25.0) -> socket.socket:
    """Establish one full-duplex TCP link (lower rank listens, higher rank connects)."""
    deadline = time.monotonic() + timeout_s
    if my_rank < peer_rank:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.settimeout(timeout_s)
        srv.bind(("0.0.0.0", port))
        srv.listen(4)
        try:
            conn, _ = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(timeout_s)
            return conn
        finally:
            srv.close()
    while True:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.settimeout(3.0)
        try:
            s.connect((peer_ip, port))
            s.settimeout(timeout_s)
            return s
        except OSError:
            s.close()
            if time.monotonic() >= deadline:
                raise TimeoutError(f"TCP connect rank {my_rank} -> {peer_rank} ({peer_ip}:{port}) timed out")
            time.sleep(0.05)


def run_metal_tcp_dist_worker(
    *,
    mode: DistMode,
    rank: int,
    world_size: int,
    rows: int,
    cols: int,
    shard_rows: Sequence[int],
    relay_ranks: Sequence[int],
    peer_addrs: Sequence[str],
    base_port: int = 29400,
    trials: int = 6,
) -> dict[str, Any]:
    """Execute one real Apple Metal GPU rank in a live multi-node (e.g. 12/12 M6) collective over TCP + compiled AIR folds."""
    import torch
    import mesh_compiler.abi_schema as abi
    import mesh_compiler.algebra as alg
    import mesh_compiler.numerics_ir as nir
    from mesh_compiler.contract_ir import mg_dtype_nbytes
    from mesh_compiler.eager_guard import allow_compiler_frontend
    from mesh_compiler.graph_lowering_dp import compile_to_solved_tile_graph
    from mesh_compiler.hardware_model import resolve_node_arch_from_model
    from mesh_compiler.metal_solved_exec import CompiledMetalSolvedGraph

    ws, my_r = int(world_size), int(rank)
    relays = tuple(sorted({int(r) for r in relay_ranks if 0 <= int(r) < ws}))
    is_relay = my_r in relays
    sh_rows = tuple(int(x) for x in shard_rows)
    if len(peer_addrs) != ws:
        return {"ok": False, "mode": mode, "rank": my_r, "world_size": ws, "error": f"expected {ws} peer_addrs, got {len(peer_addrs)}"}

    # Build real compiled Apple Silicon AIR BF16 add graph for GPU folding
    hw_model = subprocess.run(["sysctl", "-n", "hw.model"], capture_output=True, text=True, check=False).stdout.strip()
    node = resolve_node_arch_from_model(hw_model)
    tot_r = sum(sh_rows) if mode != DistMode.PACKED_TREE_RELAY else int(rows)
    row_b = int(cols) * mg_dtype_nbytes(abi.MG_DTYPE_BF16)
    max_fold_rows = tot_r if mode == DistMode.PACKED_TREE_RELAY else max(sh_rows)

    def _compile_gpu_add(n_rows: int) -> CompiledMetalSolvedGraph:
        dt = abi.MG_DTYPE_BF16
        sh = (int(n_rows), int(cols))
        nb = int(n_rows) * row_b
        g = nir.MeshIRGraph(
            values={"a": nir.IRValue("a", sh, dt, nb), "b": nir.IRValue("b", sh, dt, nb), "c": nir.IRValue("c", sh, dt, nb)},
            nodes=[nir.IRNode(kind=abi.MG_OP_ELEMENTWISE, mg_dtype=dt, inputs=["a", "b"], outputs=["c"], u=[int(n_rows) * int(cols), abi.MG_EW_ADD, 0, 0, 0, 0, 0, 0], attrs={"node_id": "fold_add"}, op=alg.PointwiseOp(expr=alg.scalar_expr_from_op(alg.PointwiseKind.ADD)))],
        )
        sg = compile_to_solved_tile_graph(g, node, input_names=["a", "b"], output_names=["c"])
        return CompiledMetalSolvedGraph(sg, node_arch=node, input_names=["a", "b"], output_names=["c"])

    add_execs: dict[int, CompiledMetalSolvedGraph] = {}
    socks: dict[int, socket.socket] = {}
    try:
        # Build edges for the selected collective topology
        if mode == DistMode.PACKED_TREE_RELAY:
            # Spanning tree rooted at relay rank (last rank by default) with fanout up to 4
            root_r = relays[0] if relays else (ws - 1)
            others = [r for r in range(ws) if r != root_r]
            mid_roots = others[::4]  # e.g. for W=12: [0, 4, 8]
            parent_of: dict[int, int] = {}
            children_of: dict[int, list[int]] = {r: [] for r in range(ws)}
            for idx_m, mr in enumerate(mid_roots):
                parent_of[mr] = root_r
                children_of[root_r].append(mr)
                hi = mid_roots[idx_m + 1] if (idx_m + 1 < len(mid_roots)) else ws
                for r in others:
                    if mr < r < hi and r not in mid_roots:
                        parent_of[r] = mr
                        children_of[mr].append(r)
            need_peers = set(children_of[my_r]) | ({parent_of[my_r]} if my_r in parent_of else set())
            if children_of[my_r]:
                add_execs[tot_r] = _compile_gpu_add(tot_r)
        else:
            # Ring topology: my_r sends to (my_r + 1) % ws and receives from (my_r - 1) % ws
            nxt_r = (my_r + 1) % ws
            prv_r = (my_r - 1) % ws
            need_peers = {nxt_r, prv_r}
            if mode == DistMode.VCOLL_REDUCESCATTERV:
                for sr in sorted(set(sh_rows)):
                    add_execs[sr] = _compile_gpu_add(sr)

        def _pair_port(a: int, b: int) -> int:
            lo, hi = (a, b) if a < b else (b, a)
            return int(base_port) + lo * ws + hi

        # Connect all required peer sockets concurrently (deterministic server=min(u,v))
        with ThreadPoolExecutor(max_workers=max(1, len(need_peers))) as cex:
            cfuts = {cex.submit(_tcp_connect_pair, my_r, p, peer_addrs[p], _pair_port(my_r, p)): p for p in sorted(need_peers)}
            for fut in as_completed(cfuts):
                socks[cfuts[fut]] = fut.result()

        offs = [0]
        for sr in sh_rows[:-1]:
            offs.append(offs[-1] + sr)
        with allow_compiler_frontend():
            if mode == DistMode.PACKED_TREE_RELAY:
                x_local = (
                    torch.full((tot_r, int(cols)), _POISON_VAL, dtype=torch.bfloat16).contiguous()
                    if is_relay
                    else _det_bf16(1000 + my_r, tot_r, int(cols))
                )
                out_t = torch.zeros((tot_r, int(cols)), dtype=torch.bfloat16)
            elif mode == DistMode.VCOLL_ALLGATHERV:
                x_local = _det_bf16(2000 + my_r, sh_rows[my_r], int(cols))
                out_t = torch.zeros((tot_r, int(cols)), dtype=torch.bfloat16)
            else:
                x_local = _det_bf16(3000 + my_r, tot_r, int(cols))
                r_cnt = sh_rows[my_r]
                out_t = torch.zeros((r_cnt, int(cols)), dtype=torch.bfloat16)

        def _tensor_to_bytes(t: Any) -> bytes:
            with allow_compiler_frontend():
                tc = t.contiguous()
                return ctypes.string_at(int(tc.data_ptr()), int(tc.numel() * tc.element_size()))

        def _bytes_to_bf16(raw: bytes | bytearray, n_r: int) -> Any:
            with allow_compiler_frontend():
                u8 = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
                return u8.view(torch.bfloat16).reshape(int(n_r), int(cols)).contiguous()

        def _run_step() -> tuple[float, float]:
            nonlocal out_t
            tw0 = time.perf_counter()
            if mode == DistMode.PACKED_TREE_RELAY:
                tot_b = tot_r * row_b
                if children_of[my_r]:
                    acc: Any = None if is_relay else x_local
                    rx_chunks: list[bytearray] = []
                    for ch in children_of[my_r]:
                        buf = bytearray(tot_b)
                        _tcp_recv_into(socks[ch], buf)
                        rx_chunks.append(buf)
                    for buf in rx_chunks:
                        t_ch = _bytes_to_bf16(buf, tot_r)
                        if acc is None:
                            acc = t_ch  # RX-only switch relay: NEVER add poisoned local input!
                        else:
                            res_t = add_execs[tot_r].run(acc, t_ch)
                            with allow_compiler_frontend():
                                acc = res_t.clone()
                    assert acc is not None
                    if my_r in parent_of:
                        _tcp_send_all(socks[parent_of[my_r]], _tensor_to_bytes(acc))
                        bcast_buf = bytearray(tot_b)
                        _tcp_recv_into(socks[parent_of[my_r]], bcast_buf)
                        out_t = _bytes_to_bf16(bcast_buf, tot_r)
                    else:
                        out_t = acc
                    bcast_bytes = _tensor_to_bytes(out_t)
                    for ch in children_of[my_r]:
                        _tcp_send_all(socks[ch], bcast_bytes)
                else:
                    _tcp_send_all(socks[parent_of[my_r]], _tensor_to_bytes(x_local))
                    bcast_buf = bytearray(tot_b)
                    _tcp_recv_into(socks[parent_of[my_r]], bcast_buf)
                    out_t = _bytes_to_bf16(bcast_buf, tot_r)
            elif mode == DistMode.VCOLL_ALLGATHERV:
                # 12-node full-duplex ring allgatherv (concurrent send/recv threads)
                nxt_r, prv_r = (my_r + 1) % ws, (my_r - 1) % ws
                chunks: list[bytes | None] = [None] * ws
                chunks[my_r] = _tensor_to_bytes(x_local)
                cur_send_idx = my_r
                with ThreadPoolExecutor(max_workers=1) as tx_ex:
                    for _step in range(ws - 1):
                        recv_idx = (cur_send_idx - 1) % ws
                        send_b = chunks[cur_send_idx]
                        assert send_b is not None
                        rx_b = bytearray(sh_rows[recv_idx] * row_b)
                        tx_f = tx_ex.submit(_tcp_send_all, socks[nxt_r], send_b)
                        _tcp_recv_into(socks[prv_r], rx_b)
                        tx_f.result()
                        chunks[recv_idx] = bytes(rx_b)
                        cur_send_idx = recv_idx
                joined = b"".join(c for c in chunks if c is not None)
                out_t = _bytes_to_bf16(joined, tot_r)
            else:
                # 12-node full-duplex ring reduce-scatterv with real Apple M6 Metal GPU AIR add folds!
                nxt_r, prv_r = (my_r + 1) % ws, (my_r - 1) % ws
                cur_idx = (my_r - 1) % ws
                with allow_compiler_frontend():
                    cur_t = x_local[offs[cur_idx] : offs[cur_idx] + sh_rows[cur_idx]].contiguous()
                with ThreadPoolExecutor(max_workers=1) as tx_ex:
                    for _step in range(ws - 1):
                        recv_idx = (cur_idx - 1) % ws
                        send_b = _tensor_to_bytes(cur_t)
                        rx_b = bytearray(sh_rows[recv_idx] * row_b)
                        tx_f = tx_ex.submit(_tcp_send_all, socks[nxt_r], send_b)
                        _tcp_recv_into(socks[prv_r], rx_b)
                        tx_f.result()
                        rx_t = _bytes_to_bf16(rx_b, sh_rows[recv_idx])
                        with allow_compiler_frontend():
                            loc_sl = x_local[offs[recv_idx] : offs[recv_idx] + sh_rows[recv_idx]].contiguous()
                        cur_t = add_execs[sh_rows[recv_idx]].run(loc_sl, rx_t)
                        cur_idx = recv_idx
                out_t = cur_t
            dt_us = (time.perf_counter() - tw0) * 1e6
            return dt_us, dt_us

        for _ in range(2):
            _run_step()
        g_us, w_us = [], []
        for _ in range(max(1, int(trials))):
            gu, wu = _run_step()
            g_us.append(gu)
            w_us.append(wu)
        with allow_compiler_frontend():
            score = _collective_score(out_t, mode, my_r, sh_rows or (rows,)*ws, relays, tot_r, cols, 1000)
        ok = score.get("reduction_verified", True)
        return {
            "ok": bool(ok),
            "mode": mode,
            "rank": my_r,
            "world_size": ws,
            "is_relay": bool(mode == DistMode.PACKED_TREE_RELAY and is_relay),
            "relay_active": bool(mode == DistMode.PACKED_TREE_RELAY and is_relay and ok),
            "relay_rx_bytes": int(tot_r * row_b) if (mode == DistMode.PACKED_TREE_RELAY and is_relay) else 0,
            "local_compute_rows": 0 if (mode == DistMode.PACKED_TREE_RELAY and is_relay) else int(sh_rows[my_r] if my_r < len(sh_rows) else tot_r),
            **score,
            "gpu_us": [round(x, 3) for x in g_us],
            "wall_us": [round(x, 3) for x in w_us],
            "total_wire_bytes": int(tot_r * row_b),
            "error": "" if ok else "relay inactive or reduction outside rounding envelope",
        }
    except Exception as exc:
        return {"ok": False, "mode": mode, "rank": my_r, "world_size": ws, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        for s in socks.values():
            try:
                s.close()
            except Exception:
                pass
        for ex in add_execs.values():
            try:
                ex.close()
            except Exception:
                pass


def _discover_live_rdma_clique(pool: PoolKind, live_fabric_data: Mapping[str, Any]) -> list[tuple[int, str, str]]:
    """Return live PAIRED `/mesh0` RDMA clique as `[(node_id, host_id, ssh_host), ...]` from live mesh-stat."""
    stats = live_fabric_data.get("stats") or ()
    host_by_nid: dict[int, tuple[str, str]] = {}
    adj: dict[int, set[int]] = {}
    model_by_nid: dict[int, str] = {}
    tb5_ssh_fallback = {
        "studio-1": "mdots-Mac-Studio-ts",
        "studio-2": "mdots-Mac-Studio-2-ts",
        "studio-3": "mdots-Mac-Studio-3-ts",
        "m5ult2": "m5ult2-ts",
        "m4-mini": "Ms-Mac-mini-ts",
    }
    for st in stats:
        if not isinstance(st, dict) or not st.get("up"):
            continue
        nid = int(st.get("node") or 0)
        if nid <= 0:
            continue
        hid = str(st.get("host_id") or "")
        sh = str(st.get("ssh_host") or tb5_ssh_fallback.get(hid, hid))
        if hid and sh:
            host_by_nid[nid] = (hid, sh)
        for nd in (st.get("nodes") or ()):
            if isinstance(nd, dict) and nd.get("node") and nd.get("model"):
                model_by_nid[int(nd["node"])] = str(nd["model"])
        for p in (st.get("peers") or ()):
            if isinstance(p, dict) and str(p.get("phase") or "").upper() == "PAIRED" and int(p.get("node") or 0) > 0:
                pn = int(p["node"])
                adj.setdefault(nid, set()).add(pn)
                adj.setdefault(pn, set()).add(nid)
        smap = st.get("map") or {}
        for lk in (smap.get("links") or ()):
            if isinstance(lk, (list, tuple)) and len(lk) >= 2:
                a, b = int(lk[0]), int(lk[1])
                adj.setdefault(a, set()).add(b)
                adj.setdefault(b, set()).add(a)

    # Probe any TB5 nodes visible in map.nodes that weren't directly in fleet targets (e.g. studio-2, studio-3, m5ult2)
    if pool == PoolKind.TB5:
        missing = [h for h in ("studio-2", "studio-3", "m5ult2") if h not in {v[0] for v in host_by_nid.values()}]
        for hid in missing:
            sh = tb5_ssh_fallback[hid]
            res = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", sh, "~/mesh/rdma/mesh-stat 2>/dev/null || ~/mesh/rdma/.build/mesh-stat 2>/dev/null || echo '{}'"],
                capture_output=True, text=True, check=False, timeout=8,
            )
            try:
                d = json.loads(res.stdout.strip() or "{}")
                if d.get("up") and int(d.get("node") or 0) > 0:
                    host_by_nid[int(d["node"])] = (hid, sh)
            except Exception:
                pass

    # Find largest connected component of live reachable RDMA nodes
    visited: set[int] = set()
    best_comp: list[int] = []
    for nid in sorted(adj.keys()):
        if nid in visited or nid not in host_by_nid:
            continue
        comp, q = [], [nid]
        visited.add(nid)
        while q:
            u = q.pop(0)
            comp.append(u)
            for v in sorted(adj.get(u, ())):
                if v not in visited and v in host_by_nid:
                    visited.add(v)
                    q.append(v)
        if len(comp) > len(best_comp):
            best_comp = comp
    # Deterministic order: compute-heavy nodes first, Mac mini (Mac16,11 / m4-mini) last as natural switch rank
    best_comp.sort(key=lambda nid: (1 if ("mini" in host_by_nid[nid][0].lower() or "Mac16,11" in model_by_nid.get(nid, "")) else 0, host_by_nid[nid][0]))
    return [(nid, host_by_nid[nid][0], host_by_nid[nid][1]) for nid in best_comp]


_DIST_STAGE = f"~/mesh-pareto-dist-{uuid4().hex}"
_DIST_HOSTS: set[str] = set()


def cleanup_dist_stages() -> None:
    def cleanup(host: str) -> None:
        result = subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
                                 host, f"rm -rf {_DIST_STAGE}"], capture_output=True, text=True)
        if result.returncode:
            print(f"Stage cleanup on {host} failed {result.stderr}", file=sys.stderr)

    if _DIST_HOSTS:
        with ThreadPoolExecutor(max_workers=len(_DIST_HOSTS)) as workers:
            list(workers.map(cleanup, _DIST_HOSTS))
        _DIST_HOSTS.clear()


def _sync_stage_to_host(local_stage: Path, ssh_host: str) -> None:
    _DIST_HOSTS.add(ssh_host)
    subprocess.run(
        ["rsync", "-az", "--delete", "--exclude", "__pycache__", "--exclude", "*.pyc", f"{local_stage}/", f"{ssh_host}:{_DIST_STAGE}/"],
        capture_output=True, text=True, check=True, timeout=30,
    )


def _entry_from_dist_results(
    program_id: str,
    mode: DistMode,
    *,
    rows: int,
    cols: int,
    world_size: int,
    available_cluster_ranks: int,
    ranks: Sequence[Mapping[str, Any]],
    shard_rows: Sequence[int],
    relay_ranks: Sequence[int],
    require_persistent_icb: bool = True,
    error_override: str = "",
) -> ProgramCertEntry:
    from mesh_compiler.operation_types import TransportKind
    ok = (not error_override) and len(ranks) == world_size and all(bool(r.get("ok")) for r in ranks)
    comp_ranks = [r for r in ranks if not r.get("is_relay")]
    relay_rs = [r for r in ranks if r.get("is_relay")]
    accounting = _rank_accounting(ranks, 0.0 if mode == DistMode.VCOLL_ALLGATHERV else None)
    dist_mse = accounting["distortion_mse"]
    if not comp_ranks or any(r.get("distortion_mse") is None for r in comp_ranks):
        ok = False
        error_override = error_override or next((r.get("error") for r in ranks if r.get("error")), "missing collective measurement")
    relay_verified = bool(relay_rs) and all(bool(r.get("relay_active")) and int(r.get("relay_rx_bytes", 0)) > 0 and int(r.get("local_compute_rows", -1)) == 0 for r in relay_rs)
    if mode == DistMode.PACKED_TREE_RELAY and relay_ranks and not relay_verified:
        ok = False
        error_override = error_override or f"switch relay rank(s) {relay_ranks} failed relay_verified check"
    if ok and require_persistent_icb:
        for r in ranks:
            if r.get("active_transport") != TransportKind.PERSISTENT_ICB:
                ok = False
                error_override = f"rank {r.get('rank')} requires persistent_icb, got {r.get('active_transport')}"
                break

    n_trials = min((len(r.get("gpu_us") or ()) for r in ranks), default=0) if ok else 0
    if ok and (not n_trials or any(
        len(r.get(key) or ()) != n_trials or any(not math.isfinite(v) for v in r[key])
        for r in ranks for key in ("gpu_us", "wall_us")
    )):
        ok = False
        error_override = "Missing, non-finite, or mismatched rank trial timings"
    wire_bytes = int(rows) * int(cols) * 2
    samples: list[list[float]] = []
    compile_ms = accounting["cold_synthesis_ms"] if accounting["cold_synthesis_ms"] is not None else math.nan
    num_stages = max((int(r.get("num_stages", 1)) for r in ranks), default=1)
    eff_bw_vals: list[float] = []
    host_overhead_us: list[float] = []
    med_gpu_us = 0.0
    med_wall_us = 0.0
    if ok and n_trials > 0:
        gpu_max_t = [max(float(r["gpu_us"][i]) for r in ranks) for i in range(n_trials)]
        wall_max_t = [max(float(r["wall_us"][i]) for r in ranks) for i in range(n_trials)]
        med_gpu_us = sorted(gpu_max_t)[n_trials // 2]
        med_wall_us = sorted(wall_max_t)[n_trials // 2]
        for gu, wu in zip(gpu_max_t, wall_max_t):
            bw_gbs = (float(wire_bytes) / max(1e-3, gu)) / 1e3
            eff_bw_vals.append(bw_gbs)
            overhead = max(0.0, wu - gu)
            host_overhead_us.append(overhead)
            samples.append([
                gu / float(max(1, rows)),
                overhead,
                0.0,
                -bw_gbs / 100.0,
                0.0,
                0.0,
                -float(world_size) / float(max(1, available_cluster_ranks)),
                gu,
                math.nan,
                float(num_stages),
                compile_ms,
                dist_mse,
            ])
        moments = KVectorMoments.from_samples(samples, DEFAULT_AXES)
    else:
        zero = (0.0,) * len(DEFAULT_AXES)
        moments = KVectorMoments(DEFAULT_AXES, zero, (zero,) * len(zero), 0)

    err_msg = error_override or "; ".join(str(r.get("error")) for r in ranks if r.get("error"))
    return ProgramCertEntry(
        program_id=program_id,
        is_reference=True,
        topology=f"dist_{mode}",
        shape=(int(rows), int(cols), int(cols), int(cols), num_stages),
        codecs=("bf16",),
        requested_world_size=int(world_size),
        realized_world_size=int(world_size) if ok else 0,
        available_world_size=int(available_cluster_ranks),
        hw_utilization_frac=round(float(world_size) / float(max(1, available_cluster_ranks)), 4) if ok else 0.0,
        status="OK" if ok else "ERROR",
        error=err_msg,
        dispatch_count=num_stages,
        transient_bytes=wire_bytes,
        realized_snr_db=accounting["snr_db"],
        moments=moments,
        extra={
            "live_dist_executed": True,
            "mode": mode,
            "shard_rows": list(shard_rows),
            "relay_ranks": list(relay_ranks),
            "relay_verified": bool(relay_verified and ok),
            "vcoll_verified": ok and mode in (DistMode.VCOLL_ALLGATHERV, DistMode.VCOLL_REDUCESCATTERV) and len(set(shard_rows)) > 1,
            **accounting, "verification_mode": "exact_collective_algebra",
            "poison_pill_clean": bool(ok and all(r.get("poison_pill_clean") for r in comp_ranks)) if relay_ranks else None,
            "median_gpu_us": round(med_gpu_us, 3),
            "median_wall_us": round(med_wall_us, 3),
            "effective_bw_gbs": round(sorted(eff_bw_vals)[len(eff_bw_vals) // 2], 3) if eff_bw_vals else 0.0,
            "host_overhead_us": host_overhead_us,
            "rank_summaries": [
                {
                    "rank": r.get("rank"),
                    "node_id": r.get("node_id"),
                    "is_relay": r.get("is_relay"),
                    "relay_active": r.get("relay_active"),
                    "relay_rx_bytes": r.get("relay_rx_bytes"),
                    "snr_db": r.get("snr_db"), "distortion_mse": r.get("distortion_mse"),
                    "await_modes": r.get("await_modes"),
                    "stage_roles": r.get("stage_roles"),
                    **{key: r[key] for key in (
                        "active_transport", "timing_source", "prepare_us", "kick_to_gpu_us",
                        "host_overhead_us", "wall_us", "gpu_us",
                    ) if key in r},
                }
                for r in ranks
            ],
        },
    )


def _entry_from_tp_results(
    spec: Any, candidate: Any, *, ranks: Sequence[Mapping[str, Any]], available_cluster_ranks: int,
    peak_native_tf: float, peak_bf16_tf: float, peak_bw_gbs: float, standalone_gpu_us: float | None,
) -> ProgramCertEntry:
    from mesh_compiler.operation_types import TransportKind
    for rank in ranks:
        if rank.get("ok"):
            for key in ("weight_bytes", "encoded_act_bpe"):
                value = rank.get(key)
                if type(value) not in (int, float) or value < 0 or not math.isfinite(value):
                    raise ValueError(f"Successful TP rank {rank.get('node_id')} has missing or invalid {key}: {value!r}")
    expected = tuple(zip(candidate.participants, candidate.rank_shard_counts))
    actual = tuple((r.get("node_id"), r.get("K_r")) for r in ranks)
    n_trials = len(ranks[0].get("gpu_us", ())) if ranks else 0
    problems = [str(r["error"]) for r in ranks if r.get("error")]
    if actual != expected or sum(candidate.rank_shard_counts) != spec.d_in:
        problems.append(f"Expected rank shards {expected}, got {actual}, global K={spec.d_in}")
    if not n_trials or any(not r.get("ok") or r.get("active_transport") != TransportKind.PERSISTENT_ICB for r in ranks):
        problems.append("Every rank must complete a persistent ICB measurement")
    timing_keys = ("wall_us", "gpu_us", "host_overhead_us")
    if any(len(r.get(key, ())) != n_trials or any(
               not math.isfinite(v) or v < 0 or (key != "host_overhead_us" and v == 0) for v in r.get(key, ())
           )
           for key in timing_keys for r in ranks):
        problems.append("Missing, non-finite, or mismatched rank trial timings")
    contributors = [r for r in ranks if r.get("K_r", 0) > 0]
    accounting = _rank_accounting(ranks, spec.max_rel_rmse)
    if not contributors or any(r.get("distortion_mse") is None for r in contributors):
        problems.append("missing global contraction measurement")
    relay_ids = {int(r["node_id"]) for r in ranks if r.get("K_r") == 0 and r.get("relay_active") and r.get("relay_rx_bytes", 0) > 0}
    if relay_ids != set(candidate.relay_ranks):
        problems.append(f"Expected forwarding from relays {candidate.relay_ranks}, got {sorted(relay_ids)}")

    ok = not problems
    timing = {key: [max(float(r[key][i]) for r in ranks) for i in range(n_trials)] if ok else []
              for key in timing_keys}
    dispatch_count = max((int(r.get("dispatch_count", 0)) for r in ranks), default=0)
    compile_ms = accounting["cold_synthesis_ms"] if accounting["cold_synthesis_ms"] is not None else math.nan
    realized = len(candidate.compute_ranks) if ok else 0
    utilization = realized / available_cluster_ranks
    flops = 2 * spec.m * spec.d_in * spec.d_out
    payload_bytes = sum(int(r.get("payload_bytes", 0)) for r in ranks)
    weight_bpe = 8 * sum(r["weight_bytes"] for r in ranks) / (spec.d_in * spec.d_out) if ok else None
    engines = [r.get("selected_engine_peaks", {}) for r in contributors]
    peak = sum(sum(e.values()) for e in engines)
    physical = sum(r["physical_macs"] for r in contributors) if all(r.get("physical_macs") is not None for r in contributors) else None
    samples = []
    for gpu_us, host_us in zip(timing["gpu_us"], timing["host_overhead_us"]):
        tflops = flops / max(gpu_us, 1e-6) / 1e6
        # The fused timing bounds exposed communication by the whole device span.
        samples.append([
            gpu_us / spec.m, host_us, -tflops,
            -(payload_bytes / max(gpu_us, 1e-6) / 1e3) / peak_bw_gbs,
            -tflops / peak_native_tf, -flops / max(1, payload_bytes),
            -utilization * (standalone_gpu_us / max(gpu_us, 1e-6) if standalone_gpu_us else 1.0),
            1.0, weight_bpe,
            float(dispatch_count), compile_ms, accounting["distortion_mse"],
        ])
    medians = {f"median_{key}": sorted(values)[len(values) // 2] if values else None for key, values in timing.items()}
    zero = (0.0,) * len(DEFAULT_AXES)
    moments = KVectorMoments.from_samples(samples, DEFAULT_AXES) if ok else KVectorMoments(DEFAULT_AXES, zero, (zero,) * len(zero), 0)
    return ProgramCertEntry(
        spec.program_id, spec.is_reference, spec.topology,
        (spec.m, spec.d_in, spec.d_out, spec.d_hidden), spec.codecs,
        spec.world_size, available_cluster_ranks, realized, utilization, dispatch_count,
        max((int(r.get("transient_bytes", 0)) for r in ranks), default=0), accounting["snr_db"],
        moments, status="OK" if ok else "ERROR", error=" | ".join(problems),
        extra={
            **asdict(candidate), "weight_bpe": weight_bpe, "effective_bpe": weight_bpe, "requested_world_size": spec.world_size,
            "encoded_act_bpe": sum(r["encoded_act_bpe"] * r["K_r"] for r in contributors) / spec.d_in if ok else None,
            "physical_macs": physical,
            "physical_mma_util": -moments.mean[2] * 2 * physical / (flops * peak) if ok and peak and physical is not None else None,
            "pct_bf16_ref": -moments.mean[2] / peak_bf16_tf if ok and peak_bf16_tf else None,
            "live_multi_gpu_ranks": len(ranks) if ok else sum(bool(r.get("ok")) for r in ranks),
            "live_dist_executed": any("active_transport" in r for r in ranks), **accounting,
            "verification_mode": "same_representation_autobisection", "refinement_codec": "dyadic_q50_i128",
            "relay_verified": bool(relay_ids) and ok,
            "rank_summaries": list(ranks), "exposed_comm_frac_is_upper_bound": True,
            **timing, **medians,
        },
    )


def run_live_metal_tp_suite(
    specs: Sequence[Any], *, fabric_data: Mapping[str, Any], local_stage: Path, trials: int,
    available_cluster_ranks: int, resolve_codec: Callable[[str], Any], standalone_gpu_us: float | None,
    on_result: Callable[[ProgramCertEntry], None] | None = None,
    remote_checkout: str = "",
) -> list[ProgramCertEntry]:
    """Run the best solved placement for each feasible compute/relay capability mix."""
    from dataclasses import replace
    from uuid import uuid4
    from mesh_compiler.hardware_model import HwOperand
    from mesh_compiler.fabric_flow_ir import InterconnectFabric, Placement, solve_tp_rank_candidates

    stats = [st for st in fabric_data.get("stats", ()) if st.get("up")]
    hosts = {int(st["node"]): str(st["ssh_host"]) for st in stats if st.get("node") and st.get("ssh_host")}
    if not specs or len(hosts) < 2:
        return []
    fabric = InterconnectFabric.from_live_cluster_stats(stats, node_models=fabric_data.get("node_models"))
    parts = tuple(Placement(nid) for nid in hosts if nid in fabric.node_arches)
    widths = {spec.world_size for spec in specs}
    base = specs[0]
    candidates = solve_tp_rank_candidates(
        m=base.m, n=base.d_out, k=base.d_in, codec_expr=resolve_codec(base.codecs[0]),
        fabric=fabric, participants=parts, requested_world_sizes=tuple(widths),
    )
    if not candidates:
        return []

    sync_errors = {}
    if not remote_checkout:
        used_hosts = sorted({hosts[nid] for candidate in candidates for nid in candidate.participants})
        with ThreadPoolExecutor(max_workers=len(used_hosts)) as pool:
            for future in as_completed(pending := {pool.submit(_sync_stage_to_host, local_stage, host): host for host in used_hosts}):
                try:
                    future.result()
                except (OSError, subprocess.SubprocessError) as exc:
                    sync_errors[pending[future]] = str(exc)

    def run_rank(rank: int, host: str, cmd: str) -> dict[str, Any]:
        try:
            result = subprocess.run(
                ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, cmd],
                capture_output=True, text=True, check=False, timeout=120,
            )
            for line in reversed(result.stdout.splitlines()):
                if line.startswith("{"):
                    return dict(json.loads(line))
            raise RuntimeError(f"SSH exit {result.returncode}: {(result.stderr or result.stdout)[-500:]}")
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            return {"rank": rank, "ok": False, "error": f"{host}: {exc}"}

    candidate_records = [asdict(c) for c in candidates]
    measured = []
    for candidate in candidates:
        width = len(candidate.participants)
        spec = next(s for s in specs if s.world_size == width)
        payload = shlex.quote(json.dumps({
            "spec": spec.to_canonical_dict(), "candidate": asdict(candidate), "candidates": candidate_records,
        }))
        comm_id = f"tp_{uuid4().hex}"
        cmd = (
            f"cd {remote_checkout or _DIST_STAGE} && "
            "PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=compiler:bin ~/.venv-mesh-uv/bin/python "
            f"bin/mesh-pareto-certify.py dist-worker --backend metal --mode tp_linear --tp-plan {payload} "
            f"--comm-id {comm_id} --trials {trials}"
        )
        rank_hosts = [hosts[nid] for nid in candidate.participants]
        errors = [{"ok": False, "error": f"{host}: {sync_errors[host]}"} for host in rank_hosts if host in sync_errors]
        if errors:
            ranks = errors
        else:
            with ThreadPoolExecutor(max_workers=width) as pool:
                ranks = list(pool.map(lambda pair: run_rank(pair[0], pair[1], f"{cmd} --rank {pair[0]}"), enumerate(rank_hosts)))
        arches = [fabric.node_arches[nid] for nid in candidate.compute_ranks]
        entry = _entry_from_tp_results(
            spec, candidate, ranks=ranks, available_cluster_ranks=available_cluster_ranks,
            peak_native_tf=sum(a.peak_native_mma_tflops()[0] for a in arches),
            peak_bf16_tf=sum(a.mma_tflops(HwOperand.BF16) for a in arches), peak_bw_gbs=sum(a.total_dram_bw_gbs for a in arches),
            standalone_gpu_us=standalone_gpu_us,
        )
        if on_result:
            on_result(entry)
        measured.append((candidate, entry))
    comparisons = [
        {**asdict(candidate), "status": entry.status, "error": entry.error,
         **{key: entry.extra[key] for key in ("median_gpu_us", "median_wall_us", "median_host_overhead_us", "snr_db")}}
        for candidate, entry in measured
    ]
    entries = []
    for width in sorted({entry.requested_world_size for _, entry in measured}):
        group = sorted(((c, e) for c, e in measured if len(c.participants) == width),
                       key=lambda pair: (pair[1].status != "OK", pair[0].cost_vector_us))
        selected, entry = group[0]
        full = next((c for c, e in group if len(c.compute_ranks) == width), None)
        def record(candidate):
            return next((r for r in comparisons if candidate and r["participants"] == candidate.participants
                         and r["rank_shard_counts"] == candidate.rank_shard_counts), None)
        entries.append(replace(entry, extra={**entry.extra, "candidate_comparisons": comparisons,
                                             "selected_placement": record(selected), "full_compute_placement": record(full)}))
    return entries


def _run_ssh_metal_collective(
    program_id: str,
    mode: DistMode,
    *,
    clique: Sequence[tuple[int, str, str]],
    rows: int,
    cols: int,
    shard_rows: Sequence[int],
    relay_ranks: Sequence[int],
    trials: int,
    available_cluster_ranks: int,
    wire_codec: str = "bf16",
    remote_checkout: str = "",
) -> ProgramCertEntry:
    ws = len(clique)
    comm_id = f"p3_{program_id}_{os.getpid()}_{int(time.time() * 1000) % 100000}"
    sh_csv = ",".join(str(int(x)) for x in shard_rows)
    rel_csv = ",".join(str(int(x)) for x in relay_ranks)

    def _run_one(rank_i: int, ssh_host: str) -> dict[str, Any]:
        cmd = (
            f"cd {remote_checkout or _DIST_STAGE} && "
            "PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=compiler:bin ~/.venv-mesh-uv/bin/python "
            f"bin/mesh-pareto-certify.py dist-worker --backend metal --mode {shlex.quote(mode)} "
            f"--rank {rank_i} --world-size {ws} --comm-id {shlex.quote(comm_id)} "
            f"--rows {int(rows)} --cols {int(cols)} --shard-rows {shlex.quote(sh_csv)} "
            f"--relay-ranks {shlex.quote(rel_csv)} --wire-codec {shlex.quote(wire_codec)} --trials {int(trials)}"
        )
        res = subprocess.run(
            ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", ssh_host, cmd],
            capture_output=True, text=True, check=False, timeout=90,
        )
        for line in reversed(res.stdout.splitlines()):
            s = line.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    return dict(json.loads(s))
                except Exception:
                    pass
        return {
            "ok": False,
            "mode": mode,
            "rank": rank_i,
            "world_size": ws,
            "error": f"ssh {ssh_host} rc={res.returncode}: {(res.stderr or res.stdout)[-300:]}",
        }

    ranks_out: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=ws) as ex:
        futs = {ex.submit(_run_one, i, sh): i for i, (_nid, _hid, sh) in enumerate(clique)}
        for fut in as_completed(futs):
            ranks_out.append(fut.result())
    ranks_out.sort(key=lambda d: int(d.get("rank", 0)))
    return _entry_from_dist_results(
        program_id,
        mode,
        rows=rows,
        cols=cols,
        world_size=ws,
        available_cluster_ranks=available_cluster_ranks,
        ranks=ranks_out,
        shard_rows=shard_rows,
        relay_ranks=relay_ranks,
    )


def _run_ssh_metal_tcp_collective(
    program_id: str,
    mode: DistMode,
    *,
    nodes: Sequence[tuple[str, str, str]],  # (host_id, ssh_host, ipv4)
    rows: int,
    cols: int,
    shard_rows: Sequence[int],
    relay_ranks: Sequence[int],
    base_port: int,
    trials: int,
    available_cluster_ranks: int,
) -> ProgramCertEntry:
    ws = len(nodes)
    sh_csv = ",".join(str(int(x)) for x in shard_rows)
    rel_csv = ",".join(str(int(x)) for x in relay_ranks)
    addr_csv = ",".join(ip for _hid, _sh, ip in nodes)

    def _run_one(rank_i: int, ssh_host: str) -> dict[str, Any]:
        cmd = (
            f"cd {_DIST_STAGE} && PYTHONPATH=compiler:bin ~/.venv-mesh-uv/bin/python "
            f"bin/mesh-pareto-certify.py dist-worker --backend metal_tcp --mode {shlex.quote(mode)} "
            f"--rank {rank_i} --world-size {ws} --rows {int(rows)} --cols {int(cols)} "
            f"--shard-rows {shlex.quote(sh_csv)} --relay-ranks {shlex.quote(rel_csv)} "
            f"--peer-addrs {shlex.quote(addr_csv)} --base-port {int(base_port)} --trials {int(trials)}"
        )
        res = subprocess.run(
            ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", ssh_host, cmd],
            capture_output=True, text=True, check=False, timeout=120,
        )
        for line in reversed(res.stdout.splitlines()):
            s = line.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    return dict(json.loads(s))
                except Exception:
                    pass
        return {
            "ok": False,
            "mode": mode,
            "rank": rank_i,
            "world_size": ws,
            "error": f"ssh {ssh_host} rc={res.returncode}: {(res.stderr or res.stdout)[-300:]}",
        }

    ranks_out: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=ws) as ex:
        futs = {ex.submit(_run_one, i, sh): i for i, (_hid, sh, _ip) in enumerate(nodes)}
        for fut in as_completed(futs):
            ranks_out.append(fut.result())
    ranks_out.sort(key=lambda d: int(d.get("rank", 0)))
    return _entry_from_dist_results(
        program_id,
        mode,
        rows=rows,
        cols=cols,
        world_size=ws,
        available_cluster_ranks=available_cluster_ranks,
        ranks=ranks_out,
        require_persistent_icb=False,
        shard_rows=shard_rows,
        relay_ranks=relay_ranks,
    )


def _discover_m6_cluster_tcp_nodes(repo_root: Path | None) -> list[tuple[str, str, str]]:
    """Return all live M6 nodes `[(host_id, ssh_host, en1_ipv4), ...]` strictly from roster (fail-closed)."""
    if repo_root is None:
        raise RuntimeError("M6 cluster discovery requires repo_root pointing to etc/fleet-ops-roster.json")
    rp = repo_root / "etc" / "fleet-ops-roster.json"
    if not rp.exists():
        raise RuntimeError(f"M6 cluster roster missing at {rp}")
    try:
        roster = json.loads(rp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Failed to read/parse M6 cluster roster {rp}: {exc}") from exc
    hosts: list[tuple[str, str]] = []
    for nd in roster.get("nodes") or ():
        nid_s = str(nd.get("id", "")).strip()
        ssh_s = str(nd.get("ssh", "")).strip()
        if nid_s.startswith("m6v"):
            if not ssh_s:
                raise RuntimeError(f"M6 cluster host {nid_s!r} in roster {rp} is missing required 'ssh' target")
            hosts.append((nid_s, ssh_s))
    if not hosts:
        raise RuntimeError(f"M6 cluster roster {rp} contains zero m6v* nodes")

    def _probe_ip(item: tuple[str, str]) -> tuple[str, str, str]:
        hid, sh = item
        res = subprocess.run(
            ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", sh, "ipconfig getifaddr en1"],
            capture_output=True, text=True, check=False, timeout=8,
        )
        ip = res.stdout.strip()
        if res.returncode != 0 or not ip:
            raise RuntimeError(
                f"M6 node {hid} ({sh}) en1 IPv4 probe failed (rc={res.returncode}, stderr={res.stderr.strip()!r})"
            )
        return (hid, sh, ip)

    with ThreadPoolExecutor(max_workers=min(12, max(1, len(hosts)))) as ex:
        return list(ex.map(_probe_ip, hosts))


def run_live_distributed_suite(
    pool: PoolKind,
    *,
    live_fabric_data: Mapping[str, Any],
    local_stage: Path,
    trials: int,
    available_cluster_ranks: int,
    sm120_ssh_host: str = "ws-1",
    sm120_python: str = "/home/user/vllm/.venv/bin/python",
    sm120_hosts: Sequence[str] = (),
    repo_root: Path | None = None,
    on_result: Callable[[ProgramCertEntry], None] | None = None,
    remote_checkout: str = "",
) -> list[ProgramCertEntry]:
    """Run mandatory live multi-node / multi-GPU Point-3 ridgeline anchors on real hardware."""
    entries: list[ProgramCertEntry] = []

    def record(entry: ProgramCertEntry) -> None:
        entries.append(entry)
        if on_result:
            on_result(entry)

    if pool == PoolKind.SM120:
        hosts_sm = tuple(sorted(set(sm120_hosts))) if sm120_hosts else (sm120_ssh_host,)
        nic_rails = list(live_fabric_data.get("nic_rails") or ())
        if len(hosts_sm) >= 2 and nic_rails:
            h0, h1 = hosts_sm[0], hosts_sm[1]
            with ThreadPoolExecutor(max_workers=2) as sex:
                list(sex.map(lambda h: _sync_stage_to_host(local_stage, h), (h0, h1)))
            # Copy compiled libsm120_*.so into stage on h0, and stream from h0 -> h1 via controller SSH
            subprocess.run(
                ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", h0, f"cp -f ~/mesh/compiler/mesh_compiler/csrc/libsm120_*.so {_DIST_STAGE}/compiler/mesh_compiler/csrc/"],
                capture_output=True, text=True, check=False, timeout=15,
            )
            tar_pull = subprocess.run(
                ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", h0, "tar -C ~/mesh/compiler/mesh_compiler/csrc -cf - libsm120_ep_ipc.so libsm120_ops.so"],
                capture_output=True, check=False, timeout=20,
            )
            if tar_pull.returncode == 0 and tar_pull.stdout:
                subprocess.run(
                    ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", h1, f"mkdir -p {_DIST_STAGE}/compiler/mesh_compiler/csrc && tar -C {_DIST_STAGE}/compiler/mesh_compiler/csrc -xf -"],
                    input=tar_pull.stdout, capture_output=True, check=False, timeout=20,
                )
            loc_ips_h0 = ",".join(str(r["local_ip"]) for r in nic_rails)
            peer_ips_h0 = ",".join(str(r["peer_ip"]) for r in nic_rails)
            port_base0 = 29100 + (os.getpid() % 500) * 16
            for idx_m, (pid, mode, rows, cols, sh_rows, rels) in enumerate((
                ("ref_dist_vcoll_allgatherv", DistMode.VCOLL_ALLGATHERV, 128, 2048, (23, 41, 19, 45), ()),
                ("ref_dist_vcoll_reducescatterv", DistMode.VCOLL_REDUCESCATTERV, 128, 2048, (23, 41, 19, 45), ()),
                ("ref_dist_packed_tree_relay_4n", DistMode.PACKED_TREE_RELAY, 128, 2048, (128, 0, 128, 128), (1,)),
            )):
                sh_csv = ",".join(str(x) for x in sh_rows)
                rel_csv = ",".join(str(x) for x in rels)
                p_base = port_base0 + idx_m * 16

                def _run_sm_host(h_idx: int, ssh_h: str, l_ips: str, p_ips: str) -> dict[str, Any]:
                    cmd = (
                        f"cd {_DIST_STAGE} && PYTHONPATH=compiler:bin {shlex.quote(sm120_python)} "
                        f"bin/mesh-pareto-certify.py dist-worker --backend sm120_4gpu --host-idx {h_idx} "
                        f"--mode {shlex.quote(mode)} --rows {rows} --cols {cols} "
                        f"--shard-rows {shlex.quote(sh_csv)} --relay-ranks {shlex.quote(rel_csv)} "
                        f"--local-ips {shlex.quote(l_ips)} --peer-ips {shlex.quote(p_ips)} "
                        f"--base-port {p_base} --trials {int(trials)}"
                    )
                    res = subprocess.run(
                        ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", ssh_h, cmd],
                        capture_output=True, text=True, check=False, timeout=120,
                    )
                    for line in reversed(res.stdout.splitlines()):
                        s = line.strip()
                        if s.startswith("{") and s.endswith("}"):
                            try:
                                return dict(json.loads(s))
                            except Exception:
                                pass
                    return {"ok": False, "ranks": [], "error": f"ssh {ssh_h} rc={res.returncode}: {(res.stderr or res.stdout)[-300:]}"}

                with ThreadPoolExecutor(max_workers=2) as ex:
                    f0 = ex.submit(_run_sm_host, 0, h0, loc_ips_h0, peer_ips_h0)
                    f1 = ex.submit(_run_sm_host, 1, h1, peer_ips_h0, loc_ips_h0)
                    r0_d, r1_d = f0.result(), f1.result()
                all_ranks = sorted(list(r0_d.get("ranks") or ()) + list(r1_d.get("ranks") or ()), key=lambda d: int(d.get("rank", 0)))
                err_s = "; ".join(e for e in (str(r0_d.get("error") or ""), str(r1_d.get("error") or "")) if e)
                record(
                    _entry_from_dist_results(
                        pid, mode, rows=rows, cols=cols, world_size=4,
                        available_cluster_ranks=available_cluster_ranks,
                        ranks=all_ranks, shard_rows=sh_rows, relay_ranks=rels,
                        require_persistent_icb=False,
                        error_override=err_s,
                    )
                )
            return entries

        _sync_stage_to_host(local_stage, sm120_ssh_host)
        subprocess.run(
            ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", sm120_ssh_host, f"cp -f ~/mesh/compiler/mesh_compiler/csrc/libsm120_*.so {_DIST_STAGE}/compiler/mesh_compiler/csrc/"],
            capture_output=True, text=True, check=False, timeout=15,
        )
        for pid, mode, rows, cols, sh_rows, rels in (
            ("ref_dist_vcoll_allgatherv", DistMode.VCOLL_ALLGATHERV, 128, 2048, (47, 81), ()),
            ("ref_dist_vcoll_reducescatterv", DistMode.VCOLL_REDUCESCATTERV, 128, 2048, (47, 81), ()),
            ("ref_dist_packed_tree_relay", DistMode.PACKED_TREE_RELAY, 128, 2048, (128, 0), (1,)),
        ):
            sh_csv = ",".join(str(x) for x in sh_rows)
            cmd = (
                f"cd {_DIST_STAGE} && PYTHONPATH=compiler:bin {shlex.quote(sm120_python)} "
                f"bin/mesh-pareto-certify.py dist-worker --backend sm120 --mode {shlex.quote(mode)} "
                f"--rows {rows} --cols {cols} --shard-rows {shlex.quote(sh_csv)} --trials {int(trials)}"
            )
            res = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", sm120_ssh_host, cmd],
                capture_output=True, text=True, check=False, timeout=90,
            )
            parsed: dict[str, Any] | None = None
            for line in reversed(res.stdout.splitlines()):
                s = line.strip()
                if s.startswith("{") and s.endswith("}"):
                    try:
                        parsed = dict(json.loads(s))
                        break
                    except Exception:
                        pass
            if parsed is None:
                record(
                    _entry_from_dist_results(
                        pid, mode, rows=rows, cols=cols, world_size=2,
                        available_cluster_ranks=available_cluster_ranks,
                        ranks=[], shard_rows=sh_rows, relay_ranks=rels,
                        require_persistent_icb=False,
                        error_override=f"sm120 dist-worker failed rc={res.returncode}: {(res.stderr or res.stdout)[-300:]}",
                    )
                )
            else:
                record(
                    _entry_from_dist_results(
                        pid, mode, rows=rows, cols=cols, world_size=2,
                        available_cluster_ranks=available_cluster_ranks,
                        ranks=list(parsed.get("ranks") or ()),
                        shard_rows=sh_rows, relay_ranks=rels,
                        require_persistent_icb=False,
                        error_override=str(parsed.get("error") or ""),
                    )
                )
        return entries

    if pool == PoolKind.M6:
        # Run live 12/12 M6 Metal GPU + TCP collectives across all 12 M6 Mac minis, PLUS /mesh0 RDMA clique if paired.
        m6_nodes = _discover_m6_cluster_tcp_nodes(repo_root)
        if len(m6_nodes) >= 4:
            with ThreadPoolExecutor(max_workers=len(m6_nodes)) as ex:
                list(ex.map(lambda item: _sync_stage_to_host(local_stage, item[1]), m6_nodes))
            w_m6 = len(m6_nodes)
            ragged_m6 = (17, 23, 19, 29, 13, 31, 11, 27, 15, 21, 25, 9) if w_m6 == 12 else tuple(17 + (i % 5) * 4 for i in range(w_m6))
            p_m6_base = 29400 + (os.getpid() % 100) * 180
            record(
                _run_ssh_metal_tcp_collective(
                    f"ref_dist_packed_tree_relay_{w_m6}n", DistMode.PACKED_TREE_RELAY,
                    nodes=m6_nodes, rows=128, cols=2048,
                    shard_rows=tuple(0 if i == w_m6 - 1 else 128 for i in range(w_m6)),
                    relay_ranks=(w_m6 - 1,), base_port=p_m6_base, trials=trials,
                    available_cluster_ranks=available_cluster_ranks,
                )
            )
            record(
                _run_ssh_metal_tcp_collective(
                    "ref_dist_vcoll_allgatherv", DistMode.VCOLL_ALLGATHERV,
                    nodes=m6_nodes, rows=sum(ragged_m6), cols=2048,
                    shard_rows=ragged_m6, relay_ranks=(), base_port=p_m6_base + 160, trials=trials,
                    available_cluster_ranks=available_cluster_ranks,
                )
            )
            record(
                _run_ssh_metal_tcp_collective(
                    "ref_dist_vcoll_reducescatterv", DistMode.VCOLL_REDUCESCATTERV,
                    nodes=m6_nodes, rows=sum(ragged_m6), cols=2048,
                    shard_rows=ragged_m6, relay_ranks=(), base_port=p_m6_base + 320, trials=trials,
                    available_cluster_ranks=available_cluster_ranks,
                )
            )
            # Also verify live /mesh0 direct-nhi RDMA pair if present
            rdma_clique = _discover_live_rdma_clique(pool, live_fabric_data)
            if len(rdma_clique) >= 2:
                w_r = len(rdma_clique)
                ragged_r = (47, 81) if w_r == 2 else tuple(37 + 6 * i for i in range(w_r))
                record(
                    _run_ssh_metal_collective(
                        "ref_dist_rdma_vcoll_allgatherv", DistMode.VCOLL_ALLGATHERV,
                        clique=rdma_clique, rows=sum(ragged_r), cols=2048,
                        shard_rows=ragged_r, relay_ranks=(), trials=trials,
                        available_cluster_ranks=available_cluster_ranks,
                    )
                )
            return entries

    clique = _discover_live_rdma_clique(pool, live_fabric_data)
    if len(clique) < 2:
        record(
            _entry_from_dist_results(
                "ref_dist_vcoll_allgatherv", DistMode.VCOLL_ALLGATHERV, rows=128, cols=2048, world_size=2,
                available_cluster_ranks=available_cluster_ranks, ranks=[], shard_rows=(47, 81), relay_ranks=(),
                error_override=f"pool={pool} has <2 live PAIRED /mesh0 RDMA nodes (found {len(clique)})",
            )
        )
        return entries

    if not remote_checkout:
        with ThreadPoolExecutor(max_workers=len(clique)) as ex:
            list(ex.map(lambda item: _sync_stage_to_host(local_stage, item[2]), clique))

    if pool == PoolKind.TB5:
        by_hid = {hid: item for item in clique for hid in (item[1],)}
        # 1) 3-node m5ult2 <-> m4-mini (s_r=0 switch relay!) <-> studio-2
        if all(h in by_hid for h in ("m5ult2", "m4-mini", "studio-2")):
            c3 = [by_hid["m5ult2"], by_hid["m4-mini"], by_hid["studio-2"]]
            record(
                _run_ssh_metal_collective(
                    "ref_dist_packed_tree_relay_3n", DistMode.PACKED_TREE_RELAY,
                    clique=c3, rows=128, cols=2048, shard_rows=(128, 0, 128), relay_ranks=(1,),
                    trials=trials, available_cluster_ranks=available_cluster_ranks, remote_checkout=remote_checkout,
                )
            )
        # 2) Full live TB5 clique packed_tree_allreduce with m4-mini as s_r=0 switch relay
        if len(clique) >= 3:
            relay_idx = [i for i, (_nid, hid, _sh) in enumerate(clique) if "mini" in hid.lower()] or [len(clique) - 1]
            sh_tree = tuple(0 if i in relay_idx else 128 for i in range(len(clique)))
            record(
                _run_ssh_metal_collective(
                    f"ref_dist_packed_tree_relay_{len(clique)}n", DistMode.PACKED_TREE_RELAY,
                    clique=clique, rows=128, cols=2048, shard_rows=sh_tree, relay_ranks=tuple(relay_idx),
                    trials=trials, available_cluster_ranks=available_cluster_ranks, remote_checkout=remote_checkout,
                )
            )
        # 3 & 4) Live ragged v-collectives across full TB5 clique (non-uniform, non-divisible!)
        w_tb5 = len(clique)
        ragged_tb5 = (59, 59, 59, 59, 20) if w_tb5 == 5 else tuple([59] * (w_tb5 - 1) + [20])
        record(
            _run_ssh_metal_collective(
                "ref_dist_vcoll_allgatherv", DistMode.VCOLL_ALLGATHERV,
                clique=clique, rows=sum(ragged_tb5), cols=2048, shard_rows=ragged_tb5, relay_ranks=(),
                trials=trials, available_cluster_ranks=available_cluster_ranks, remote_checkout=remote_checkout,
            )
        )
        record(
            _run_ssh_metal_collective(
                "ref_dist_vcoll_reducescatterv", DistMode.VCOLL_REDUCESCATTERV,
                clique=clique, rows=sum(ragged_tb5), cols=2048, shard_rows=ragged_tb5, relay_ranks=(),
                trials=trials, available_cluster_ranks=available_cluster_ranks, remote_checkout=remote_checkout,
            )
        )
    else:
        w_m = len(clique)
        ragged_m = (47, 81) if w_m == 2 else tuple([37 + 6 * i for i in range(w_m)])
        record(
            _run_ssh_metal_collective(
                "ref_dist_vcoll_allgatherv", DistMode.VCOLL_ALLGATHERV,
                clique=clique, rows=sum(ragged_m), cols=2048, shard_rows=ragged_m, relay_ranks=(),
                trials=trials, available_cluster_ranks=available_cluster_ranks,
            )
        )
        record(
            _run_ssh_metal_collective(
                "ref_dist_vcoll_reducescatterv", DistMode.VCOLL_REDUCESCATTERV,
                clique=clique, rows=sum(ragged_m), cols=2048, shard_rows=ragged_m, relay_ranks=(),
                trials=trials, available_cluster_ranks=available_cluster_ranks,
            )
        )
        if w_m >= 3:
            record(
                _run_ssh_metal_collective(
                    f"ref_dist_packed_tree_relay_{w_m}n", DistMode.PACKED_TREE_RELAY,
                    clique=clique, rows=128, cols=2048, shard_rows=tuple(0 if i == w_m - 1 else 128 for i in range(w_m)),
                    relay_ranks=(w_m - 1,), trials=trials, available_cluster_ranks=available_cluster_ranks,
                )
            )
    return entries
