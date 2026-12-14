# SPDX-License-Identifier: Apache-2.0
"""Thin declarative DeepSeek-V4.1-Flash graph specification lowered via fx_lower -> SolvedTileGraph.

Per SPEC-05, this module is a pure declarative graph specification (NOT an imperative model runner
inside ``mesh_compiler``). It targets CUDA SM 120 exclusively and never inserts silent fallbacks.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.fx as fx
import torch.nn.functional as F

from mesh_compiler.basis_gauge_types import IdentityBasis, IndirectMode, UnitGauge
from mesh_compiler.codec_algebra import (
    ATOM_FP4_E2M1,
    ATOM_WIRE_BF16,
    CodecExpr,
    DataDomain,
    KVCacheCodec,
    TensorMoments,
)
from mesh_compiler.codec_optimizer import (
    LayerCodecSpec,
    apply_sensitivity_floors,
    compute_depthwise_sensitivity,
)
from mesh_compiler.contract_ir import IndexGatherSpec
from mesh_compiler.fx_lower import annotate_mesh_ir_with_tile_programs, lift_fx_to_mesh_ir
from mesh_compiler.graph_lowering_dp import (
    HAD64_BF16_STATE,
    HAD64_FP8_STATE,
    HAD64_I8_STATE,
    PhysicalEdgeRepr,
    STD_BF16_STATE,
    STD_FP4_STATE,
    STD_FP8_STATE,
    SolvedTileGraph,
    compile_to_solved_tile_graph,
)
from mesh_compiler.hardware_model import NodeArch, RTX_5090_NODE, get_node_arch
from mesh_compiler.numerics_ir import MeshIRGraph
from mesh_compiler.page_table_ir import PersistentStatePort
from mesh_compiler.tile_monoid_ir import IndirectTileDomain, RaggedExtent


class _DeclarativeMeshOp:
    """Callable FX op marker lifted by ``fx_lower`` (never executed eagerly)."""

    def __init__(self, qualified_name: str) -> None:
        self._qualified_op_name = qualified_name
        self.__name__ = qualified_name

    def name(self) -> str:
        return self._qualified_op_name

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(
            f"TODO: {self._qualified_op_name} is a declarative MeshIR FX op; "
            "compile via fx_lower -> SolvedTileGraph -> CompiledSM120MeshGraph on SM 120."
        )


_OP_RMS_NORM = _DeclarativeMeshOp("mesh::rms_norm")
_OP_PAGED_MIXED_ATTENTION = _DeclarativeMeshOp("mesh::paged_mixed_attention")


@dataclass(frozen=True)
class _TensorMeta:
    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device


@dataclass(frozen=True)
class DeepSeekV41FlashConfig:
    """Architectural specification for DeepSeek-V4.1-Flash-1017 (748B total, 40L Enc-Dec)."""

    vocab_size: int = 129_280
    hidden_size: int = 5_120
    num_encoder_layers: int = 20
    num_decoder_layers: int = 20
    num_q_heads: int = 32
    num_kv_heads: int = 1
    d_k: int = 192
    d_v: int = 128
    page_size: int = 16
    kv_pool_producer_layers: tuple[int, ...] = (4, 9, 14, 19)
    csa2_index_heads: int = 32
    csa2_index_dim: int = 128
    csa2_topk: int = 64
    dense_ffn_dim: int = 16_384
    num_routed_experts: int = 512
    expert_ffn_dim: int = 1_792
    shared_ffn_dim: int = 1_792
    top_k: int = 10
    engram_layers: tuple[int, ...] = (2, 15, 22, 35)
    engram_num_heads: int = 8
    engram_dim: int = 1_280
    engram_vocab_slots_per_head: int = 4_785_156
    mhc_streams: int = 4
    mhc_dim: int = 256
    dspark_block_size: int = 8
    dspark_sub_block_size: int = 2
    dspark_topology: str = "block_recurrent"
    rmsnorm_eps: float = 1e-6
    is_synthetic_profile: bool = False

    def __post_init__(self) -> None:
        if self.num_encoder_layers < 1 or self.num_decoder_layers < 1:
            raise ValueError("Causal Encoder-Decoder requires >= 1 encoder and >= 1 decoder layer")
        if self.hidden_size <= 0 or (self.hidden_size % 64) != 0:
            raise ValueError(f"hidden_size must be a positive multiple of 64, got {self.hidden_size}")
        if (self.d_k % 16) != 0 or (self.d_v % 16) != 0:
            raise ValueError(f"NVFP4 paged KV requires d_k and d_v divisible by 16, got ({self.d_k}, {self.d_v})")
        if self.page_size < 1 or (self.page_size & (self.page_size - 1)) != 0:
            raise ValueError(f"page_size must be a power of 2, got {self.page_size}")
        if self.num_q_heads % self.num_kv_heads != 0:
            raise ValueError(f"num_q_heads ({self.num_q_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})")
        if self.dspark_topology not in ("parallel", "causal", "block_recurrent"):
            raise ValueError(f"Unsupported dspark_topology={self.dspark_topology!r}")
        if not self.kv_pool_producer_layers:
            raise ValueError("kv_pool_producer_layers must be non-empty")
        if any(not (0 <= l < self.num_encoder_layers) for l in self.kv_pool_producer_layers):
            raise ValueError(f"kv_pool_producer_layers must lie inside encoder [0, {self.num_encoder_layers})")
        if self.mhc_streams < 1 or self.mhc_dim <= 0 or (self.mhc_dim % 64) != 0:
            raise ValueError(f"mhc_streams >= 1 and mhc_dim multiple of 64 required, got {(self.mhc_streams, self.mhc_dim)}")

    @classmethod
    def full_748b(cls) -> DeepSeekV41FlashConfig:
        """Canonical 748B DeepSeek-V4.1-Flash-1017 config (552B MoE + 196B Engram, 890 B/tok KV)."""
        return cls(is_synthetic_profile=False)

    @classmethod
    def synthetic_40l(
        cls,
        *,
        hidden_size: int = 256,
        num_q_heads: int = 2,
        num_kv_heads: int = 1,
        d_k: int = 192,
        d_v: int = 128,
        num_routed_experts: int = 8,
        expert_ffn_dim: int = 128,
        shared_ffn_dim: int = 128,
        dense_ffn_dim: int = 256,
        top_k: int = 2,
        engram_dim: int = 128,
        vocab_size: int = 256,
        csa2_index_heads: int = 4,
        csa2_index_dim: int = 64,
    ) -> DeepSeekV41FlashConfig:
        """Explicitly-requested scaled 40-layer synthetic profile for live SM 120 ws-2 verification."""
        return cls(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_encoder_layers=20,
            num_decoder_layers=20,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            d_k=d_k,
            d_v=d_v,
            page_size=16,
            kv_pool_producer_layers=(4, 9, 14, 19),
            csa2_index_heads=csa2_index_heads,
            csa2_index_dim=csa2_index_dim,
            csa2_topk=32,
            dense_ffn_dim=dense_ffn_dim,
            num_routed_experts=num_routed_experts,
            expert_ffn_dim=expert_ffn_dim,
            shared_ffn_dim=shared_ffn_dim,
            top_k=top_k,
            engram_layers=(2, 15, 22, 35),
            engram_num_heads=4,
            engram_dim=engram_dim,
            engram_vocab_slots_per_head=64,
            mhc_streams=4,
            mhc_dim=64,
            dspark_block_size=8,
            dspark_sub_block_size=2,
            dspark_topology="block_recurrent",
            is_synthetic_profile=True,
        )

    @property
    def num_layers(self) -> int:
        return self.num_encoder_layers + self.num_decoder_layers

    @property
    def num_kv_pools(self) -> int:
        return len(self.kv_pool_producer_layers)

    def is_encoder_layer(self, layer_idx: int) -> bool:
        return 0 <= layer_idx < self.num_encoder_layers

    def is_decoder_layer(self, layer_idx: int) -> bool:
        return self.num_encoder_layers <= layer_idx < self.num_layers

    def is_kv_pool_producer(self, layer_idx: int) -> bool:
        return layer_idx in self.kv_pool_producer_layers

    def kv_pool_for_layer(self, layer_idx: int) -> int:
        n_pools = len(self.kv_pool_producer_layers)
        if self.is_encoder_layer(layer_idx):
            for p_idx, prod in enumerate(self.kv_pool_producer_layers):
                if layer_idx <= prod:
                    return p_idx
            return n_pools - 1
        dec_idx = layer_idx - self.num_encoder_layers
        group = max(1, (self.num_decoder_layers + n_pools - 1) // n_pools)
        return min(n_pools - 1, dec_idx // group)

    @property
    def kv_bytes_per_token(self) -> int:
        """Exact NVFP4 (FP4 E2M1 + UE4M3/16) KV + CSA2 hierarchical indexer bytes/token."""
        per_pool_kv = self.num_kv_heads * ((self.d_k * 9) // 16 + (self.d_v * 9) // 16)
        kv_payload = self.num_kv_pools * per_pool_kv
        csa2_fine_fp8 = self.csa2_index_dim
        csa2_coarse_fp8 = max(16, self.csa2_index_dim // 4)
        gscale_and_norm = 8 + 2
        return kv_payload + csa2_fine_fp8 + csa2_coarse_fp8 + gscale_and_norm

    def nvfp4_kv_codec(self, *, max_seq_len: int = 4096, hot_window: int = 128) -> KVCacheCodec:
        return KVCacheCodec(
            hot=ATOM_FP4_E2M1,
            cold=ATOM_FP4_E2M1,
            hot_window=min(hot_window, max_seq_len),
            max_seq_len=max_seq_len,
            key_value_tied=False,
            preserve_sink=4,
            kv_mode="standard",
            basis_hoisted_qk=True,
        )

    def parameter_summary(self) -> dict[str, int | float]:
        d, v = self.hidden_size, self.vocab_size
        n_moe_enc = max(0, self.num_encoder_layers - 1)
        n_moe_dec = self.num_decoder_layers
        n_moe = n_moe_enc + n_moe_dec
        embed_lm = 2 * v * d
        attn_q_o = self.num_layers * (d * (self.num_q_heads * self.d_k) + d * (self.num_q_heads * self.d_v))
        attn_kv_prod = self.num_kv_pools * (d * self.num_kv_heads * (self.d_k + self.d_v))
        csa2 = self.num_layers * (d * self.csa2_index_dim + d * self.csa2_index_heads) + self.num_kv_pools * (d * self.csa2_index_dim)
        mhc_layer = 2 * d * self.mhc_dim + self.mhc_dim * self.mhc_dim
        mhc = self.num_layers * mhc_layer
        l0_ffn = 3 * d * self.dense_ffn_dim
        routers = n_moe * (d * self.num_routed_experts)
        shared_exp = n_moe * (3 * d * self.shared_ffn_dim)
        routed_exp = n_moe * self.num_routed_experts * (3 * d * self.expert_ffn_dim)
        n_eng_enc = sum(1 for l in self.engram_layers if self.is_encoder_layer(l))
        n_eng_tot = len(self.engram_layers)
        engram_proj = n_eng_tot * (2 * self.engram_dim * d + 2 * d * d + 2 * d)
        backbone = embed_lm + attn_q_o + attn_kv_prod + csa2 + mhc + l0_ffn + routers + shared_exp + routed_exp + engram_proj
        engram_mem = n_eng_tot * self.engram_num_heads * self.engram_vocab_slots_per_head * self.engram_dim
        enc_attn = self.num_encoder_layers * (d * (self.num_q_heads * self.d_k) + d * (self.num_q_heads * self.d_v)) + attn_kv_prod
        enc_csa2 = self.num_encoder_layers * (d * self.csa2_index_dim + d * self.csa2_index_heads) + self.num_kv_pools * (d * self.csa2_index_dim)
        enc_mhc = self.num_encoder_layers * mhc_layer
        enc_engram = n_eng_enc * (2 * self.engram_dim * d + 2 * d * d + 2 * d)
        active_prefill = (
            (v * d) + enc_attn + enc_csa2 + enc_mhc + l0_ffn + enc_engram
            + n_moe_enc * (d * self.num_routed_experts + 3 * d * self.shared_ffn_dim + self.top_k * 3 * d * self.expert_ffn_dim)
        )
        active_decode = (
            embed_lm + attn_q_o + attn_kv_prod + csa2 + mhc + l0_ffn + engram_proj
            + n_moe * (d * self.num_routed_experts + 3 * d * self.shared_ffn_dim + self.top_k * 3 * d * self.expert_ffn_dim)
        )
        return {
            "num_layers": self.num_layers,
            "num_encoder_layers": self.num_encoder_layers,
            "num_decoder_layers": self.num_decoder_layers,
            "num_kv_pools": self.num_kv_pools,
            "kv_bytes_per_token": self.kv_bytes_per_token,
            "backbone_params": backbone,
            "engram_memory_params": engram_mem,
            "total_params": backbone + engram_mem,
            "active_prefill_params": active_prefill,
            "active_decode_params": active_decode,
        }


def require_sm120_node(target: str | NodeArch | None = None) -> NodeArch:
    """Strictly resolve an SM 120 CUDA NodeArch; fail loudly on any non-SM120 target."""
    if target is None:
        return RTX_5090_NODE
    node = target if isinstance(target, NodeArch) else get_node_arch(str(target))
    sku = str(node.sku_id).lower()
    is_sm120 = any(tok in sku for tok in ("5090", "sm120", "sm_120", "blackwell", "rtx50")) or (
        "sm120_tc" in tuple(getattr(isa, "value", str(isa)) for isa in getattr(node, "supported_isas", ()))
    )
    if not is_sm120:
        raise NotImplementedError(
            f"TODO: DeepSeek-V4.1-Flash declarative graph targets CUDA SM 120 only; "
            f"unsupported target node {node.sku_id!r}"
        )
    return node


@dataclass(frozen=True)
class DeepSeekV41FlashGraphSpec:
    """Declarative FX graph + weight metadata + cross-layer KV topology."""

    config: DeepSeekV41FlashConfig
    phase: str
    moe_mode: str
    batch: int
    q_len: int
    max_seq_len: int
    fx_graph: fx.Graph
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    weight_key_map: dict[str, str]
    weight_shapes: dict[str, tuple[int, ...]]
    weight_roles: dict[str, str]
    weight_layers: dict[str, int]
    kv_pool_map: dict[int, int]
    kv_fanout_targets: dict[str, tuple[int, ...]]
    persistent_ports: tuple[PersistentStatePort, ...]
    grouped_moe_node_meta: dict[str, tuple[int, int, int, str, str, str]]
    layer_boundary_edges: tuple[str, ...] = ()


def _edge_id(ckpt_key: str) -> str:
    return ckpt_key.replace(".", "_")


def build_deepseek_v41_flash_fx_graph(
    config: DeepSeekV41FlashConfig,
    *,
    batch: int = 1,
    q_len: int = 1,
    max_seq_len: int = 128,
    csa2_topk: int | None = None,
    phase: str = "decode",
    moe_mode: str = "explicit_active",
    dspark_topology: str | None = None,
    layer_range: tuple[int, int] | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> DeepSeekV41FlashGraphSpec:
    """Build a thin declarative FX graph for DeepSeek-V4.1-Flash compiled through ``fx_lower``."""
    if phase not in ("prefill", "decode"):
        raise ValueError(f"phase must be 'prefill' or 'decode', got {phase!r}")
    if moe_mode not in ("explicit_active", "grouped_indirect"):
        raise ValueError(f"moe_mode must be 'explicit_active' or 'grouped_indirect', got {moe_mode!r}")
    if batch < 1 or q_len < 1 or max_seq_len < 1:
        raise ValueError(f"Invalid sequence geometry: batch={batch}, q_len={q_len}, max_seq_len={max_seq_len}")
    if layer_range is not None:
        l_start, l_end = int(layer_range[0]), int(layer_range[1])
    elif phase == "prefill":
        l_start, l_end = 0, config.num_encoder_layers
    else:
        l_start, l_end = 0, config.num_layers
    if not (0 <= l_start < l_end <= config.num_layers):
        raise ValueError(f"Invalid layer_range={(l_start, l_end)} for num_layers={config.num_layers}")

    dev = torch.device("cuda", 0)
    m_tokens = batch * q_len
    d = config.hidden_size
    s_mhc = config.mhc_streams
    eff_topk = min(max_seq_len, int(csa2_topk if csa2_topk is not None else config.csa2_topk))
    eff_topo = str(dspark_topology or config.dspark_topology)
    max_pages = (max_seq_len + config.page_size - 1) // config.page_size
    num_pages = max(1, batch * max_pages)
    kv_codec = config.nvfp4_kv_codec(max_seq_len=max_seq_len)

    g = fx.Graph()
    input_names: list[str] = []
    weight_key_map: dict[str, str] = {}
    weight_shapes: dict[str, tuple[int, ...]] = {}
    weight_roles: dict[str, str] = {}
    weight_layers: dict[str, int] = {}
    grouped_moe_meta: dict[str, tuple[int, int, int, str, str, str]] = {}

    def _meta(node: fx.Node, shape: tuple[int, ...], dt: torch.dtype = dtype) -> fx.Node:
        node.meta["tensor_meta"] = _TensorMeta(shape=tuple(shape), dtype=dt, device=dev)
        return node

    def _inp(name: str, shape: tuple[int, ...], dt: torch.dtype = dtype) -> fx.Node:
        n = _meta(g.placeholder(name), shape, dt)
        input_names.append(n.name)
        return n

    def _weight(ckpt_key: str, shape: tuple[int, ...], role: str, layer_idx: int, dt: torch.dtype = dtype) -> fx.Node:
        ename = _edge_id(ckpt_key)
        n = _meta(g.placeholder(ename), shape, dt)
        weight_key_map[n.name] = ckpt_key
        weight_shapes[n.name] = tuple(shape)
        weight_roles[n.name] = role
        weight_layers[n.name] = layer_idx
        return n

    def _linear(x: fx.Node, w: fx.Node, out_shape: tuple[int, ...]) -> fx.Node:
        return _meta(g.call_function(F.linear, (x, w)), out_shape)

    def _rms(x: fx.Node, w: fx.Node, shape: tuple[int, ...]) -> fx.Node:
        return _meta(g.call_function(_OP_RMS_NORM, (x, w, config.rmsnorm_eps)), shape)

    def _add(a: fx.Node, b: fx.Node, shape: tuple[int, ...]) -> fx.Node:
        return _meta(g.call_function(torch.add, (a, b)), shape)

    def _mul(a: fx.Node, b: fx.Node, shape: tuple[int, ...]) -> fx.Node:
        return _meta(g.call_function(torch.mul, (a, b)), shape)

    def _silu(x: fx.Node, shape: tuple[int, ...]) -> fx.Node:
        return _meta(g.call_function(F.silu, (x,)), shape)

    def _sigmoid(x: fx.Node, shape: tuple[int, ...]) -> fx.Node:
        return _meta(g.call_function(torch.sigmoid, (x,)), shape)

    # Single-Pass mHC multi-stream residual entry (compact width-1 boundary state)
    h = _inp("h_in", (m_tokens, d))
    d_mhc = config.mhc_dim

    # Shared paged NVFP4 KV cache pools + block tables + CSA2/DSpark gather indices
    block_tables = _inp("block_tables", (batch, max_pages), torch.int32)
    kv_seq_lens = _inp("kv_seq_lens", (batch,), torch.int32)
    ctx_idx = _inp("ctx_idx", (batch, eff_topk), torch.int32)
    ctx_valid = _inp("ctx_valid", (batch, eff_topk), torch.uint8)

    used_pools = sorted({config.kv_pool_for_layer(l) for l in range(l_start, l_end)})
    kv_pools: dict[int, tuple[fx.Node, fx.Node, fx.Node, fx.Node, fx.Node, fx.Node]] = {}
    persistent_ports: list[PersistentStatePort] = []
    k_pool_bytes = num_pages * config.num_kv_heads * config.page_size * (config.d_k // 2)
    v_pool_bytes = num_pages * config.num_kv_heads * config.page_size * (config.d_v // 2)
    for p in used_pools:
        kp = _inp(f"kv_pool_{p}_k", (num_pages, config.num_kv_heads, config.page_size, config.d_k // 2), torch.uint8)
        vp = _inp(f"kv_pool_{p}_v", (num_pages, config.num_kv_heads, config.page_size, config.d_v // 2), torch.uint8)
        ks = _inp(f"kv_pool_{p}_k_scale", (num_pages, config.num_kv_heads, config.page_size, config.d_k // 16), torch.uint8)
        vs = _inp(f"kv_pool_{p}_v_scale", (num_pages, config.num_kv_heads, config.page_size, config.d_v // 16), torch.uint8)
        kg = _inp(f"kv_pool_{p}_k_gscale", (1,), torch.float32)
        vg = _inp(f"kv_pool_{p}_v_gscale", (1,), torch.float32)
        kv_pools[p] = (kp, vp, ks, vs, kg, vg)
        persistent_ports.extend((
            PersistentStatePort(f"kv_pool_{p}_k", f"kv_pool_{p}_k", f"kv_pool_{p}_k", k_pool_bytes, is_kv_cache=True),
            PersistentStatePort(f"kv_pool_{p}_v", f"kv_pool_{p}_v", f"kv_pool_{p}_v", v_pool_bytes, is_kv_cache=True),
        ))

    kv_pool_map: dict[int, int] = {l: config.kv_pool_for_layer(l) for l in range(l_start, l_end)}
    kv_fanout_targets: dict[str, tuple[int, ...]] = {}
    for p in used_pools:
        prod_l = config.kv_pool_producer_layers[p]
        consumers = tuple(l for l in range(l_start, l_end) if kv_pool_map[l] == p and l != prod_l)
        if consumers:
            kv_fanout_targets[f"layers.{prod_l}.attn.k_proj.weight"] = consumers
            kv_fanout_targets[f"layers.{prod_l}.attn.v_proj.weight"] = consumers

    aux_outputs: list[fx.Node] = []
    layer_boundary_edges: list[str] = []

    for l in range(l_start, l_end):
        # 1. Single-Pass mHC multi-stream residual mixing (treewidth <= 2)
        w_attn_norm = _weight(f"layers.{l}.attn_norm.weight", (d,), "layer0" if l == 0 else "norm", l)
        x_norm = _rms(h, w_attn_norm, (m_tokens, d))

        w_mhc_pre = _weight(f"layers.{l}.mhc.h_pre_proj.weight", (d_mhc, d), "mhc", l)
        w_mhc_res = _weight(f"layers.{l}.mhc.h_res_proj.weight", (d_mhc, d_mhc), "mhc", l)
        w_mhc_post = _weight(f"layers.{l}.mhc.h_post_proj.weight", (d, d_mhc), "mhc", l)
        mhc_s = _linear(x_norm, w_mhc_pre, (m_tokens, d_mhc))
        mhc_m = _sigmoid(_linear(mhc_s, w_mhc_res, (m_tokens, d_mhc)), (m_tokens, d_mhc))
        mhc_delta = _linear(mhc_m, w_mhc_post, (m_tokens, d))
        x_branch = _add(x_norm, mhc_delta, (m_tokens, d))
        layer_boundary_edges.append(x_branch.name)

        # 2. CSA2 hierarchical Top-K sparse indexer + cross-layer shared NVFP4 paged KV attention
        q_dim = config.num_q_heads * config.d_k
        v_dim = config.num_q_heads * config.d_v
        attn_role = "layer0" if l == 0 else "attn_proj"
        w_idx_q = _weight(f"layers.{l}.attn.indexer.wq.weight", (config.csa2_index_dim, d), "csa2_indexer", l)
        w_idx_w = _weight(f"layers.{l}.attn.indexer.weights_proj.weight", (config.csa2_index_heads, d), "csa2_indexer", l)
        idx_q = _linear(x_branch, w_idx_q, (m_tokens, config.csa2_index_dim))
        idx_w = _linear(x_branch, w_idx_w, (m_tokens, config.csa2_index_heads))
        aux_outputs.extend((idx_q, idx_w))

        pool_id = kv_pool_map[l]
        if config.is_kv_pool_producer(l):
            w_k = _weight(f"layers.{l}.attn.k_proj.weight", (config.num_kv_heads * config.d_k, d), attn_role, l)
            w_v = _weight(f"layers.{l}.attn.v_proj.weight", (config.num_kv_heads * config.d_v, d), attn_role, l)
            w_idx_k = _weight(f"layers.{l}.attn.indexer.wk.weight", (config.csa2_index_dim, d), "csa2_indexer", l)
            aux_outputs.extend((
                _linear(x_branch, w_k, (m_tokens, config.num_kv_heads * config.d_k)),
                _linear(x_branch, w_v, (m_tokens, config.num_kv_heads * config.d_v)),
                _linear(x_branch, w_idx_k, (m_tokens, config.csa2_index_dim)),
            ))

        w_q = _weight(f"layers.{l}.attn.q_proj.weight", (q_dim, d), attn_role, l)
        q_proj = _linear(x_branch, w_q, (m_tokens, q_dim))

        kp, vp, ks, vs, kg, vg = kv_pools[pool_id]
        ig_spec = IndexGatherSpec(
            ctx_idx_name=ctx_idx.name,
            ctx_valid_name=ctx_valid.name,
            ctx_len=eff_topk,
            kv_head_stride=config.page_size,
            topology=eff_topo,
            block_size=config.dspark_block_size,
            sub_block_size=config.dspark_sub_block_size,
            has_self_kv=True,
            k_base=0,
        )
        attn_out = _meta(
            g.call_function(
                _OP_PAGED_MIXED_ATTENTION,
                (q_proj, kp, vp, block_tables, kv_seq_lens),
                {
                    "k_scale": ks,
                    "v_scale": vs,
                    "k_gscale": kg,
                    "v_gscale": vg,
                    "ctx_idx": ctx_idx,
                    "ctx_valid": ctx_valid,
                    "batch": batch,
                    "num_q_heads": config.num_q_heads,
                    "num_kv_heads": config.num_kv_heads,
                    "head_dim": config.d_k,
                    "d_v": config.d_v,
                    "max_seq_len": max_seq_len,
                    "q_len": q_len,
                    "page_size": config.page_size,
                    "causal": True,
                    "kv_codec": kv_codec,
                    "index_gather": ig_spec,
                },
            ),
            (m_tokens, v_dim),
        )
        w_o = _weight(f"layers.{l}.attn.o_proj.weight", (d, v_dim), attn_role, l)
        h_attn = _linear(attn_out, w_o, (m_tokens, d))
        h = _add(h, h_attn, (m_tokens, d))
        layer_boundary_edges.append(h.name)

        # 3. Optional Engram conditional memory branch (multi-head N-gram gather -> W_K/W_V -> dual norm -> gate)
        if l in config.engram_layers:
            eng_lookup = _inp(f"engram_l{l}_lookup", (m_tokens, config.engram_dim))
            w_ek = _weight(f"layers.{l}.engram.w_k.weight", (d, config.engram_dim), "engram_proj", l)
            w_ev = _weight(f"layers.{l}.engram.w_v.weight", (d, config.engram_dim), "engram_proj", l)
            w_enq = _weight(f"layers.{l}.engram.norm_q.weight", (d,), "norm", l)
            w_enk = _weight(f"layers.{l}.engram.norm_k.weight", (d,), "norm", l)
            w_egate = _weight(f"layers.{l}.engram.gate_proj.weight", (d, d), "engram_gate", l)
            w_econv = _weight(f"layers.{l}.engram.conv_proj.weight", (d, d), "engram_gate", l)
            ek = _linear(eng_lookup, w_ek, (m_tokens, d))
            qn = _rms(h, w_enq, (m_tokens, d))
            kn = _rms(ek, w_enk, (m_tokens, d))
            eg = _sigmoid(_linear(_mul(qn, kn, (m_tokens, d)), w_egate, (m_tokens, d)), (m_tokens, d))
            ev = _linear(eng_lookup, w_ev, (m_tokens, d))
            eng_out = _silu(_linear(_mul(eg, ev, (m_tokens, d)), w_econv, (m_tokens, d)), (m_tokens, d))
            h = _add(h, eng_out, (m_tokens, d))
            layer_boundary_edges.append(h.name)

        # 4. Layer 0 dense SwiGLU vs Layers 1..39 fine-grained routed MoE + shared expert
        w_ffn_norm = _weight(f"layers.{l}.ffn_norm.weight", (d,), "layer0" if l == 0 else "norm", l)
        x_ffn = _rms(h, w_ffn_norm, (m_tokens, d))
        layer_boundary_edges.append(x_ffn.name)

        if l == 0:
            w_g0 = _weight("layers.0.mlp.gate_proj.weight", (config.dense_ffn_dim, d), "layer0", 0)
            w_u0 = _weight("layers.0.mlp.up_proj.weight", (config.dense_ffn_dim, d), "layer0", 0)
            w_d0 = _weight("layers.0.mlp.down_proj.weight", (d, config.dense_ffn_dim), "layer0", 0)
            ffn_out = _linear(
                _mul(_silu(_linear(x_ffn, w_g0, (m_tokens, config.dense_ffn_dim)), (m_tokens, config.dense_ffn_dim)),
                     _linear(x_ffn, w_u0, (m_tokens, config.dense_ffn_dim)), (m_tokens, config.dense_ffn_dim)),
                w_d0,
                (m_tokens, d),
            )
            h = _add(h, ffn_out, (m_tokens, d))
        else:
            w_router = _weight(f"layers.{l}.moe.router.weight", (config.num_routed_experts, d), "router", l)
            router_scores = _sigmoid(_linear(x_ffn, w_router, (m_tokens, config.num_routed_experts)), (m_tokens, config.num_routed_experts))
            aux_outputs.append(router_scores)

            w_sg = _weight(f"layers.{l}.moe.shared_expert.gate_proj.weight", (config.shared_ffn_dim, d), "shared_expert", l)
            w_su = _weight(f"layers.{l}.moe.shared_expert.up_proj.weight", (config.shared_ffn_dim, d), "shared_expert", l)
            w_sd = _weight(f"layers.{l}.moe.shared_expert.down_proj.weight", (d, config.shared_ffn_dim), "shared_expert", l)
            sh_out = _linear(
                _mul(_silu(_linear(x_ffn, w_sg, (m_tokens, config.shared_ffn_dim)), (m_tokens, config.shared_ffn_dim)),
                     _linear(x_ffn, w_su, (m_tokens, config.shared_ffn_dim)), (m_tokens, config.shared_ffn_dim)),
                w_sd,
                (m_tokens, d),
            )
            h = _add(h, sh_out, (m_tokens, d))
            layer_boundary_edges.append(h.name)

            if moe_mode == "grouped_indirect":
                tasks_n = _inp(f"moe_l{l}_tile_tasks", (max(1, config.num_routed_experts * 4),), torch.int32)
                toks_n = _inp(f"moe_l{l}_token_indices", (max(1, m_tokens * config.top_k),), torch.int32)
                w_eg = _weight(f"layers.{l}.moe.experts.gate_up.weight", (config.num_routed_experts * 2 * config.expert_ffn_dim, d), "moe_expert", l)
                w_ed = _weight(f"layers.{l}.moe.experts.down.weight", (config.num_routed_experts * d, config.expert_ffn_dim), "moe_expert", l)
                routed_mid = _linear(x_ffn, w_eg, (m_tokens, config.expert_ffn_dim))
                routed_out = _linear(routed_mid, w_ed, (m_tokens, d))
                grouped_moe_meta[routed_mid.name] = (config.num_routed_experts, config.expert_ffn_dim, d, tasks_n.name, toks_n.name, "swiglu")
                grouped_moe_meta[routed_out.name] = (config.num_routed_experts, d, config.expert_ffn_dim, tasks_n.name, toks_n.name, "")
                h = _add(h, routed_out, (m_tokens, d))
            else:
                for e_slot in range(config.top_k):
                    w_eg = _weight(f"layers.{l}.moe.experts.{e_slot}.gate_proj.weight", (config.expert_ffn_dim, d), "moe_expert", l)
                    w_eu = _weight(f"layers.{l}.moe.experts.{e_slot}.up_proj.weight", (config.expert_ffn_dim, d), "moe_expert", l)
                    w_ed = _weight(f"layers.{l}.moe.experts.{e_slot}.down_proj.weight", (d, config.expert_ffn_dim), "moe_expert", l)
                    e_out = _linear(
                        _mul(_silu(_linear(x_ffn, w_eg, (m_tokens, config.expert_ffn_dim)), (m_tokens, config.expert_ffn_dim)),
                             _linear(x_ffn, w_eu, (m_tokens, config.expert_ffn_dim)), (m_tokens, config.expert_ffn_dim)),
                        w_ed,
                        (m_tokens, d),
                    )
                    h = _add(h, e_out, (m_tokens, d))
                    layer_boundary_edges.append(h.name)

        layer_boundary_edges.append(h.name)

    w_final_norm = _weight("model.norm.weight", (d,), "lm_head", config.num_layers - 1)
    h_norm = _rms(h, w_final_norm, (m_tokens, d))
    w_lm_head = _weight("lm_head.weight", (config.vocab_size, d), "lm_head", config.num_layers - 1)
    logits = _linear(h_norm, w_lm_head, (m_tokens, config.vocab_size))

    out_nodes = (logits, *aux_outputs)
    g.output(out_nodes)
    return DeepSeekV41FlashGraphSpec(
        config=config,
        phase=phase,
        moe_mode=moe_mode,
        batch=batch,
        q_len=q_len,
        max_seq_len=max_seq_len,
        fx_graph=g,
        input_names=tuple(input_names),
        output_names=tuple(n.name for n in out_nodes),
        weight_key_map=weight_key_map,
        weight_shapes=weight_shapes,
        weight_roles=weight_roles,
        weight_layers=weight_layers,
        kv_pool_map=kv_pool_map,
        kv_fanout_targets=kv_fanout_targets,
        persistent_ports=tuple(persistent_ports),
        grouped_moe_node_meta=grouped_moe_meta,
        layer_boundary_edges=tuple(dict.fromkeys(layer_boundary_edges)),
    )


def build_deepseek_layer_codec_specs(
    config: DeepSeekV41FlashConfig,
    *,
    m: int = 1,
    seq_len: int = 4096,
    weight_moments: Mapping[str, TensorMoments] | None = None,
    empirical_sensitivities: Mapping[str, float] | None = None,
    include_all_routed_experts_per_layer: bool = False,
) -> list[LayerCodecSpec]:
    """Construct all 40-layer ``LayerCodecSpec`` entries with depthwise sensitivity + floors."""
    d = config.hidden_size
    specs: list[LayerCodecSpec] = []
    kv_fanout: dict[str, tuple[int, ...]] = {}
    for p, prod_l in enumerate(config.kv_pool_producer_layers):
        consumers = tuple(l for l in range(config.num_layers) if config.kv_pool_for_layer(l) == p and l != prod_l)
        if consumers:
            kv_fanout[f"layers.{prod_l}.attn.k_proj.weight"] = consumers
            kv_fanout[f"layers.{prod_l}.attn.v_proj.weight"] = consumers

    def _add(name: str, layer_idx: int, n_out: int, k_in: int, role: str) -> None:
        tm = weight_moments.get(name) if weight_moments else None
        specs.append(
            LayerCodecSpec(
                name=name,
                layer_idx=layer_idx,
                m=m,
                n=n_out,
                k=k_in,
                tensor_moments=tm,
                has_hessian=True,
                role=role,
            )
        )

    d_mhc = config.mhc_dim
    for l in range(config.num_layers):
        attn_role = "layer0" if l == 0 else "attn_proj"
        _add(f"layers.{l}.mhc.h_pre_proj.weight", l, d_mhc, d, "mhc")
        _add(f"layers.{l}.mhc.h_res_proj.weight", l, d_mhc, d_mhc, "mhc")
        _add(f"layers.{l}.mhc.h_post_proj.weight", l, d, d_mhc, "mhc")
        _add(f"layers.{l}.attn.q_proj.weight", l, config.num_q_heads * config.d_k, d, attn_role)
        if config.is_kv_pool_producer(l):
            _add(f"layers.{l}.attn.k_proj.weight", l, config.num_kv_heads * config.d_k, d, attn_role)
            _add(f"layers.{l}.attn.v_proj.weight", l, config.num_kv_heads * config.d_v, d, attn_role)
            _add(f"layers.{l}.attn.indexer.wk.weight", l, config.csa2_index_dim, d, "csa2_indexer")
        _add(f"layers.{l}.attn.indexer.wq.weight", l, config.csa2_index_dim, d, "csa2_indexer")
        _add(f"layers.{l}.attn.indexer.weights_proj.weight", l, config.csa2_index_heads, d, "csa2_indexer")
        _add(f"layers.{l}.attn.o_proj.weight", l, d, config.num_q_heads * config.d_v, attn_role)
        if l in config.engram_layers:
            _add(f"layers.{l}.engram.w_k.weight", l, d, config.engram_dim, "engram_proj")
            _add(f"layers.{l}.engram.w_v.weight", l, d, config.engram_dim, "engram_proj")
            _add(f"layers.{l}.engram.gate_proj.weight", l, d, d, "engram_gate")
            _add(f"layers.{l}.engram.conv_proj.weight", l, d, d, "engram_gate")
        if l == 0:
            _add("layers.0.mlp.gate_proj.weight", 0, config.dense_ffn_dim, d, "layer0")
            _add("layers.0.mlp.up_proj.weight", 0, config.dense_ffn_dim, d, "layer0")
            _add("layers.0.mlp.down_proj.weight", 0, d, config.dense_ffn_dim, "layer0")
        else:
            _add(f"layers.{l}.moe.router.weight", l, config.num_routed_experts, d, "router")
            _add(f"layers.{l}.moe.shared_expert.gate_proj.weight", l, config.shared_ffn_dim, d, "shared_expert")
            _add(f"layers.{l}.moe.shared_expert.up_proj.weight", l, config.shared_ffn_dim, d, "shared_expert")
            _add(f"layers.{l}.moe.shared_expert.down_proj.weight", l, d, config.shared_ffn_dim, "shared_expert")
            if include_all_routed_experts_per_layer:
                for e in range(config.num_routed_experts):
                    _add(f"layers.{l}.moe.experts.{e}.gate_proj.weight", l, config.expert_ffn_dim, d, "moe_expert")
                    _add(f"layers.{l}.moe.experts.{e}.up_proj.weight", l, config.expert_ffn_dim, d, "moe_expert")
                    _add(f"layers.{l}.moe.experts.{e}.down_proj.weight", l, d, config.expert_ffn_dim, "moe_expert")
            else:
                e_scale = config.num_routed_experts
                _add(f"layers.{l}.moe.experts.gate_proj.weight", l, e_scale * config.expert_ffn_dim, d, "moe_expert")
                _add(f"layers.{l}.moe.experts.up_proj.weight", l, e_scale * config.expert_ffn_dim, d, "moe_expert")
                _add(f"layers.{l}.moe.experts.down_proj.weight", l, e_scale * d, config.expert_ffn_dim, "moe_expert")
    _add("lm_head.weight", config.num_layers - 1, config.vocab_size, d, "lm_head")

    weighted = compute_depthwise_sensitivity(
        specs,
        kv_fanout_targets=kv_fanout,
        output_layer_names=("lm_head",),
        output_layer_gain=2.0,
        empirical_sensitivities=empirical_sensitivities,
    )
    return apply_sensitivity_floors(weighted)


def lower_deepseek_spec_to_mesh_ir(
    spec: DeepSeekV41FlashGraphSpec,
    *,
    node: str | NodeArch | None = None,
) -> MeshIRGraph:
    """Lift declarative DeepSeek-V4.1-Flash FX graph into annotated ``MeshIRGraph`` for SM 120."""
    arch = require_sm120_node(node)
    ir_graph, _ = lift_fx_to_mesh_ir(spec.fx_graph)
    ir_graph.metadata["node_arch"] = arch
    ir_graph.metadata["model_name"] = "DeepSeek-V4.1-Flash-1017"
    ir_graph.metadata["kv_pool_map"] = dict(spec.kv_pool_map)
    ir_graph.metadata["kv_bytes_per_token"] = spec.config.kv_bytes_per_token
    for nd in ir_graph.nodes:
        out0 = nd.outputs[0] if nd.outputs else None
        if out0 and out0 in spec.grouped_moe_node_meta:
            n_exp, n_out, k_in, tasks_e, toks_e, act_s = spec.grouped_moe_node_meta[out0]
            nd.inputs = [*nd.inputs[:2], tasks_e, toks_e]
            nd.u = [spec.batch * spec.q_len, n_out, k_in, *nd.u[3:]]
            upd: dict[str, Any] = {
                "tile_program": None,
                "contract": None,
                "indirect_domain": IndirectTileDomain(
                    mode=IndirectMode.GROUPED_MOE,
                    group_count=n_exp,
                    ragged_extent=RaggedExtent(tasks_e, toks_e, max(1, spec.batch * spec.q_len), max(1, spec.batch * spec.q_len * spec.config.top_k)),
                ),
                "num_experts": n_exp,
            }
            if act_s:
                upd["act"] = act_s
            nd.attrs = nd.attrs.updated(**upd)
    return annotate_mesh_ir_with_tile_programs(ir_graph)


def compile_deepseek_v41_flash_to_solved_graph(
    spec: DeepSeekV41FlashGraphSpec,
    *,
    node: str | NodeArch | None = None,
    weight_codecs: Mapping[str, CodecExpr] | None = None,
    max_weight_bpe: float | None = None,
    memory_budget_bytes: int | None = None,
    pin_io_bf16: bool = True,
    pin_layer_boundaries: bool = True,
    candidate_states: Sequence[PhysicalEdgeRepr] | None = None,
) -> SolvedTileGraph:
    """Compile declarative DeepSeek-V4.1-Flash FX spec through ``fx_lower`` -> ``SolvedTileGraph`` (SM 120 only)."""
    arch = require_sm120_node(node)
    ir_graph = lower_deepseek_spec_to_mesh_ir(spec, node=arch)
    bf16_state = PhysicalEdgeRepr(basis=IdentityBasis(), gauge=UnitGauge(), codec=ATOM_WIRE_BF16)
    pinned: dict[str, PhysicalEdgeRepr] = {}
    if pin_io_bf16:
        for nm in (*spec.input_names, *spec.output_names):
            v = ir_graph.values.get(nm)
            if v is not None and v.source_dtype in (torch.bfloat16, torch.float16):
                pinned[nm] = bf16_state
    if pin_layer_boundaries:
        for nm in spec.layer_boundary_edges:
            if nm in ir_graph.values:
                pinned[nm] = bf16_state
    eff_cands = (
        tuple(candidate_states)
        if candidate_states is not None
        else (STD_BF16_STATE, HAD64_BF16_STATE, HAD64_I8_STATE, STD_FP8_STATE, HAD64_FP8_STATE, STD_FP4_STATE)
    )
    mapped_wc: dict[str, CodecExpr] | None = None
    if weight_codecs:
        mapped_wc = {}
        for edge_nm, ckpt_key in spec.weight_key_map.items():
            if edge_nm in weight_codecs:
                mapped_wc[edge_nm] = weight_codecs[edge_nm]
            elif ckpt_key in weight_codecs:
                mapped_wc[edge_nm] = weight_codecs[ckpt_key]
    return compile_to_solved_tile_graph(
        ir_graph,
        arch,
        candidate_states=eff_cands,
        input_names=spec.input_names,
        output_names=spec.output_names,
        memory_budget_bytes=memory_budget_bytes,
        max_weight_bpe=max_weight_bpe,
        persistent_ports=spec.persistent_ports,
        pinned_edge_states=pinned or None,
        weight_codecs=mapped_wc,
    )


__all__ = [
    "DeepSeekV41FlashConfig",
    "DeepSeekV41FlashGraphSpec",
    "build_deepseek_layer_codec_specs",
    "build_deepseek_v41_flash_fx_graph",
    "compile_deepseek_v41_flash_to_solved_graph",
    "lower_deepseek_spec_to_mesh_ir",
    "require_sm120_node",
]
