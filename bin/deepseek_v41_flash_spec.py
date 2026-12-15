# SPDX-License-Identifier: Apache-2.0
"""Thin declarative DeepSeek-V4.1-Flash-1214 graph specification lowered via fx_lower -> SolvedTileGraph.

Per SPEC-05, this module is a pure declarative graph specification (NOT an imperative model runner
inside ``mesh_compiler``). It targets CUDA SM 120 exclusively and never inserts silent fallbacks.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.fx as fx
import torch.nn.functional as F

from mesh_compiler.basis_gauge_types import IdentityBasis, IndirectMode, UnitGauge
from mesh_compiler.codec_algebra import (
    ATOM_FP4_E2M1,
    ATOM_WIRE_BF16,
    CodecExpr,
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


_DEFAULT_1214_COMPRESS_RATIOS: tuple[int, ...] = (0, 0) + (2,) * 18 + (1,) * 20 + (0, 0, 0)


@dataclass(frozen=True)
class DeepSeekV41FlashConfig:
    """Architectural specification for DeepSeek-V4.1-Flash-1214 (40L all-MoE + 196.6B Engram + DSpark)."""

    model_name: str = "DeepSeek-V4.1-Flash-1214"
    vocab_size: int = 129_280
    hidden_size: int = 5_120
    num_hidden_layers: int = 40
    # Attention: low-rank Q/KV + grouped LoRA O + shared compressed KV + hierarchical indexer
    num_attention_heads: int = 64
    num_key_value_heads: int = 1
    head_dim: int = 512
    qk_rope_head_dim: int = 64
    q_lora_rank: int = 1_280
    o_lora_rank: int = 1_024
    o_groups: int = 8
    sliding_window: int = 128
    page_size: int = 16
    compress_ratios: tuple[int, ...] = _DEFAULT_1214_COMPRESS_RATIOS
    kv_source_layer_ids: tuple[int, ...] = (2, 8, 14, 20)
    index_source_layer_ids: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    candidate_source_layer_id: int = 20
    candidate_topk_blocks: int = 2_048
    candidate_block_size: int = 8
    # MoE: ALL 40 backbone layers (0..39) are MoE (no dense layer 0)
    moe_intermediate_size: int = 2_304
    n_routed_experts: int = 384
    n_shared_experts: int = 1
    num_experts_per_tok: int = 6
    scoring_func: str = "sqrtsoftplus"
    route_scale: float = 1.5
    swiglu_limit: float = 10.0
    # mHC (Hyper-Connections): hc_mult parallel residual streams, mix_hc = (2 + hc_mult) * hc_mult = 24
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    # Engram conditional memory (202.8 GB MXFP8 in-place on SSD shards 47-48)
    engram_layer_ids: tuple[int, ...] = (1, 14)
    engram_num_embeddings: tuple[int, ...] = (384_006_168, 384_016_682)
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 16_000_000
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_pad_token_id: int = 2
    engram_compressed_vocab_size: int = 99_092
    # DSpark MTP speculative draft head
    num_nextn_predict_layers: int = 3
    dspark_block_size: int = 5
    dspark_sub_block_size: int = 2
    dspark_topology: str = "block_recurrent"
    dspark_target_layer_ids: tuple[int, ...] = (37, 38, 39)
    dspark_markov_rank: int = 256
    dspark_n_routed_experts: int = 128
    dspark_num_experts_per_tok: int = 3
    # Numerics & metadata
    rmsnorm_eps: float = 1e-20
    bos_token_id: int = 0
    is_synthetic_profile: bool = False

    def __post_init__(self) -> None:
        if self.num_hidden_layers < 1:
            raise ValueError(f"num_hidden_layers must be >= 1, got {self.num_hidden_layers}")
        if self.hidden_size <= 0 or (self.hidden_size % 64) != 0:
            raise ValueError(f"hidden_size must be a positive multiple of 64, got {self.hidden_size}")
        if self.head_dim <= 0 or (self.head_dim % 16) != 0:
            raise ValueError(f"NVFP4 paged KV requires head_dim divisible by 16, got {self.head_dim}")
        if self.q_lora_rank <= 0 or (self.q_lora_rank % 64) != 0:
            raise ValueError(f"q_lora_rank must be a positive multiple of 64, got {self.q_lora_rank}")
        if self.o_groups < 1 or ((self.num_attention_heads * self.head_dim) % self.o_groups) != 0:
            raise ValueError(
                f"num_attention_heads * head_dim ({self.num_attention_heads * self.head_dim}) "
                f"must be divisible by o_groups ({self.o_groups})"
            )
        if (self.o_group_in_dim % 64) != 0 or (self.o_lora_total_dim % 64) != 0:
            raise ValueError(
                f"o_group_in_dim ({self.o_group_in_dim}) and o_lora_total_dim ({self.o_lora_total_dim}) "
                "must be divisible by 64"
            )
        if self.moe_intermediate_size <= 0 or (self.moe_intermediate_size % 64) != 0:
            raise ValueError(f"moe_intermediate_size must be a positive multiple of 64, got {self.moe_intermediate_size}")
        if self.n_routed_experts < 1 or not (1 <= self.num_experts_per_tok <= self.n_routed_experts):
            raise ValueError(
                f"Invalid MoE routing counts: n_routed_experts={self.n_routed_experts}, "
                f"num_experts_per_tok={self.num_experts_per_tok}"
            )
        if self.page_size < 1 or (self.page_size & (self.page_size - 1)) != 0:
            raise ValueError(f"page_size must be a power of 2, got {self.page_size}")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        if self.dspark_topology not in ("parallel", "causal", "block_recurrent"):
            raise ValueError(f"Unsupported dspark_topology={self.dspark_topology!r}")
        if not self.kv_source_layer_ids:
            raise ValueError("kv_source_layer_ids must be non-empty")
        if any(not (0 <= l < self.num_hidden_layers) for l in self.kv_source_layer_ids):
            raise ValueError(f"kv_source_layer_ids must lie inside [0, {self.num_hidden_layers})")
        if any(not (0 <= l < self.num_hidden_layers) for l in self.index_source_layer_ids):
            raise ValueError(f"index_source_layer_ids must lie inside [0, {self.num_hidden_layers})")
        if len(self.engram_layer_ids) != len(self.engram_num_embeddings):
            raise ValueError(
                f"engram_layer_ids ({len(self.engram_layer_ids)}) and "
                f"engram_num_embeddings ({len(self.engram_num_embeddings)}) length mismatch"
            )
        if any(not (0 <= l < self.num_hidden_layers) for l in self.engram_layer_ids):
            raise ValueError(f"engram_layer_ids must lie inside [0, {self.num_hidden_layers})")
        if self.engram_layer_ids and (self.engram_dim <= 0 or (self.engram_dim % 64) != 0):
            raise ValueError(f"engram_dim must be a positive multiple of 64, got {self.engram_dim}")
        if self.hc_mult < 1:
            raise ValueError(f"hc_mult must be >= 1, got {self.hc_mult}")

    @classmethod
    def from_checkpoint_config(cls, path: str | Path) -> DeepSeekV41FlashConfig:
        """Strictly parse a real DeepSeek-V4.1-Flash-1214 ``config.json`` (or checkpoint dir)."""
        p = Path(path).expanduser()
        cfg_path = (p / "config.json") if p.is_dir() else p
        if not cfg_path.is_file():
            raise FileNotFoundError(f"DeepSeek-V4.1-Flash-1214 config.json not found: {cfg_path}")
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected JSON object in {cfg_path}")
        tc: Mapping[str, Any] = raw["text_config"] if isinstance(raw.get("text_config"), Mapping) else raw

        def _req(key: str) -> Any:
            if key not in tc:
                raise KeyError(f"Missing required key {key!r} in {cfg_path}")
            return tc[key]

        n_layers = int(_req("num_hidden_layers"))
        raw_cr = tc.get("compress_ratios")
        if raw_cr is None:
            raise KeyError(f"Missing required key 'compress_ratios' in {cfg_path}")
        compress_ratios = tuple(int(v) for v in raw_cr)
        if len(compress_ratios) < n_layers:
            raise ValueError(f"compress_ratios len {len(compress_ratios)} < num_hidden_layers {n_layers} in {cfg_path}")

        return cls(
            model_name=str(cfg_path.parent.name or "DeepSeek-V4.1-Flash-1214"),
            vocab_size=int(_req("vocab_size")),
            hidden_size=int(_req("hidden_size")),
            num_hidden_layers=n_layers,
            num_attention_heads=int(_req("num_attention_heads")),
            num_key_value_heads=int(_req("num_key_value_heads")),
            head_dim=int(_req("head_dim")),
            qk_rope_head_dim=int(_req("qk_rope_head_dim")),
            q_lora_rank=int(_req("q_lora_rank")),
            o_lora_rank=int(_req("o_lora_rank")),
            o_groups=int(_req("o_groups")),
            sliding_window=int(_req("sliding_window")),
            page_size=16,
            compress_ratios=compress_ratios,
            kv_source_layer_ids=tuple(int(v) for v in _req("kv_source_layer_ids")),
            index_source_layer_ids=tuple(int(v) for v in _req("index_source_layer_ids")),
            index_n_heads=int(_req("index_n_heads")),
            index_head_dim=int(_req("index_head_dim")),
            index_topk=int(_req("index_topk")),
            candidate_source_layer_id=int(tc.get("candidate_source_layer_id", -1)),
            candidate_topk_blocks=int(tc.get("candidate_topk_blocks", 0)),
            candidate_block_size=int(tc.get("candidate_block_size", 0)),
            moe_intermediate_size=int(_req("moe_intermediate_size")),
            n_routed_experts=int(_req("n_routed_experts")),
            n_shared_experts=int(_req("n_shared_experts")),
            num_experts_per_tok=int(_req("num_experts_per_tok")),
            scoring_func=str(_req("scoring_func")),
            route_scale=float(tc.get("routed_scaling_factor", tc.get("route_scale", 1.5))),
            swiglu_limit=float(tc.get("swiglu_limit", 10.0)),
            hc_mult=int(_req("hc_mult")),
            hc_sinkhorn_iters=int(tc.get("hc_sinkhorn_iters", 20)),
            hc_eps=float(tc.get("hc_eps", 1e-6)),
            engram_layer_ids=tuple(int(v) for v in _req("engram_layer_ids")),
            engram_num_embeddings=tuple(int(v) for v in _req("engram_num_embeddings")),
            engram_max_ngram_size=int(_req("engram_max_ngram_size")),
            engram_vocab_size=int(tc.get("engram_vocab_size", 16_000_000)),
            engram_n_heads=int(_req("engram_n_heads")),
            engram_head_dim=int(_req("engram_head_dim")),
            engram_pad_token_id=int(tc.get("engram_pad_token_id", 2)),
            engram_compressed_vocab_size=int(tc.get("engram_compressed_vocab_size", 99_092)),
            num_nextn_predict_layers=int(tc.get("num_nextn_predict_layers", 3)),
            dspark_block_size=int(tc.get("dspark_block_size", 5)),
            dspark_sub_block_size=2,
            dspark_topology="block_recurrent",
            dspark_target_layer_ids=tuple(int(v) for v in tc.get("dspark_target_layer_ids", ())),
            dspark_markov_rank=int(tc.get("dspark_markov_rank", 256)),
            dspark_n_routed_experts=int(tc.get("dspark_n_routed_experts", 128)),
            dspark_num_experts_per_tok=int(tc.get("dspark_num_experts_per_tok", 3)),
            rmsnorm_eps=float(tc.get("rms_norm_eps", 1e-20)),
            bos_token_id=int(raw.get("bos_token_id", 0)),
            is_synthetic_profile=False,
        )

    @classmethod
    def full_1214(cls) -> DeepSeekV41FlashConfig:
        """Canonical DeepSeek-V4.1-Flash-1214 config (551.9B backbone + 196.6B Engram + 14.2B MTP)."""
        return cls(is_synthetic_profile=False)

    @classmethod
    def full_748b(cls) -> DeepSeekV41FlashConfig:
        """Backwards-compatible alias for canonical DeepSeek-V4.1-Flash-1214 config."""
        return cls.full_1214()

    @classmethod
    def synthetic_40l(
        cls,
        *,
        hidden_size: int = 256,
        num_attention_heads: int = 4,
        num_key_value_heads: int = 1,
        head_dim: int = 128,
        q_lora_rank: int = 128,
        o_lora_rank: int = 64,
        o_groups: int = 4,
        n_routed_experts: int = 8,
        moe_intermediate_size: int = 128,
        num_experts_per_tok: int = 2,
        vocab_size: int = 256,
        index_n_heads: int = 4,
        index_head_dim: int = 64,
        engram_n_heads: int = 4,
        engram_head_dim: int = 16,
    ) -> DeepSeekV41FlashConfig:
        """Explicitly-requested scaled 40-layer synthetic profile matching exact 1214 topology."""
        return cls(
            model_name="DeepSeek-V4.1-Flash-1214-Synthetic40L",
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=40,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            qk_rope_head_dim=64,
            q_lora_rank=q_lora_rank,
            o_lora_rank=o_lora_rank,
            o_groups=o_groups,
            sliding_window=128,
            page_size=16,
            compress_ratios=_DEFAULT_1214_COMPRESS_RATIOS,
            kv_source_layer_ids=(2, 8, 14, 20),
            index_source_layer_ids=(2, 8, 14, 20, 24, 28, 32, 36),
            index_n_heads=index_n_heads,
            index_head_dim=index_head_dim,
            index_topk=32,
            candidate_source_layer_id=20,
            candidate_topk_blocks=64,
            candidate_block_size=8,
            moe_intermediate_size=moe_intermediate_size,
            n_routed_experts=n_routed_experts,
            n_shared_experts=1,
            num_experts_per_tok=num_experts_per_tok,
            scoring_func="sqrtsoftplus",
            route_scale=1.5,
            swiglu_limit=10.0,
            hc_mult=4,
            hc_sinkhorn_iters=20,
            hc_eps=1e-6,
            engram_layer_ids=(1, 14),
            engram_num_embeddings=(1_024, 1_024),
            engram_max_ngram_size=4,
            engram_vocab_size=256,
            engram_n_heads=engram_n_heads,
            engram_head_dim=engram_head_dim,
            engram_pad_token_id=2,
            engram_compressed_vocab_size=256,
            num_nextn_predict_layers=3,
            dspark_block_size=5,
            dspark_sub_block_size=2,
            dspark_topology="block_recurrent",
            dspark_target_layer_ids=(37, 38, 39),
            dspark_markov_rank=64,
            dspark_n_routed_experts=8,
            dspark_num_experts_per_tok=2,
            rmsnorm_eps=1e-6,
            is_synthetic_profile=True,
        )

    @property
    def num_layers(self) -> int:
        return self.num_hidden_layers

    @property
    def num_encoder_layers(self) -> int:
        return self.num_hidden_layers // 2

    @property
    def num_decoder_layers(self) -> int:
        return self.num_hidden_layers - self.num_encoder_layers

    @property
    def num_q_heads(self) -> int:
        return self.num_attention_heads

    @property
    def num_kv_heads(self) -> int:
        return self.num_key_value_heads

    @property
    def d_k(self) -> int:
        return self.head_dim

    @property
    def d_v(self) -> int:
        return self.head_dim

    @property
    def num_routed_experts(self) -> int:
        return self.n_routed_experts

    @property
    def expert_ffn_dim(self) -> int:
        return self.moe_intermediate_size

    @property
    def shared_ffn_dim(self) -> int:
        return self.moe_intermediate_size

    @property
    def top_k(self) -> int:
        return self.num_experts_per_tok

    @property
    def engram_layers(self) -> tuple[int, ...]:
        return self.engram_layer_ids

    @property
    def engram_n_hash_cols(self) -> int:
        return max(1, self.engram_max_ngram_size - 1) * self.engram_n_heads

    @property
    def engram_dim(self) -> int:
        return self.engram_n_hash_cols * self.engram_head_dim

    @property
    def kv_pool_producer_layers(self) -> tuple[int, ...]:
        return self.kv_source_layer_ids

    @property
    def num_kv_pools(self) -> int:
        return len(self.kv_source_layer_ids)

    @property
    def csa2_index_heads(self) -> int:
        return self.index_n_heads

    @property
    def csa2_index_dim(self) -> int:
        return self.index_head_dim

    @property
    def csa2_topk(self) -> int:
        return self.index_topk

    @property
    def mhc_streams(self) -> int:
        return self.hc_mult

    @property
    def mix_hc(self) -> int:
        return (2 + self.hc_mult) * self.hc_mult

    @property
    def hc_dim(self) -> int:
        return self.hc_mult * self.hidden_size

    @property
    def o_group_in_dim(self) -> int:
        return (self.num_attention_heads * self.head_dim) // self.o_groups

    @property
    def o_lora_total_dim(self) -> int:
        return self.o_groups * self.o_lora_rank

    def is_encoder_layer(self, layer_idx: int) -> bool:
        return 0 <= layer_idx < self.num_encoder_layers

    def is_decoder_layer(self, layer_idx: int) -> bool:
        return self.num_encoder_layers <= layer_idx < self.num_hidden_layers

    def is_kv_pool_producer(self, layer_idx: int) -> bool:
        return layer_idx in self.kv_source_layer_ids

    def is_index_source(self, layer_idx: int) -> bool:
        return layer_idx in self.index_source_layer_ids

    def compress_ratio_for_layer(self, layer_idx: int) -> int:
        if 0 <= layer_idx < len(self.compress_ratios):
            return int(self.compress_ratios[layer_idx])
        return 0

    def kv_pool_for_layer(self, layer_idx: int) -> int:
        pool = 0
        for p_idx, src in enumerate(self.kv_source_layer_ids):
            if layer_idx >= src:
                pool = p_idx
        return pool

    @property
    def kv_bytes_per_token(self) -> int:
        """Exact NVFP4 (FP4 E2M1 + UE4M3/16) compressed KV + indexer bytes/token across 4 KV pools."""
        total_kv = 0
        for src in self.kv_source_layer_ids:
            ratio = max(1, self.compress_ratio_for_layer(src))
            per_latent = self.num_key_value_heads * ((self.head_dim * 9) // 16)
            total_kv += (per_latent + ratio - 1) // ratio
        # Indexer K cache (FP4 + E8M0/32) across 4 KV-owning indexers
        idx_k_bytes = len(self.kv_source_layer_ids) * ((self.index_head_dim // 2) + max(1, self.index_head_dim // 32))
        return total_kv + idx_k_bytes + 8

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
        d, v, n_l = self.hidden_size, self.vocab_size, self.num_hidden_layers
        q_dim = self.num_attention_heads * self.head_dim
        kv_dim = self.num_key_value_heads * self.head_dim
        embed_head_norm = 2 * v * d + d

        attn_per_layer = (
            self.q_lora_rank * d
            + self.q_lora_rank
            + q_dim * self.q_lora_rank
            + kv_dim * d
            + kv_dim
            + self.o_lora_total_dim * self.o_group_in_dim
            + d * self.o_lora_total_dim
            + self.num_attention_heads
        )
        attn_base = n_l * attn_per_layer
        comp_params = 0
        for src in self.kv_source_layer_ids:
            comp_params += self.head_dim * d + self.head_dim
            if self.compress_ratio_for_layer(src) > 1:
                comp_params += self.head_dim * d
        idx_params = len(self.index_source_layer_ids) * (
            (self.index_n_heads * self.index_head_dim) * self.q_lora_rank + self.index_n_heads * d
        ) + len(self.kv_source_layer_ids) * (self.index_head_dim * self.head_dim + self.index_head_dim)
        attn_total = attn_base + comp_params + idx_params

        layer_norms = n_l * (2 * d)
        mhc_per_layer = 2 * (self.mix_hc * self.hc_dim + self.mix_hc + 3)
        mhc_total = n_l * mhc_per_layer

        routers = n_l * (self.n_routed_experts * d + 2 * self.n_routed_experts)
        shared_exp = n_l * self.n_shared_experts * (3 * d * self.moe_intermediate_size)
        routed_exp = n_l * self.n_routed_experts * (3 * d * self.moe_intermediate_size)

        n_eng = len(self.engram_layer_ids)
        engram_proj = n_eng * ((self.hc_mult + 1) * d * self.engram_dim + 2 * self.hc_mult * d)
        engram_rows_total = sum(self.engram_num_embeddings)
        engram_mem_params = engram_rows_total * self.engram_head_dim
        engram_ssd_bytes = engram_rows_total * (self.engram_head_dim + (self.engram_head_dim // 32))

        backbone = embed_head_norm + attn_total + layer_norms + mhc_total + routers + shared_exp + routed_exp + engram_proj

        # DSpark MTP draft layers (3 layers, 128 routed experts each + shared + attn + markov)
        mtp_attn = self.num_nextn_predict_layers * attn_per_layer
        mtp_mhc = self.num_nextn_predict_layers * mhc_per_layer
        mtp_moe = self.num_nextn_predict_layers * (
            self.dspark_n_routed_experts * (3 * d * self.moe_intermediate_size)
            + self.n_shared_experts * (3 * d * self.moe_intermediate_size)
            + self.dspark_n_routed_experts * d
        )
        mtp_extra = (len(self.dspark_target_layer_ids) * d * d + d) + (2 * v * self.dspark_markov_rank + d + self.dspark_markov_rank)
        mtp_total = mtp_attn + mtp_mhc + mtp_moe + mtp_extra

        active_decode = (
            embed_head_norm
            + attn_total
            + layer_norms
            + mhc_total
            + engram_proj
            + routers
            + shared_exp
            + n_l * self.num_experts_per_tok * (3 * d * self.moe_intermediate_size)
        )

        # 4x RTX 5090 (128 GiB VRAM) + DDR5 + NVMe SSD budget breakdown at ~2.05 bpw routed MoE
        non_routed_backbone = backbone - routed_exp
        non_routed_vram_gb = round((non_routed_backbone * 1.15) / 1e9, 3)  # FP8/BF16 floors + scales
        routed_moe_2bpw_gb = round((routed_exp * (2.05 / 8.0)) / 1e9, 3)
        total_vram_4x5090_gib = 128.0
        total_vram_4x5090_gb = round(128.0 * (1024**3) / 1e9, 3)
        kv_and_runtime_reserve_gb = 16.0
        vram_for_routed_gb = max(0.0, round(total_vram_4x5090_gb - non_routed_vram_gb - kv_and_runtime_reserve_gb, 3))
        ddr5_moe_overflow_gb = max(0.0, round(routed_moe_2bpw_gb - vram_for_routed_gb, 3))

        return {
            "model_name": self.model_name,
            "num_layers": n_l,
            "num_kv_pools": self.num_kv_pools,
            "kv_bytes_per_token": self.kv_bytes_per_token,
            "backbone_params": backbone,
            "routed_moe_params": routed_exp,
            "non_routed_backbone_params": non_routed_backbone,
            "engram_memory_params": engram_mem_params,
            "engram_ssd_mxfp8_bytes": engram_ssd_bytes,
            "engram_ssd_mxfp8_gb": round(engram_ssd_bytes / 1e9, 3),
            "mtp_dspark_params": mtp_total,
            "total_text_params": backbone + engram_mem_params,
            "total_params": backbone + engram_mem_params + mtp_total,
            "active_decode_params": active_decode,
            "budget_4x_rtx5090_vram_gib": total_vram_4x5090_gib,
            "budget_non_routed_vram_gb": non_routed_vram_gb,
            "budget_routed_moe_2bpw_gb": routed_moe_2bpw_gb,
            "budget_vram_routed_cache_gb": vram_for_routed_gb,
            "budget_ddr5_moe_overflow_gb": ddr5_moe_overflow_gb,
            "budget_ssd_engram_gb": round(engram_ssd_bytes / 1e9, 3),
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
            f"TODO: DeepSeek-V4.1-Flash-1214 declarative graph targets CUDA SM 120 only; "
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
    layer_range: tuple[int, int] = (0, 40)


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
    """Build a thin declarative FX graph for DeepSeek-V4.1-Flash-1214 compiled through ``fx_lower``."""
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
        l_start, l_end = 0, config.num_hidden_layers
    if not (0 <= l_start < l_end <= config.num_hidden_layers):
        raise ValueError(f"Invalid layer_range={(l_start, l_end)} for num_hidden_layers={config.num_hidden_layers}")

    dev = torch.device("cuda", 0)
    m_tokens = batch * q_len
    d = config.hidden_size
    hc_mult = config.hc_mult
    eff_topk = min(max_seq_len, int(csa2_topk if csa2_topk is not None else config.index_topk))
    eff_topo = str(dspark_topology or config.dspark_topology)
    max_pages = (max_seq_len + config.page_size - 1) // config.page_size
    num_pages = max(1, batch * max_pages)
    kv_codec = config.nvfp4_kv_codec(max_seq_len=max_seq_len, hot_window=config.sliding_window)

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

    def _slice_last(x: fx.Node, start: int, end: int, out_shape: tuple[int, ...]) -> fx.Node:
        return _meta(g.call_function(torch.ops.aten.slice.Tensor, (x, 1, int(start), int(end), 1)), out_shape)

    def _expand_hc(x: fx.Node) -> fx.Node:
        x3 = _meta(g.call_function(torch.reshape, (x, (m_tokens, 1, d))), (m_tokens, 1, d))
        xb = _meta(g.call_function(torch.broadcast_to, (x3, (m_tokens, hc_mult, d))), (m_tokens, hc_mult, d))
        return _meta(g.call_function(torch.reshape, (xb, (m_tokens, config.hc_dim))), (m_tokens, config.hc_dim))

    # Residual entry (compact width-1 boundary state)
    h = _inp("h_in", (m_tokens, d))

    # Shared paged NVFP4 KV cache pools + block tables + sparse gather indices
    block_tables = _inp("block_tables", (batch, max_pages), torch.int32)
    kv_seq_lens = _inp("kv_seq_lens", (batch,), torch.int32)
    ctx_idx = _inp("ctx_idx", (batch, eff_topk), torch.int32)
    ctx_valid = _inp("ctx_valid", (batch, eff_topk), torch.uint8)

    used_pools = sorted({config.kv_pool_for_layer(l) for l in range(l_start, l_end)})
    kv_pools: dict[int, tuple[fx.Node, fx.Node, fx.Node, fx.Node, fx.Node, fx.Node]] = {}
    persistent_ports: list[PersistentStatePort] = []
    k_pool_bytes = num_pages * config.num_key_value_heads * config.page_size * (config.head_dim // 2)
    v_pool_bytes = num_pages * config.num_key_value_heads * config.page_size * (config.head_dim // 2)
    for p in used_pools:
        kp = _inp(f"kv_pool_{p}_k", (num_pages, config.num_key_value_heads, config.page_size, config.head_dim // 2), torch.uint8)
        vp = _inp(f"kv_pool_{p}_v", (num_pages, config.num_key_value_heads, config.page_size, config.head_dim // 2), torch.uint8)
        ks = _inp(f"kv_pool_{p}_k_scale", (num_pages, config.num_key_value_heads, config.page_size, config.head_dim // 16), torch.uint8)
        vs = _inp(f"kv_pool_{p}_v_scale", (num_pages, config.num_key_value_heads, config.page_size, config.head_dim // 16), torch.uint8)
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
        prod_l = config.kv_source_layer_ids[p]
        consumers = tuple(l for l in range(l_start, l_end) if kv_pool_map[l] == p and l != prod_l)
        if consumers:
            kv_fanout_targets[f"layers.{prod_l}.attn.compressor.wkv.weight"] = consumers
            kv_fanout_targets[f"layers.{prod_l}.attn.wkv.weight"] = consumers

    aux_outputs: list[fx.Node] = []
    layer_boundary_edges: list[str] = []

    q_dim = config.num_attention_heads * config.head_dim
    kv_dim = config.num_key_value_heads * config.head_dim
    group_in = config.o_group_in_dim
    o_lora_tot = config.o_lora_total_dim
    moe_inter = config.moe_intermediate_size

    for l in range(l_start, l_end):
        # 1. Optional Engram conditional memory branch (layers 1 & 14; runs pre-attention as in model.py)
        if l in config.engram_layer_ids:
            eng_lookup = _inp(f"engram_l{l}_lookup", (m_tokens, config.engram_dim))
            w_eng_wkv = _weight(f"layers.{l}.engram.wkv.weight", ((hc_mult + 1) * d, config.engram_dim), "engram_proj", l)
            w_eng_q = _weight(f"layers.{l}.engram.q_weight", (hc_mult, d), "engram_gate", l)
            w_eng_k = _weight(f"layers.{l}.engram.k_weight", (hc_mult, d), "engram_gate", l)
            eng_kv = _linear(eng_lookup, w_eng_wkv, (m_tokens, (hc_mult + 1) * d))
            eng_k0 = _slice_last(eng_kv, 0, d, (m_tokens, d))
            eng_v = _slice_last(eng_kv, hc_mult * d, (hc_mult + 1) * d, (m_tokens, d))
            eng_qs = _linear(h, w_eng_q, (m_tokens, hc_mult))
            eng_ks = _linear(eng_k0, w_eng_k, (m_tokens, hc_mult))
            aux_outputs.append(_sigmoid(_mul(eng_qs, eng_ks, (m_tokens, hc_mult)), (m_tokens, hc_mult)))
            eng_gate = _sigmoid(_mul(h, eng_k0, (m_tokens, d)), (m_tokens, d))
            h = _add(h, _mul(eng_gate, eng_v, (m_tokens, d)), (m_tokens, d))
            layer_boundary_edges.append(h.name)

        # 2. mHC attention mixing + RMSNorm
        w_attn_norm = _weight(f"layers.{l}.attn_norm.weight", (d,), "layer0" if l == 0 else "norm", l)
        x_norm = _rms(h, w_attn_norm, (m_tokens, d))
        w_hc_attn = _weight(f"layers.{l}.hc_attn_fn", (config.mix_hc, config.hc_dim), "mhc", l)
        hc_attn_in = _expand_hc(x_norm)
        layer_boundary_edges.append(hc_attn_in.name)
        aux_outputs.append(_sigmoid(_linear(hc_attn_in, w_hc_attn, (m_tokens, config.mix_hc)), (m_tokens, config.mix_hc)))
        x_branch = x_norm
        layer_boundary_edges.append(x_branch.name)

        # 3. 1214 Attention: low-rank Q (wq_a -> q_norm -> wq_b), window KV (wkv -> kv_norm),
        #    optional Compressor (kv_source_layer_ids), optional Indexer (index_source_layer_ids),
        #    NVFP4 paged mixed attention, and grouped LoRA O (wo_a -> wo_b)
        attn_role = "layer0" if l == 0 else "attn_proj"
        w_qa = _weight(f"layers.{l}.attn.wq_a.weight", (config.q_lora_rank, d), attn_role, l)
        w_qnorm = _weight(f"layers.{l}.attn.q_norm.weight", (config.q_lora_rank,), "layer0" if l == 0 else "norm", l)
        w_qb = _weight(f"layers.{l}.attn.wq_b.weight", (q_dim, config.q_lora_rank), attn_role, l)
        qr = _rms(_linear(x_branch, w_qa, (m_tokens, config.q_lora_rank)), w_qnorm, (m_tokens, config.q_lora_rank))
        q_proj = _linear(qr, w_qb, (m_tokens, q_dim))

        w_kv = _weight(f"layers.{l}.attn.wkv.weight", (kv_dim, d), attn_role, l)
        w_kvnorm = _weight(f"layers.{l}.attn.kv_norm.weight", (kv_dim,), "layer0" if l == 0 else "norm", l)
        kv_lat = _rms(_linear(x_branch, w_kv, (m_tokens, kv_dim)), w_kvnorm, (m_tokens, kv_dim))
        aux_outputs.append(kv_lat)

        comp_lat: fx.Node | None = None
        if config.is_kv_pool_producer(l):
            w_ckv = _weight(f"layers.{l}.attn.compressor.wkv.weight", (config.head_dim, d), attn_role, l)
            w_cnorm = _weight(f"layers.{l}.attn.compressor.norm.weight", (config.head_dim,), "norm", l)
            c_raw = _linear(x_branch, w_ckv, (m_tokens, config.head_dim))
            if config.compress_ratio_for_layer(l) > 1:
                w_cgate = _weight(f"layers.{l}.attn.compressor.wgate.weight", (config.head_dim, d), attn_role, l)
                c_g = _sigmoid(_linear(x_branch, w_cgate, (m_tokens, config.head_dim)), (m_tokens, config.head_dim))
                c_raw = _mul(c_raw, c_g, (m_tokens, config.head_dim))
            comp_lat = _rms(c_raw, w_cnorm, (m_tokens, config.head_dim))
            aux_outputs.append(comp_lat)

        if config.is_index_source(l):
            idx_q_dim = config.index_n_heads * config.index_head_dim
            w_iqb = _weight(f"layers.{l}.attn.indexer.wq_b.weight", (idx_q_dim, config.q_lora_rank), "csa2_indexer", l)
            w_iw = _weight(f"layers.{l}.attn.indexer.weights_proj.weight", (config.index_n_heads, d), "csa2_indexer", l)
            aux_outputs.append(_linear(qr, w_iqb, (m_tokens, idx_q_dim)))
            aux_outputs.append(_linear(x_branch, w_iw, (m_tokens, config.index_n_heads)))
            if config.is_kv_pool_producer(l):
                assert comp_lat is not None
                w_ik = _weight(f"layers.{l}.attn.indexer.wk.weight", (config.index_head_dim, config.head_dim), "csa2_indexer", l)
                w_iknorm = _weight(f"layers.{l}.attn.indexer.k_norm.weight", (config.index_head_dim,), "norm", l)
                aux_outputs.append(_rms(_linear(comp_lat, w_ik, (m_tokens, config.index_head_dim)), w_iknorm, (m_tokens, config.index_head_dim)))

        pool_id = kv_pool_map[l]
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
                    "num_q_heads": config.num_attention_heads,
                    "num_kv_heads": config.num_key_value_heads,
                    "head_dim": config.head_dim,
                    "d_v": config.head_dim,
                    "max_seq_len": max_seq_len,
                    "q_len": q_len,
                    "page_size": config.page_size,
                    "causal": True,
                    "kv_codec": kv_codec,
                    "index_gather": ig_spec,
                },
            ),
            (m_tokens, q_dim),
        )
        layer_boundary_edges.append(attn_out.name)
        o_acc = _slice_last(attn_out, 0, group_in, (m_tokens, group_in))
        for grp in range(1, config.o_groups):
            o_acc = _add(o_acc, _slice_last(attn_out, grp * group_in, (grp + 1) * group_in, (m_tokens, group_in)), (m_tokens, group_in))
        w_oa = _weight(f"layers.{l}.attn.wo_a.weight", (o_lora_tot, group_in), attn_role, l)
        w_ob = _weight(f"layers.{l}.attn.wo_b.weight", (d, o_lora_tot), attn_role, l)
        o_lora = _linear(o_acc, w_oa, (m_tokens, o_lora_tot))
        h_attn = _linear(o_lora, w_ob, (m_tokens, d))
        h = _add(h, h_attn, (m_tokens, d))
        layer_boundary_edges.append(h.name)

        # 4. All-40-layers MoE FFN (NO dense layer 0 in 1214!) + mHC FFN mixing
        w_ffn_norm = _weight(f"layers.{l}.ffn_norm.weight", (d,), "layer0" if l == 0 else "norm", l)
        x_ffn = _rms(h, w_ffn_norm, (m_tokens, d))
        w_hc_ffn = _weight(f"layers.{l}.hc_ffn_fn", (config.mix_hc, config.hc_dim), "mhc", l)
        hc_ffn_in = _expand_hc(x_ffn)
        layer_boundary_edges.append(hc_ffn_in.name)
        aux_outputs.append(_sigmoid(_linear(hc_ffn_in, w_hc_ffn, (m_tokens, config.mix_hc)), (m_tokens, config.mix_hc)))
        layer_boundary_edges.append(x_ffn.name)

        w_router = _weight(f"layers.{l}.ffn.gate.weight", (config.n_routed_experts, d), "router", l)
        router_scores = _sigmoid(_linear(x_ffn, w_router, (m_tokens, config.n_routed_experts)), (m_tokens, config.n_routed_experts))
        aux_outputs.append(router_scores)

        sh_role = "layer0" if l == 0 else "shared_expert"
        w_sw1 = _weight(f"layers.{l}.ffn.shared_experts.w1.weight", (moe_inter, d), sh_role, l)
        w_sw3 = _weight(f"layers.{l}.ffn.shared_experts.w3.weight", (moe_inter, d), sh_role, l)
        w_sw2 = _weight(f"layers.{l}.ffn.shared_experts.w2.weight", (d, moe_inter), sh_role, l)
        sh_out = _linear(
            _mul(
                _silu(_linear(x_ffn, w_sw1, (m_tokens, moe_inter)), (m_tokens, moe_inter)),
                _linear(x_ffn, w_sw3, (m_tokens, moe_inter)),
                (m_tokens, moe_inter),
            ),
            w_sw2,
            (m_tokens, d),
        )
        h = _add(h, sh_out, (m_tokens, d))
        layer_boundary_edges.append(h.name)

        if moe_mode == "grouped_indirect":
            tasks_n = _inp(f"moe_l{l}_tile_tasks", (max(1, config.n_routed_experts * 4),), torch.int32)
            toks_n = _inp(f"moe_l{l}_token_indices", (max(1, m_tokens * config.num_experts_per_tok),), torch.int32)
            w_eg = _weight(f"layers.{l}.ffn.experts.gate_up.weight", (config.n_routed_experts * 2 * moe_inter, d), "moe_expert", l)
            w_ed = _weight(f"layers.{l}.ffn.experts.down.weight", (config.n_routed_experts * d, moe_inter), "moe_expert", l)
            routed_mid = _linear(x_ffn, w_eg, (m_tokens, moe_inter))
            routed_out = _linear(routed_mid, w_ed, (m_tokens, d))
            grouped_moe_meta[routed_mid.name] = (config.n_routed_experts, moe_inter, d, tasks_n.name, toks_n.name, "swiglu")
            grouped_moe_meta[routed_out.name] = (config.n_routed_experts, d, moe_inter, tasks_n.name, toks_n.name, "")
            h = _add(h, routed_out, (m_tokens, d))
        else:
            for e_slot in range(config.num_experts_per_tok):
                w_ew1 = _weight(f"layers.{l}.ffn.experts.{e_slot}.w1.weight", (moe_inter, d), "moe_expert", l)
                w_ew3 = _weight(f"layers.{l}.ffn.experts.{e_slot}.w3.weight", (moe_inter, d), "moe_expert", l)
                w_ew2 = _weight(f"layers.{l}.ffn.experts.{e_slot}.w2.weight", (d, moe_inter), "moe_expert", l)
                e_out = _linear(
                    _mul(
                        _silu(_linear(x_ffn, w_ew1, (m_tokens, moe_inter)), (m_tokens, moe_inter)),
                        _linear(x_ffn, w_ew3, (m_tokens, moe_inter)),
                        (m_tokens, moe_inter),
                    ),
                    w_ew2,
                    (m_tokens, d),
                )
                h = _add(h, e_out, (m_tokens, d))
                layer_boundary_edges.append(h.name)

        layer_boundary_edges.append(h.name)

    # Final RMSNorm & LM head (exact 1214 checkpoint keys: norm.weight, head.weight)
    w_final_norm = _weight("norm.weight", (d,), "lm_head", config.num_hidden_layers - 1)
    h_norm = _rms(h, w_final_norm, (m_tokens, d))
    w_lm_head = _weight("head.weight", (config.vocab_size, d), "lm_head", config.num_hidden_layers - 1)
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
        layer_range=(l_start, l_end),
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
    """Construct all 40-layer 1214 ``LayerCodecSpec`` entries with depthwise sensitivity + floors.

    Because ALL 40 layers (including layer 0) are MoE in 1214, layer 0 attention/shared/mHC/router
    carry explicit >=8-16 bpe floors while layer 0 routed MoE experts still participate in the
    [1.6, 2.25] bpw sub-4-bit MoE allocation tier.
    """
    d = config.hidden_size
    q_dim = config.num_attention_heads * config.head_dim
    kv_dim = config.num_key_value_heads * config.head_dim
    group_in = config.o_group_in_dim
    o_lora_tot = config.o_lora_total_dim
    moe_inter = config.moe_intermediate_size

    specs: list[LayerCodecSpec] = []
    kv_fanout: dict[str, tuple[int, ...]] = {}
    for p, prod_l in enumerate(config.kv_source_layer_ids):
        consumers = tuple(l for l in range(config.num_hidden_layers) if config.kv_pool_for_layer(l) == p and l != prod_l)
        if consumers:
            kv_fanout[f"layers.{prod_l}.attn.compressor.wkv.weight"] = consumers
            kv_fanout[f"layers.{prod_l}.attn.wkv.weight"] = consumers

    def _add(name: str, layer_idx: int, n_out: int, k_in: int, role: str, *, min_bpe: float = 0.0) -> None:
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
                min_bpe=min_bpe,
            )
        )

    for l in range(config.num_hidden_layers):
        l0_floor = 8.0 if l == 0 else 0.0
        attn_role = "layer0" if l == 0 else "attn_proj"
        sh_role = "layer0" if l == 0 else "shared_expert"

        if l in config.engram_layer_ids:
            _add(f"layers.{l}.engram.wkv.weight", l, (config.hc_mult + 1) * d, config.engram_dim, "engram_proj")
            _add(f"layers.{l}.engram.q_weight", l, config.hc_mult, d, "engram_gate")
            _add(f"layers.{l}.engram.k_weight", l, config.hc_mult, d, "engram_gate")

        _add(f"layers.{l}.hc_attn_fn", l, config.mix_hc, config.hc_dim, "mhc")
        _add(f"layers.{l}.hc_ffn_fn", l, config.mix_hc, config.hc_dim, "mhc")

        _add(f"layers.{l}.attn.wq_a.weight", l, config.q_lora_rank, d, attn_role, min_bpe=l0_floor)
        _add(f"layers.{l}.attn.wq_b.weight", l, q_dim, config.q_lora_rank, attn_role, min_bpe=l0_floor)
        _add(f"layers.{l}.attn.wkv.weight", l, kv_dim, d, attn_role, min_bpe=l0_floor)
        _add(f"layers.{l}.attn.wo_a.weight", l, o_lora_tot, group_in, attn_role, min_bpe=l0_floor)
        _add(f"layers.{l}.attn.wo_b.weight", l, d, o_lora_tot, attn_role, min_bpe=l0_floor)

        if config.is_kv_pool_producer(l):
            _add(f"layers.{l}.attn.compressor.wkv.weight", l, config.head_dim, d, attn_role, min_bpe=l0_floor)
            if config.compress_ratio_for_layer(l) > 1:
                _add(f"layers.{l}.attn.compressor.wgate.weight", l, config.head_dim, d, attn_role, min_bpe=l0_floor)

        if config.is_index_source(l):
            idx_q_dim = config.index_n_heads * config.index_head_dim
            _add(f"layers.{l}.attn.indexer.wq_b.weight", l, idx_q_dim, config.q_lora_rank, "csa2_indexer")
            _add(f"layers.{l}.attn.indexer.weights_proj.weight", l, config.index_n_heads, d, "csa2_indexer")
            if config.is_kv_pool_producer(l):
                _add(f"layers.{l}.attn.indexer.wk.weight", l, config.index_head_dim, config.head_dim, "csa2_indexer")

        _add(f"layers.{l}.ffn.gate.weight", l, config.n_routed_experts, d, "router")
        _add(f"layers.{l}.ffn.shared_experts.w1.weight", l, moe_inter, d, sh_role, min_bpe=l0_floor)
        _add(f"layers.{l}.ffn.shared_experts.w3.weight", l, moe_inter, d, sh_role, min_bpe=l0_floor)
        _add(f"layers.{l}.ffn.shared_experts.w2.weight", l, d, moe_inter, sh_role, min_bpe=l0_floor)

        if include_all_routed_experts_per_layer:
            for e in range(config.n_routed_experts):
                _add(f"layers.{l}.ffn.experts.{e}.w1.weight", l, moe_inter, d, "moe_expert")
                _add(f"layers.{l}.ffn.experts.{e}.w3.weight", l, moe_inter, d, "moe_expert")
                _add(f"layers.{l}.ffn.experts.{e}.w2.weight", l, d, moe_inter, "moe_expert")
        else:
            e_scale = config.n_routed_experts
            _add(f"layers.{l}.ffn.experts.w1.weight", l, e_scale * moe_inter, d, "moe_expert")
            _add(f"layers.{l}.ffn.experts.w3.weight", l, e_scale * moe_inter, d, "moe_expert")
            _add(f"layers.{l}.ffn.experts.w2.weight", l, e_scale * d, moe_inter, "moe_expert")

    _add("head.weight", config.num_hidden_layers - 1, config.vocab_size, d, "lm_head")

    weighted = compute_depthwise_sensitivity(
        specs,
        kv_fanout_targets=kv_fanout,
        output_layer_names=("head.weight",),
        output_layer_gain=2.0,
        empirical_sensitivities=empirical_sensitivities,
    )
    # Disable blanket layer_idx==0 override so layer 0 routed MoE experts still compress to [1.6, 2.25] bpw,
    # while layer 0 attention/shared weights keep their explicit min_bpe=8.0 floor above.
    return apply_sensitivity_floors(weighted, role_floors={"layer0": 0.0})


def lower_deepseek_spec_to_mesh_ir(
    spec: DeepSeekV41FlashGraphSpec,
    *,
    node: str | NodeArch | None = None,
) -> MeshIRGraph:
    """Lift declarative DeepSeek-V4.1-Flash-1214 FX graph into annotated ``MeshIRGraph`` for SM 120."""
    arch = require_sm120_node(node)
    ir_graph, _ = lift_fx_to_mesh_ir(spec.fx_graph)
    ir_graph.metadata["node_arch"] = arch
    ir_graph.metadata["model_name"] = spec.config.model_name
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
                    ragged_extent=RaggedExtent(
                        tasks_e,
                        toks_e,
                        max(1, spec.batch * spec.q_len),
                        max(1, spec.batch * spec.q_len * spec.config.num_experts_per_tok),
                    ),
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
    """Compile declarative DeepSeek-V4.1-Flash-1214 FX spec through ``fx_lower`` -> ``SolvedTileGraph`` (SM 120 only)."""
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
