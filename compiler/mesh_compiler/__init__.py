# SPDX-License-Identifier: Apache-2.0
"""MeshIR compiler package: canonical factored IR, solvers, AD, lowering, and executors."""

from __future__ import annotations

from .binary_tiles import BinaryProduct, BinaryTable, PageProgram
from .tile_codec import BinaryFormat, PhaseBlock, PhaseRadix, TileHeader, unpack_binary, unpack_phases
from .artifact_cache import ArtifactCache, ArtifactCacheStats, ArtifactKey
from .bridge import MeshTransportClient, probe_live_mesh0_stat
from .codec_algebra import (
    ATOM_FP4_E2M1, ATOM_FP8_E4M3, ATOM_FP32, ATOM_INT4, ATOM_INT6, ATOM_INT8,
    ATOM_LUT4_16, ATOM_RVQ_27B, ATOM_WIRE_BF16, ATOM_ZERO, AtomKind, BlockSplitSum, BlockStratum, CodecAtom,
    CodecDescriptor, CodecExpr, CodecFrontierPoint, CodecSynthesisResult, DiagonalGauge,
    KVCacheCodec, OperatorMoments, OrthoWrap, RecurrentCarryCodec, ResidualCode, RoundingMode,
    SparseOutlierSplit, StreamLutCode, SubspaceSplitSum, WaterfillingBreakpoint, WaterfillingBreakpointTable,
    antithetic_fwht64_basis, best_hw_operand_for_codec, bulk_bpe_of,
    codec_expr_tag, effective_bpe, evaluate_codec_expr,
    evaluate_operator_moments, pareto_nondominated, select_by_cost_vector, synthesize_codec_expr,
    synthesize_codec_frontier, synthesize_waterfilling_breakpoint_table, walsh_row_mask64,
)
from .codec_micro_ir import ResidualSubOp, SliceStratumOp
from .codec_optimizer import (
    LayerCodecAssignment, LayerCodecCandidate, LayerCodecSpec, NetworkCodecPlan,
    OnlineActivationStats, PackedWeightBundle, PackedWeightEntry,
    fwht64_antithetic_torch, measure_2d_operand_moments, measure_operand_moments,
    optimize_network_codecs, pack_residual_svd_mmse,
    pack_weights_for_solved_graph, quantize_block64_ldlq, solve_diagonal_gauge,
)
from .eager_guard import (
    ASSENT_PHRASE, EagerPyTorchForbiddenError, EagerPyTorchGuardMode,
    NumpyTensorNamespaceForbiddenError, allow_compiler_frontend,
    assert_no_numpy_in_tensor_namespace, eager_guard_status, ensure_thread_eager_guard,
    install_eager_pytorch_guard, install_numpy_tensor_guard, request_letter_by_letter_assent,
)
from .graph_lowering_dp import (
    GraphLoweringPlan, PhysicalEdgeRepr, PhysicalStreamSpec, SolvedTileEdge, SolvedTileGraph, SolvedTileOp,
    compile_to_solved_tile_graph,
)
from .hardware_model import (
    M4_PRO_NODE, M5_MAX_NODE, M5_ULTRA_NODE, NODE_REGISTRY, RTX_5090_NODE,
    ClusterGraph, CodecStructure, ComputeUnitArch, CutCommCost, DieArch, HwOperand,
    LocalKernelCost, MmaUnitSpec, NodeArch, TilingFeasibility,
    derive_active_die_bw, derive_codec_bw, derive_cut_comm_cost, derive_gemv_mma_crossover_m,
    derive_heterogeneous_shares, derive_local_linear_cost, derive_split_k,
    derive_tiling_and_occupancy, get_node_arch, load_node_registry_json,
    query_host_wired_headroom_bytes, rebalance_cluster, register_node_arch,
)
from .metal_solved_exec import CompiledMetalSolvedGraph
from .no_numpy_guard import (
    NumpyForbiddenError, install_no_numpy_guard, lint_no_numpy_paths,
    lint_mesh_paths, lint_mesh_source, lint_shell_command, lint_no_numpy_source, lint_shell_command_no_numpy,
)
from .numerics_ir import IRNode, IRValue, MeshIRGraph
from .sm120_backend import CompiledSM120MeshGraph
from .solver_dispatch import IndirectGridSpec, LoweredSolvedGraph, lower_solved_tile_graph
from .solver_ledger import (
    EMPTY_SOLVER_LEDGER, LedgerReceipt, MissingSolverPropertyError, SCOPE_ADVISORY,
    SCOPE_EXECUTION_BACKEND, SCOPE_LOWERING, SCOPE_VERIFICATION, SolverLedger, SolverProperty,
    SolverPropertyError, SolverPropertyIgnoredError, SolverPropertyLostError, require_solver_ledger,
)
from .tile_graph_ad import DifferentiatedGraphResult, differentiate_mesh_ir_graph
from .page_table_ir import (
    CooperativePageTablePlan, NodePageTablePlan, PersistentStatePort,
    pack_cooperative_page_table, pack_node_page_table,
)

install_no_numpy_guard()
install_eager_pytorch_guard()
install_numpy_tensor_guard()

__all__ = [
    "BinaryFormat", "BinaryProduct", "BinaryTable", "PageProgram", "PhaseBlock", "PhaseRadix", "TileHeader", "unpack_binary", "unpack_phases",
    "ASSENT_PHRASE", "ATOM_FP4_E2M1", "ATOM_FP8_E4M3", "ATOM_FP32", "ATOM_INT4", "ATOM_INT6",
    "ATOM_INT8", "ATOM_LUT4_16", "ATOM_RVQ_27B", "ATOM_WIRE_BF16", "ATOM_ZERO",
    "EMPTY_SOLVER_LEDGER", "M4_PRO_NODE", "M5_MAX_NODE",
    "M5_ULTRA_NODE", "NODE_REGISTRY", "RTX_5090_NODE",
    "ArtifactCache", "ArtifactCacheStats", "ArtifactKey", "AtomKind",
    "BlockSplitSum", "BlockStratum", "ClusterGraph", "CodecAtom",
    "CodecDescriptor", "CodecExpr", "CodecFrontierPoint", "CodecStructure", "CodecSynthesisResult",
    "CompiledMetalSolvedGraph", "CompiledSM120MeshGraph", "ComputeUnitArch",
    "CooperativePageTablePlan", "CutCommCost", "DiagonalGauge", "DieArch", "DifferentiatedGraphResult",
    "EagerPyTorchForbiddenError",
    "EagerPyTorchGuardMode", "GraphLoweringPlan", "HwOperand", "IRNode", "IRValue", "IndirectGridSpec", "KVCacheCodec",
    "LayerCodecAssignment", "LayerCodecCandidate", "LayerCodecSpec", "LedgerReceipt", "LocalKernelCost",
    "LoweredSolvedGraph", "MeshIRGraph",
    "MeshTransportClient", "MissingSolverPropertyError", "MmaUnitSpec", "NetworkCodecPlan",
    "NodeArch", "NodePageTablePlan", "NumpyForbiddenError", "NumpyTensorNamespaceForbiddenError",
    "OperatorMoments", "OrthoWrap", "PackedWeightBundle", "PackedWeightEntry", "PersistentStatePort",
    "PhysicalEdgeRepr", "PhysicalStreamSpec",
    "RecurrentCarryCodec", "ResidualCode", "ResidualSubOp", "RoundingMode",
    "SCOPE_ADVISORY", "SCOPE_EXECUTION_BACKEND", "SCOPE_LOWERING", "SCOPE_VERIFICATION",
    "SliceStratumOp", "SolvedTileEdge", "SolvedTileGraph", "SolvedTileOp",
    "SolverLedger", "SolverProperty", "SolverPropertyError", "SolverPropertyIgnoredError", "SolverPropertyLostError",
    "SparseOutlierSplit", "StreamLutCode", "SubspaceSplitSum", "TilingFeasibility",
    "allow_compiler_frontend", "antithetic_fwht64_basis", "assert_no_numpy_in_tensor_namespace",
    "best_hw_operand_for_codec", "bulk_bpe_of",
    "codec_expr_tag",
    "compile_to_solved_tile_graph",
    "derive_active_die_bw", "derive_codec_bw", "derive_cut_comm_cost", "derive_gemv_mma_crossover_m",
    "derive_heterogeneous_shares", "derive_local_linear_cost", "derive_split_k",
    "derive_tiling_and_occupancy", "differentiate_mesh_ir_graph", "eager_guard_status",
    "effective_bpe", "ensure_thread_eager_guard", "evaluate_codec_expr", "evaluate_operator_moments",
    "fwht64_antithetic_torch", "get_node_arch",
    "install_eager_pytorch_guard", "install_no_numpy_guard", "install_numpy_tensor_guard",
    "lint_mesh_paths", "lint_mesh_source", "lint_shell_command",
    "lint_no_numpy_paths", "lint_no_numpy_source",
    "lint_shell_command_no_numpy", "load_node_registry_json",
    "lower_solved_tile_graph", "optimize_network_codecs",
    "pack_cooperative_page_table", "pack_node_page_table", "pack_residual_svd_mmse",
    "pack_weights_for_solved_graph", "probe_live_mesh0_stat",
    "quantize_block64_ldlq", "query_host_wired_headroom_bytes", "rebalance_cluster",
    "register_node_arch", "request_letter_by_letter_assent", "require_solver_ledger",
    "pareto_nondominated", "select_by_cost_vector", "solve_diagonal_gauge",
    "synthesize_codec_expr", "synthesize_codec_frontier", "walsh_row_mask64",
]
