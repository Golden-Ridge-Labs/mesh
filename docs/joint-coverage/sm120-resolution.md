# SM120 launch and readout evidence · 12 December 2026

[Checklist 14](../checklists/14-joint-compiler-closure.md) B07.1–B07.3 and [comparison records](comparison-checklist.md) OBS268–OBS352 as enumerated below. See independent review below.

## Diagnosis

On both RTX 5090 hosts the current 512-row flat residual case reproduced the NVRTC failure before the change. The selected activation was FP8. The multi-stratum loader assumed a BF16 pointer while the prologue only declared `fast_a` and `a_batch` for BF16. Both names failed to resolve. Defining them unconditionally would have read two bytes from a one-byte stream. The typed input path now reads E4M3 data and its aligned block-32 exponent tail and writes BF16 fragments into the shared tile.

Each GPU on ws-1 and ws-2 reported 101376 bytes per opt-in thread block via `torch.cuda.get_device_properties(i).shared_memory_per_block_optin`. The archived 116736-byte request exceeded capacity by 15360 bytes. The archive lacks the rejected tile and codec, so the exact old allocation cannot be reconstructed from its diagnostic. The current automatic case instead encountered an unsupported FP32 activation. A subsequent run with priced wide products exposed a late error budget breach at 0.00679119 for M=512 and 0.00679122 for M=2048. The graph solver had credited the activation with a compound codec even when the encoder wrote the primary atom.

- `ff5825b0b` changes the explicit staging calculation in [codec_micro_ir.py](../../compiler/mesh_compiler/codec_micro_ir.py) and [sm120_tc_jit.py](../../compiler/mesh_compiler/sm120_tc_jit.py). The model counts encoded payload, scale words, pipelined buffers, unpack scratch and LUT storage. Sequential strata reuse shared storage. It also adds the typed activation loads and prices wide products in [tile_monoid_ir.py](../../compiler/mesh_compiler/tile_monoid_ir.py).
- `06ba0d1cd` charges physical activation conversion error in [graph_lowering_dp.py](../../compiler/mesh_compiler/graph_lowering_dp.py) while considering alternatives. The selected automatic plans consume FP32 storage for both operands. They reuse the same staged BF16 buffers for all four products of the rounded high part and rounded residual of each operand. This is approximate arithmetic. These runs establish neither exact FP32 semantics nor a low-bit compression win.

## Operational measurement

The branch checkouts on both hosts ran the same code at `06ba0d1cd`. Run `PYTHONPATH=compiler:bin OMP_NUM_THREADS=8 /home/user/vllm/.venv/bin/python -u -` from the repository root on each host. The inline invocation used `runpy.run_path("bin/mesh-pareto-certify.py", run_name="cert")`, `generate_certified_domain(available_cluster_ranks=4)` and the eight reference specs whose names begin with `ref_ridge_res_i8` or `ref_ridge_auto54`. For each original index i, call `_certify_single_program(spec, node=RTX_5090_NODE, available_cluster_ranks=4, n_trials=2, seed_offset=_program_seed_offset(i))`. A forwarding wrapper logged the generated source's kernel name and shared bytes alongside the plan's SRAM bytes. It left the plan, source and dispatches unchanged. GPU times below are observations only.

The current domain is `2be15f8b3d0103a28225eeaa`. The archived domain prefix is `714d2a849e16`. This is a rerun of named anchors with current domain seeds. The historical input bytes and plan identities are unverified. Each row compiled, launched on one requested rank on CUDA device 0 and returned a sampled dyadic readout. K and N were 4096. Heavy cases put 95% of energy in 256 outlier channels. The relative RMSE limit for automatic cases was 0.001995. Residual cases specified two block-64 INT8 weight terms and no limit. Reported bytes per CTA matched between the selected plan and the emitted contraction in every row. GPU latency is the two-trial CUDA event mean divided by M.

| Record | Host | M | Distribution | Weights | Shared bytes | Split K | Dispatches | SNR dB | Budget | µs per row |
|---|---|---:|---|---|---:|---:|---:|---:|---|---:|
| [OBS268](observations.tsv#L269) | ws-1 | 512 | flat | residual | 81920 | 1 | 2 | 31.6461 | unbudgeted | 12.9836 |
| [OBS269](observations.tsv#L270) | ws-1 | 512 | flat | auto | 65536 | 8 | 2 | 55.5527 | pass | 3.8221 |
| [OBS272](observations.tsv#L273) | ws-1 | 512 | heavy | residual | 81920 | 1 | 2 | 31.9700 | unbudgeted | 12.8363 |
| [OBS273](observations.tsv#L274) | ws-1 | 512 | heavy | auto | 65536 | 8 | 2 | 55.5796 | pass | 3.8156 |
| [OBS275](observations.tsv#L276) | ws-1 | 2048 | flat | residual | 81920 | 4 | 3 | 31.6788 | unbudgeted | 4.8242 |
| [OBS276](observations.tsv#L277) | ws-1 | 2048 | flat | auto | 65536 | 4 | 2 | 55.6185 | pass | 3.5766 |
| [OBS279](observations.tsv#L280) | ws-1 | 2048 | heavy | residual | 81920 | 4 | 3 | 31.9564 | unbudgeted | 4.7694 |
| [OBS280](observations.tsv#L281) | ws-1 | 2048 | heavy | auto | 65536 | 4 | 2 | 55.5645 | pass | 3.5727 |
| [OBS340](observations.tsv#L341) | ws-2 | 512 | flat | residual | 81920 | 1 | 2 | 31.6461 | unbudgeted | 13.1478 |
| [OBS341](observations.tsv#L342) | ws-2 | 512 | flat | auto | 65536 | 8 | 2 | 55.5527 | pass | 3.8324 |
| [OBS344](observations.tsv#L345) | ws-2 | 512 | heavy | residual | 81920 | 1 | 2 | 31.9700 | unbudgeted | 13.0013 |
| [OBS345](observations.tsv#L346) | ws-2 | 512 | heavy | auto | 65536 | 8 | 2 | 55.5796 | pass | 3.8429 |
| [OBS347](observations.tsv#L348) | ws-2 | 2048 | flat | residual | 81920 | 4 | 3 | 31.6788 | unbudgeted | 4.8788 |
| [OBS348](observations.tsv#L349) | ws-2 | 2048 | flat | auto | 65536 | 4 | 2 | 55.6185 | pass | 3.5831 |
| [OBS351](observations.tsv#L352) | ws-2 | 2048 | heavy | residual | 81920 | 4 | 3 | 31.9564 | unbudgeted | 4.8338 |
| [OBS352](observations.tsv#L353) | ws-2 | 2048 | heavy | auto | 65536 | 4 | 2 | 55.5645 | pass | 3.5962 |

## Follow-up on the execution type and K depth

At the revision above, the residual plans specify FP8 execution but their emitted per-stratum MMA uses BF16. Their input is quantized to FP8. The estimated operation type and depth therefore disagree with the generated kernel. The automatic plans use a 128×128×64 two-stage tile. The residual plans use a 256×64 two-stage tile with 64-element BF16 loads per stratum. The wider schedule's block K is 128. There is no claim of full hardware utilization, equivalence for arbitrary dynamic range, full-output error bounds, or coverage of every cross-product of activation and weight representations. A fleet comparison still needs matched domains, current launch paths and measured resource accounting.

At `21057b5ae`, [tile selection](../../compiler/mesh_compiler/tile_monoid_ir.py) uses the same stratum instruction classification as emission. When every stratum stages BF16, the physical kernel processes one 64-value group per stage. This corrects the instruction and depth used for pricing while preserving the separate input encoding choices. Repeating the same two-trial invocation with the wrapper also logging plan execution type, BK and the emitted MMA feature gave the following rows. All contraction plans now specify BF16 and BK 64 and emit `mma_bf16_m16n8k16`. Planned and emitted bytes agree.

| Record | Host | M | Distribution | Weights | Shared bytes | Split K | Dispatches | SNR dB | Budget | µs per row |
|---|---|---:|---|---|---:|---:|---:|---:|---|---:|
| [OBS268](observations.tsv#L269) | ws-1 | 512 | flat | residual | 49152 | 8 | 3 | 31.6454 | unbudgeted | 4.9172 |
| [OBS269](observations.tsv#L270) | ws-1 | 512 | flat | auto | 65536 | 8 | 2 | 55.5527 | pass | 3.7999 |
| [OBS272](observations.tsv#L273) | ws-1 | 512 | heavy | residual | 49152 | 8 | 3 | 31.9702 | unbudgeted | 4.8365 |
| [OBS273](observations.tsv#L274) | ws-1 | 512 | heavy | auto | 65536 | 8 | 2 | 55.5796 | pass | 3.8032 |
| [OBS275](observations.tsv#L276) | ws-1 | 2048 | flat | residual | 81920 | 4 | 3 | 31.6788 | unbudgeted | 9.6660 |
| [OBS276](observations.tsv#L277) | ws-1 | 2048 | flat | auto | 65536 | 4 | 2 | 55.6185 | pass | 3.5631 |
| [OBS279](observations.tsv#L280) | ws-1 | 2048 | heavy | residual | 81920 | 4 | 3 | 31.9564 | unbudgeted | 9.5657 |
| [OBS280](observations.tsv#L281) | ws-1 | 2048 | heavy | auto | 65536 | 4 | 2 | 55.5645 | pass | 3.5593 |
| [OBS340](observations.tsv#L341) | ws-2 | 512 | flat | residual | 49152 | 8 | 3 | 31.6454 | unbudgeted | 4.9744 |
| [OBS341](observations.tsv#L342) | ws-2 | 512 | flat | auto | 65536 | 8 | 2 | 55.5527 | pass | 3.8357 |
| [OBS344](observations.tsv#L345) | ws-2 | 512 | heavy | residual | 49152 | 8 | 3 | 31.9702 | unbudgeted | 4.9322 |
| [OBS345](observations.tsv#L346) | ws-2 | 512 | heavy | auto | 65536 | 8 | 2 | 55.5796 | pass | 3.8431 |
| [OBS347](observations.tsv#L348) | ws-2 | 2048 | flat | residual | 81920 | 4 | 3 | 31.6788 | unbudgeted | 9.8132 |
| [OBS348](observations.tsv#L349) | ws-2 | 2048 | flat | auto | 65536 | 4 | 2 | 55.6185 | pass | 3.5946 |
| [OBS351](observations.tsv#L352) | ws-2 | 2048 | heavy | residual | 81920 | 4 | 3 | 31.9564 | unbudgeted | 9.7134 |
| [OBS352](observations.tsv#L353) | ws-2 | 2048 | heavy | auto | 65536 | 4 | 2 | 55.5645 | pass | 3.5959 |

The 512-row residual cases became faster with eight K splits and a smaller tile. The 2048-row residual cases became about twice as slow on both hosts. The same reported M/N tile dimensions, split count and shared bytes do not establish the same warp grid or machine code. The regression remains open for scheduling and instruction analysis. No observed runtime entered the solver.

## Independent review

Codex boundary agent, 2026-12-12, reviewed ff5825b0b, 06ba0d1cd and 21057b5ae against dea9c6ed5 and 6fac4176d. B07.1–B07.3 and OBS268, 269, 272, 273, 275, 276, 279, 280, 340, 341, 344, 345, 347, 348, 351 and 352 are reconciled for these anchors. The reviewer inspected the E4M3 loader, aligned scale tail, encoder and batch declaration, reproduced 49,152, 65,536 and 81,920 bytes against 101,376 usable bytes and checked both tables and the RMSE threshold. The reviewer did not replay GPU dispatches. Historical runs remain unmatched because the domains and seeds differ. The archive lacks the old rejected tile. The 2,048-row residual slowdown remains open.
