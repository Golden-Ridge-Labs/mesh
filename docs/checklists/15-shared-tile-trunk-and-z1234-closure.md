# Checklist 15 — Shared Hardware-Independent Scheduled Tile IR Trunk & Checklist 13 (`Z1`–`Z4`) Review #10 Closure

> **Authority:** [SPEC-14](../design/SPEC-14-polytopic-no-rejection-and-shared-tile-trunk.md), [Checklist 13](13-true-compression-dead-zero-and-native-mma-flops.md), and Independent Review #10 (`gpt-6.3-astra`, session `01a26bb9` on `c8951bd8b`).
> **Three-state discipline (`AGENTS.md`):** `[ ]` committed a priori before edits -> `[\]` after implementation, commit & programmatic verification -> `[X]` ONLY after independent `gpt-6.3-astra` review (`author != reviewer`).
> **Hard invariants:** Zero `.double(`/`float64`, zero `torch.randn`/Gaussians, zero BF16 input pre-casts, zero `attrs.get`, zero interior `parse_codec_expr()`, zero output-space calibration products, zero §24 embedded tests, zero heuristics/model-name branches, all hardware parameters from capabilitiesfiles, `26/26` disjoint `BufferRole` isolation.

## Checklist Items (Committed `[ ]` A Priori)

- [X] **T1 (Close Review #10 Blockers on `Z1`, `Z2`, `Z3` — Exact Certification, Cancellation Safety, Zero Heuristic Pruning, Multi-Op Coupling Interface):**
  1. **Z1 telemetry soundness (`bin/mesh_pareto_dist.py`):** Require real `weight_bytes` and `encoded_act_bpe` on successful ranks; fail loudly on missing telemetry instead of silently defaulting to `0.0`.
  2. **Z2 cancellation soundness (`codec_optimizer.py`, `codec_algebra.py`):** When the FP32 signal Gram cancels or its outward-rounded lower bound is non-positive / relative-error upper bound is `inf`, NEVER assign `rel_mse = 0.0` and NEVER insert `ATOM_ZERO` (or any uncertified candidate) into `points` before checking the outward-rounded upper bound. Independently verify on the Review #10 cancellation counterexample (`M=64, N=128, K=64`, `a = 1`, `w[:,0] = 1`, `w[:,1] = -1 + 2^-15`: `ATOM_ZERO` is NOT certified!).
  3. **Z3 no heuristic radix proxy (`codec_algebra.py`):** Delete `lambda r: (-r.k_window, 1/r.q_a_max + 1/r.q_w_max)` pre-measurement elimination; replace with mathematically lossless universal dominance over `(>= k_window, >= q_a_max, >= q_w_max, <= storage_bpe)` within identical `(row_pack, col_pack, unsigned_intra_block, phase_bits)`.
  4. **Z3 multi-op coupling interface preservation (`codec_algebra.py`, `graph_lowering_dp.py`):** Preserve the full observable coupling interface `(time_us, weight_bpe, error_upper_bound, compact_interface)` across multi-op DP frontier extraction — never projecting onto 2D `(time, bpe)` when downstream ops consume remaining error budget, and never unconditionally dropping noncompact interfaces whenever a compact interface exists.

- [X] **T2 (Shared Hardware-Independent Scheduled Tile IR Trunk `scheduled_tile_ir.py` + `Z1` SM120 Carry-Window Physical MMA + `Z4` `K_chunk` SRAM Staging & Vectorized Sub-Byte Unpack):**
  1. Create `compiler/mesh_compiler/scheduled_tile_ir.py` implementing the hardware-independent `ScheduledTileProgram` trunk (`grid -> k_block -> k_chunk -> mma_atom`) parameterized strictly by `NodeArch` / capabilitiesfiles (AS4/AS5/AS6, SM120/SM103, ANE/SME2, universal baseline), providing the single source of truth for `sram_bytes()`, `physical_mma_ops()` (including SM120 `ceil(mma_k / k_window)` carry-window fragments and `ATOM_ZERO` zero products), `barrier_count()`, `fold_ops()`, `unpack_ops()`, and `dram_bytes()`.
  2. Wire `bin/mesh_pareto_stats.py` to derive `physical_mma_util` directly from `ScheduledTileProgram.physical_mma_ops()`, closing Review #10's `Z1` SM120 carry-window MMA undercount structurally (verifying `k_window=5` counts `7` native MMA fragments per 32-element tile, matching `sm120_tc_jit.py:988-1004`).
  3. Wire `air_stratum_gemm.py` and `tile_monoid_ir.py` to consume `ScheduledTileProgram`:
     - Replace `bn * block` SRAM reservation with `K_chunk` sub-tiling inside `scale_block_k` (`bn * chunk_k`, accumulating all `scale_block_k / chunk_k` chunks directly into the same `INT32` accumulator and folding scale ONCE per `scale_block_k`), restoring `BN = 128` (`64×128` / `128×128`) for `int4_bk512`, `int2_bk512`, `auto54_ht`, and `dead50k`!
     - Vectorize sub-byte weight unpack in `air_stratum_gemm.py` (load each packed byte/word ONCE and unpack all `lanes` via shifts/masks with zero `udiv`/`urem`).
     - Price per-K-block barriers, scale-fold epilogues, and unpack ops in `tile_monoid_ir.py` directly from `ScheduledTileProgram` (fixing `auto54_flat` picking slow `fp16_bk128` over `fp16_row` without empirical constants).

- [\] **T3 (Live M5 Ultra `studio-2` Silicon Proof & 5-Node TB5 Fleet Certification):**
  1. Fast-forward `studio-2` (`m5_ultra`) to merged `origin/main` and measure live silicon across `bf16`, `fp16_row`, `fp16_bk128`, `int8_row`, `int8_bk512`, `int4_bk512`, `int2_bk512`, `ref_ridge_auto54_ht_m2048_4096`, `ref_ridge_auto54_flat_m2048_4096`, `dead50k_m2048_4096_auto54`, and the `ref_dead*` anchors — verifying `BN=128` recovery, `auto54_ht` Pareto-dominating BF16 on BOTH `weight_bpe` (`<= 5.0`) and throughput, `auto54_flat` beating BF16, and `dead50k_m2048_4096_auto54` beating `100%` of M5 Ultra's dense `209.72 TOP/s` native `INT8` peak!
  2. Run live 5-node TB5 fleet certification (`bin/mesh-pareto-certify.py fleet --pools tb5 --git-rev origin/main`) once `studio-1` is free.
  - **Evidence (`12fb07c16d`, 2026-12-12, pending independent review):** Live `studio-2` M5 Ultra silicon sweep & live 5-node TB5 fleet certification (`sha=12fb07c16d`, `git_dirty=False`, `etc/pareto-certificates/ledger.jsonl` last 2 entries) completed **`77/77 OK`** (`0` errors, `7/7` live 5-node distributed, `0` budget misses, `relay=True`, `vcoll=True`, `max_w=5`) on BOTH `studio-1` (`m5_ultra`: `peak=113.12 TF/s`, `auto54_flat_m2048` `795.5 µs` / `86.38 TF/s` / `55.51 dB` beating BF16 `862.0 µs`, `auto54_ht_m2048` `806.4 µs` / `85.22 TF/s` / `8.594 bpe` / `55.56 dB`, `dead50k/dead50n/neardead` `4.40/3.20/3.20 bpe` at `54.08–55.33 dB`) and `m4-mini` (`m4_pro`: `peak=9.83 TF/s`, `auto54_ht_m512` `9.039 bpe` / `55.47 dB`, `dead50k/dead50n/neardead` `4.40/6.40/6.40 bpe` at `54.14–55.54 dB`); `studio-2` `flat_int8_row` `532.8 µs` (`128.97 TOP/s`, `61.5%` peak) and `dead50k_m2048_4096_auto54` `444.0 µs` (`154.79 TF/s`, `1.92×` BF16, `4.344 bpe`, `54.49 dB`). Honest remaining stretch targets: `auto54_ht` weight rate is `8.594 bpe` (below `16.0` BF16, above `<= 5.0` stretch) and `dead50k_m2048` effective throughput is `154.79 TF/s` (`1.92×` BF16, below `> 209.72 TOP/s` stretch).

- [X] **T5 (Unbreak All P0/P1 Historical Regressions From Forensic Audit `01a26bf2` — Eliminate Register/Occupancy Guessers, Unlock `128×128` Direct INT8, Restore Native ABI-v2 Hardware `I4`, Fix 1-SG Row Activation Encoder, Unify SM120 Warp-Grid & SLC Capabilities):**
  1. **Delete direct-accumulator double-charging (`d66f5c49d`/`e8c43b69a`), `max(1, ...)` residency floor, and megakernel/occupancy guessers:** Derive exact live registers directly from `ScheduledTileProgram` + `NodeArch` (`tile_monoid_ir.py:1413-1444`, `graph_lowering_dp.py:4508,4534,4546,4549,4562`) — charging ONE accumulator tile when `air_stratum_gemm.py` aliases direct native accumulation (unlocking `128×128` for `INT8_ROW` & `FP16_ROW`!), removing the `max(1, ...)` zero-residency floor, removing `mega_extra_regs = 32 + 4*min(4, len(live_ops))` and hardcoded `0.75` occupancy cap, sharing the exact SM120 warp-grid layout from `scheduled_tile_ir.py` (eliminating the 25% fragment-term discrepancy at `tile_monoid_ir.py:1246-1249`), and propagating `slc_bytes` from `NodeArch` into `air_emitter.py:2276` (deleting the hardcoded `32 MiB` fallback).
  2. **Restore native ABI-v2 hardware `I4` operand execution (`cd2348113` `+23.6%` / `143.86 TOP/s` on Ultra):** Wire `air_stratum_gemm.py` + `scheduled_tile_ir.py` + `tile_monoid_ir.py` so standalone `int4` strata on ABI-v2 nodes with compatible packing execute directly through hardware `I8 × I4` TensorOps (zero unpack loop, zero unpack SRAM, zero unpack barriers) while retaining vectorized `i32` TG unpack for non-ABI-v2 / `int2` / `lut` / `rvq` / residual strata.
  3. **Fix `nax_activation.py` + `solver_dispatch.py:454` single-row-scale 1-SG / 128-live-SSA bottleneck (`ff3b5bad1` / `86ed19987`):** Replace 1-SG 128-SSA-value row retention with multi-SG streaming row reduction sized from `NodeArch` (`warp_size`, `max_warps_per_cu`, `reg_file_bytes`), cutting `INT8_ROW`/`FP16_ROW` activation encoding from `~153 µs` down toward `~25–35 µs` on M5 Max!
  4. **Restore full-unroll loop metadata (`209890f91`) & verify `nsg` geometry capability on M5:** Emit `llvm.loop.unroll.full` on constant-bound inner fold/unpack loops in `air_stratum_gemm.py`, and empirically check `nsg = 8` on M5 Metal (admitting it in `air-capabilities.json` only if verified bit-exact and faster).

- [ ] **T4 (Independent `gpt-6.3-astra` Review #11 & `[X]` Sign-Offs):**
  - Fresh read-only independent `gpt-6.3-astra` review (`author != reviewer`) reproducing the Review #10 counterexamples, SM120 carry-window MMA count, multi-op coupling frontier, `ScheduledTileProgram` single-source accounting, and live M5 Ultra silicon results, promoting `T1`–`T3` and Checklist 13 `Z1`–`Z4` to `[X]`.

- [X] **T6 (Independent Review #11, session `01a26c2d` on `03746077d`)** Unify mixed SM120 staging (B1), admit cancelling K runs (B2), preserve compact N supports (B3) and size row activation against register residency (B4).

- [X] **T7 (Review #12)** Skip ZERO staging and CUDA pipelines (R12-1) and discover arbitrary cancelling K-block sets for joint codec assignment (R12-2).

- [X] **T8 (Review #13)** Share SM120 product passes (R13-1) and staging across planning, scheduling and CUDA emission (R13-2).

Independent Review #14 signed off Z1, T2, T6, and T8 (Codex gpt-6.3-astra session 01a26c56, 93b5123aa, 2026-12-12, 16/16 SM120 MAC/SRAM 0% discrepancy across planner, schedule, certificate, and emitted CUDA; 7× carry-window; 512/512 warp-grid; 10/10 telemetry; 26/26 BufferRole; 60/60 alpha-renaming).

Independent Review #13 signed off Z3, T1 (telemetry, cancellation and coupling) and T7 (ZERO staging and cancelling sets) (Codex gpt-6.3-astra session 01a26c4b, fdc4b0d4b, 2026-12-12).

Independent Review #12 signed off T5 (Codex gpt-6.3-astra session 01a26c3e, b5a7ea29a, 2026-12-12, register accounting, native I4 lowering and row activation).

## Local implementation evidence, 2026-12-12

- T1 `4513bea23018f1be4bb7a9bc7930025569c2de8f`. Ten missing or invalid telemetry cases failed loudly. The K=64 cancellation case had unresolved signal and zero certified points. The (1, 2) radix frontier retained 29 witnesses for all 90 distinct pairs across 4,547 configurations. The unconstrained single op chose INT8 row, the 5 bpe cap chose INT4 BK128, and the two-op budget chose INT8 BK128 then INT8 row.
- T2 `7bdd29c9486125db9fcbafbda5a2914676664132`, with pricing changes `5249f0368166ec53aef25a915220fe5b5f63efa7` and `eddf55fdc878f5c0003a6ca80580ada7fc240d86`. The SM120 K-window of 5 issued seven fragments per 32 values, giving 29,360,128 physical MACs. The 128×64 eight-warp layout gave 4×2 in the solver and JIT, with 512 replicated rows in both. These are structural SM120 checks. All 26 buffer roles had disjoint offsets. Alpha-renaming preserved 15/15 observations for each of the contraction, norm chain, layout rewrite and adjoint cases.
- T5 `84dbf29c2df2cc1e774612598879106d1ebd75fa`. The 128×128 SG4 INT8 and FP16 row plans charge 128 accumulator words per lane. Synthetic register-file, per-thread and SRAM overflows returned zero resident groups. The M5 Max SLC resolved to 50,331,648 bytes. The shared persistent kernel plan uses the maximum live helper frame plus control and pointer-table state. Register figures describe compiler accounting. Physical allocations were not measured.

### M5 Max Metal measurements

The baseline checkout was `fffe77873e36068b454502b2b3cf7c128457999e`. The flat inputs use M=2048, N=4096 and K=4096. The paired flat runs, tile probes and full automatic solves report the median of 11 GPU counter readings. Separate large automatic replays use nine readings. Dispatch times are separate medians of nine batches of eight replays. They need not sum to graph time. Rates use dense logical 2MNK, including for dead support. The percentage uses the requested 131.1 TOP/s denominator. BF16 encode measures the input seam. Timings are local observations and vary with load.

#### Before

| Case | Tile / SG | Encode µs | GEMM µs | Graph µs | TF/s | % of 131.1 | Dyadic dB | Weight bpe |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| bf16 | 128×128 / 4 | 95.859 | 1378.990 | 1686.375 | 40.75 | 31.08% | 51.0283 | 16 |
| fp16_row | 64×128 / 4 | 130.490 | 1182.813 | 1477.875 | 46.50 | 35.47% | 55.5139 | 16.0078 |
| fp16_bk128 | 64×128 / 4 | 75.500 | 1655.083 | 1966.125 | 34.95 | 26.66% | 55.5173 | 16.125 |
| int8_row | 64×128 / 4 | 148.333 | 700.698 | 953.708 | 72.06 | 54.96% | 44.6858 | 8.00781 |
| int8_bk512 | 64×128 / 4 | 47.531 | 840.542 | 1026.000 | 66.98 | 51.09% | 44.7746 | 8.03125 |
| int4_bk512 | 128×64 / 4 | 45.688 | 1101.870 | 1256.167 | 54.71 | 41.73% | 23.0092 | 4.03125 |
| int2_bk512 | 128×64 / 4 | 46.062 | 934.318 | 1120.167 | 61.35 | 46.79% | 5.9927 | 2.03125 |

#### After

| Case | Tile / SG | Encode µs | GEMM µs | Graph µs | TF/s | % of 131.1 | Dyadic dB | Weight bpe |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| bf16 | 128×128 / 4 | 95.964 | 1374.969 | 1665.917 | 41.25 | 31.46% | 51.0283 | 16 |
| fp16_row | 128×128 / 8 | 68.250 | 1204.938 | 1348.292 | 50.97 | 38.88% | 55.5139 | 16.0078 |
| fp16_bk128 | 64×128 / 4 | 70.615 | 1655.927 | 1787.042 | 38.45 | 29.33% | 55.5173 | 16.125 |
| int8_row | 128×128 / 8 | 47.813 | 703.849 | 874.000 | 78.63 | 59.97% | 44.6858 | 8.00781 |
| int8_bk512 | 64×128 / 4 | 45.057 | 846.490 | 1036.167 | 66.32 | 50.59% | 44.7746 | 8.03125 |
| int4_bk512 | 128×64 / 4 | 45.630 | 1101.411 | 1275.833 | 53.86 | 41.09% | 23.0092 | 4.03125 |
| int2_bk512 | 128×64 / 4 | 46.953 | 928.531 | 1128.500 | 60.89 | 46.45% | 5.9927 | 2.03125 |
| int4_row | 128×128 / 8 | 48.005 | 1175.786 | 1353.417 | 50.77 | 38.73% | 23.0076 | 4.00781 |

The seven shared outputs had identical hashes before and after. INT8 row encoding improved 3.102× and FP16 row encoding improved 1.912×. INT8 row missed the 45 µs encoding and 820 µs graph targets. The three integer BK512 graph medians increased by 0.7–1.6%. INT4 BK512 took 6.333 µs longer than the earlier 1,269.5 µs reference.

#### Direct tile comparison

| Codec | Tile / SG | Words per lane / resident TGs | Encode µs | GEMM µs | Graph µs | Dyadic dB |
|---|---|---|---:|---:|---:|---:|
| int8_row | 64×128 / 4 | 84/5 | 50.380 | 701.599 | 861.417 | 44.6858 |
| int8_row | 128×128 / 4 | 148/3 | 47.813 | 958.609 | 1123.250 | 44.6858 |
| int8_row | 128×128 / 8 | 84/2 | 47.969 | 708.370 | 880.667 | 44.6858 |
| fp16_row | 64×128 / 4 | 84/5 | 70.594 | 1174.932 | 1373.292 | 55.5139 |
| fp16_row | 128×128 / 4 | 148/3 | 71.932 | 1596.188 | 1731.000 | 55.5139 |
| fp16_row | 128×128 / 8 | 84/2 | 71.875 | 1200.906 | 1337.792 | 55.5139 |

All three shapes produced identical output hashes within each codec. At 128×128, eight groups improved GEMM time by 1.353× for INT8 and 1.329× for FP16 over four groups. The 64×128 SG4 probe remained faster on INT8 graph time. Eight groups are listed only for the M5 Max direct 128×128 geometry. Row activation uses four groups and one partial-max barrier. At K=4096 each lane caches 32 values. K=16384 exercised two-pass streaming, with dyadic results of 44.7180 and 55.3697 dB for INT8 and FP16 respectively.

#### Automatic selection

| Case | Tile / SG | Encode µs | GEMM µs | Graph µs | TF/s | % of 131.1 | Dyadic dB | Weight bpe |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ref_ridge_auto54_flat_m2048_4096 | 128×128 / 8 | 73.625 | 1201.052 | 1338.000 | 51.36 | 39.18% | 55.5139 | 16.0078 |
| ref_ridge_auto54_ht_m2048_4096 | 64×128 / 4 | 88.031 | 1134.875 | 1580.208 | 43.49 | 33.17% | 55.5555 | 8.58984 |
| dead50k_m2048_4096_auto54 | 32×64 / 4 | 82.870 | 555.552 | 754.958 | 91.02 | 69.43% | 54.6028 | 4.33984 |
| ref_dead50k_out5_auto54 | 32×16 / 4 | 2.693 | 9.625 | 23.500 | 3.57 | 2.72% | 54.0744 | 2.65 |
| ref_dead50n_out5_auto54 | 32×16 / 4 | 2.500 | 12.094 | 27.125 | 0.39 | 0.29% | 54.4448 | 2.55 |
| ref_neardead50k_out5_auto54 | 16×32 / 4 | 2.047 | 6.125 | 18.625 | 0.56 | 0.43% | 54.2336 | 2.825 |

The full solves above ran during development. The table below isolates final execution of the selected codecs. The three large baseline replays come from the T2b measurement log. The three small baseline graphs were solved again on the starting checkout.

| Case | Earlier graph µs | Final graph µs | Ratio |
|---|---:|---:|---:|
| ref_ridge_auto54_flat_m2048_4096 | 1515.917 | 1345.833 | 1.126× |
| ref_ridge_auto54_ht_m2048_4096 | 1375.625 | 1331.750 | 1.033× |
| dead50k_m2048_4096_auto54 | 786.583 | 751.833 | 1.046× |
| ref_dead50k_out5_auto54 | 23.125 | 23.500 | 0.984× |
| ref_dead50n_out5_auto54 | 39.833 | 27.125 | 1.468× |
| ref_neardead50k_out5_auto54 | 32.333 | 18.625 | 1.736× |

The HT replay went from 1,375.625 to 1,331.750 µs. Its full solve measured 1,580.208 µs. The HT selection uses an INT8 residual, INT8 BK128 and INT8 BK512. It contains no native I4 operand.

#### Standalone parity and native I4 boundary

M=64, N=128, K=512. All 12 requested cases matched both baseline output hashes and completed dyadic refinement. The additional INT8+INT8 residual matched too.

| Codec | Dyadic dB |
|---|---:|
| int4_bk64 | 23.02926 |
| int4_bk128 | 22.90017 |
| int4_bk512 | 22.79413 |
| int2_bk64 | 6.21307 |
| int2_bk128 | 6.09740 |
| int2_bk512 | 6.02356 |
| lut2_g64 | 9.73567 |
| lut4_16 | 23.76979 |
| rvq2_2b | 19.37527 |
| rvq2_4b | 44.45402 |
| Residual(int8_bk64 + int8_bk64) | 55.56623 |
| Residual(int8_bk64 + int4_bk64) | 55.36208 |
| Residual(int8_bk64 + int2_bk64) | 53.22923 |

**Native I4 execution remains unverified.** Local macOS 26.3.2 build 25D2150 advertises ABI v1. An isolated ABI v2 probe for BK64, BK128, BK512 and row failed at PSO creation with undefined symbol `__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i4_i32_v2`. All local I4 results use signed low-nibble-first vector unpack. The M5 Ultra and M6 records each produced four compiled metallibs with the device I4 call, zero unpack operations and zero unpack bytes. At 64×128 K=4096, BK64/128/512 and row retained 3/1/1/0 scale barriers respectively. M4 Pro retained unpack staging. No native I4 timing, signedness parity or speedup is claimed.

#### Verification record

Local commands used the vLLM virtual environment and `PYTHONPATH=compiler:bin:/tmp`. Measurement drivers lived outside the repository. They called the single-program certification and Metal replay paths without writing the ledger.

- `python /tmp/t2b_checks.py`, `python /tmp/t2b_couple.py`, `python /tmp/t5struct.py`, `python /tmp/s3proof.py C` and the same alpha-renaming run for D, E and A.
- `python /tmp/t5parity.py`, `python /tmp/t5large.py`, `python /tmp/t5v2.py`, `bash /tmp/t5repeat.sh`, `python /tmp/t5final.py ht dead flat ref_dead50k_out5_auto54 ref_dead50n_out5_auto54 ref_neardead50k_out5_auto54`, `python /tmp/t5replay.py flat ht dead`.
- `python -m py_compile` and `ruff check --select F821,F811` on the 13 changed Python files, `git diff --check` and an added-line scan for forbidden patterns passed. T3 fleet certification and T4 independent review remain open.

## T6 verification on M5 Max, 2026-12-12

Implementation `4ae7c5b8c5bb963ca95d2be0e83c50ce8aa16f64`. All four failures were reproduced on `03746077d` before editing. Independent review of T6 is pending.

- **B1.** At M64 N128 K192 the original schedule counted 2,097,152 MACs and zero SRAM bytes. For `sm120_tc_bf16_64x128x128_s2_sg4_sk1`, the CUDA source advances BF16 by 64 and NVFP4 by 128. The shared schedule counts 524,288 + 1,048,576 = 1,572,864 MACs. The plan, launch and certificate report 49,152 bytes, with zero discrepancy. Both stratum orders and single BF16 and NVFP4 also agreed at BK64 and BK128. These are source and launch checks without an SM120 device.
- **B2.** For the signed three-block all-ones example at 0.02 RMSE, the minimum rate fell from 2.0833333333 to 0.75 bpe. Negative prefix/suffix covariance in the signal Gram admits all aligned middle codecs between the two zero runs. Joint certification selected `zero(64) + int2_bk64(64) + zero(64)` at 0.010451313318681772 RMSE, one product and 524,288 MACs.
- **B3.** The two-INT8-row chain originally raised `NoFeasiblePlanError`. The first op's 1,024 zero rows and 1,024 rows costing 7e-5 total omission MSE now yield 1,026 interfaces including dense, 3,072 at zero omission error and every smaller count through 2,048. Under the 7.1 bpe and 0.01 RMSE caps with 0.007 second-op RMSE, the solver selected 3,072 then 4,096 rows at 7.0068359375 bpe and 0.008855385077520551 certified graph RMSE including rounding. For capped multi-op ties on time and work, lower certified RMSE precedes lower storage.
- **B4.** At K4096 the original 8,192-byte case retained 32 values per lane with zero resident groups. With 262,144 bytes the new layout uses four SIMD groups, 32 retained values, 104 words per lane and four resident groups. With 8,192 bytes it streams twice using four SIMD groups and 14 words rounded to 16, giving one resident group. With 4,096 bytes it streams with two SIMD groups. All three compiled to Metal. Residency is modeled. The standard layout emitted identical AIR to the prior encoder. Its INT8 row median was 47.608 µs for 51 batches of 32 replays. Nine batches of eight measured 47.323 and 48.917 µs in isolated repeats and 55.250–74.250 µs in earlier runs.

### Calibration

The M2048 N4096 K4096 runs used the B2 change during development. The elapsed column covers entry into moment measurement through frontier return. The MPS column samples current allocated bytes every millisecond. All three passed dyadic refinement.

| Input | Reported calibration s | Elapsed s | Peak MiB | dB |
|---|---:|---:|---:|---:|
| auto54_flat | 57.3913 | 62.4928 | 17.5322 | 55.5139 |
| auto54_ht | 59.7063 | 61.6055 | 15.8291 | 55.5555 |
| dead50k | 61.0621 | 63.6273 | 17.5322 | 54.6028 |

### Regression record

Review #10 reproduced 10/10 telemetry errors, unresolved K64 cancellation with zero certified points, 29 radix witnesses covering 90 pairs across 4,547 configurations, INT8 row versus capped INT4 BK128 and the two-op INT8 BK128 then INT8 row choice. The window of five issued 29,360,128 versus 4,194,304 MACs (7×). The 4×2 warp grid replicated 512 rows in both solver and JIT. All 26 BufferRole offsets were disjoint. Alpha-renaming preserved 15/15 observations each for C, D, E and A. Both Metal hashes and dyadic results matched the prior record for all 12 requested standalone cases plus the INT8 + INT8 residual. Running the 8 KiB activation layout on the real M5 Max also matched both standard INT8 row hashes at 44.68584 dB.

Used the vLLM environment with `PYTHONPATH=compiler:bin:/tmp` and `python -Bu` on external drivers `/tmp/t6sm.py`, `/tmp/t6modes.py`, `/tmp/t6cases.py`, `/tmp/t6rows.py`, `/tmp/t6air.py`, `/tmp/t5bfinaltime.py flat ht dead`, `/tmp/t6final.py int8_row`, `/tmp/t6warm.py int8_row`, `/tmp/t6stream.py int8_row`, `/tmp/t2b_checks.py`, `/tmp/t2b_couple.py`, `/tmp/t5struct.py`, `/tmp/t5parity.py` and `/tmp/t6alpha.py` for C, D, E and A. Ran `diff -u /tmp/t5bparity /tmp/t6parity2`, `python -m py_compile compiler/mesh_compiler/*.py bin/*.py`, `ruff check --no-cache --select F821,F811 compiler/mesh_compiler bin/*.py`, `git diff --check` and an added-Python-line scan for forbidden patterns. All passed. No fleet or ledger write was performed.

## T7 verification on M5 Max, 2026-12-12

Implementation `b07adb2612e8e6062b5a12a5b5f07c267936c748`.

### R12-1 and B1

At M64 N128 K192 with `sm120_tc_bf16_64x128x128_s2_sg4_sk1`, the schedule, `mesh_pareto_stats.scheduled_work` and CUDA pipeline depths agreed on work. Plan, schedule, certificate and launch agreed on SRAM with zero discrepancy. SM120 checks inspected emitted source and launch metadata on the Mac. They did not execute CUDA.

| K strata | CUDA depths in source K order | Physical MACs | SRAM bytes |
|---|---|---:|---:|
| 64 ZERO + 128 NVFP4 | 128 at offset 64 | 1,048,576 | 27,648 |
| 64 BF16 + 128 NVFP4 | 64 and 128 | 1,572,864 | 49,152 |
| 64 ZERO + 128 ZERO | none | 0 | 0 |
| 192 ZERO | none | 0 | 0 |

ZERO contributes no weight parameters, decoder, loads or MMA. Both all-zero bodies initialize accumulators to zero and store them. The carry window of five still costs seven fragments per 32 lanes, or 29,360,128 versus 4,194,304 MACs. The 128×64 SG8 solver and JIT grids are both 4×2, giving 512/512 replicated rows.

### R12-2 and B2

The search starts from negative edges of the ordered signal Gram. It grows clusters by minimum incremental energy and combines budget-feasible sets, including disjoint pairs. The row lower bound includes every negative covariance even outside the proposed subset. Uniform codecs and all three waterfilling axes operate on the complement. Adjacent equal assignments coalesce in K order before joint Gram certification. This is greedy discovery as requested, without a claim of exhaustive subset enumeration.

M64 N128, 64 columns per block, FP32 ones for A, 0.02 RMSE budget. W starts at +1. Block 2 is −1 and even rows of block 1 are −1. When present, block 3 is −1 on rows congruent to 1 or 2 modulo 4. Block 4 is the negative of block 1. Every live block uses `int2_bk64`.

| K | Zero blocks | Live blocks | Weight bpe | Certified RMSE | Products | Physical MACs |
|---:|---|---|---:|---:|---:|---:|
| 192 | 0, 2 | 1 | 0.75 | 0.010451313318681772 | 1 | 524,288 |
| 256 | 0, 2 | 1, 3 | 1.125 | 0.0073901218201640395 | 2 | 1,048,576 |
| 320 | 0, 1, 2, 4 | 3 | 0.45 | 0.017745374890272364 | 1 | 524,288 |

K256 reduced rate by 45.45% from 2.0625 bpe. K320 discovered {0,2}, {1,4} and their union, emitting ZERO(192), INT2(64), ZERO(64). The original joint bound alone gave 0.020905917479424087. The additional bound computes each disconnected negative-covariance component's outward norm at the zero factor width and sums those norms with live-run norms by the triangle inequality. The certificate retains the minimum of valid upper bounds.

### Regression checks

B3 produced 1,026 interfaces, selected 3,072 then 4,096 rows and certified 0.008855385077520551 RMSE at 7.0068359375 bpe. B4 compiled 256/8/4 KiB register configurations with 4/4/2 groups and 32/0/0 retained values per lane. The 8 KiB case modeled one resident group.

Review #10 passed 5/5. Ten invalid telemetry cases failed loudly, unresolved K64 cancellation certified zero points, 29 radix witnesses covered 90 pairs across 4,547 configurations, the 5 bpe cap changed INT8 row to INT4 BK128, and the chain chose INT8 BK128 then INT8 row. Buffer offsets were disjoint for 26/26 roles. Alpha-renaming preserved 15/15 observations each for C, D, E and A. Both output hashes and dyadic results matched the standalone table above for 12/12 Metal cases plus the INT8 + INT8 residual.

Used the vLLM environment with `PYTHONPATH=compiler:bin:/tmp` and `python -Bu` on external drivers `/tmp/t7sm.py`, `/tmp/t7sets.py`, `/tmp/t6sm.py`, `/tmp/t6modes.py`, `/tmp/t6rows.py`, `/tmp/t6air.py`, `/tmp/t2b_checks.py`, `/tmp/t2b_couple.py`, `/tmp/t5struct.py`, `/tmp/t6alpha.py` for C/D/E/A and `/tmp/t5parity.py`. Ran `diff -u /tmp/t5bparity /tmp/t7parity`, `python -m py_compile compiler/mesh_compiler/*.py bin/*.py`, `ruff check --no-cache --select F821,F811 compiler/mesh_compiler bin/*.py`, `git diff --check` and an added-line forbidden-pattern scan. All passed.

An additional discovery probe (`/tmp/t7triple.py`) used K320 and three contiguous interior blocks with cyclic row patterns (+1, −1, 0) over 126 rows and zeros in the last two rows. The only returned set was {1,2,3}. No individual pair met the budget.

### Calibration and Metal refinement

`python -Bu /tmp/t6time.py flat ht dead` and `python -Bu /tmp/t6time.py flat` used M2048 N4096 K4096. Reported calibration is `total_calibration_ms` converted to seconds. Elapsed includes solver work through frontier return. Peak is live MPS allocation sampled every millisecond. All four runs passed dyadic refinement. The first flat run overlapped regression work and exceeded the calibration limit by 0.4912 s. The isolated repeat passed. These measurements do not establish a worst-case latency guarantee.

| Input | Reported calibration s | Elapsed s | Peak MiB | dB | Weight bpe |
|---|---:|---:|---:|---:|---:|
| auto54_flat, overlapping | 65.4912 | 70.8619 | 15.3838 | 55.5139 | 16.0078125 |
| auto54_flat, isolated | 61.2306 | 65.9446 | 15.3838 | 55.5139 | 16.0078125 |
| auto54_ht | 64.0449 | 67.0001 | 15.8291 | 55.5555 | 8.58984375 |
| dead50k | 57.0085 | 59.4646 | 17.5322 | 54.6028 | 4.33984375 |

An earlier timing driver used an obsolete allocation callback and failed before refinement. Its partial timings are excluded. No fleet or ledger write was performed.

## T8 verification on M5 Max, 2026-12-12

Implementation `607321d0523f058fd08dedb515d4f9819f50a2d5` awaits independent review. Review #13 covered the earlier revision `fdc4b0d4b`.

**R13-1.** With BF16 activations and FP32 weights, the CUDA product loop runs twice. Each pass covers 64 × 128 outputs and two BK128 tiles. Both geometries therefore issue 64 × 128 × 256 × 2 = 4,194,304 MACs. The original schedule reported 2,097,152. The planner now prices each scheduled product at its operand's MMA rate, including padding. The local solve no longer retained the previously reported 64×64×128 SG8 point on the FP32 frontier. Both requested geometries were priced and emitted explicitly.

**R13-2.** Sequential pipelines reuse the largest allocation. Concurrent decode scratch and LUT storage follow the pipeline, and the sparse tail reuses the allocation. For BF16 + ZERO + MR, the maximum of two I8 BK64 stages and one BF16 BK32 stage is 128 × (BM + BN) bytes. The earlier planner charged 40,960 and 65,536 bytes. For NVFP4 + MR at BK32 the packed stages use 12,288 bytes. The double-buffered auxiliary pipeline needs 2 × 192 × (32 + 4) = 13,824 bytes including scale words. Automatic pricing also returned the 64×128×32 S2 SG4 SK1 candidate with that allocation.

The 16 rows below each had zero difference in MACs and bytes across the planner's schedule, `schedule_plan`, `mesh_pareto_stats.scheduled_work` and emitted CUDA. The external driver counted loop bounds, native instruction depths, masked fragments, packed-cell repeats and grid tiles from source and compared launch shared memory. CUDA did not run on silicon. Counts assume live NVFP4 scales. M64 N128 K192, two stages, split one, SG8 for BN64 and SG4 for BN128 unless indicated. MR uses 1×2 packing.

| Weight or K strata | BM×BN×BK | Physical MACs | SRAM bytes |
|---|---|---:|---:|
| FP32 | 64×64×128 | 4,194,304 | 65,536 |
| FP32 | 64×128×128 | 4,194,304 | 98,304 |
| 64 BF16 + 64 ZERO + 64 MR window 5 | 64×64×64 | 2,359,296 | 16,384 |
| 64 BF16 + 64 ZERO + 64 MR window 5 | 64×128×64 | 4,718,592 | 24,576 |
| 64 NVFP4 + 128 MR window 5 | 64×128×32 | 8,388,608 | 13,824 |
| 64 NVFP4 + 128 MR window 62 | 64×128×32 | 2,097,152 | 13,824 |
| B1, 64 BF16 + 128 NVFP4 | 64×128×128 | 1,572,864 | 49,152 |
| R12-1, 64 ZERO + 128 NVFP4 | 64×128×128 | 1,048,576 | 27,648 |
| ZERO | 64×128×128 | 0 | 0 |
| 64 ZERO + 128 ZERO | 64×128×128 | 0 | 0 |
| K512 MR window 5 | 64×128×32 | 29,360,128 | 12,288 |
| K512 MR window 62 | 64×128×32 | 4,194,304 | 12,288 |
| Ozaki, four moduli, one block | 64×128×64 | 6,291,456 | 24,576 |
| Ozaki, four moduli, three 64-wide blocks | 64×128×128 | 12,582,912 | 49,152 |
| NVFP4 + NVFP4 residual | 64×128×64 | 3,145,728 | 13,824 |
| MR + MR residual, window 5 | 64×128×64 | 22,020,096 | 24,576 |

The K512 ratio was 7× from seven masks per native K32 fragment. The separate 128×64 SG8 grid was 4×2 in both planner and emitter, giving 512/512 replicated rows. B2, R12-2 and the five-block case reproduced 0.75, 1.125 and 0.45 bpe with 524,288, 1,048,576 and 524,288 MACs. B3 retained 1,026 interfaces and selected 3,072 then 4,096 rows at 7.0068359375 bpe and 0.008855385077520551 RMSE. B4 compiled the 256/8/4 KiB layouts with 4/4/2 groups. Review #10 passed 5/5, BufferRole offsets were disjoint for 26/26 roles and alpha-renaming preserved 15/15 observations each for C, D, E and A. All 13 Metal parity records matched T7.

Used the vLLM environment with `PYTHONPATH=compiler:bin:/tmp` and `python -Bu` on external drivers `/tmp/t8probe.py`, `/tmp/t8verify.py`, `/tmp/t7sets.py`, `/tmp/t6rows.py`, `/tmp/t6air.py`, `/tmp/t2b_checks.py`, `/tmp/t2b_couple.py`, `/tmp/t5struct.py`, `/tmp/t6sm.py`, `/tmp/t6modes.py`, `/tmp/t7sm.py`, `/tmp/t5parity.py` and `/tmp/t6alpha.py` for C/D/E/A. Ran `diff -u /tmp/t7parity /tmp/t8-t5parity.log`, `python -m py_compile compiler/mesh_compiler/*.py bin/*.py`, `ruff check --no-cache --select F821,F811 compiler/mesh_compiler bin/*.py`, `git diff --check` and a forbidden-pattern scan of added Python lines. All passed. No fleet run or ledger write.
