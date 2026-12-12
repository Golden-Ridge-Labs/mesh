# Checklist 13 — True Weight Compression (`ATOM_ZERO` + Low-Bit Bulk/Outlier Codecs) & Native Peak MMA Utilization

> **Authority:** Operator critique (2026-12-12, verbatim):
> *"none of those effective bpe numberes are right if the solvers are being used correcctly; weights should be substantially compressed by any literal implementation of our coding algorithms in any setting where we 'receive' optimized weights which are riddled with 'dead neurons', 'outlier weights', 'outlier activations', or similar. the 'flops%' is also incoherent for similar reasons, as no computers we operate use fp16@fp16 for all operations at all times; all computers we operate have at least int8@int8 operations at superior flops to fp16@fp16."*
> Grounded in `gpt-6.3-astra` read-only forensic audit (`session 01a26b8c-e575-7470-8eab-c1ace1c103ad` on `65d3d7b34`).
> **Three-state discipline (`AGENTS.md`):** `[ ]` a priori committed before edits → `[\]` after code + verification → `[X]` ONLY after independent `gpt-6.3-astra` review (`author ≠ reviewer`).
> **Hard invariants:** Zero `.double(`/`float64`, zero `torch.randn`/Gaussians, zero BF16 input pre-casts, zero `attrs.get`, zero interior `parse_codec_expr()`, zero output-space calibration baselines, zero §24 embedded tests, zero heuristics/model-name branches, all hardware parameters from `etc/node-capabilities.json` / `etc/air-capabilities.json`.

## Forensic Baseline (`01a26b8c-e575-7470-8eab-c1ace1c103ad`, `65d3d7b34`)
1. **Dead-neuron compression failure:** `ATOM_ZERO` is absent from `native_nax_codec_pool` / `contraction_strata`, and directly lowering `ATOM_ZERO` emitted `PIPE_I8` with 1 contraction product (`0` payload/product elimination missing). On a `50% dead K + 5% 30× outlier` matrix (`640` all-zero K-columns), the solver spent `4.5 bpe` (`MR 1×2`) coding 640 exact zeros (`6.875` weight bpe instead of `<= 4.6` with zero elimination alone); on `30% dead K` it spent `14.10` weight bpe; on `50% dead N rows` it spent `14.925` weight bpe (no dead-output-row elimination); on `50% K` at `1e-5` relative energy it spent `12.625` weight bpe.
2. **Low-bit bulk & outlier codecs cut off from measured search/lowering:** `codec_micro_ir.py:349–426,532–574,653–769` implements LUT/RVQ/SparseOutlier encode/decode, but `codec_optimizer.py:2338`, `codec_algebra.py:930–941,3185–3187`, `tile_monoid_ir.py:2041–2047`, and `graph_lowering_dp.py:2319–2332` exclude them from measured `BlockSplit` contraction selection. Even on `ref_ridge_auto54_ht_m2048_4096` (where `3840` bulk channels carry only `0.0185%` of output energy), standalone `int4`/`int2`/`StreamLutCode`/`SparseOutlier` were unavailable as bulk strata, leaving weights at `8.59 bpe` instead of `2–5.5 bpe`.
3. **Diluted `effective_bpe` metric:** `bin/mesh-pareto-certify.py:1754–1775` and `bin/mesh_pareto_stats.py:31,46` averaged uncoded FP32 host inputs (`32 MiB`) + conversion buffers (`16 MiB`) + BF16 outputs (`16 MiB`) into `effective_bpe`, turning `16.0 bpe` BF16 weights into **`19.20 bpe`** and `8.59 bpe` HT weights into **`14.57 bpe`**.
4. **Incoherent `flops%` (`% BF16 roof`):** `bin/mesh-pareto-certify.py:1333–1340,1478,1749,1785–1795` and `bin/mesh_pareto_stats.py:27,42–47,57` normalized throughput against `peak_bf16_tflops` (`104.86 TF/s` on M5 Ultra, `6.55 TF/s` on M4 Pro GPU, `209.77 TF/s` on SM120) despite every node having superior native matrix hardware (`M5 Ultra INT8 = 209.72 TOP/s`, `M5 Max INT8 = 131.07 TOP/s`, `M6 INT8 = 39.81 TOP/s`, `M4 Pro ANE INT8 = 24.58 TOP/s`, `SM120 INT8/FP8 = 419.53 TOP/s`, `SM120 FP4 = 839.07 TF/s`, `SM103 FP4 = 2546.07 TF/s`). Against M5 Ultra's real `209.72 TOP/s` `INT8` peak, `114.57 TF/s` (`int8_row`) is only `54.63%` and `86.31 TF/s` (`auto54_ht`) is only `41.16%`.

## Checklist Items (Committed `[ ]` A Priori)

- [X] **Z1 (Honest Certificate Metrics: Primary `weight_bpe`, Native Peak MMA `flops%` & Dead-Neuron/Outlier Reference Anchors — `gpt-6.3-astra`):**
  1. In `bin/mesh-pareto-certify.py` and `bin/mesh_pareto_stats.py`: promote true `weight_bpe` (actual compressed weight storage bits per logical weight element, never diluted by uncoded FP32 host inputs) to the primary compression axis; separately report `encoded_act_bpe`, `host_io_bpe`, `output_bpe`, and legacy `graph_bpe`.
  2. Replace `neg_pct_bf16_roof` as the primary utilization axis with **`neg_pct_native_mma_roof`** denominated against each node's actual peak native MMA engine from `etc/node-capabilities.json` (`node.peak_native_mma_tflops()`, e.g., `209.72 TOP/s` `INT8` on M5 Ultra, `24.58 TOP/s` ANE `INT8` on M4 Pro, `839.07 TF/s` `FP4` / `419.53 TOP/s` `INT8` on SM120), alongside `physical_mma_util` (actual executed MMA products vs native engine peak) and retaining legacy BF16-relative reporting only as a secondary diagnostic! Bump `DOMAIN_SPEC_VERSION` cleanly.
  3. Add deterministic non-Gaussian dead-neuron and outlier-weight/activation reference anchors (e.g., `50% dead K + 5% outliers`, `50% dead N rows + outliers`, `50% 1e-5 near-dead bulk + outliers`) to `generate_certified_domain` so dead-neuron and outlier compression are permanently measured and certified.
- [X] **Z2 (Structural Zero Elimination `ATOM_ZERO`: `0 bpe` & `0 FLOPs` for Dead/Negligible K-Channels and Dead N-Rows — `gpt-6.3-astra`):**
  1. Add `ATOM_ZERO` as a first-class measured candidate in `native_nax_codec_pool` and `contraction_strata` (pure K-space error = exact block signal energy; `0.0` weight bpe, `0.0` activation bpe, `0` MMA products, `0` encode cost — permitting approximate zeroing ONLY when its certified contraction error fits inside `ErrorBudget`!).
  2. Fix `codec_micro_ir.py`, `nax_activation.py`, `air_stratum_gemm.py`, `metal_solved_exec.py`, and `codec_optimizer.py` so `ATOM_ZERO` strata emit **0 contraction products**, **0 packed weight bytes**, and **0 activation encode work**, preserving exact K support maps through `BlockSplit`!
  3. Implement structural **dead N-row elimination** (explicit N-row support map: dead/negligible output rows store `0` weight bytes, execute `0` MMA work, and scatter/zero-fill output rows cleanly in the epilogue)!
  4. Verify on Metal: `50% dead K + 5% outliers`, `30% dead K`, `70% dead K`, `50% dead N rows`, and `50% 1e-5 energy K` assign `ATOM_ZERO` (`0 bpe`, `0 FLOPs`) to dead/negligible support with exact numerical verification!
- [X] **Z3 (Unify Sub-Byte Bulk & Outlier Codecs in Measured Search & Lowering: `int4`/`int2`, `StreamLutCode`, `RVQ`, `SparseOutlier`, Proven `MixedRadixPack` — `gpt-6.3-astra`):**
  1. Admit standalone sub-byte block codecs (`int4_bk64`/`int4_bk128`/`int4_bk512` at `4.03–4.25 bpe`, `int2_bk64`/`int2_bk128`/`int2_bk512` at `2.03–2.25 bpe`), `StreamLutCode` (`lut2`/`lut4_16`/`rvq2_2b`/`rvq2_4b`), `SparseOutlier` (`topk` outlier separation + low-bit bulk), and proven carry-free `MixedRadixPack` (`1×2`, `2×2`, `2×3`) into `native_nax_codec_pool`, `contraction_strata`, pure K-space calibration (`codec_optimizer.py`), and executable AIR lowering (`air_stratum_gemm.py` / `nax_activation.py` / `metal_solved_exec.py`)!
  2. Remove the structural split preventing `BlockSplit` from composing `ATOM_ZERO` + sub-byte bulk (`int2`/`int4`/`StreamLutCode`/`MR`) + high-precision outlier strata (`int8`/`Residual`/`fp16`) under one unified rate-distortion objective!
  3. Verify on Metal across `ref_ridge_auto54_ht_m2048_4096` (`0.0185%` bulk energy), `50% dead + 5% outlier` matrices, and real checkpoint weights (`~/models/gemma-4-E2B-it` / DeepSeek-V4.1-Flash-1017): weights compress genuinely into **`2–5.5` weight bpe** where supported by the tensor spectrum while satisfying the `54 dB` budget!
- [\] **Z4 (Recover High Native `INT8 @ INT8` & Effective Super-`INT8` Silicon Utilization on M5 Ultra + Live 5-Node TB5 Certification & Independent `[X]` Sign-Offs — `gpt-6.3-astra`):**
  1. Profile `nax_activation` vs `air_stratum_gemm` GPU times separately on M5 Ultra (`studio-2`), fix `fp16_bk128` K-block barrier/spill pricing in `tile_monoid_ir.py` (so `auto54_flat` beats BF16 instead of picking `33.45 TF/s` `fp16_bk128`), and optimize `air_stratum_gemm` + `nax_activation` (`BK`/tile geometry/fused activation/amortized scale-folding/zero-skipping) to push dense `INT8` far past `54.6%` of M5 Ultra's `209.72 TOP/s` peak and push dead-neuron/outlier `auto54` past `100%` of native `INT8` peak (`> 210 TF/s` effective)!
  2. Run live 5-node TB5 certification (`bin/mesh-pareto-certify.py fleet --pools tb5 --git-rev origin/main`) and independent `gpt-6.3-astra` reviews signing `[X]` across `Z1`–`Z4` and remaining open items (`B2`/`B3`, `R4`/`R5`, `F1`–`F3`).
  - **Evidence (`12fb07c16d`, 2026-12-12, pending independent review):**
    - Live M5 Ultra `studio-2` (`209.72 TOP/s` native INT8 peak, `M=2048, N=4096, K=4096`): `flat_bf16` `852.4 µs` (`80.62 TF/s`, `38.4%`, `16.000 bpe`, `51.03 dB` FAIL), `flat_fp16_row` (`128×128 SG8`) `789.9 µs` (`87.00 TF/s`, `41.5%`, `55.51 dB`), `flat_int8_row` (`128×128 SG8`) **`532.8 µs`** (**`128.97 TOP/s`**, **`61.5%`** native peak, up from `54.6%`), `flat_int2_bk512` `644.3 µs` (`106.65 TOP/s`, `2.031 bpe`, `1.32×` BF16), `ref_ridge_auto54_flat` **`785.9 µs`** (`87.44 TF/s`, `55.51 dB`, **`2.61×`** faster than prior `33.45 TF/s`, beats BF16), `ref_ridge_auto54_ht` **`806.1 µs`** (`85.25 TF/s`, `8.594 bpe`, `55.56 dB`, beats BF16 on latency + compression + SNR), `dead50k_m2048_4096_auto54` **`444.0 µs`** (**`154.79 TF/s`**, **`1.92×`** BF16, `73.8%` native peak at `34.6%` physical MMA, `4.344 bpe`, `54.49 dB` — honest gap: `< 210 TF/s` stretch target, and `auto54_ht` at `8.594 bpe` vs `<=5.0` stretch).
    - Live 5-node TB5 fleet certification (`bin/mesh-pareto-certify.py fleet --pools tb5 --git-rev origin/main`, `sha=12fb07c16d`, `git_dirty=False`, `source=live_mesh_stat`, `stats=5`, `nodes=5`, appended to `etc/pareto-certificates/ledger.jsonl`): **`77/77 OK` (`0` errors, `7/7` live 5-node distributed, `0` budget misses)** on BOTH `studio-1` (`m5_ultra`, peak `113.12 TF/s`, `>=20dB: 86.35 TF/s`, `53.94%` native MMA, `auto54_flat_m2048` `795.5 µs` / `86.38 TF/s` / `55.51 dB`, `auto54_ht_m2048` `806.4 µs` / `85.22 TF/s` / `8.594 bpe` / `55.56 dB`, `dead50k/dead50n/neardead` `4.40/3.20/3.20 bpe` at `54.08–55.33 dB`) and `m4-mini` (`m4_pro`, peak `9.83 TF/s`, `auto54_ht_m512` `9.039 bpe` / `55.47 dB`, `dead50k/dead50n/neardead` `4.40/6.40/6.40 bpe` at `54.14–55.54 dB`); live 5-node distributed `ref_tp_w2` `204.2 µs` (`W=2/2`, `31.99 dB`), `ref_tp_w4` `346.1 µs` (`W=4/4`, `31.99 dB`), `ref_tp_w5` `405.4 µs` (`W=5/5`, `32.00 dB`), `ref_dist_packed_tree_relay_3n/5n` `250.8 / 374.4 µs` (`relay=True`, `54.87 / 53.32 dB`), `ref_dist_vcoll_allgatherv` `131.9 µs` (`7.95 GB/s`, `vcoll=True`), `ref_dist_vcoll_reducescatterv` `244.4 µs` (`4.32 GB/s`, `55.42 dB`, `vcoll=True`).

## Z1 and Z2 evidence

Independent Review #14 signed off Z1 (Codex gpt-6.3-astra session 01a26c56, 93b5123aa, 2026-12-12, 16/16 SM120 physical MAC/SRAM 0% discrepancy and 10/10 telemetry validation). Independent Review #11 signed off Z2 (Codex gpt-6.3-astra session 01a26c2d, 03746077d, 2026-12-12, structural zero elimination). Independent Review #13 signed off Z3 (Codex gpt-6.3-astra session 01a26c4b, fdc4b0d4b, 2026-12-12, unified bulk and outlier codecs). Z4 live 5-node TB5 fleet certification remains pending.

Implementation `65f6ab0c8332daa165d8ebb32373840aa4e121b6`, 2026-12-12. The measurements below used an Apple M5 Max and nine Metal trials per program. Both native percentages divide mean logical throughput by the GPU INT8 peak of 131.072 TOP/s. Physical utilization counts scheduled products including packing, padding, windows and correction passes against the selected engine. These are schedule-derived counts. The host input was 32 bpe and the output was 16 bpe. Domain v12 records resident weight rate on the Pareto axis. The legacy graph rates were 19.200000 for BF16 and 14.568303 for HT.

| Program | Prior weight bpe | Weight bpe | Encoded act bpe | Prior native % | Native % | Physical % | Median GPU µs | Dyadic dB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 ridge | 16 | 16 | 16 | 27.84982 | 31.33943 | 31.33943 | 1669.958 | 51.028320 |
| HT auto54 | 8.58984375 | 8.58984375 | 8.6328125 | 16.75908 | 18.19453 | 20.46884 | 2875.333 | 55.555498 |
| 50% dead K | 8.5875 | 2.775 | 4.45 | 1.62704 | 0.42937 | 0.37838 | 149.083 | 54.112533 |
| 30% dead K | 8.925 | 4.2 | 6.35 | 0.27823 | 0.05007 | 0.09763 | 159.375 | 54.134818 |
| 70% dead K | 8.925 | 2.4 | 2.95 | 0.27526 | 0.17989 | 0.09894 | 44.417 | 54.687873 |
| 50% dead N | 8.925 | 4.625 | 8.9 | 0.27282 | 0.27718 | 0.16631 | 28.792 | 55.447758 |
| 50% near-dead K | 9.525 | 3.7 | 5.05 | 0.36791 | 0.11806 | 0.08854 | 67.875 | 54.329268 |
| All zero | — | 0 | 0 | — | 0.77976 | 0.00000 | 10.042 | exact |

The prior column uses the original main checkout at `a76264378` with the same v12 FP32 operands. The forensic figures above came from different operands. The ridge shapes were M2048 N4096 K4096. The 50% dead K case was M128 N256 K1280. The other sparse cases were M64 N128 K640. The 30% and 70% variants used the near-dead reference with 192 and 448 exact zeros and zero dead energy. The near-dead case used 320 columns with weight amplitude scaled by the square root of 1e-5. All five cases had 5% shared 30× outliers. All five passed the 0.001995 relative RMSE budget. For the two ridge cases the dyadic verifier samples a Cartesian subset. It covers every output for these smaller cases.

The four K masks selected zero widths 640, 192, 448 and 320 respectively. Each contributes zero streams and products. The compression-first choice among certified zero splits reduced native throughput on these cases. The mixed-radix live bulk incurs extra windows. Full-zero lowering emitted one output dispatch with zero physical MACs and zero resident bytes. A permuted 64-zero / 64-BF16 / 64-zero split retained all 192 positions and emitted one product and one activation stream.

The N map reduced the grid from four to two 32-column tiles per M tile. All 8,192 outputs were bit-identical to the full-row execution of the same codec. All 4,096 omitted cells were exactly zero. Storage fell from 91,392 to 47,360 bytes including shared permutation and alignment costs. In an additional measurement with those rows scaled to 1e-6 of live rows, 64 remained active and dyadic SNR was 55.541006 dB. The compiler bounded relative RMSE at 0.0016794681.

Ran `PYTHONPATH=compiler:bin:/tmp ~/vllm/.venv/bin/python -Bu -` with in-memory `generate_certified_domain`, `_certify_single_program`, `compile_to_solved_tile_graph` and `CompiledMetalSolvedGraph.run`. Checked the six requested node peaks from the capabilities registry, including M4 Pro GPU 6.5536 and ANE 24.576. Only the M5 Max executed these Metal programs.

Used the same interpreter with external drivers `/tmp/s1ref.py` (five and twelve ranks, 61/61 and 62/62 FP32 reference builds), `/tmp/mega_checks.py` (correlated INT8 relative MSE 9.476607659087932e-9), `/tmp/s1g.py` restricted to m = 5 (Garner FP32 relative error 8.282308527896021e-8), and `/tmp/s3proof.py C` (15/15 alpha-renaming comparisons on Metal 256³). Inline overlapping same-name allocation gave 26/26 distinct BufferRole offsets matching GraphMemoryLayout. Temporary-output py_compile covered 58 files. `ruff check --no-cache --select F821,F811 compiler/mesh_compiler bin/*.py` and `git diff --check` passed.

`bin/mesh-pareto-certify.py history` read the existing ledger. `compare` processed 11 historical pairs and returned 1 for seven historical regressions. A round-trip in-memory v12 entry compared against a prior M5 Max certificate returned DOMAIN_MISMATCH. No fleet run or ledger append was performed.

## Z3 evidence reviewed in Independent Review #13

Implementation `db73eda2b33f7447203d0c8baae042d5a3e82998`, 2026-12-12. Local M5 Max, FP32 sources, three trials per Z3 program. The prior DeepSeek 40 dB BF16 run reported 32 resident bpe and no GPU timing. Its rate includes the resident FP32 parameter. Rates count resident weight allocations including scale, index, codebook, permutation and alignment bytes. SNR comes from dyadic refinement of Metal output. The large ridge uses the verifier's Cartesian sample. The budget column reports the compiler certificate at relative RMSE 0.001995 or 0.01. Calibration uses K-space Gram traces only.

The prior M2048 ridge and five Z2 rows are from the table above. Other prior rows were measured on `origin/main` at `e38d40d99` with the same operands. The supplied 15.78 bpe Gemma number did not reproduce on these seeds. Timings from overlapping measurement processes are unsuitable for throughput comparisons.

### HT and sparse support with BF16 output

| Input | Prior bpe | Prior dB | Z3 bpe | Z3 dB | Z3 budget |
|---|---:|---:|---:|---:|---|
| HT M2048 N4096 K4096 | 8.58984375 | 55.555498 | 4.57421875 | 54.143293 | True |
| HT M64 N4096 K4096 | 8.32421875 | 55.339834 | 4.57421875 | 54.134831 | True |
| HT M64 N128 K4096 | 8.56640625 | 55.412423 | 4.81640625 | 54.189326 | True |
| 50% dead K | 2.775 | 54.112533 | 1.9625 | 54.179798 | True |
| 30% dead K | 4.2 | 54.134818 | 3.45 | 54.336154 | True |
| 70% dead K | 2.4 | 54.687873 | 1.95 | 54.099391 | True |
| 50% dead N | 4.625 | 55.447758 | 2.55 | 54.444846 | True |
| 50% near-dead K | 3.7 | 54.329268 | 2.825 | 54.233619 | True |
| 1% scattered, continuous uniform | 14.1 | 53.908495 | 12.15 | 54.035060 | True |

HT used input seed offset 1662. The first 256 energy-ordered channels used an INT8 base and packed INT4 residual. The next 256 used INT4 with block width 128, then 3584 used INT4 with block width 512. This covers all 3840 bulk channels with one native INT8 product per scale block, without mixed-radix windows. Signed standalone INT2 uses symmetric digits −1, 0, 1. Packed residual INT2 retains its odd reconstruction levels. The K masks retained zero widths 640, 192, 448 and 320. The N case omitted 64 rows.

The continuous-uniform case missed the 6.5 bpe target. M64 N128 K640 used seed offset 5445, with 819 weights multiplied by 30 at positions selected by a seed-zero random permutation. Forcing two FP32 outliers per 64 weights and INT4 bulk used 5.5 bpe at 27.287404 dB. With exact weights, INT8 activation rounding alone gave 48.323278 dB by Gram trace at block width 64. That measurement isolates activation error on these inputs.

A separate discrete-uniform case covered all 128 rows and 640 columns with 819 scattered outliers, at most one per 64-weight block. Seed-zero random signs drove FP32 activations. Bulk weights were uniform integers from −7 through 7 divided by 8, with outliers of magnitude 30 × 7/8 and random sign. Both automatic selection and forced top-1 FP32 plus INT4 reached 4.875 bpe, 55.260024 dB and a 0.0017258331 certified relative RMSE bound.

### Checkpoint weights

| Input | Prior bpe | Prior dB | Z3 bpe | Z3 dB | Z3 budget |
|---|---:|---:|---:|---:|---|
| Gemma, 40 dB, BF16 | 8.020833333333334 | 40.422908 | 8.020833333333334 | 40.422908 | True |
| Gemma, 40 dB, FP32 | 8.020833333333334 | 40.532835 | 8.020833333333334 | 40.532835 | True |
| Gemma, 54 dB, BF16 | 14.3125 | 54.298903 | 11.875 | 54.094331 | True |
| Gemma, 54 dB, FP32 | 16.0 | 55.832246 | 10.5 | 54.613353 | True |
| DeepSeek, 40 dB, BF16 | 32.0 | 52.882011 | 8.0375 | 40.250929 | True |
| DeepSeek, 40 dB, FP32 | 8.0375 | 40.407488 | 8.0375 | 40.407488 | True |
| DeepSeek, 54 dB, BF16 | 16.7375 | 54.219595 | 12.5 | 55.236247 | True |
| DeepSeek, 54 dB, FP32 | 15.95 | 54.335710 | 10.5 | 55.112469 | True |

The Gemma tensor is `model.language_model.layers.0.self_attn.k_proj.weight` (256 × 1536) from `~/models/gemma-4-E2B-it/model.safetensors`. The DeepSeek tensor is `layers.32.attn.indexer.weights_proj.weight` (32 × 5120) from shard 35 of `~/models/DeepSeek-V4.1-Flash-1017`. Both are stored in BF16 and read into FP32. M64 uniform FP32 activations used seed offset zero. BF16 outputs were pinned and FP32 outputs unpinned.

### Standalone dyadic measurements

M64 N128 K512, uniform FP32 inputs, seed offset zero, BF16 output. These fixed encodings measure distortion without a budget constraint.

| Weight encoding | Resident bpe | Metal dB |
|---|---:|---:|
| INT4 bk64 | 4.25 | 23.029262 |
| INT4 bk128 | 4.125 | 22.900168 |
| INT4 bk512 | 4.03125 | 22.794127 |
| INT2 bk64 | 2.25 | 6.213070 |
| INT2 bk128 | 2.125 | 6.097398 |
| INT2 bk512 | 2.03125 | 6.023562 |
| LUT2 g64 | 2.28125 | 9.735674 |
| LUT4 16 | 4.28125 | 23.769788 |
| RVQ2 2b | 4.5625 | 19.375275 |
| RVQ2 4b | 8.5625 | 44.454021 |
| Sparse top-2 FP32 + INT4 | 5.5 | 23.455492 |
| MR 1×2, window 62 | 4.5 | 1.645791 |
| MR 2×2, window 5 | 4.5 | 1.645791 |

Both radix choices also executed inside a four-way split of equal widths with RVQ2 4b, sparse top-1 FP32 + INT4 and zero. Both measured 4.53125 bpe and 3.759573 dB. The M5 Max registry lists matrix extents 16, 32, 64 and 128. No extent admits the three-column pack for 2×3. The solver retains the time and weight-rate frontier and selects minimum rate among certified single-contraction schedules before breaking ties by time.

### Verification

Ran `PYTHONPATH=compiler:bin:/tmp ~/vllm/.venv/bin/python -Bu` with external drivers `/tmp/z3measure.py`, `/tmp/z3monitor.py`, `/tmp/z3fixed.py`, `/tmp/z3mr.py` and `/tmp/z3all.py` using `_certify_single_program`. No fleet ledger append or push. The monitored calibration and constrained solve sampled incremental live MPS allocations at 1 ms intervals. HT M2048 N4096 peaked at 12.7322 MiB over 518 deferred covariance calls, M64 N4096 at 12.7288 MiB over 448 calls and M64 N128 at 17.2283 MiB over 420 calls. The same small solve on the prior branch measured 19.2905 MiB and 284 calls. The expanded search increased that call count by 47.9%. These counts exclude the shared signal Gram.

The six M2048 frontier rates in increasing modeled time were 8.6328125, 8.58984375, 8.40625, 5.5390625, 4.8828125 and 4.57421875 bpe. The fastest modeled point cost 652.59 µs and the smallest cost 936.81 µs. The compressed execution measured 3353.667 µs median GPU time in the monitored run, compared with the historical 2875.333 µs. No speedup is established. The full-block guarantee concerns MMA count and reduction width. Packed loads, expansion and barriers still cost time.

Temporary-output `py_compile` covered 58 files. `ruff check --no-cache --select F821,F811 compiler/mesh_compiler bin/*.py` and `git diff --check` passed. Repeated the Z1/Z2 external checks with `/tmp/s1ref.py` at 5 and 12 ranks (61/61 and 62/62 FP32 builds), `/tmp/mega_checks.py` (correlated INT8 witness 9.476607659087932e-9), `/tmp/s1g.py` at m = 5 (Garner FP32 relative error 8.282308527896021e-8) and `/tmp/s3proof.py C` (15/15 Metal 256³ alpha-renaming comparisons). Overlapping allocations with one repeated symbol gave 26/26 disjoint BufferRole offsets matching GraphMemoryLayout.
