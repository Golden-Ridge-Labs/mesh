# SM120 mixed-radix high activation · 12 December 2026

The current fleet worker reported a missing `A_hi` binding on `ref_ridge_bs64_res_mr1x2_4096`. The workload has 2048 rows and K = N = 4096. Its first 64 K entries use a BF16 stream and its remaining 4032 use two residual mixed-radix terms.

The graph could reuse an identity BF16 input but omitted the high stream when its input was FP32. The converter also lost the high extent. At `58cc4b02e` the [graph compiler](../../compiler/mesh_compiler/graph_lowering_dp.py) propagates that extent and registers an output when the source cannot be shared. The [CUDA row emitter](../../compiler/mesh_compiler/sm120_jit_codegen.py) writes that output at the assigned index. Local compilation showed `K_HI = 64`, producer `O_hi` at output 2 and consumer `A_hi` bound to the same edge. The full K stride reserves 16,777,216 bytes for 262,144 useful BF16 bytes.

## Measurements

On ws-1 and ws-2 the isolated branch worktrees ran the [direct single-rank procedure](sm120-resolution.md#operational-measurement) at `58cc4b02e`, selecting only this program in domain `2be15f8b3d0103a28225eeaa`. Each ran two trials on CUDA device 0. Both compiled, launched two dispatches, used 32,768 bytes of shared memory as planned and reported 8.1484375 weight bits per element.

| Host | Historical record | GPU µs per row | SNR dB | Sampled relative RMSE bound |
|---|---|---:|---:|---:|
| ws-1 | [OBS246](observations.tsv#L247) | 1.05371 | 10.26232 | 0.30682025 |
| ws-2 | [OBS318](observations.tsv#L319) | 1.19074 | 10.26232 | 0.30682025 |

The program had no requested accuracy budget. The low SNR remains a numerical limitation. The archived observations are from a different domain. This targeted run establishes binding and execution on the current inputs. Historical input equivalence and an efficiency gain remain unverified. Timings remain confined to measurement reports.
