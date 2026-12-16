# Unified Sub-2.15 bpw Quantization Architecture for DeepSeek-V4.1-Flash

**Date:** 2026-12-16  
**Target Model:** DeepSeek-V4.1-Flash-1214 (`550.85B` parameters, 40 layers, `15,360` MoE experts, `dim=5120`, `moe_inter_dim=2304`, `mHC hc_mult=4`, `MLA o_groups=8, o_lora_rank=1024`, `kv_source_layers=[2,8,14,20]`, `index_source_layers=[2,8,14,20,24,28,32,36]`, `dspark_target_layer_ids=[37,38,39]`, `engram_layer_ids=[1,14]`, `score_func="sqrtsoftplus"`, `swiglu_limit=10.0`, `129,280`-vocab `LM-Head`, `DSpark mtp.0`)  
**Target Hardware:** Portable across **NVIDIA Blackwell SM 120**, **Apple Silicon Metal (`M3/M4/M5/M6`)**, **AMD**, and **CPU** — zero vendor-specific instruction lock-in.

---

## 1. Executive Summary & Design Goal

This document specifies our current leading sub-4-bit (`1.37–2.30 bpw`) quantization architecture discovered and empirically validated on real `550.85B`-parameter `DeepSeek-V4.1-Flash-1214` silicon.

Our sole design goal is maximizing the **real LLM quality × compressed size × portable decode/prefill speed** Pareto frontier across Blackwell SM 120, Apple Silicon Metal, AMD, and CPU. Multiplies, floats, LUTs, and SMEM are **not forbidden** — we will use any of them whenever they strictly improve the quality/speed/size frontier. Empirically, however, our current winning codec beat LUT, float-scale, and trellis rivals on *both* quality and hardware simplicity at the same time.

The architecture cleanly splits into two halves:

1. **One Minimal, Portable Runtime Codec:** A **100% parallel** integer lattice decoder — **Half-Bit Barnes-Wall `BW_16` (`BW_16 / R_{16}^k BW_{16}`, `k ∈ {2..7}` → `2..7 B / 16W`) + `2-bit {3,4,5,7}` pure-integer shift-add micro-gain + 1 `FP16` epilogue scale per row**.
   - As an empirical bonus (not an ideological constraint), it happens to need **no multiplies, no inner-loop floats, no LUTs, and no SMEM**: it decodes in `~4.5` pure integer add/sub/shift ops per weight straight into native signed **`INT6` (`k=2,3`), `INT7` (`k=4,5`), or `INT8` (`k=6,7`, `max |7p| ≤ 112`)**.
   - Accumulates the **entire `K=5120` dot product in pure `INT32`** on native `INT8` Tensor Cores (`IMMA` / `dp4a` / Apple Metal `simdgroup_matrix<char>` / ARM `SDOT`) with **zero inner-loop float rescaling barriers** — hitting peak theoretical hardware rooflines for **both memory-bound `M=1` decode and compute-bound `M ≫ 1` prefill / DSpark MTP verification**.
   - Beat even our steelmanned `64D` serial Viterbi `1-Hash SWAR` trellis codec on *both* heavy-tailed `L39 Shared W2` (`-11.1%` KL, `+0.61 dB WIso`) and flat-spectrum `L39 Routed E295 W2` (`-4.5%` KL, `-12.4%` HiEnt-KL, `+0.24 dB WIso`) at identical `2.125 bpw`.
2. **An Unlimited Offline AOT Mathematical Stack (`0` Extra Runtime Bits, `0` Extra Runtime FLOPs):** Exact cross-block `eb = W_r - q` 1D/2D Kronecker-LDLQ, dynamic `5×med` dual-regime massive-activation-safe Hessians (`H_bal`), architecture-exact non-Euclidean output pullbacks (`G_Fisher`, `G_Margin`, `G_{DSpark}`, `G_{q,h}^{Attn}`, SwiGLU PSD Schur-Hadamard `G_1/G_3`, real per-group `wo_a H_oa/G_oa`), zero-remap coupled 3-matrix hidden-neuron permutation water-filling (`P W1, P W3, W2 P^T`), zero-bit variance-preserving scales (`VP-Scale`), and global `550.85B` bit allocation anchored by the `1.32%` non-routed lever and OOD-floored expert policy `[O+]`.

```mermaid
flowchart TD
    A["16k Train Calibration Tokens (Zero Test Leakage)"] --> B["Dynamic 5x-Med Massive-Activation Spike Filter"]
    B --> C["Dual-Regime Input Hessian H_bal + Shrunk Per-Expert EB-H_e"]
    B --> D["Non-Euclidean Output Pullbacks (G_Fisher / G_Margin / G_DSpark / G_q_Attn / G_1,G_3)"]
    C --> E["Zero-Cost Gauges: BENT_FWHT64, Deloc O(1280), 0-Remap 3-Mat PermWF, Shared B14"]
    D --> E
    E --> F["Exact Cross-Block eb=W_r-q 2D Kronecker-LDLQ (Spectral Trust-Region Capped)"]
    F --> G["Clamped Zero-Wrap Half-Bit BW_16 + 2-Bit {3,4,5,7} Micro-Gain + 4x4 Tile Packing"]
    G --> H["Zero-Bit VP-Scale + 0b-RtrAlign Fused into Per-Row FP16 Epilogue Scales"]
    H --> I["Packed Disk Format: 2..7 B/16W + 2b/16W Micro-Gain + 1 FP16 Scale/Row"]
```

```mermaid
flowchart LR
    M["Packed Weights: 2..7 B/16W + 2b Micro-Gain"] --> D["BW_16 Zero-Mul Decode (~3.5 add/sub ops/W, 0 LUT, 0 SMEM)"]
    D --> G["Shift-Add Gain g in {3,4,5,7} (1 op, 0 muls)"]
    G --> I["Exact Native INT6 / INT7 / INT8 [-112..+112]"]
    X["INT8 Input Activation x (BENT_FWHT64)"] --> TC["Pure INT32 Accumulation across ALL K=5120 (IMMA / Metal simdgroup_matrix)"]
    I --> TC
    TC --> EP["ONE FP16 Epilogue Scale Multiply per Row (0 inner-loop floats!)"]
```

---

## 2. The Unified Runtime Codec Specification

### 2.1 The 16-Dimensional Barnes-Wall Lattice (`BW_16`)

Scalar quantization (`INT2`: `9.30 dB` Gaussian) ignores multi-dimensional sphere-packing geometry; LUT codebooks (`IQ2_XXS`) suffer SMEM bank conflicts and choke compute-bound prefill; serial trellises (`QTIP`, `1-Hash SWAR`) require sequential state/hash ALU per block. Instead, we encode **16 weights jointly** in the optimal 16D sphere-packing lattice **Barnes-Wall $\Lambda_{16}$ (`BW_16`)**:

$$\Lambda_{16} = 2 D_{16} + \mathrm{RM}(1, 4)$$

where:
- $\mathrm{RM}(1, 4) \subset \{0, 1\}^{16}$ is the first-order Reed-Muller code of length 16 (**32 binary codewords** spanned over $\mathbb{F}_2$ by the constant-1 vector and the 4 coordinate bit-planes $b_0, b_1, b_2, b_3$).
- $D_{16} = \{z \in \mathbb{Z}^{16} : \sum_{i=0}^{15} z_i \equiv 0 \pmod 2\}$ is the 16D even-sum integer lattice.

Every point $p \in \Lambda_{16}$ satisfies $p = 2 z + c$ with $c \in \mathrm{RM}(1,4)$ and $z \in D_{16}$.

- **Exact Closest-Vector Problem (CVP) in 16D (offline encode):** Iterate over the 32 binary cosets $c \in \mathrm{RM}(1, 4)$, compute $u = (x - c)/2$, round $z = \operatorname{rint}(u)$, flip the single coordinate with largest $|u_i - z_i|$ if $\sum_i z_i$ is odd, and pick $\arg\min_c \|2 z + c - x\|_2^2$. Runs register-resident in split even/odd `[BM, 8]` lanes with zero HBM traffic (~`1.5B` weights/s on one RTX 5090).
- **Exact Algebraic Decode (online inference):** Given the `k`-byte packed lattice coordinate index $y \in \mathbb{Z}^{16}$, Voronoi reduction $p = G_{\Lambda} y - M_k Q_{\Lambda_{16}}(M_k^{-1} G_{\Lambda} y)$ is **100% parallel per 16W block**, uses **zero LUT, zero SMEM, zero multiplies**, and costs `~3.5` pure integer add/sub ops per weight.

### 2.2 Exact Zero-Multiply Half-Bit Similarity Ladder (`BW_16 / R_{16}^k BW_{16}`)

Standard scalar-multiple Voronoi codes $\Lambda_{16} / 2^m \Lambda_{16}$ jump in coarse `1.0 bpw` increments (`1, 2, 3 bpw`), leaving huge rate-allocation waste across layers, heads, and neurons. We proved an exact zero-multiply **half-bit similarity endomorphism**:

$$R_{16} = I_8 \otimes \begin{pmatrix} 1 & -1 \\ 1 & 1 \end{pmatrix}$$

**Algebraic Theorem (Verified Exact, `max_err = 0.00`):**
1. $R_{16}^\top R_{16} = 2 I_{16}$ (exact $\sqrt{2}$ orthogonal similarity; costs 1 add + 1 sub per weight, **0 multiplies**).
2. $\det(R_{16}) = 2^8 = 256 \implies \frac{1}{16}\log_2 |\det(R_{16})| = \mathbf{0.500\text{ bpw}}$ per step.
3. **$R_{16} \Lambda_{16} \subset \Lambda_{16}$:** For $2 D_{16}$, $R_{16}(2 z)$ preserves evenness and sum parity; for all 32 codewords $c \in \mathrm{RM}(1,4)$, the paired sum $\sum (R_{16} c)_i \in \{0, \pm 4, 8\}$ is always even and shifts into $2 D_{16} + \mathrm{RM}(1,4)$.

Setting $M_k = R_{16}^k$ (explicitly $M_{2m} = 2^m I_{16}$ and $M_{2m+1} = 2^m R_{16}$) yields a **unified byte-aligned half-bit quotient ladder $\Lambda_{16} / M_k \Lambda_{16}$** using **exact `k` bytes per 16 weights** (`2..7 B / 16W`), all sharing ONE decoder:

| Level `k` | Payload Rate | Total w/ `2b` Micro-Gain | Bytes / 16W | `max \|p\|` | `max \|7p\|` (Native Type) | Base Gaussian SQNR | `+2b {3,4,5,7}` SQNR |
|---|---|---|---|---|---|---|---|
| `k = 2` | `1.000 bpw` | `1.125 bpw` | `2 B` | `3` | `21` (**`INT6`**) | `5.95 dB` | `6.39 dB` |
| `k = 3` | `1.500 bpw` | `1.625 bpw` | `3 B` | `4` | `28` (**`INT6`**) | `8.47 dB` | `9.23 dB` |
| `k = 4` | `2.000 bpw` | `2.125 bpw` | `4 B` | `6` | `42` (**`INT7`**) | `10.82 dB` | `11.81 dB` |
| `k = 5` | `2.500 bpw` | `2.625 bpw` | `5 B` | `8` | `56` (**`INT7`**) | `13.53 dB` | `14.70 dB` |
| `k = 6` | `3.000 bpw` | `3.125 bpw` | `6 B` | `11` | `77` (**`INT8`**) | `16.01 dB` | `17.31 dB` |
| `k = 7` | `3.500 bpw` | `3.625 bpw` | `7 B` | `16` | `112` (**`INT8`**) | `18.69 dB` | `20.25 dB` |

### 2.3 Mandatory Offline Radial Zero-Wrap Clamping

In a Voronoi quotient codebook $\Lambda / M_k \Lambda$, any point $p = Q_{\Lambda}(z)$ lying outside the fundamental Voronoi cell $V(M_k \Lambda)$ wraps modulo $M_k \Lambda$ to the *opposite* face (`-p` instead of `+p`). Inside LDLQ error feedback, even `5%` wrap events cause catastrophic cascading sign flips (`11×–29×` KL blowup; e.g., unwrapped `BW_16` exploded to `KL = 0.01429` vs clamped `0.000552`).

- **Exact Validity Test:** $p \in V(M_k \Lambda_{16}) \iff Q_{\Lambda_{16}}(M_k^{-1} p) = \mathbf{0}$.
- **Offline Radial Clamp (`0` runtime cost, `0` hardware decoder change):** For the `~2–5%` of targets failing validity, radially contract $z \leftarrow \alpha z$ across $\alpha \in \{0.90, 0.80, 0.70, 0.58, 0.42\}$ and take the largest valid $\alpha$ (falling back to $\mathbf{0}$ if none). Guarantees **`0.00%` wrap-around** across all $k \in \{2..7\}$.

### 2.4 `2-Bit {3, 4, 5, 7}` Pure-Integer Micro-Gain (`0` Inner-Loop Floats, `0` Multiplies)

Standard 2-bit formats spend `0.125 bpw` (`8 bits / 64W`) on an `FP8`/`UE4M4` scale per 64-weight block, forcing **79 inner-loop `INT32 → FP32` float rescaling barriers** across `K=5120`.

Instead, we normalize each matrix row offline (`W_use = W / row_s`) and spend the exact same `0.125 bpw` on **four independent `2-bit` pure-integer micro-gains** (1 per 16-weight `BW_16` block):

$$g \in \{3, 4, 5, 7\} \quad \text{(relative multipliers } \{0.75, 1.00, 1.25, 1.75\}\text{)}$$

- **Zero multiplies:** Every gain is 1 shift + 1 add/sub:
  - `g = 3`: `(p << 1) + p`
  - `g = 4`: `p << 2`
  - `g = 5`: `(p << 2) + p`
  - `g = 7`: `(p << 3) - p`
- **Zero inner-loop floats:** $w_{\text{int8}} = g \cdot p \in [-112, +112]$ stays strictly inside signed `INT8` across all $k \in \{2..7\}$, so the entire `K=5120` dot product accumulates in **pure `INT32`** with **ONE single `FP16` epilogue scale per row** (`row_s * a_row * s_cal / 4`).
- **Sharp Pareto optimality:** Exhaustive sweeps proved `{3, 4, 5, 7}` beats `1-bit {1, 2}` (`KL 0.000539`), alternative 2-bit sets (`{3,4,6,9}` `0.000397`, `{4,5,7,10}` `0.000354`), 2D polar `4b/32W` (`0.00095`), AND even `3-bit` 8-level gains (`0.000351`) on both `Shared` and `Routed`.
- **FP16/BF16 Tensor Core Fallback Note:** On FP16-only pipelines (without `INT8` activations), `w_int ∈ [-42..+42]` (`k=4`) converts to `FP16` via the normal-range IEEE-754 magic-bias trick `as_half(0x6400 | (w_int + 42)) - 1066.0` with **zero `I2F` instructions**.

### 2.5 Native-Order `2D-Kronecker 4×4` Tile Packing & Zero-Bit `16-Beam` Lookahead `g`-DP

- **Native-Order `2D-Kronecker 4×4` (`G ⊗ H`) Tile Packing:** Every prior lattice/VQ codec (`QuIP#`, `NestQuant`, `QTIP`, `IQ2_XXS`) packs vectors horizontally (`1×8` or `1×16`) along `K`. On high-leverage matrices (`Shared`, `L0`, `MLA wo_a/wo_b`, `DSpark`), packing each 16D `BW_16` vector as a **`4×4` 2D tile** matches `4×4` Tensor Core / `simdgroup_matrix` fragments directly with **zero row permutation**, isolates 2D scale spikes `4×` tighter, and runs exact 32-coset `16×16` ellipsoidal search under $M_t = L_{G,4} \otimes L_{H,4}$ — cutting `L39 Shared` KL **`-15.5%`** (`0.000516 → 0.000436`, `OutIso +1.13 dB` to `29.05 dB`) over horizontal `1×16`.
- **Zero-Bit `16-Beam` Lookahead `g`-Path DP:** Inside each 64-weight LDLQ block (`4 × 16W` sub-blocks), instead of picking `g_s ∈ {3,4,5,7}` greedily before seeing how its quantization error propagates through $L_{bb}$, a 16-beam offline DP optimizes the joint 4-step `(g_3, g_2, g_1, g_0)` trajectory — cutting `L39 Shared` KL another **`-13.1%`** (`OutSNR +0.60 dB`) with **0 extra bits and 0 decoder change** (applied to all `1.32%` non-routed matrices at `~2s/layer`).

### 2.6 Controlled Apples-to-Apples Proof vs. Steelmanned `64D` Serial `1-Hash SWAR`

Giving `1-Hash SWAR` every exact fix discovered during R&D (`eb = W_r - q` inside Viterbi beam + `FS-DP Per-Row LM0+S8` + `scale_refine`, which dropped `SWAR`'s own KL from `0.001226 → 0.000380`) under 100% identical `H_pool`, `G_F_tr`, and `2.125 bpw`:

| Codec @ Exact `2.125 bpw` | Decode & Prefill Hardware | `L39 Shared W2` Val KL (`HiEnt` / `WIso`) | `L39 Routed E295 W2` Val KL (`HiEnt` / `WIso`) |
|---|---|---|---|
| Steelmanned `64D` Serial `1-Hash SWAR` (`blk-64`) | Serial 16-step hash + float scales | `0.000393` (`0.001418` / `10.90 dB`) | `0.001076` (`0.00409` / `9.96 dB`) |
| Steelmanned `64D` Serial `1-Hash SWAR` (`Per-Row`) | Serial 16-step hash, `INT8` | `0.000380` (`0.001369` / `10.61 dB`) | `0.001095` (`0.00433` / `9.85 dB`) |
| **`2b {3,4,5,7}` `2D-Kron 4×4 BW_16` (`[D5]`)** | **100% parallel, `0` inner flts, `0` muls, `INT7`** | **`0.000338` (`0.001143` / `11.22 dB`)** | **`0.001061` (`0.00401` / `10.20 dB`)** |
| **`2b {3,4,5,7}` `Horiz 1×16 BW_16` (`[D7]`)** | **100% parallel, `0` inner flts, `0` muls, `INT7`** | `0.000382` | **`0.001028` (`0.00379` / `10.16 dB`)** |

---

## 3. Exact Second-Order Feedback & Massive-Activation Calibration (Offline AOT)

### 3.1 `BENT_FWHT64` & Two Closed Input-Gauge Laws

Every matrix is pre-rotated along its input dimension by the fast bent-Rademacher 64-point Walsh-Hadamard transform `BENT_FWHT64` ($W_r = W H_{\text{bent}}$, $H_r = H_{\text{bent}}^\top H H_{\text{bent}}$). Two empirical/algebraic laws close the input-rotation design space:

1. **Cholesky-Feedback Duality Theorem:** Uniform-rate LDLQ error scales as $\frac{1}{K}\sum_{k=1}^K d_k^2(Q^\top H Q)$ subject to the orthogonal invariant $\prod_k d_k^2 = \det(H)$. Rotating **input columns** into the eigenbasis $U$ of $H$ makes $U^\top H U = \Lambda$ diagonal ($d_k^2 = \lambda_k$), **maximizing** $\frac{1}{K}\sum d_k^2 = \operatorname{AM}(\Lambda)$ and destroying Cholesky error feedback (`4.5×` worse `LM-Head` train KL!). **Rule:** *Delocalize columns; sort/water-fill rows.*
2. **High-Dim Schur Concentration Law:** At $K = 1280\text{–}5120$, `BENT_FWHT64` **already captures `97.5%` (`+6.53 / +6.70 dB`) of the exact AM-GM global minimum $\det(H)^{1/K}$** while maintaining tiny weight-column variance (`W_cv = 0.034`). Constructively forcing the last `+0.17 dB` via an exact $O(K^2)$ Equal-Cholesky-Diagonal Givens rotation (`Q_ECD`) inflated feedback norm $\|L_u - I\|_F / \sqrt{K}$ by `+71%` and `W_cv` by `6×`, hurting held-out KL across `LM-Head`, `Shared W1+W3`, and `L2 MLA`.

### 3.2 Exact Cross-Block `eb = W_r - q` 1D & 2D Kronecker-LDLQ

Let $H_r + \rho \bar{h} I = L_H L_H^\top$ with unit-lower $L_u = L_H D_H^{-1}$, and let $G_{\text{use}} = S G_{\text{out}} S = L_G L_G^\top$ (where $S = \operatorname{diag}(\text{row\_s})$) with unit-lower $L_g = L_G D_G^{-1}$. Minimizing $\|L_G^\top (W_r - Q_r) L_H\|_F^2$ in backward block-Schur order over column blocks `[c0:c1]` (`64W`) and row groups `[r0:r1]` yields:

$$S_b = E_r[:, c_1:]\,L_u[c_1:, c_0:c_1], \qquad \text{row\_fb} = L_g[r_1:, r_0:r_1]^\top (E_r L_u)[r_1:, c_0:c_1]$$
$$\text{tgt}_{j_0:j_1} = W_r[r_0:r_1, j_0:j_1] + S_b + \text{row\_fb} + e_b[:, j_1:]\,L_{bb}[j_1:, j_0:j_1]$$
$$e_b[:, j_0:j_1] = W_r[r_0:r_1, j_0:j_1] - q_s$$

After quantizing all blocks, exact per-row Hessian-weighted epilogue refinement sets:

$$a_{\text{row}} = \operatorname{clamp}\!\left(\frac{\langle W_r L_H,\; Q_r L_H \rangle_{\text{row}}}{\|Q_r L_H\|_{\text{row}}^2},\; 0.80,\; 1.25\right)$$

Three critical mathematical details make this fast and stable at `550.85B` scale:
1. **Exact `eb = W_r - q_s` cancellation:** Using `wt - q_s` double-feeds `S_b` and `row_fb` through $L_{bb}$; fixing it cut Uniform `LM-Head` KL `-21.3%` and jumped `L39 Shared OutIso +6.8 dB`.
2. **Exact Batched Similarity Identity across 384 Experts:** For any positive diagonal $S$, $L_g(S G S) = S\,L_g(G)\,S^{-1}$ — so **ONE single `5120×5120` Cholesky of $G_{\text{out}}$ per layer** serves all 384 routed experts via `row_fb = (L_g_shared[r1:, r0:r1].T @ ELu_s[r1:]) / row_s[r0:r1]`.
3. **Mandatory Spectral Trust-Region Capping:** Whenever an output metric has `AM/GM > 10 dB`, clamp the top-128 eigenvalues and apply soft power damping before Cholesky:
   $$G_{\text{tr}} = U\,\operatorname{diag}\!\big((\min(\lambda, \lambda_{128}) + 0.40)^{0.60}\big)\,U^\top$$
   eliminating OOD nullspace blowup completely.

### 3.3 Full-Rank `16k` Calibration & Dynamic `5×med` Dual-Regime Hessian (`H_bal`)

40-layer telemetry exposed extreme massive-activation spikes across `DeepSeek-V4.1-Flash`:
- `<BOS>` / `pos=1` explodes from `RMS = 1.2 (L00)` → `52.3 (L08)` → `607 (L15)` → `1,140 (L20)` → **`9,489 (L36)` = `13.5 million×` median power**.
- Mid-sequence delimiter tokens (`pos ≥ 3`, e.g. `' '` at `L39`) spike up to `281×` median power.
- On non-RMSNormed inputs (`W2`, `wo_a`, `wo_b`, `DSpark`), those few tokens hijack `>90%–95%` of $H = X^\top X / N$, starving `99.9%` of content tokens.

**Solution (`0` bits, `0` FLOPs):**
1. Calibrate on **`16 × 1024 = 16,384` `wikitext-2 train` tokens** (zero `test` leakage!) so even `H_ob` (`8192×8192`) is full-rank and routed experts average `~256` hits instead of `96`.
2. Dynamically detect spikes via $M_{\text{spike}} = \{\|x_t\|_2 > 5 \cdot \operatorname{median}(\|x\|_2)\}$, normalize spike tokens to unit RMS, and form the trace-matched dual-regime Hessian:
   $$H_{\text{bal}} = (1 - w_{\text{bos}})\,H_{\text{clean}} + w_{\text{bos}}\,\frac{\operatorname{tr}(H_{\text{clean}})}{\operatorname{tr}(H_{\text{spike,unit}})}\,H_{\text{spike,unit}}, \qquad w_{\text{bos}} = 0.02$$
   Jumps `DSpark mtp.0` **`+4.43 dB` (to `25.50 dB`)** and all 384 `L39` routed experts' `noBOS` SNR **`+1.79 dB`** while preserving attention sinks cleanly.

---

## 4. Architecture-Exact Non-Euclidean Pullbacks & Zero-Cost Gauges

All primitives below execute offline during AOT compression at **`0` extra runtime bits and `0` extra runtime FLOPs**:

### 4.1 `L39` — Exact Pre-RMSNorm Softmax Fisher Pullback (`G_Fisher`)
Our true objective is next-token $\mathrm{KL}(p \parallel \hat{p}) \approx \frac{1}{2}\,\delta z^\top F(p)\,\delta z$, where $F(p) = \operatorname{diag}(p) - p p^\top$. Pulling $F(p)$ back through `head.weight` and the exact pre-RMSNorm Jacobian $J_{\text{RMS}}(h_t)$ (top-128 probs capture `98.1%` mass):

$$G_{\text{Fisher}} = \mathbb{E}_t\!\left[J_{\text{RMS}}(h_t)^\top \!\left(\sum_{v \in \text{top128}} p_{t,v} (w_v - \bar{w}_t)(w_v - \bar{w}_t)^\top\right)\! J_{\text{RMS}}(h_t)\right]$$

- **Spectral law:** `top2048 = 97.8%`, `max/med = 2,967×`, **`AM/GM = +10.34 dB`** (`11×` sharper than Euclidean `W_head^T W_head` `+0.93 dB`), and **`94.0%` orthogonal** to the 40L Router-Reader highway.
- **Impact:** Cuts real 129k-vocab `L39 Shared W2` KL by **`-38.1%`** (`E295: -29.4%`) vs 1D LDLQ, whereas Euclidean `W_head^T W_head` *hurt* KL (`+8.4%`).

### 4.2 `L0..L38` — Exact `sqrtsoftplus` Top-6 Router-Boundary Pullback (`G_Margin`) + Folded Norms
With `ffn_norm.weight` folded into `gate.weight` (and `attn_norm.weight` folded into `wq_a, wkv`), the exact `sqrtsoftplus` score Jacobian for expert $e$ is $g_e(x) = \frac{\sigma(w_e^\top x)}{2\sqrt{\operatorname{softplus}(w_e^\top x)}}\,w_e$. The exact Top-6 vs Next-6 routing-flip curvature is:

$$G_{\text{Margin}} = \mathbb{E}_t\!\left[\sum_{i \le 6 < j \le 12} \frac{e^{-(s_i - s_j)/\beta}}{(s_i - s_j)^2 + \tau^2}\,(g_i - g_j)(g_i - g_j)^\top\right]$$

- **Spectral law:** `top256 = 99.4%`, `AM/GM = +86.84 dB`, and **`96.4%` orthogonal** to `G_Fisher`.
- **Impact:** Blind `Wg^T Wg` *hurt* E2E KL `+10.2%–18.7%`; mixing **`0.5 G_Margin + 0.5 G_Reader`** (or `+ 0.5 G_Fisher` at late layers) simultaneously won **`+5.23%` Exact-6 (`+16.1%` under 3× drift)**, **`-55%..-73%` RtrKL**, and **`-13.8%` full E2E KL**.

### 4.3 `L36..L38` & `DSpark mtp.0` — Nonlinear Fisher-Rademacher VJP & `G_{DSpark}` / `G_{mtp}`
Backpropagating unbiased Rademacher softmax probes $v_t = \sqrt{p_t} \odot \xi_t - p_t(\sqrt{p_t}^\top \xi_t)$ ($\mathbb{E}[v_t v_t^\top] = F(p_t)$) through nonlinear `L38 → L39` (`mHC` 20-iter Sinkhorn + `384`-expert MoE + `LM-Head` + `DSpark`) uncovered:
- **`77.4%` Single-Stream `mHC` Superhighway:** Exact KL sensitivity across the 4 `mHC` streams is `[6.7%, 9.2%, 6.7%, 77.4%]` (Stream #3 carries `11.5×` Streams #0/#2).
- **`95.9%` Orthogonality of `DSpark mtp.0`:** Mixing `25%` `G_{DSpark}` on `L36..L38` jumped `DSpark` KV **`+3.17 dB`** without hurting main KL, and direct Pre-RMSNorm `G_{mtp}` (`AM/GM = +40.03 dB`) + `H_bal` on `mtp.0.main_proj` (`78.6M`) jumped `DSpark` KV **`+10.89 dB`** (`14.61 → 25.50 dB`!).

### 4.4 `MLA` Attention — Delocalized `O(1280)` + Attention-Softmax Fisher `G_{q,h}^{Attn}` + Real Per-Group `wo_a`
- **Query path (`wq_a, wq_b, indexer.wq_b`):** Fold `q_norm.weight` into `(wq_b, indexer.wq_b)` and apply an exact `RMSNorm`-commuting random orthogonal delocalization $U_{\text{deloc}} \in O(1280)$ (`0` runtime FLOPs). Pull back the exact value-weighted attention-softmax covariance (`V = K = kv` with inverse-RoPE) into per-head $G_{q,h}^{\text{Attn}}$, run 64-head Fisher WF + `2D G_{q,h}^{Attn}` + zero-bit per-head `VP-Scale α_h*` → **`PostWO = 23.642 dB`, `AttnKL = 0.00168` (`-58.5%`), `IdxTop64 = 95.47%`**.
- **Output path (`wo_a, wo_b`):** Capture the real `[B, S, 8, 4096]` grouped input entering `wo_a`, build BOS-filtered per-group `H_oa` and exact `2D G_oa = wo_b^T G_out wo_b` → **`+5.64 dB` at `k=4`** and **`+11.71 dB` (`14.8×` lower MSE) at `k=6`**.
- **Multi-layer shared `kv_source` (`L2, L8, L14, L20`):** Always use clean 1D `BW_16` on `compressor.wkv` (never single-layer 2D pullback, because 6–20 consumer layers flatten $G_{\text{kv}}$ to `+0.48 dB` isotropic).

### 4.5 `SwiGLU` (`W1, W3, W2`) — PSD 2D Schur-Hadamard Pullbacks + Zero-Remap `3-Mat PermWF` + Shrunk `EB-H_e` + `B14`
- **Exact PSD 2D Schur-Hadamard Pullbacks on `W1` & `W3`:** By the Schur Product Theorem,
  $$G_3 = (W_2^\top G_{\text{out}} W_2) \odot \mathbb{E}[g_t g_t^\top] \succeq 0, \qquad G_1 = (W_2^\top G_{\text{out}} W_2) \odot \mathbb{E}[a_{1,t} a_{1,t}^\top] \succeq 0$$
  where $g_t = \operatorname{SiLU}(u_t)$ and $a_{1,t} = \operatorname{SiLU}'(u_t) v_t$. Slashes `W3` KL **`-22.3%`** and full 3-matrix `SwiGLU` KL **`-67.0%` (`Shared`) / `-51.3%` (`Routed E295`)** vs `INT2`!
- **Zero-Remap Coupled 3-Matrix Hidden-Neuron Permutation Gauge `(P W1, P W3, W2 P^T)`:** Sort each expert's `2,304` neurons offline by `G_out`-weighted functional importance $\text{imp}_j = \mathbb{E}[h_{e,j}^2]\,(w_{2,j}^\top G_{\text{out}} w_{2,j})$ and allocate 3 contiguous static K-slabs `[6 @ k+1 | 12 @ k | 6 @ k-1]` (matching `W1/W3` row slabs and `W2` column blocks). Because $P^\top P = I$, the permutation cancels identically inside `W2 @ (SiLU(W1 x) * W3 x)` — **zero remap table, zero runtime shuffle** (`-7.2%` HiEnt, `+2.02 dB` noBOS, `+0.92 dB` OOD).
- **Empirical-Bayes Expert-Conditional `EB-H_e` + Batched `50%`-Shrunk `H2_e`:** Blend pooled `H2_pool` with routed-token `H2_{routed,e}` via $\alpha_e = n_e / (n_e + 128)$ and `50%` diagonal shrinkage — cutting 384-expert KL **`-11.9%`** and lifting `noBOS +1.29 dB` at `+1.3 s/layer`.
- **Safe `QT-K-LDLQ` & `0b-RtrAlign`:** Apply delta-shrinkage `QT-K-LDLQ` ($\lambda=1.0, \rho=0.15$) on high-token `L0 / MLA / Shared` (`L3 +1.75 dB, L4 +1.70 dB, Clean-OOD +0.13 dB`), safe curvature mix `0.5 H_xf_q + 0.5 H_xf_t` on routed `W1/W3`, and generative Ridge `0b-RtrAlign` (`λ=1.0`) on `ffn.gate.weight` (`+1.08%` Rtr2).
- **`B14` Shared-Only Clamp-Safe SwiGLU Gauge:** On `Shared` experts with `p99/p10 > 2.0×`, rescale $(W_3, W_2) \leftarrow (d W_3, W_2 / d)$ capped strictly below the `±10` SwiGLU clamp (`-7.1%` KL, `+1.34 dB Iso`). *Never applied to routed experts.*

### 4.6 Post-Quantization Zero-Bit Variance-Preserving Scale (`VP-Scale`)
MMSE/LDLQ quantization **contracts** logit variance ($\operatorname{Var}(\hat{z}) - \operatorname{Var}(z) = -0.1561 < 0$), distorting the softmax partition function for *both* seen and unseen tokens (via Jensen's inequality). Fusing the exact per-row variance-preserving scalar directly into the existing `FP16` epilogue scale (`0` extra bits, `0` extra FLOPs):

$$\eta_v = \operatorname{clamp}\!\left(\sqrt{\frac{w_v^\top \Sigma_h w_v}{\hat{w}_v^\top \Sigma_h \hat{w}_v}},\; 0.85,\; 1.35\right)$$

and similarly per-expert $\beta_e^* = \frac{\langle y_t, y_q \rangle}{\|y_q\|^2} \in [0.90, 1.15]$ into `W2` row scales (`VP_out`: `+2.83 dB`) drove full `129k LM-Head` KL down to **`0.01096`** (`-84.7%` vs Uniform `0.07162`, `PPL = 2.3506` = only `+0.0164` above FP16, `UnseenΔNLL -79.7%`).

---

## 5. Global `550.85B` Bit-Allocation Policy (`1.37–2.30 bpw`)

One unified bitrate policy controls total size from **`94.5 GB` (`1.372 bpw`)** to **`158.4 GB` (`2.298 bpw`)** using the exact same `BW_16` decoder:

1. **The `1.32%` Non-Routed Lever:** Across `L00–L14`, the `7.28B` (`1.32%`) always-active parameters (`MLA 5.00B`, `Shared 1.42B`, `LM-Head 0.66B`, `KV 0.12B`, `DSpark 0.08B`) carry **`92%–99%`** of output energy. Protecting all `7.28B` at **`k=6 (3.125b)`** (or `k=7 = 3.625b` + `FP8` `LM-Head` when matching `ExLlamaV3`'s `158.9 GB`) costs only **`+0.013`–`+0.020 bpw` globally** for `+3.0 to +4.9 dB` per layer.
2. **40-Layer Cross-Layer Zero-Sum Schedule (`R6-E`):**
   ```python
   LAYER_DELTA_K = [-0.15]*15 + [+0.05]*8 + [+0.10]*14 + [+0.15]*3  # sum == 0.0000
   ```
   Shifts precision from `L00–L14` (where routed share is `1%–8%`) to `L18–L38` (where routed share surges `10–34×` up to `37%`) and `DSpark` targets `L37–L39`.
3. **OOD-Floored Hybrid Routed-Expert Policy `[O+]`:**
   $$s_e = \big(\tilde{w}_{2,\text{tr}}(e) + 0.10\big)^{0.40} \cdot \big(\tilde{r}_{\text{norm}}(e) \cdot \tilde{w}_{\text{norm}}(e)\big)^{0.60}$$
   Combines empirical squared routing weight with the 100% data-free `||W_router_e||_2 · ||W_e||_F` prior (setting $\alpha=0$ yields 100% data-free `Mode C-OOD`). Cuts 384-expert `ValKL` **`-31.3%`** while *increasing* 100% OOD uniform-expert SNR by **`+0.74 to +1.08 dB`**.
4. **Damped Sorted Fisher `LM-Head` WF:** Sort 129,280 vocab rows by $(f_v / \bar{f} + 10^{-2})^{0.30} \|w_v\|_2^2$ into 64-row tiles across `{k-1, k, k+1}` + `2b {3,4,5,7}` + zero-bit `VP-Scale η_v`.

---

## 6. Verified Silicon Results

### 6.1 Single-Module Tier-3 Summary (Real `DeepSeek-V4.1-Flash`, Held-Out `wikitext-2 validation`)

| Layer Family | Exact-LDLQ `INT2` (`2.125b`) | Our Unified `BW_16` Stack (`2.125b`) | Our Sub-2-Bit `BW_16` (`1.625b`, `INT6`) |
|---|---|---|---|
| `L39 Shared W2` (129k KL) | `0.000808` (`WIso 8.64 dB`) | **`0.000338` (`-58.2%`, `11.22 dB`)** | **`0.000713` (`-11.8% < 2.125b INT2!`)** |
| `L39 Routed E295 W2` (129k KL) | `0.002359` (`WIso 7.70 dB`) | **`0.001028` (`-56.4%`, `10.16 dB`)** | **`0.001918` (`-18.7% < 2.125b INT2!`)** |
| `L39 Shared` 3-Mat `(W1,W3,W2)` | `0.006837` (`OutIso 22.11 dB`) | **`0.002258` (`-67.0%`, `26.10 dB`)** | **`0.003995` (`-41.6% < 2.125b INT2!`)** |
| `L39 E295` 3-Mat `(W1,W3,W2)` | `0.005884` (`OutIso 5.51 dB`) | **`0.002865` (`-51.3%`, `7.84 dB`)** | **`0.005632` (`-4.3% < 2.125b INT2!`)** |
| Full `129,280×5120 LM-Head` | `0.07162` (`PPL 2.4748`) | **`0.01096` (`-84.7%`, `PPL 2.3506`)** | **`0.03089` (`< 2.125b` B16 `0.03173`)** |
| `L2 MLA` ALL-5 (`PostWO / AttnKL`) | `13.21 dB / 0.00401` | **`16.45 dB (+3.24) / 0.00168 (-58%)`** | **`13.43 dB / 0.00361` (beats `2.125b INT2`)** |
| `DSpark mtp.0.main_proj` (`78.6M`) | `14.61 dB` | **`25.50 dB (+10.89 dB` w/ `H_bal`)** | **`17.93 dB (+3.32 dB > 2.125b INT2!)`** |

### 6.2 Full 40-Layer (`550.85B`, ALL `15,360` Experts) End-to-End Held-Out `wikitext-2 validation` Pareto Frontier (`Ref FP PPL = 2.0377`)

| Model (`550.85B` Params) | Exact BPW (Size) | E2E `Mean_KL` (`40L`) | `HiEnt` / `p99` | E2E `PPL` (`ΔPPL`) | `Top-1 / Top-5` | `Unseen ΔNLL` | 40L `Rtr6 / Ex6` | `KV` `L2/8/14/20` (dB) | `DSpark` `mx/KV` (dB) |
|---|---|---|---|---|---|---|---|---|---|
| `Mode A` (`INT2` Exact-LDLQ Ref) | `2.1250b` (`146.3 GB`) | `0.7948` (`0.7529`) | `1.54 / 7.51` | `3.8987 (+1.861)` | `72.8 / 93.2%` | `+0.9334` | `75.4 / 14.0%` | `11.9/7.9/5.4/6.0` | `2.29 / 4.80` |
| `Mode B` (Uniform `[D5/D7]`) | `2.1294b` (`146.6 GB`) | `0.5098` (`0.4917`) | `1.04 / 5.69` | `3.0379 (+1.000)` | `79.3 / 96.8%` | `+0.5172` | `81.6 / 24.7%` | `13.9/9.9/7.2/7.8` | `3.95 / 6.88` |
| **`Mode F-Ultra` (Fits 128G Mac!)** | **`1.3722b` (`94.5 GB`)** | **`0.4445`** (`0.4463`) | `0.869 / 5.26` | **`2.8065 (+0.769)`** | `82.9 / 96.9%` | `+0.4715` | `82.7 / 28.4%` | `16.5/10.2/7.6/8.8` | `5.86 / 7.87` |
| **`Mode D++` (Sub-1.65b `INT6/8`)** | **`1.6190b` (`111.5 GB`)** | **`0.3354`** (`0.3332`) | `0.741 / 4.31` | **`2.5648 (+0.527)`** | `85.2 / 97.6%` | `+0.3714` | `85.2 / 34.3%` | `17.0/11.8/9.2/9.7` | `6.69 / 8.85` |
| `Mode E-Mid` (Sub-1.9b) | `1.8684b` (`128.7 GB`) | `0.2607` (`0.2570`) | `0.62 / 3.43` | `2.4948 (+0.457)` | `87.0 / 98.8%` | `+0.3055` | `86.6 / 38.5%` | `17.2/12.5/9.7/10.3` | `7.50 / 9.73` |
| `Mode C-OOD` (100% Data-Free) | `2.1202b` (`146.0 GB`) | `0.2582` (`0.2546`) | `0.58 / 3.21` | `2.3914 (+0.354)` | `87.0 / 98.7%` | **`+0.2167`** | `86.7 / 38.7%` | `17.2/12.6/9.9/10.4` | `7.43 / 9.70` |
| **`Mode C++` (Lowest PPL)** | **`2.1198b` (`146.0 GB`)** | `0.2165` (`0.2125`) | `0.546 / 3.05` | **`2.3726 (+0.335)`** | `88.2 / 99.0%` | `+0.2301` | `87.7 / 41.6%` | `17.4/13.1/10.3/10.9` | `8.12 / 10.44` |
| **`Mode C3mat` (Champion)** | **`2.1198b` (`146.0 GB`)** | **`0.2103`** (`0.2057`) | **`0.499 / 2.95`** | `2.3855 (+0.348)` | `88.2 /` **`99.12%`** | `+0.2229` | **`87.8 / 41.8%`** | **`17.4/13.2/10.5`**/10.8 | **`8.14 / 10.45`** |

*Note on `test` benchmark comparison:* The table above uses `wikitext-2 validation` (`3×1024`, `Ref FP PPL = 2.0377`) and did not yet wire `B11 G_Fisher`, `B21 G_Margin`, `B20 G_{q,h}^{Attn}`, `B31 2D G_1/G_3`, or `16k` `EB-H_e` into the 40-layer loop. Direct matched-split (`wikitext2_4096_ref` `test`, `2×2048`, `Ref FP PPL = 1.5976`) and matched-size (`≤ 158.4 GB` vs `ExLlamaV3 2.25 bpw` `158.9 GB` `KL=0.1322` and `llama.cpp UD-IQ2_XXS` `~167 GB` `KL=0.1277`) evaluation with all 5 omissions wired is in progress (`tier4v4`).

---

## 7. Honest Novelty & Literature Taxonomy

| Tier | Component | Relation to Prior Work |
|---|---|---|
| **Genuinely Novel** | Half-Bit `BW_16 / R_{16}^k BW_{16}` (`2..7 B/16W`) + `2-bit {3,4,5,7}` shift-add micro-gain + offline zero-wrap clamping + `16-Beam` lookahead `g`-DP | `BW_16` is a classical lattice (and lattice VQ appears in `QuIP#`/`NestQuant`), but the zero-multiply $R_{16}$ half-bit ladder, `2b {3,4,5,7}` zero-inner-float `INT6/7/8` micro-gain, offline zero-wrap clamp, and `g`-path DP are original inventions. |
| **Genuinely Novel** | Native-order `2D-Kronecker 4×4` (`G ⊗ H`) lattice tile packing | Prior lattice/VQ/trellis codecs (`QuIP#`, `NestQuant`, `QTIP`, `IQ2_XXS`) pack horizontally (`1×8`/`1×16`). |
| **Genuinely Novel** | Dynamic `5×med` dual-regime massive-activation-safe Hessian `H_bal` | Isolates `13.5M×` `<BOS>` & mid-sequence spikes into a `2%` unit-norm component for non-RMSNormed Hessians. |
| **Genuinely Novel** | DeepSeek-V4.1 boundary pullbacks (`G_Margin`, `MLA G_{q,h}^{Attn}`, `77.4%` `mHC` VJP & `G_{DSpark}/G_{mtp}`, real per-group `wo_a H_oa/G_oa`) | Architecture-exact non-Euclidean curvature formulations for `sqrtsoftplus` Top-6 routing, `V=K=kv` sparse MLA, `mHC`, and `DSpark`. |
| **Genuinely Novel** | Zero-remap coupled 3-matrix `(P W1, P W3, W2 P^T)` static K-slab WF + Variance-Difference Cumulant / Zero-Bit `VP-Scale` | Zero-shuffle 3-matrix permutation water-filling + proving MMSE/LDLQ logit variance contraction & unseen-token Jensen debiasing. |
| **Genuinely Novel (Alt Codec)** | Joint spin-glass dual-basis Kerdock MUB `1-Bit` (`W ≈ s(B_1 H_1 + r B_2 H_2)`) | Zero-LUT pure `±1` two-MUB interference operator (`BMMA` / zero-multiply option). |
| **Novel Extensions** | Trust-region `2D Kronecker-LDLQ` + batched `S L_g S^{-1}` + PSD SwiGLU `G_1/G_3`; Pre-RMSNorm `G_Fisher` + damped `+1e-2` `LM-Head` WF; safe delta-shrinkage `QT-K-LDLQ` & shrunk `H2_e`; `1.32%` lever + OOD-floored `[O+]` | Extends `KronQ`/`YAQA`, K-FAC/Fisher PTQ, `GPTAQ`/`QEP`, and `Unsloth Dynamic` with exact trust-region stabilization, 40L telemetry, and OOD-improving priors. |
| **Established Foundations** | `BENT_FWHT64`, 1D `LDLQ`/`GPTQ`, `RMSNorm`-commuting `O(d)` & bilinear gauges, classical water-filling | `QuIP#`/`QuaRot`/`SpinQuant`/`FlatQuant`/`GPTQ`/`EXL3`, retained where silicon proved them optimal (e.g., `BENT_FWHT64` = `97.5%` of AM-GM). |

---

## 8. Universal Structural Laws & Permanent Catalog of All 33 Refuted Dead Ends

### Three Universal Structural Laws
1. **Universal Full-Capacity Law:** At `~2 bpw`, `DeepSeek-V4.1-Flash` uses **100% of its matrix rank, independent expert storage, and all `2,304` SwiGLU neurons** (`0/2304` dead). Every compression method that trades capacity for bit-width (low-rank SVD/Binary, `1b+LR`, cross-expert superposition, neuron pruning) fails real 129k KL by `2.6×–60×`.
2. **Cholesky-Feedback Duality & High-Dim Schur Concentration:** Never eigen-diagonalize LDLQ input columns or force exact `Q_ECD`; `BENT_FWHT64` already achieves `97.5%` of the AM-GM bound at minimal feedback conditioning.
3. **Mandatory Clamping & Trust-Region Laws:** Always radially clamp Voronoi codes into $V(M_k\Lambda)$; always spectral-cap 2D pullbacks when `AM/GM > 10 dB`; strictly gate `B14` (`Shared` only), `QT` (high-token only), `Traj-SERA` (never blind ahead of `kv_source`), and `compressor.wkv` (clean 1D only).

### Complete Catalog of 33 Causally Diagnosed Dead Ends (Never Repeat)

| # | Refuted Hypothesis | Measured Failure | Causal Root Cause |
|---|---|---|---|
| 1 | Euclidean `G_LM = W_head^T W_head` on `L39` | `+8.4%` worse KL (`0.001982 → 0.002149`) | Equal weight on 129k dead tokens + shift/radial modes (`AM/GM +0.93` vs `+10.34 dB` `G_Fisher`). |
| 2 | Unsorted or undamped (`+1e-4`) `LM-Head` WF | Unsorted `0.07752`; undamped `Unseen +0.2149` | BPE order mixes hot+cold rows in 64-row tiles; `+1e-4` starves unseen tail (use `+1e-2`). |
| 3 | Canonical `GL(1024)` without WF (uniform) | `26.995 → 22.14–24.58 dB` | Concentrating `185.5×` spectrum without WF starves top modes. |
| 4 | Naive additive-noise Jensen bias (`-0.5 σ^2`) | `0.03808 → 0.04019` | LDLQ/MMSE *contracts* variance (`ΔVar = -0.156 < 0`), flipping the sign. |
| 5 | Low-rank Binary/Ternary/INT4 SVD (`W2` & `LM-Head`) | `3×–5×` worse KL (`W2`); `20×–60×` (`LM-Head`) | Both `W2` and `LM-Head` are genuinely full-rank in logit-KL space. |
| 6 | Cross-expert superposed memory (`FOAS` & `1b` expander) | `4.3×–8.2×` worse KL even in FP32 | Overwriting `1.2%` tail injects `~2.4%` collision noise (`10×` above `2 bpw` error). |
| 7 | Unrotated `RMSNorm` `γ_q` folding (`MLA`) | `-1.05 dB` on real `sparse_attn` | Amplifies intra-block outliers unless paired with global `O(1280)` delocalization. |
| 8 | SwiGLU functional width collapse (`M < 2304` @ `INT3/4`) | `+11% to +30%` worse KL vs full `INT2` | `0–1 / 2304` dead neurons; model uses 100% of hidden width. |
| 9 | Undamped `1.0 bpw` bottom-tile `U_F` MUB WF | `3.25×` train/val overfit (`0.00252` vs `0.00149`) | Starving tiles outside train top-1280 ruins val; never drop below `1.5b` or omit OOD mix. |
| 10 | Input column eigen-diagonalization (`O(5120)`) | `+75%` Val KL, `4.5×` Tr KL | Zeroes off-diagonals of $L_u$, destroying LDLQ Cholesky feedback. |
| 11 | Blind `mHC Traj-SERA` ahead of `kv_source` | `-1.45 to -2.03 dB` on `L2-KV` | Optimizes 4-stream `h` for FFN while ignoring `L2.attn_norm(hc_pre(h))`. |
| 12 | Unclamped `Leech Λ_24 / 4Λ_24` on heavy tails | `Shared KL = 0.003619` (`Iso 16.95 dB`) | Outliers exceed $V(4\Lambda)$ and wrap to opposite face. |
| 13 | `IG-SWAR g=1..3b` & `Quad/Cubic-SWAR` shapers | `-0.10 to -0.27 dB` vs `Per-Row LM0+S8` | Post-FWHT within-row block spread is only `1.65×`; losing salt bits costs more. |
| 14 | Exact Equal-Cholesky-Diagonal `Q_ECD` | `LM-Head 0.056 → 0.155`; `MLA AttnKL +121%` | `BENT_FWHT64` already gets `97.5%` of AM-GM; forcing last `2.5%` spikes `W_cv 6×` & `||L_u|| +71%`. |
| 15 | Single-layer 2D pullback on `compressor.wkv` | `-0.31 dB` on `L3..L7` | Summing 6–20 consumer layers flattens $G_{\text{kv}}$ to `+0.48 dB` isotropic. |
| 16 | Discriminative `MarginRank W_router*` | Val Top-6 `98.4% → 91.6–95.9%` | Borderline hinge loss memorizes `4k` train tokens across `1.97M` params. |
| 17 | Uncapped raw multi-layer `G_{GN-KL}^{(38)}` | `-1.62 dB WIso`, Val KL `0.000275 → 0.000295` | `AM/GM = +19.93 dB` requires mandatory spectral trust-region cap. |
| 18 | Mini-batch Adam KL-adjoint on `mHC` + `RMSNorm` | `Val KL` worse; `Clean-OOD-KL 15×` worse | Sinkhorn damps `mHC` grads; noisy `RMSNorm` updates wreck OOD calibration. |
| 19 | Unwrapped modulo-$4\Lambda$ Voronoi inside LDLQ | `11×–29×` KL cascade (`0.0074–0.0178`) | Boundary wraps feed sign-flipped error into Schur updates; cured by offline clamp. |
| 20 | `ALT-1b+LR` (`1-bit` backbone + `INT4` low-rank) | `2.6×–5.2×` worse KL everywhere | Spending `1 bpw` on `18%` rank leaves `80%` subspace stuck at `1-bit` (`2.5 dB`). |
| 21 | 2-Call Plotkin `BW_32` | `0.00071–0.00123` vs `BW_16 0.000338` | $\|x\|^2 = 2\|m\|^2 + \|w\|^2$ stretches $m$ vs $w$ by $\sqrt{2}$ (`10.06 < 10.88 dB`). |
| 22 | `1-Bit` shift micro-gain `{1, 2}` on `4×4 BW_16` | `0.000539 / 9.64 dB` vs `0.000338 / 11.22 dB` | Too coarse; `2-bit {3,4,5,7}` is the sharp phase transition. |
| 23 | Sub-2b wrap-free dyadic `E_8` shells | `0.00173 / 0.00304` vs `BW_16 0.00120 / 0.00235` | Single-radius shell has an inner-norm hole; superseded by clamped half-bit Voronoi. |
| 24 | `16`-cluster gated Hessian `H_c` on SwiGLU | Overfit both `Shared` & `E295` | Splitting `4k` tokens into 16 subsets starves `5120×5120` Hessian rank. |
| 25 | Weak-ridge (`λ=0.25`) `QT` on low-hit routed experts | `E295 0.00334 → 0.00411` (`tr 0.00124`) | Low token count (`< 2304`) makes inverse ill-conditioned; restrict `QT` to high-token layers. |
| 26 | Starving `W3` to `1.5 bpw` in `SwiGLU` | KL crashed `0.0042–0.0046` | `W3` drives `37%–48%` of total 3-matrix MoE KL. |
| 27 | `3-Bit` 8-level & rival 2-bit micro-gains | All lost to `{3,4,5,7}` on `Shared` & `E295` | `{3,4,5,7}` is the exact rate-distortion & shift-add optimum. |
| 28 | Inverted `SwiGLU` budget starving `W2` (`1.0–1.5b`) | Lost on both `Shared` and `E295` | Neither `W2` nor `W3` can drop below `2.0b` in `2.125b` mode; balanced + `2D G_1/G_3/G_F` wins. |
| 29 | Joint 2D Polar-Gain `4b/32W` constellation | `11.77 < 11.82 dB`; `Shared 0.00095 > 0.00062` | Independent `2b/16W {3,4,5,7}` + `16-Beam` lookahead DP strictly dominates. |
| 30 | `E_8 / 4E_8 + 1b/8W {3, 5}` micro-gain | `11.593 < 11.817 dB` | Superseded by `BW_16 + 2b/16W {3,4,5,7}` (keep `E_8 + 2b` only if `<2 ops/W` required). |
| 31 | `O(1024)` gauge between `wo_a` and `wo_b` | Neutral (`17.14` vs `17.17 dB`) | Unnecessary once real per-group `H_oa + 2D G_oa` is active. |
| 32 | `B14-Whiten` SwiGLU gauge on routed experts | `noBOS -4.1 dB` (`10.22 → 6.13 dB`) | Unrouted tokens push rescaled `up` into `±10` clamp; restrict `B14` to `Shared` only. |
| 33 | Simultaneous Jacobi `DQ-KL-Polish` & routed 4-beam | Jacobi overshot (`KL → 13.2`); routed 4-beam `>310 s/L` | Simultaneous correlated flips overshoot trust region; keep lookahead DP on `1.32%` non-routed. |

*(Earlier pre-campaign codec dead ends also permanently closed: uniform Hurwitz-$D_4$/Forney coset trellis, stateless 4D k-means, 8D-B8 branching blowup, circular tail-biting trellis, rANS ECSQ/ECD4, $L>64$ / Ozaki hashing, analytical-orthant `AO-SWAR` `-0.88 dB`, stratified-cell `SC-SWAR`, full-matrix `W2*/W3*` ridge refits, weak LDLQ damping `ρ=0.01`, multi-pass 2-sided `BCD-K-LDLQ` `+0.000 dB`, pre-deflated `HE-LR`, Euclidean `W2` column-norm gauge, raw weight-only SVD & cross-expert Gram, weak `SERA`/`W_router*` `λ=0.05`, and unclipped salience outlier selection.)*
