# Evidence flows out of the solver

[Operator rule and algebra](../../design/SPEC-13-annotated-program-and-joint-allocation.md#direction-of-evidence--2026-12-12) · [Joint checklist](../checklists/14-joint-compiler-closure.md)

An execution report can contradict a performance prediction. A correction must identify a missing physical operation, dependency or constraint. Historical throughput, duration, rank order, fitted coefficients and performance penalties cannot supply the correction. This includes constants copied from a report. Previous wording in SPEC-13 incorrectly directed feedback into the cost model.

## Decisions and evidence

| Path | Change | Evidence and scope |
|---|---|---|
| Tile pricing and terminal selection | 9fb19a74e and dc6e5eea3 removed the NAX slowdown multiplier, timing callbacks and repricing during lowering. Occupancy, work and waves remain inputs. | For M of 16, 64 and 256 at N = K = 256, the model estimate survived pricing and emission on M5 Max and Ultra target descriptions. These are compilation results. |
| Architecture and rank allocation | 3af2fbc71 deleted the public fit of memory efficiency from time samples. Callers of the removed observation-based API can use rebalance_cluster with the cluster, codec and dimensions. | The same typed mapping connects execution domains to MMA hardware for graph, tile and TP planning. String lookup had emptied TP eligibility. |
| Link model | 3af2fbc71, 682663c94 and 5875e897b removed per-port timing, ping-derived weights and static time tables. The 20 transport profiles use nominal bits/s. DMA timing slots remain reserved for ABI compatibility. | All 20 profiles roundtrip from bits/s to decimal GB/s. Negotiated values override nominal values. The link model gives an optimistic serialization floor. Missing startup, doorbell and gather bounds stay unknown, so these terms contribute zero. |
| Discovery | 841cf576a reads endpoint and per-pair topology instead of a GPU topology legend. Ping establishes connectivity only. | Live probes found 18 TB links and 10 Ethernet paths in the M6 pool. PHB links were identified on both workstations. Their idle PCIe line rates may change with power state. The 10 and 40 Gb/s rails supply an equal share of 25 Gb/s to each of two GPU pairs. Dynamic borrowing is open. |
| Switch | d0b7e1459 uses current queue occupancy and declared port capacity. | The bridge, status clients and shared library built locally. No fleet services were installed or restarted. Older peers may still send time-derived gossip. |
| C09 | 6ef0ae853 streams program records to a separate directory per invocation and starts pool measurements as host prerequisites complete. | In the run at 3af2fbc71 both SM120 host results and three distributed outcomes were on disk while Apple hosts were still processing individual programs. A journal records progress. Only the final ledger is consumed by the comparison command. No journal supplies compiler input. |
| BND115 | 628457518 propagates uncertainty through RMS using integer energy bounds. | Local two-program OOD run with rolling seed 123 and two trials recovered ood_00 at 31.6 dB. The down_proj feasibility failure on ood_01 remained. See the [independent enclosure review](boundary-checklist.md). |

## Reproduction and remaining scope

With PYTHONPATH set to compiler:bin, construct two Mac17,15 nodes using InterconnectFabric.from_live_cluster_stats. Supply one 40 or 80 Gbit/s link and vary peer rate_gbs, hop_alpha_us, post_alpha_us and the three DMA timing fields independently of the link. Values 0, 1, 10¹² and nonnumeric text produced identical links, DMA capabilities and rank candidates at each capacity. The direct-NHI solver returned a candidate for the BF16 64 × 512 × 512 contraction and the FP8 128 × 3840 × 2048 TP case. The IBV transport produced links but the direct-NHI communicator does not realize IBV. A peer-only IBV record with 64 credits retained 64 and produced both directions. A 20 Gbit/s PCIe link priced at 2.5 GB/s and a 25 Gbit/s NIC share at 3.125 GB/s.

This evidence covers specific paths. The provenance of remaining node-level launch, efficiency and handoff constants still needs review. A nominal capacity does not establish attainable bandwidth. Keep tests of model quality external and track omitted packet work, shared-port contention and startup resources under D07 and C06. The local build used the available principles and measurement documents. The referenced metal-microbench standards file was absent.

The fleet run began at 3af2fbc71. Subsequent topology, transport and kernel changes cannot be credited to it. The [high-activation follow-up](sm120-high-activation.md) records a separate low-SNR launch on both hosts.

## Progress review

Codex boundary reviewer, 2026-12-12, 6ef0ae853 and 163c8749e, C09.1–3. Run 707ad598a6794a7e985c3fa9e0c94a6d at 3af2fbc71 had 314 program records across five gap-free prefixes at review. All 217 normalized records from three completed hosts matched. Both SM120 hosts finished by +140 s and three distributed results arrived at +146–151 s. Studio finished at +265 s with two other hosts still incomplete. These times describe controller progress only.

Each completed line survives ordinary controller interruption. A partial last line can be lost. The review covered the isolated staging paths in source. The run predates isolation. There was no forced interruption or power-loss experiment. Suite exceptions can wait for other futures and remote cleanup precedes host publication. Retry reconciliation remains open under C09.4.

## Adjoint observations

69a355d51 corrects affine pullbacks for slice and transpose on both terminals. The M5 Max run gave about 51 dB. In 2320e84ef the weight gradient follows the physical activation representation and preserves the Hadamard frame. Two-trial local M5 Max backward runs gave 50.33 dB for BF16 linear, 49.59 dB for coded linear and about 44.04 dB for both SwiGLU variants. These observations establish execution on this host only.
