# Fleet comparison records

[Joint compiler closure](../checklists/14-joint-compiler-closure.md) · [Audit](README.md) · 364 records

Match each observation to a current request and execution or record why it remains unmatched. Preserve the original domain, source state, input, demand, host and requested width. Keep unmatched rows visible. Separate automatic selection from constrained references and record changed domains separately. Compare actual ranks, budget, SNR, bytes, dispatches and time on matched rows. None and unrecorded both leave the budget outcome unknown. OK records execution only. Shared runs may support multiple host rows.

IDs follow the archived TSV order. Source lines refer to the audit snapshot and may move. Each box tracks reconciliation in the joint compiler. Apply the review rules in checklist 14. Append new IDs without renumbering existing entries.

[Independent SM120 review](sm120-resolution.md#independent-review) covers 16 explicitly unmatched historical rows. Their original errors remain below.

## Crosswalk at 3af2fbc71

[Worker observations by archive ID](fleet-reconciliation.tsv) freeze a partial external comparison from invocation 707ad598a6794a7e985c3fa9e0c94a6d. All five domains changed relative to the archive. Program names nominate rows for inspection. They cannot establish identical workloads, inputs or budgets. Fresh draws in particular can change topology. No pair here establishes a matched speedup. A blank measurement is unavailable.

The snapshot contains 310 individual outcomes from 364 requested worker programs, with 247 OK and 63 errors including provisional TP launcher failures. The archive separately contains 364 rows. Of those, 301 have a same-host, same-name worker observation, 48 await worker results and 15 concern pool follow-ups. The 9 new worker cases without historical names explain why these totals differ. Distributed entries may replace provisional entries in the ledger. Keep those stages separate.

On studio-1, 27 errors refer to the shared staging tree disappearing during the run. The journal establishes missing files, without identifying which process removed them. Change 163c8749e separates staging by worker and controller. No earlier run can validate that change. The nonfinite slice and transpose observations predate 69a355d51, which recovered both on local M5 Max at 51.04 and 51.00 dB. The [SM120 high-stream correction](sm120-high-activation.md) also came after the run started.

Codex GPT-6 requirements reviewer, 2026-12-12, independently verified all 364 mappings against the archived IDs and journal at 3af2fbc71. The 168 additional reviewed IDs below have the same host, name, topology and requested width, completed at that width and recorded both GPU and wall time. Their domains differ. Review closes historical reconciliation only. These rows have no explicit budget. The 16 SM120 cases above have separate review. The remaining 180 records include 49 without GPU time, 8 successful fresh draws, 60 errors, 48 absent worker results and 15 pool records.

## 1 · Fleet launcher (7)

- [ ] [OBS117](observations.tsv#L118) ` ref_tp_w4 ` · m6v1 · ERROR · TP 4 → 0 · budget None · SNR None · dispatches 0
- [ ] [OBS118](observations.tsv#L119) ` ref_tp_w6 ` · m6v1 · ERROR · TP 6 → 0 · budget None · SNR None · dispatches 0
- [ ] [OBS119](observations.tsv#L120) ` ref_tp_w12 ` · m6v1 · ERROR · TP 12 → 0 · budget None · SNR None · dispatches 0
- [ ] [OBS265](observations.tsv#L266) ` ref_tp_w2 ` · ws-1 · ERROR · TP 2 → 0 · budget None · SNR None · dispatches 0
- [ ] [OBS266](observations.tsv#L267) ` ref_tp_w4 ` · ws-1 · ERROR · TP 4 → 0 · budget None · SNR None · dispatches 0
- [ ] [OBS337](observations.tsv#L338) ` ref_tp_w2 ` · ws-2 · ERROR · TP 2 → 0 · budget None · SNR None · dispatches 0
- [ ] [OBS338](observations.tsv#L339) ` ref_tp_w4 ` · ws-2 · ERROR · TP 4 → 0 · budget None · SNR None · dispatches 0

## 2 · NVRTC compilation (8)

- [X] [OBS268](observations.tsv#L269) ` ref_ridge_res_i8_m512_4096 ` · ws-1 · ERROR · TP 1 → 0 · budget None · SNR None · dispatches 0
- [X] [OBS272](observations.tsv#L273) ` ref_ridge_res_i8_ht_m512_4096 ` · ws-1 · ERROR · TP 1 → 0 · budget None · SNR None · dispatches 0
- [X] [OBS275](observations.tsv#L276) ` ref_ridge_res_i8_4096 ` · ws-1 · ERROR · TP 1 → 0 · budget None · SNR None · dispatches 0
- [X] [OBS279](observations.tsv#L280) ` ref_ridge_res_i8_ht_m2048_4096 ` · ws-1 · ERROR · TP 1 → 0 · budget None · SNR None · dispatches 0
- [X] [OBS340](observations.tsv#L341) ` ref_ridge_res_i8_m512_4096 ` · ws-2 · ERROR · TP 1 → 0 · budget None · SNR None · dispatches 0
- [X] [OBS344](observations.tsv#L345) ` ref_ridge_res_i8_ht_m512_4096 ` · ws-2 · ERROR · TP 1 → 0 · budget None · SNR None · dispatches 0
- [X] [OBS347](observations.tsv#L348) ` ref_ridge_res_i8_4096 ` · ws-2 · ERROR · TP 1 → 0 · budget None · SNR None · dispatches 0
- [X] [OBS351](observations.tsv#L352) ` ref_ridge_res_i8_ht_m2048_4096 ` · ws-2 · ERROR · TP 1 → 0 · budget None · SNR None · dispatches 0

## 3 · Shared memory (8)

- [X] [OBS269](observations.tsv#L270) ` ref_ridge_auto54_flat_m512_4096 ` · ws-1 · ERROR · TP 1 → 0 · budget None · SNR None · dispatches 0
- [X] [OBS273](observations.tsv#L274) ` ref_ridge_auto54_ht_m512_4096 ` · ws-1 · ERROR · TP 1 → 0 · budget None · SNR None · dispatches 0
- [X] [OBS276](observations.tsv#L277) ` ref_ridge_auto54_flat_m2048_4096 ` · ws-1 · ERROR · TP 1 → 0 · budget None · SNR None · dispatches 0
- [X] [OBS280](observations.tsv#L281) ` ref_ridge_auto54_ht_m2048_4096 ` · ws-1 · ERROR · TP 1 → 0 · budget None · SNR None · dispatches 0
- [X] [OBS341](observations.tsv#L342) ` ref_ridge_auto54_flat_m512_4096 ` · ws-2 · ERROR · TP 1 → 0 · budget None · SNR None · dispatches 0
- [X] [OBS345](observations.tsv#L346) ` ref_ridge_auto54_ht_m512_4096 ` · ws-2 · ERROR · TP 1 → 0 · budget None · SNR None · dispatches 0
- [X] [OBS348](observations.tsv#L349) ` ref_ridge_auto54_flat_m2048_4096 ` · ws-2 · ERROR · TP 1 → 0 · budget None · SNR None · dispatches 0
- [X] [OBS352](observations.tsv#L353) ` ref_ridge_auto54_ht_m2048_4096 ` · ws-2 · ERROR · TP 1 → 0 · budget None · SNR None · dispatches 0

## 4 · Width reduced (2)

- [ ] [OBS044](observations.tsv#L45) ` ref_tp_w5 ` · m4-mini · OK · TP 5 → 4 · budget unrecorded · SNR 32.048 · dispatches 4
- [ ] [OBS193](observations.tsv#L194) ` ref_tp_w5 ` · studio-1 · OK · TP 5 → 4 · budget unrecorded · SNR 32.048 · dispatches 4

## 5 · Execution by topology · ad_gate_up_bwd (10)

- [ ] [OBS039](observations.tsv#L40) ` ref_ad_bf16_swiglu_bwd ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 45.7921 · dispatches 1
- [ ] [OBS040](observations.tsv#L41) ` ref_ad_coded_swiglu_bwd ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 43.8394 · dispatches 1
- [ ] [OBS113](observations.tsv#L114) ` ref_ad_bf16_swiglu_bwd ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 45.792126439488136 · dispatches 1
- [ ] [OBS114](observations.tsv#L115) ` ref_ad_coded_swiglu_bwd ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 43.877598290842215 · dispatches 1
- [ ] [OBS188](observations.tsv#L189) ` ref_ad_bf16_swiglu_bwd ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 45.7921 · dispatches 1
- [ ] [OBS189](observations.tsv#L190) ` ref_ad_coded_swiglu_bwd ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 43.8394 · dispatches 1
- [X] [OBS262](observations.tsv#L263) ` ref_ad_bf16_swiglu_bwd ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 45.79149502313547 · dispatches 10
- [X] [OBS263](observations.tsv#L264) ` ref_ad_coded_swiglu_bwd ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 43.87772721252976 · dispatches 13
- [X] [OBS334](observations.tsv#L335) ` ref_ad_bf16_swiglu_bwd ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 45.79149502313547 · dispatches 10
- [X] [OBS335](observations.tsv#L336) ` ref_ad_coded_swiglu_bwd ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 43.87772721252976 · dispatches 13

## 5 · Execution by topology · ad_linear_bwd (10)

- [ ] [OBS037](observations.tsv#L38) ` ref_ad_bf16_linear_bwd ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 53.8308 · dispatches 1
- [ ] [OBS038](observations.tsv#L39) ` ref_ad_coded_fwht64_bwd ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 48.5608 · dispatches 1
- [ ] [OBS111](observations.tsv#L112) ` ref_ad_bf16_linear_bwd ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 53.83073342968724 · dispatches 1
- [ ] [OBS112](observations.tsv#L113) ` ref_ad_coded_fwht64_bwd ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 48.61588278602811 · dispatches 1
- [ ] [OBS186](observations.tsv#L187) ` ref_ad_bf16_linear_bwd ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 53.8307 · dispatches 1
- [ ] [OBS187](observations.tsv#L188) ` ref_ad_coded_fwht64_bwd ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 48.5607 · dispatches 1
- [X] [OBS260](observations.tsv#L261) ` ref_ad_bf16_linear_bwd ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 53.83018740462192 · dispatches 3
- [X] [OBS261](observations.tsv#L262) ` ref_ad_coded_fwht64_bwd ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 48.6181176777118 · dispatches 5
- [X] [OBS332](observations.tsv#L333) ` ref_ad_bf16_linear_bwd ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 53.83018740462192 · dispatches 3
- [X] [OBS333](observations.tsv#L334) ` ref_ad_coded_fwht64_bwd ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 48.6181176777118 · dispatches 5

## 5 · Execution by topology · chain (35)

- [ ] [OBS026](observations.tsv#L27) ` ref_chain2_had ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 15.4027 · dispatches 1
- [ ] [OBS027](observations.tsv#L28) ` ref_chain4_had ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 13.044 · dispatches 1
- [ ] [OBS028](observations.tsv#L29) ` ref_chain8_had ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 10.2715 · dispatches 1
- [ ] [OBS029](observations.tsv#L30) ` ref_chain2_bf16 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 52.5995 · dispatches 1
- [ ] [OBS065](observations.tsv#L66) ` rand_06 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 20.8392 · dispatches 1
- [ ] [OBS066](observations.tsv#L67) ` rand_07 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 16.8508 · dispatches 1
- [ ] [OBS067](observations.tsv#L68) ` fresh_00 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 17.4138 · dispatches 1
- [ ] [OBS068](observations.tsv#L69) ` fresh_01 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 30.7171 · dispatches 1
- [ ] [OBS100](observations.tsv#L101) ` ref_chain2_had ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 15.402695650287132 · dispatches 1
- [ ] [OBS101](observations.tsv#L102) ` ref_chain4_had ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 13.043993041059128 · dispatches 1
- [ ] [OBS102](observations.tsv#L103) ` ref_chain8_had ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 10.271142922590945 · dispatches 1
- [ ] [OBS103](observations.tsv#L104) ` ref_chain2_bf16 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 52.60300010660614 · dispatches 1
- [ ] [OBS140](observations.tsv#L141) ` rand_06 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 20.841739444155152 · dispatches 1
- [ ] [OBS141](observations.tsv#L142) ` rand_07 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 16.74869660962931 · dispatches 1
- [ ] [OBS145](observations.tsv#L146) ` fresh_03 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 4.863037013820372 · dispatches 1
- [ ] [OBS175](observations.tsv#L176) ` ref_chain2_had ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 15.4027 · dispatches 1
- [ ] [OBS176](observations.tsv#L177) ` ref_chain4_had ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 13.044 · dispatches 1
- [ ] [OBS177](observations.tsv#L178) ` ref_chain8_had ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 10.2711 · dispatches 1
- [ ] [OBS178](observations.tsv#L179) ` ref_chain2_bf16 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 52.5993 · dispatches 1
- [ ] [OBS214](observations.tsv#L215) ` rand_06 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 20.8392 · dispatches 3
- [ ] [OBS215](observations.tsv#L216) ` rand_07 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 16.8507 · dispatches 5
- [ ] [OBS216](observations.tsv#L217) ` fresh_00 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 17.4138 · dispatches 1
- [ ] [OBS217](observations.tsv#L218) ` fresh_01 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 30.7175 · dispatches 1
- [X] [OBS249](observations.tsv#L250) ` ref_chain2_had ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 16.661158943477403 · dispatches 5
- [X] [OBS250](observations.tsv#L251) ` ref_chain4_had ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 13.67884254520877 · dispatches 9
- [X] [OBS251](observations.tsv#L252) ` ref_chain8_had ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 10.552505679460314 · dispatches 17
- [X] [OBS252](observations.tsv#L253) ` ref_chain2_bf16 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 52.605217062334624 · dispatches 4
- [X] [OBS287](observations.tsv#L288) ` rand_06 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 20.728216422568853 · dispatches 4
- [X] [OBS288](observations.tsv#L289) ` rand_07 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 18.912100744312607 · dispatches 7
- [X] [OBS321](observations.tsv#L322) ` ref_chain2_had ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 16.661158943477403 · dispatches 5
- [X] [OBS322](observations.tsv#L323) ` ref_chain4_had ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 13.67884254520877 · dispatches 9
- [X] [OBS323](observations.tsv#L324) ` ref_chain8_had ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 10.552505679460314 · dispatches 17
- [X] [OBS324](observations.tsv#L325) ` ref_chain2_bf16 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 52.605217062334624 · dispatches 4
- [X] [OBS359](observations.tsv#L360) ` rand_06 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 20.728216422568853 · dispatches 4
- [X] [OBS360](observations.tsv#L361) ` rand_07 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 18.912100744312607 · dispatches 7

## 5 · Execution by topology · dist_packed_tree_relay (6)

- [ ] [OBS071](observations.tsv#L72) ` ref_dist_packed_tree_relay_3n ` · m4-mini · OK · TP 3 → 3 · budget unrecorded · SNR 54.895 · dispatches 2
- [ ] [OBS072](observations.tsv#L73) ` ref_dist_packed_tree_relay_5n ` · m4-mini · OK · TP 5 → 5 · budget unrecorded · SNR 51.913 · dispatches 4
- [ ] [OBS146](observations.tsv#L147) ` ref_dist_packed_tree_relay_12n ` · m6v1 · OK · TP 12 → 12 · budget None · SNR 49.17192554496839 · dispatches 1
- [ ] [OBS220](observations.tsv#L221) ` ref_dist_packed_tree_relay_3n ` · studio-1 · OK · TP 3 → 3 · budget unrecorded · SNR 54.895 · dispatches 2
- [ ] [OBS221](observations.tsv#L222) ` ref_dist_packed_tree_relay_5n ` · studio-1 · OK · TP 5 → 5 · budget unrecorded · SNR 51.913 · dispatches 4
- [ ] [OBS295](observations.tsv#L296) ` ref_dist_packed_tree_relay_4n ` · ws-1 · OK · TP 4 → 4 · budget None · SNR 52.69183609047202 · dispatches 1

## 5 · Execution by topology · dist_vcoll_allgatherv (5)

- [ ] [OBS073](observations.tsv#L74) ` ref_dist_vcoll_allgatherv ` · m4-mini · OK · TP 5 → 5 · budget unrecorded · SNR 80.0 · dispatches 1
- [ ] [OBS147](observations.tsv#L148) ` ref_dist_vcoll_allgatherv ` · m6v1 · OK · TP 12 → 12 · budget True · SNR None · dispatches 1
- [ ] [OBS149](observations.tsv#L150) ` ref_dist_rdma_vcoll_allgatherv ` · m6v1 · OK · TP 2 → 2 · budget True · SNR None · dispatches 1
- [ ] [OBS222](observations.tsv#L223) ` ref_dist_vcoll_allgatherv ` · studio-1 · OK · TP 5 → 5 · budget unrecorded · SNR 80.0 · dispatches 1
- [ ] [OBS293](observations.tsv#L294) ` ref_dist_vcoll_allgatherv ` · ws-1 · OK · TP 4 → 4 · budget True · SNR None · dispatches 1

## 5 · Execution by topology · dist_vcoll_reducescatterv (4)

- [ ] [OBS074](observations.tsv#L75) ` ref_dist_vcoll_reducescatterv ` · m4-mini · OK · TP 5 → 5 · budget unrecorded · SNR 55.44 · dispatches 1
- [ ] [OBS148](observations.tsv#L149) ` ref_dist_vcoll_reducescatterv ` · m6v1 · OK · TP 12 → 12 · budget None · SNR 47.05874287068244 · dispatches 1
- [ ] [OBS223](observations.tsv#L224) ` ref_dist_vcoll_reducescatterv ` · studio-1 · OK · TP 5 → 5 · budget unrecorded · SNR 55.44 · dispatches 1
- [ ] [OBS294](observations.tsv#L295) ` ref_dist_vcoll_reducescatterv ` · ws-1 · OK · TP 4 → 4 · budget None · SNR 51.83697754708934 · dispatches 1

## 5 · Execution by topology · egraph_ortho_bypass (5)

- [ ] [OBS036](observations.tsv#L37) ` ref_egraph_ortho_bypass ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 15.3143 · dispatches 1
- [ ] [OBS110](observations.tsv#L111) ` ref_egraph_ortho_bypass ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 15.314325482175263 · dispatches 1
- [ ] [OBS185](observations.tsv#L186) ` ref_egraph_ortho_bypass ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 15.3143 · dispatches 1
- [X] [OBS259](observations.tsv#L260) ` ref_egraph_ortho_bypass ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 16.521808772604054 · dispatches 5
- [X] [OBS331](observations.tsv#L332) ` ref_egraph_ortho_bypass ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 16.521808772604054 · dispatches 5

## 5 · Execution by topology · gated_branch (7)

- [ ] [OBS061](observations.tsv#L62) ` rand_02 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 4.5824 · dispatches 5
- [ ] [OBS136](observations.tsv#L137) ` rand_02 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR -0.5688972406414805 · dispatches 5
- [ ] [OBS210](observations.tsv#L211) ` rand_02 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 4.5824 · dispatches 5
- [X] [OBS283](observations.tsv#L284) ` rand_02 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 1.5158095995745895 · dispatches 6
- [ ] [OBS292](observations.tsv#L293) ` fresh_03 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 17.44227575273041 · dispatches 7
- [X] [OBS355](observations.tsv#L356) ` rand_02 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 1.5158095995745895 · dispatches 6
- [ ] [OBS364](observations.tsv#L365) ` fresh_03 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 17.44227575273041 · dispatches 7

## 5 · Execution by topology · linear (179)

- [ ] [OBS001](observations.tsv#L2) ` ref_lin_bf16_m16 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 55.6284 · dispatches 1
- [ ] [OBS002](observations.tsv#L3) ` ref_lin_bf16_m64 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 55.5851 · dispatches 1
- [X] [OBS003](observations.tsv#L4) ` ref_lin_bf16_m512 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 55.5973 · dispatches 1
- [ ] [OBS004](observations.tsv#L5) ` ref_lin_bf16_m2048 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 55.1453 · dispatches 1
- [ ] [OBS005](observations.tsv#L6) ` ref_lin_fp8_m64 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 30.7621 · dispatches 1
- [X] [OBS006](observations.tsv#L7) ` ref_lin_fp8_m512 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 30.7874 · dispatches 1
- [X] [OBS007](observations.tsv#L8) ` ref_lin_nvfp4_m64 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 19.81 · dispatches 1
- [X] [OBS008](observations.tsv#L9) ` ref_lin_nvfp4_m512 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 19.7989 · dispatches 1
- [ ] [OBS009](observations.tsv#L10) ` ref_lin_int4_m64 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 23.9332 · dispatches 1
- [X] [OBS010](observations.tsv#L11) ` ref_lin_lut4had_m64 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 16.9563 · dispatches 1
- [X] [OBS011](observations.tsv#L12) ` ref_lin_mr1x2_m64 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 8.357 · dispatches 1
- [X] [OBS012](observations.tsv#L13) ` ref_lin_umr1x2_m64 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 8.3479 · dispatches 1
- [X] [OBS013](observations.tsv#L14) ` ref_lin_mr2x2_m64 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 1.1447 · dispatches 1
- [ ] [OBS014](observations.tsv#L15) ` ref_lin_ozaki3c_p2_m64 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 55.5377 · dispatches 1
- [ ] [OBS015](observations.tsv#L16) ` ref_decode_splitk_mr1x2_m16 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 8.3811 · dispatches 1
- [ ] [OBS016](observations.tsv#L17) ` ref_decode_splitk_mr2x2_m16 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 1.114 · dispatches 1
- [ ] [OBS017](observations.tsv#L18) ` ref_decode_splitk_lut4had_m16 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 16.5217 · dispatches 1
- [ ] [OBS018](observations.tsv#L19) ` ref_ridge_bf16_4096 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 54.826 · dispatches 1
- [X] [OBS019](observations.tsv#L20) ` ref_ridge_fp8_4096 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 31.6887 · dispatches 1
- [X] [OBS020](observations.tsv#L21) ` ref_ridge_lut4had_4096 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 16.5485 · dispatches 2
- [X] [OBS021](observations.tsv#L22) ` ref_ridge_mr1x2_4096 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 8.361 · dispatches 2
- [X] [OBS022](observations.tsv#L23) ` ref_ridge_ozaki3_4096 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 55.5704 · dispatches 2
- [X] [OBS023](observations.tsv#L24) ` ref_ridge_bs64_res_mr1x2_4096 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 13.6063 · dispatches 2
- [X] [OBS024](observations.tsv#L25) ` ref_ridge_carry_mr1x2_4096 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 13.535 · dispatches 2
- [ ] [OBS025](observations.tsv#L26) ` ref_ridge_autosynth_4096 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 54.8317 · dispatches 1
- [ ] [OBS045](observations.tsv#L46) ` ref_ridge_bf16_m512_4096 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 54.8229 · dispatches 1
- [X] [OBS046](observations.tsv#L47) ` ref_ridge_res_i8_m512_4096 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 55.5863 · dispatches 2
- [ ] [OBS047](observations.tsv#L48) ` ref_ridge_auto54_flat_m512_4096 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 55.5873 · dispatches 1
- [ ] [OBS048](observations.tsv#L49) ` ref_ridge_bf16_ht_m512_4096 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 55.3033 · dispatches 1
- [ ] [OBS049](observations.tsv#L50) ` ref_ridge_ozaki3_ht_m512_4096 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 55.5667 · dispatches 2
- [ ] [OBS050](observations.tsv#L51) ` ref_ridge_res_i8_ht_m512_4096 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 55.578 · dispatches 2
- [ ] [OBS051](observations.tsv#L52) ` ref_ridge_auto54_ht_m512_4096 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 55.5809 · dispatches 1
- [ ] [OBS052](observations.tsv#L53) ` ref_ridge_ozaki3_m2048_4096 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 55.5694 · dispatches 2
- [ ] [OBS053](observations.tsv#L54) ` ref_ridge_res_i8_4096 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 55.5851 · dispatches 2
- [ ] [OBS054](observations.tsv#L55) ` ref_ridge_auto54_flat_m2048_4096 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 55.5862 · dispatches 1
- [ ] [OBS055](observations.tsv#L56) ` ref_ridge_bf16_ht_m2048_4096 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 55.3085 · dispatches 1
- [ ] [OBS056](observations.tsv#L57) ` ref_ridge_ozaki3_ht_m2048_4096 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 55.5713 · dispatches 2
- [ ] [OBS057](observations.tsv#L58) ` ref_ridge_res_i8_ht_m2048_4096 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 55.5825 · dispatches 2
- [ ] [OBS058](observations.tsv#L59) ` ref_ridge_auto54_ht_m2048_4096 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 55.5855 · dispatches 1
- [ ] [OBS075](observations.tsv#L76) ` ref_lin_bf16_m16 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 55.62836593788094 · dispatches 1
- [X] [OBS076](observations.tsv#L77) ` ref_lin_bf16_m64 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 55.5954756854772 · dispatches 1
- [X] [OBS077](observations.tsv#L78) ` ref_lin_bf16_m512 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 55.519303545931606 · dispatches 1
- [X] [OBS078](observations.tsv#L79) ` ref_lin_bf16_m2048 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 55.56663453035114 · dispatches 1
- [X] [OBS079](observations.tsv#L80) ` ref_lin_fp8_m64 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 30.70738106315149 · dispatches 1
- [X] [OBS080](observations.tsv#L81) ` ref_lin_fp8_m512 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 30.856656537796002 · dispatches 1
- [X] [OBS081](observations.tsv#L82) ` ref_lin_nvfp4_m64 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 19.904385904394303 · dispatches 1
- [X] [OBS082](observations.tsv#L83) ` ref_lin_nvfp4_m512 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 19.728362757990322 · dispatches 1
- [X] [OBS083](observations.tsv#L84) ` ref_lin_int4_m64 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 23.94698954399693 · dispatches 1
- [X] [OBS084](observations.tsv#L85) ` ref_lin_lut4had_m64 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 17.069416170342613 · dispatches 2
- [X] [OBS085](observations.tsv#L86) ` ref_lin_mr1x2_m64 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 5.711311110894799 · dispatches 2
- [X] [OBS086](observations.tsv#L87) ` ref_lin_umr1x2_m64 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 1.2605189369204188 · dispatches 2
- [X] [OBS087](observations.tsv#L88) ` ref_lin_mr2x2_m64 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 1.353011606365524 · dispatches 2
- [X] [OBS088](observations.tsv#L89) ` ref_lin_ozaki3c_p2_m64 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 55.43141169388874 · dispatches 1
- [ ] [OBS089](observations.tsv#L90) ` ref_decode_splitk_mr1x2_m16 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 5.700776626339338 · dispatches 1
- [X] [OBS090](observations.tsv#L91) ` ref_decode_splitk_mr2x2_m16 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 1.4703030392253604 · dispatches 1
- [ ] [OBS091](observations.tsv#L92) ` ref_decode_splitk_lut4had_m16 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 16.582968711530434 · dispatches 1
- [X] [OBS092](observations.tsv#L93) ` ref_ridge_bf16_4096 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 55.69930677992407 · dispatches 1
- [X] [OBS093](observations.tsv#L94) ` ref_ridge_fp8_4096 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 31.68570655663901 · dispatches 1
- [X] [OBS094](observations.tsv#L95) ` ref_ridge_lut4had_4096 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 16.550353743138977 · dispatches 2
- [X] [OBS095](observations.tsv#L96) ` ref_ridge_mr1x2_4096 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 5.626196030447119 · dispatches 2
- [X] [OBS096](observations.tsv#L97) ` ref_ridge_ozaki3_4096 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 55.401510087784935 · dispatches 2
- [X] [OBS097](observations.tsv#L98) ` ref_ridge_bs64_res_mr1x2_4096 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 11.2879193482325 · dispatches 2
- [X] [OBS098](observations.tsv#L99) ` ref_ridge_carry_mr1x2_4096 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 11.232323274876965 · dispatches 2
- [X] [OBS099](observations.tsv#L100) ` ref_ridge_autosynth_4096 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 0.8734028848966715 · dispatches 2
- [X] [OBS120](observations.tsv#L121) ` ref_ridge_bf16_m512_4096 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 55.51528802700844 · dispatches 1
- [X] [OBS121](observations.tsv#L122) ` ref_ridge_res_i8_m512_4096 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 55.514189099625135 · dispatches 2
- [ ] [OBS122](observations.tsv#L123) ` ref_ridge_auto54_flat_m512_4096 ` · m6v1 · OK · TP 1 → 1 · budget True · SNR 55.51528802700844 · dispatches 1
- [ ] [OBS123](observations.tsv#L124) ` ref_ridge_bf16_ht_m512_4096 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 55.5434448023129 · dispatches 1
- [ ] [OBS124](observations.tsv#L125) ` ref_ridge_ozaki3_ht_m512_4096 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 55.446954640513496 · dispatches 2
- [ ] [OBS125](observations.tsv#L126) ` ref_ridge_res_i8_ht_m512_4096 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 55.540778970476566 · dispatches 2
- [ ] [OBS126](observations.tsv#L127) ` ref_ridge_auto54_ht_m512_4096 ` · m6v1 · OK · TP 1 → 1 · budget True · SNR 55.535278023617074 · dispatches 2
- [ ] [OBS127](observations.tsv#L128) ` ref_ridge_ozaki3_m2048_4096 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 55.583445273525484 · dispatches 2
- [ ] [OBS128](observations.tsv#L129) ` ref_ridge_res_i8_4096 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 55.69816115802378 · dispatches 2
- [ ] [OBS129](observations.tsv#L130) ` ref_ridge_auto54_flat_m2048_4096 ` · m6v1 · OK · TP 1 → 1 · budget True · SNR 55.69930677992407 · dispatches 1
- [ ] [OBS130](observations.tsv#L131) ` ref_ridge_bf16_ht_m2048_4096 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 55.61378351901628 · dispatches 1
- [ ] [OBS131](observations.tsv#L132) ` ref_ridge_ozaki3_ht_m2048_4096 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 55.51518049135754 · dispatches 2
- [ ] [OBS132](observations.tsv#L133) ` ref_ridge_res_i8_ht_m2048_4096 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 55.610690116044324 · dispatches 2
- [ ] [OBS133](observations.tsv#L134) ` ref_ridge_auto54_ht_m2048_4096 ` · m6v1 · OK · TP 1 → 1 · budget True · SNR 55.60502122909986 · dispatches 2
- [ ] [OBS150](observations.tsv#L151) ` ref_lin_bf16_m16 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 55.6284 · dispatches 1
- [ ] [OBS151](observations.tsv#L152) ` ref_lin_bf16_m64 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 55.5851 · dispatches 1
- [X] [OBS152](observations.tsv#L153) ` ref_lin_bf16_m512 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 55.5973 · dispatches 1
- [X] [OBS153](observations.tsv#L154) ` ref_lin_bf16_m2048 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 55.5862 · dispatches 1
- [ ] [OBS154](observations.tsv#L155) ` ref_lin_fp8_m64 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 30.7621 · dispatches 1
- [X] [OBS155](observations.tsv#L156) ` ref_lin_fp8_m512 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 30.7874 · dispatches 1
- [ ] [OBS156](observations.tsv#L157) ` ref_lin_nvfp4_m64 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 19.81 · dispatches 1
- [X] [OBS157](observations.tsv#L158) ` ref_lin_nvfp4_m512 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 19.7989 · dispatches 1
- [ ] [OBS158](observations.tsv#L159) ` ref_lin_int4_m64 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 23.9332 · dispatches 1
- [ ] [OBS159](observations.tsv#L160) ` ref_lin_lut4had_m64 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 16.9563 · dispatches 1
- [ ] [OBS160](observations.tsv#L161) ` ref_lin_mr1x2_m64 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 8.357 · dispatches 1
- [ ] [OBS161](observations.tsv#L162) ` ref_lin_umr1x2_m64 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 8.3479 · dispatches 1
- [X] [OBS162](observations.tsv#L163) ` ref_lin_mr2x2_m64 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 1.1447 · dispatches 3
- [ ] [OBS163](observations.tsv#L164) ` ref_lin_ozaki3c_p2_m64 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 55.5377 · dispatches 1
- [ ] [OBS164](observations.tsv#L165) ` ref_decode_splitk_mr1x2_m16 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 8.3811 · dispatches 1
- [X] [OBS165](observations.tsv#L166) ` ref_decode_splitk_mr2x2_m16 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 1.114 · dispatches 3
- [ ] [OBS166](observations.tsv#L167) ` ref_decode_splitk_lut4had_m16 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 16.5217 · dispatches 1
- [X] [OBS167](observations.tsv#L168) ` ref_ridge_bf16_4096 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 55.5862 · dispatches 1
- [X] [OBS168](observations.tsv#L169) ` ref_ridge_fp8_4096 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 31.6887 · dispatches 1
- [X] [OBS169](observations.tsv#L170) ` ref_ridge_lut4had_4096 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 16.5485 · dispatches 2
- [X] [OBS170](observations.tsv#L171) ` ref_ridge_mr1x2_4096 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 8.361 · dispatches 2
- [X] [OBS171](observations.tsv#L172) ` ref_ridge_ozaki3_4096 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 55.5704 · dispatches 2
- [X] [OBS172](observations.tsv#L173) ` ref_ridge_bs64_res_mr1x2_4096 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 13.6063 · dispatches 2
- [X] [OBS173](observations.tsv#L174) ` ref_ridge_carry_mr1x2_4096 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 13.535 · dispatches 2
- [X] [OBS174](observations.tsv#L175) ` ref_ridge_autosynth_4096 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 28.8951 · dispatches 2
- [X] [OBS194](observations.tsv#L195) ` ref_ridge_bf16_m512_4096 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 55.5873 · dispatches 1
- [X] [OBS195](observations.tsv#L196) ` ref_ridge_res_i8_m512_4096 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 55.5863 · dispatches 2
- [ ] [OBS196](observations.tsv#L197) ` ref_ridge_auto54_flat_m512_4096 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 55.5873 · dispatches 1
- [ ] [OBS197](observations.tsv#L198) ` ref_ridge_bf16_ht_m512_4096 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 55.5809 · dispatches 1
- [ ] [OBS198](observations.tsv#L199) ` ref_ridge_ozaki3_ht_m512_4096 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 55.5667 · dispatches 2
- [ ] [OBS199](observations.tsv#L200) ` ref_ridge_res_i8_ht_m512_4096 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 55.578 · dispatches 2
- [ ] [OBS200](observations.tsv#L201) ` ref_ridge_auto54_ht_m512_4096 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 55.5722 · dispatches 2
- [ ] [OBS201](observations.tsv#L202) ` ref_ridge_ozaki3_m2048_4096 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 55.5694 · dispatches 2
- [ ] [OBS202](observations.tsv#L203) ` ref_ridge_res_i8_4096 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 55.5851 · dispatches 2
- [ ] [OBS203](observations.tsv#L204) ` ref_ridge_auto54_flat_m2048_4096 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 55.5862 · dispatches 1
- [ ] [OBS204](observations.tsv#L205) ` ref_ridge_bf16_ht_m2048_4096 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 55.5855 · dispatches 1
- [ ] [OBS205](observations.tsv#L206) ` ref_ridge_ozaki3_ht_m2048_4096 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 55.5713 · dispatches 2
- [ ] [OBS206](observations.tsv#L207) ` ref_ridge_res_i8_ht_m2048_4096 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 55.5825 · dispatches 2
- [ ] [OBS207](observations.tsv#L208) ` ref_ridge_auto54_ht_m2048_4096 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 55.5767 · dispatches 2
- [X] [OBS224](observations.tsv#L225) ` ref_lin_bf16_m16 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 55.62836594689756 · dispatches 2
- [X] [OBS225](observations.tsv#L226) ` ref_lin_bf16_m64 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 55.5954756854772 · dispatches 2
- [X] [OBS226](observations.tsv#L227) ` ref_lin_bf16_m512 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 55.519293424948984 · dispatches 1
- [X] [OBS227](observations.tsv#L228) ` ref_lin_bf16_m2048 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 55.56663072632108 · dispatches 1
- [X] [OBS228](observations.tsv#L229) ` ref_lin_fp8_m64 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 28.14630816869719 · dispatches 2
- [X] [OBS229](observations.tsv#L230) ` ref_lin_fp8_m512 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 28.196263279751523 · dispatches 1
- [X] [OBS230](observations.tsv#L231) ` ref_lin_nvfp4_m64 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 16.887708861224173 · dispatches 2
- [X] [OBS231](observations.tsv#L232) ` ref_lin_nvfp4_m512 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 16.78231711867428 · dispatches 2
- [X] [OBS232](observations.tsv#L233) ` ref_lin_int4_m64 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 23.946989330169977 · dispatches 2
- [X] [OBS233](observations.tsv#L234) ` ref_lin_lut4had_m64 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 19.232011486885856 · dispatches 3
- [X] [OBS234](observations.tsv#L235) ` ref_lin_mr1x2_m64 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 5.152058531210667 · dispatches 3
- [X] [OBS235](observations.tsv#L236) ` ref_lin_umr1x2_m64 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 4.635370865081279 · dispatches 3
- [X] [OBS236](observations.tsv#L237) ` ref_lin_mr2x2_m64 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 4.747463030950573 · dispatches 3
- [X] [OBS237](observations.tsv#L238) ` ref_lin_ozaki3c_p2_m64 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 55.431435464447254 · dispatches 2
- [X] [OBS238](observations.tsv#L239) ` ref_decode_splitk_mr1x2_m16 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 5.218384737194574 · dispatches 3
- [X] [OBS239](observations.tsv#L240) ` ref_decode_splitk_mr2x2_m16 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 4.7156855175614 · dispatches 3
- [X] [OBS240](observations.tsv#L241) ` ref_decode_splitk_lut4had_m16 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 19.385780158263216 · dispatches 3
- [X] [OBS241](observations.tsv#L242) ` ref_ridge_bf16_4096 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 55.699279614213395 · dispatches 1
- [X] [OBS242](observations.tsv#L243) ` ref_ridge_fp8_4096 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 28.694760905372316 · dispatches 2
- [X] [OBS243](observations.tsv#L244) ` ref_ridge_lut4had_4096 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 19.248752634421333 · dispatches 2
- [X] [OBS244](observations.tsv#L245) ` ref_ridge_mr1x2_4096 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 5.144111303956079 · dispatches 2
- [X] [OBS245](observations.tsv#L246) ` ref_ridge_ozaki3_4096 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 55.40195185356593 · dispatches 2
- [ ] [OBS246](observations.tsv#L247) ` ref_ridge_bs64_res_mr1x2_4096 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 10.248270657725378 · dispatches 2
- [X] [OBS247](observations.tsv#L248) ` ref_ridge_carry_mr1x2_4096 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 10.204181359058143 · dispatches 2
- [X] [OBS248](observations.tsv#L249) ` ref_ridge_autosynth_4096 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 6.703260091243166 · dispatches 2
- [X] [OBS267](observations.tsv#L268) ` ref_ridge_bf16_m512_4096 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 55.515274753360096 · dispatches 1
- [X] [OBS270](observations.tsv#L271) ` ref_ridge_bf16_ht_m512_4096 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 55.54338850011372 · dispatches 1
- [X] [OBS271](observations.tsv#L272) ` ref_ridge_ozaki3_ht_m512_4096 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 55.44703527569694 · dispatches 2
- [X] [OBS274](observations.tsv#L275) ` ref_ridge_ozaki3_m2048_4096 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 55.58370943614028 · dispatches 2
- [X] [OBS277](observations.tsv#L278) ` ref_ridge_bf16_ht_m2048_4096 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 55.61375313534871 · dispatches 1
- [X] [OBS278](observations.tsv#L279) ` ref_ridge_ozaki3_ht_m2048_4096 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 55.51525928225422 · dispatches 2
- [X] [OBS296](observations.tsv#L297) ` ref_lin_bf16_m16 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 55.62836594689756 · dispatches 2
- [X] [OBS297](observations.tsv#L298) ` ref_lin_bf16_m64 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 55.5954756854772 · dispatches 2
- [X] [OBS298](observations.tsv#L299) ` ref_lin_bf16_m512 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 55.519293424948984 · dispatches 1
- [X] [OBS299](observations.tsv#L300) ` ref_lin_bf16_m2048 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 55.56663072632108 · dispatches 1
- [X] [OBS300](observations.tsv#L301) ` ref_lin_fp8_m64 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 28.14630816869719 · dispatches 2
- [X] [OBS301](observations.tsv#L302) ` ref_lin_fp8_m512 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 28.196263279751523 · dispatches 1
- [X] [OBS302](observations.tsv#L303) ` ref_lin_nvfp4_m64 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 16.887708861224173 · dispatches 2
- [X] [OBS303](observations.tsv#L304) ` ref_lin_nvfp4_m512 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 16.78231711867428 · dispatches 2
- [X] [OBS304](observations.tsv#L305) ` ref_lin_int4_m64 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 23.946989330169977 · dispatches 2
- [X] [OBS305](observations.tsv#L306) ` ref_lin_lut4had_m64 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 19.232011486885856 · dispatches 3
- [X] [OBS306](observations.tsv#L307) ` ref_lin_mr1x2_m64 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 5.152058531210667 · dispatches 3
- [X] [OBS307](observations.tsv#L308) ` ref_lin_umr1x2_m64 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 4.635370865081279 · dispatches 3
- [X] [OBS308](observations.tsv#L309) ` ref_lin_mr2x2_m64 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 4.747463030950573 · dispatches 3
- [X] [OBS309](observations.tsv#L310) ` ref_lin_ozaki3c_p2_m64 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 55.431435464447254 · dispatches 2
- [X] [OBS310](observations.tsv#L311) ` ref_decode_splitk_mr1x2_m16 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 5.218384737194574 · dispatches 3
- [X] [OBS311](observations.tsv#L312) ` ref_decode_splitk_mr2x2_m16 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 4.7156855175614 · dispatches 3
- [X] [OBS312](observations.tsv#L313) ` ref_decode_splitk_lut4had_m16 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 19.385780158263216 · dispatches 3
- [X] [OBS313](observations.tsv#L314) ` ref_ridge_bf16_4096 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 55.699279614213395 · dispatches 1
- [X] [OBS314](observations.tsv#L315) ` ref_ridge_fp8_4096 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 28.694760905372316 · dispatches 2
- [X] [OBS315](observations.tsv#L316) ` ref_ridge_lut4had_4096 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 19.248752634421333 · dispatches 2
- [X] [OBS316](observations.tsv#L317) ` ref_ridge_mr1x2_4096 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 5.144111303956079 · dispatches 2
- [X] [OBS317](observations.tsv#L318) ` ref_ridge_ozaki3_4096 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 55.40195185356593 · dispatches 2
- [ ] [OBS318](observations.tsv#L319) ` ref_ridge_bs64_res_mr1x2_4096 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 10.248270657725378 · dispatches 2
- [X] [OBS319](observations.tsv#L320) ` ref_ridge_carry_mr1x2_4096 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 10.204181359058143 · dispatches 2
- [X] [OBS320](observations.tsv#L321) ` ref_ridge_autosynth_4096 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 6.703260091243166 · dispatches 2
- [X] [OBS339](observations.tsv#L340) ` ref_ridge_bf16_m512_4096 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 55.515274753360096 · dispatches 1
- [X] [OBS342](observations.tsv#L343) ` ref_ridge_bf16_ht_m512_4096 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 55.54338850011372 · dispatches 1
- [X] [OBS343](observations.tsv#L344) ` ref_ridge_ozaki3_ht_m512_4096 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 55.44703527569694 · dispatches 2
- [X] [OBS346](observations.tsv#L347) ` ref_ridge_ozaki3_m2048_4096 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 55.58370943614028 · dispatches 2
- [X] [OBS349](observations.tsv#L350) ` ref_ridge_bf16_ht_m2048_4096 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 55.61375313534871 · dispatches 1
- [X] [OBS350](observations.tsv#L351) ` ref_ridge_ozaki3_ht_m2048_4096 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 55.51525928225422 · dispatches 2

## 5 · Execution by topology · norm_lin_chain (11)

- [ ] [OBS059](observations.tsv#L60) ` rand_00 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 15.5033 · dispatches 1
- [ ] [OBS069](observations.tsv#L70) ` fresh_02 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 28.0046 · dispatches 3
- [ ] [OBS134](observations.tsv#L135) ` rand_00 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 15.38252981446303 · dispatches 1
- [ ] [OBS142](observations.tsv#L143) ` fresh_00 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 4.798631090192774 · dispatches 3
- [ ] [OBS144](observations.tsv#L145) ` fresh_02 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 5.956794865623017 · dispatches 3
- [ ] [OBS208](observations.tsv#L209) ` rand_00 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 15.5033 · dispatches 1
- [ ] [OBS218](observations.tsv#L219) ` fresh_02 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 28.0049 · dispatches 4
- [X] [OBS281](observations.tsv#L282) ` rand_00 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 14.494387996467822 · dispatches 5
- [ ] [OBS290](observations.tsv#L291) ` fresh_01 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 16.22332972666929 · dispatches 3
- [X] [OBS353](observations.tsv#L354) ` rand_00 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 14.494387996467822 · dispatches 5
- [ ] [OBS362](observations.tsv#L363) ` fresh_01 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 16.22332972666929 · dispatches 3

## 5 · Execution by topology · res_diamond (22)

- [ ] [OBS032](observations.tsv#L33) ` ref_res_diamond ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 34.9926 · dispatches 1
- [ ] [OBS063](observations.tsv#L64) ` rand_04 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 14.6101 · dispatches 1
- [ ] [OBS064](observations.tsv#L65) ` rand_05 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 14.5228 · dispatches 1
- [ ] [OBS070](observations.tsv#L71) ` fresh_03 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 13.008 · dispatches 4
- [ ] [OBS106](observations.tsv#L107) ` ref_res_diamond ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 34.99257182782884 · dispatches 1
- [ ] [OBS138](observations.tsv#L139) ` rand_04 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 11.810536784787475 · dispatches 1
- [ ] [OBS139](observations.tsv#L140) ` rand_05 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 10.128471540428395 · dispatches 1
- [ ] [OBS143](observations.tsv#L144) ` fresh_01 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 10.239294586729123 · dispatches 1
- [ ] [OBS181](observations.tsv#L182) ` ref_res_diamond ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 34.9926 · dispatches 1
- [ ] [OBS212](observations.tsv#L213) ` rand_04 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 14.6101 · dispatches 1
- [ ] [OBS213](observations.tsv#L214) ` rand_05 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 14.5229 · dispatches 5
- [ ] [OBS219](observations.tsv#L220) ` fresh_03 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 13.008 · dispatches 1
- [X] [OBS255](observations.tsv#L256) ` ref_res_diamond ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 31.929610652936134 · dispatches 5
- [X] [OBS285](observations.tsv#L286) ` rand_04 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 11.199091957662384 · dispatches 6
- [X] [OBS286](observations.tsv#L287) ` rand_05 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 11.966542909960253 · dispatches 5
- [ ] [OBS289](observations.tsv#L290) ` fresh_00 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 34.04480347528326 · dispatches 4
- [ ] [OBS291](observations.tsv#L292) ` fresh_02 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 19.937144784049497 · dispatches 6
- [X] [OBS327](observations.tsv#L328) ` ref_res_diamond ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 31.929610652936134 · dispatches 5
- [X] [OBS357](observations.tsv#L358) ` rand_04 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 11.199091957662384 · dispatches 6
- [X] [OBS358](observations.tsv#L359) ` rand_05 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 11.966542909960253 · dispatches 5
- [ ] [OBS361](observations.tsv#L362) ` fresh_00 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 34.04480347528326 · dispatches 4
- [ ] [OBS363](observations.tsv#L364) ` fresh_02 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 19.937144784049497 · dispatches 6

## 5 · Execution by topology · rms_linear (15)

- [X] [OBS030](observations.tsv#L31) ` ref_rms_linear ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 31.6767 · dispatches 2
- [ ] [OBS060](observations.tsv#L61) ` rand_01 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 17.8275 · dispatches 2
- [ ] [OBS062](observations.tsv#L63) ` rand_03 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 23.9094 · dispatches 1
- [X] [OBS104](observations.tsv#L105) ` ref_rms_linear ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 31.67670635430941 · dispatches 2
- [ ] [OBS135](observations.tsv#L136) ` rand_01 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 17.887187309933523 · dispatches 2
- [ ] [OBS137](observations.tsv#L138) ` rand_03 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 23.86348463112278 · dispatches 1
- [X] [OBS179](observations.tsv#L180) ` ref_rms_linear ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 31.6767 · dispatches 2
- [ ] [OBS209](observations.tsv#L210) ` rand_01 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 17.8275 · dispatches 2
- [ ] [OBS211](observations.tsv#L212) ` rand_03 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 23.9094 · dispatches 3
- [X] [OBS253](observations.tsv#L254) ` ref_rms_linear ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 28.719154960587503 · dispatches 3
- [X] [OBS282](observations.tsv#L283) ` rand_01 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 19.33664618292181 · dispatches 2
- [X] [OBS284](observations.tsv#L285) ` rand_03 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 22.66406669872783 · dispatches 3
- [X] [OBS325](observations.tsv#L326) ` ref_rms_linear ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 28.719154960587503 · dispatches 3
- [X] [OBS354](observations.tsv#L355) ` rand_01 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 19.33664618292181 · dispatches 2
- [X] [OBS356](observations.tsv#L357) ` rand_03 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 22.66406669872783 · dispatches 3

## 5 · Execution by topology · shared_w_dual (5)

- [ ] [OBS035](observations.tsv#L36) ` ref_shared_w_dual ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 23.2934 · dispatches 1
- [ ] [OBS109](observations.tsv#L110) ` ref_shared_w_dual ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 23.293358829129 · dispatches 1
- [ ] [OBS184](observations.tsv#L185) ` ref_shared_w_dual ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 23.2934 · dispatches 1
- [X] [OBS258](observations.tsv#L259) ` ref_shared_w_dual ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 25.325173223275797 · dispatches 6
- [X] [OBS330](observations.tsv#L331) ` ref_shared_w_dual ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 25.325173223275797 · dispatches 6

## 5 · Execution by topology · slice_linear (5)

- [X] [OBS033](observations.tsv#L34) ` ref_slice_linear ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 55.5849 · dispatches 1
- [X] [OBS107](observations.tsv#L108) ` ref_slice_linear ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 55.584858614918 · dispatches 1
- [X] [OBS182](observations.tsv#L183) ` ref_slice_linear ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 55.5849 · dispatches 1
- [ ] [OBS256](observations.tsv#L257) ` ref_slice_linear ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 55.58485862739084 · dispatches 2
- [ ] [OBS328](observations.tsv#L329) ` ref_slice_linear ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 55.58485862739084 · dispatches 2

## 5 · Execution by topology · swiglu_mlp (5)

- [ ] [OBS031](observations.tsv#L32) ` ref_swiglu_mlp ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 28.5391 · dispatches 1
- [ ] [OBS105](observations.tsv#L106) ` ref_swiglu_mlp ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 28.539221431179765 · dispatches 1
- [ ] [OBS180](observations.tsv#L181) ` ref_swiglu_mlp ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 28.5392 · dispatches 1
- [X] [OBS254](observations.tsv#L255) ` ref_swiglu_mlp ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 25.573827129134422 · dispatches 7
- [X] [OBS326](observations.tsv#L327) ` ref_swiglu_mlp ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 25.573827129134422 · dispatches 7

## 5 · Execution by topology · tp_linear (10)

- [X] [OBS041](observations.tsv#L42) ` ref_tp_w1 ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 32.0688 · dispatches 1
- [ ] [OBS042](observations.tsv#L43) ` ref_tp_w2 ` · m4-mini · OK · TP 2 → 2 · budget unrecorded · SNR 32.047 · dispatches 3
- [ ] [OBS043](observations.tsv#L44) ` ref_tp_w4 ` · m4-mini · OK · TP 4 → 4 · budget unrecorded · SNR 32.036 · dispatches 5
- [X] [OBS115](observations.tsv#L116) ` ref_tp_w1 ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 32.02809402368989 · dispatches 1
- [ ] [OBS116](observations.tsv#L117) ` ref_tp_w2 ` · m6v1 · OK · TP 2 → 2 · budget None · SNR 32.01675459102188 · dispatches 3
- [X] [OBS190](observations.tsv#L191) ` ref_tp_w1 ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 32.0688 · dispatches 1
- [ ] [OBS191](observations.tsv#L192) ` ref_tp_w2 ` · studio-1 · OK · TP 2 → 2 · budget unrecorded · SNR 32.047 · dispatches 3
- [ ] [OBS192](observations.tsv#L193) ` ref_tp_w4 ` · studio-1 · OK · TP 4 → 4 · budget unrecorded · SNR 32.036 · dispatches 5
- [X] [OBS264](observations.tsv#L265) ` ref_tp_w1 ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 28.855155681674624 · dispatches 2
- [X] [OBS336](observations.tsv#L337) ` ref_tp_w1 ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 28.855155681674624 · dispatches 2

## 5 · Execution by topology · transpose_linear (5)

- [ ] [OBS034](observations.tsv#L35) ` ref_transpose_linear ` · m4-mini · OK · TP 1 → 1 · budget unrecorded · SNR 55.6114 · dispatches 1
- [ ] [OBS108](observations.tsv#L109) ` ref_transpose_linear ` · m6v1 · OK · TP 1 → 1 · budget None · SNR 55.61135423262002 · dispatches 1
- [ ] [OBS183](observations.tsv#L184) ` ref_transpose_linear ` · studio-1 · OK · TP 1 → 1 · budget unrecorded · SNR 55.6114 · dispatches 1
- [ ] [OBS257](observations.tsv#L258) ` ref_transpose_linear ` · ws-1 · OK · TP 1 → 1 · budget None · SNR 55.61135428567723 · dispatches 2
- [ ] [OBS329](observations.tsv#L330) ` ref_transpose_linear ` · ws-2 · OK · TP 1 → 1 · budget None · SNR 55.61135428567723 · dispatches 2
