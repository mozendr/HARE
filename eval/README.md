# Evaluation Code, Metrics, and Result Artifacts

## Runnable Evaluation Scripts (`eval/`)

- `wy_block.py`: shared-`L^-1` PyTorch block-WY factorization implementing Appendix B Eq. (7) (`gdr_sgpr_shared_wy` and `patch_hare_shared_wy`).
- `metrics.py`: exact statistical helpers and filtering rules used across the paper:
  - `tie_averaged_ndcg10`: column-order-invariant tie-averaged nDCG@10 (identical twins bounded at 81.55).
  - `exact_mcnemar_2sided`, `paired_binary_report`, `paired_continuous_report`: paired bootstrap 95% CIs, two-sided sign-flip permutation tests with the Phipson-Smyth `(r + 1) / (B + 1)` floor, and exact two-sided McNemar probabilities in scientific precision.
  - `filter_verified_same_relation`: Wikidata property and evidence-keyword filter producing the 137-entity relation-filtered TimeQA-Stream subset (68 strictly disjoint entity pairs).
- `eval_symmetric_timeqa.py`: self-contained 3-seed symmetric separate-chunk TimeQA-Stream trainer and evaluator comparing zero-shot `HARE-Unified`, 3-seed `HARE-Sym`, 3-seed 1-layer and 2-layer self-attending chunk caches, and a zero-eviction full-history 2-layer self-attending 128d token cache (`max_tokens=4096`).
- `verify_tables.py`: standalone programmatic verifier checking `wy_block.py` parity against step-by-step Eqs. (2)-(3), `metrics.py` invariants, and core JSON table anchors.

## Result Artifacts (`eval/results/`)

- `state_tracking_3seed.json`, `trained_controls_3seed.json`, `continuous_gdr_3seed.json`, `sim_cache_associative.json`: 3-seed associative tracking ablations and similarity-cache controls (Table 1, Figure 2a, Appendix Table 7).
- `timeqa_verified_and_wy_parity.json`: tie-averaged Twin-240 (`72.07` reset, `93.88` HARE-Unified, `88.89` matched cache), 137-entity relation-filtered subset, same-entity value substitution, and FP32 block-WY forward/backward gradient parity (Table 2, Section 5.2, Appendix B).
- `timeqa_matched_controls.json`: 1K/2K counterfactual controls, FP32 perturbation checks, and paired K=16 Kinetics-Mini SDPA comparison (Figure 2b, Section 3, Section 6.1; note that its earlier non-tie-averaged reset Twin-240 score `86.87` is superseded by `72.07` in `timeqa_verified_and_wy_parity.json`).
- `timeqa_symmetric_and_token_cache.json`: 3-seed symmetric separate-chunk TimeQA-Stream evaluation with 1L chunk cache, 2L self-attending chunk cache, zero-eviction full-history 2L 128d token cache, per-episode Mean A/B paired tests, and seed-42 per-episode outcomes (Table 3, Section 5.2).
- `timeqa_horizon_and_3seed.json`: 3-seed 1K-8K filler horizon extrapolation and strictly disjoint 68-pair relation-filtered subset (Section 5.2, Appendix Table 8).
- `hare_unified_full_eval.json`, `hare_unified_light_dist_eval.json`, `interleaved_400_baselines.json`, `interleaved_400_released.json`: canonical 450-step HARE-Unified, 240-step light-distillation, 400-document interleaved retrieval (Protocols A and B), stationary 400-doc carryover, Q-Fork, and checkpoint-by-task matrix (Table 4, Appendix Tables 9-11).
- `causal_streaming_gte.json`, `causal_streaming_hare.json`, `salience_ablation.json`: 460-document causal streaming retrieval (`84.94` carry, `78.24` reset, `78.36` shuffled, `80.88` overlap64, `95.05` offline late), SaliencePooler sweep, BEIR (`74.17` SciFact, `34.68` NFCorpus), and LoCo Core (`78.60` stream, `79.41` offline) (Appendix Tables 9, 16, and 18).
- `streaming_latency_t4.json`, `streaming_latency_3090.json`: T4 Triton and RTX 3090 PyTorch block-WY latency/VRAM benchmarks (`hare_256_turn_wy256_fused_ms` denotes the shared-L^-1 PyTorch block-WY scan without a compiled Triton kernel) and matched N=79 SWE-bench pooling controls (Figure 3, Appendix Tables 12-13).
- `state_operations.json`: BF16 state transfer, subspace merge, subspace suppression, 50-branch 8K forking, and scene change detection (`240` true scene cuts across `1,189` frame transitions in `80` streams) (Section 7, Appendix Tables 14 and 17).
- `omni_video_memory.json`, `omni_paired_and_crossmodal.json`, `omni_localization.json`, `omni_state_norm_diag.json`: HARE-Omni standalone parity, Kinetics-Mini K-sweep, paired K=32 comparison, 40-frame localization (`omni_localization.json` stores doubled bootstrap tail probabilities `min(1, 2 * P(diff_boot <= 0))`, which clip to `1.0` for negative point estimates), zero-shot T->V state transfer, and state-norm diagnostics (Tables 5-6, Figure 4, Appendix Tables 15 and 17).
- `longembed32k_hare.json`, `longembed32k_moderncolbert.json`, `longembed8k_hare.json`, `longembed8k_gte.json`: controlled 32K LongEmbed and matched 8K single-pass controls (Appendix Table 18).
