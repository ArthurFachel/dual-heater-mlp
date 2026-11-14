# Reproducibility: confirmatory families

One line per pre-registered (confirmatory) family: the command that recomputes its
analysis from the per-seed artifacts, the frozen protocol, and the commit that froze it.
Protocol hashes are those of Appendix A/B of the paper (`paper/icml-draft`,
`article/icml/manuscript/A_registry.md`, `B_protocols.md`); F19 is taken from `git log`.

Conventions
- Run from the root of this repository (branch `main`). `PY` is any Python with
  numpy + scipy (on the Lab: `/home/fachel/novoenv/bin/python`). Tests use the project
  venv: `PYTHONPATH=.:src .venv/bin/pytest -q` (CPU, 1220 passed / 2 skipped for CUDA
  at the T4 consolidation, commit `8f1a584`).
- `results/` is gitignored. Each family's per-seed artifacts live in the worktree where
  it ran; `L=/mnt/B-SSD/fachel` below. Every analysis script takes the artifact path as
  an argument, so the code on `main` reads the original artifacts in place.
- "T4 check" = output of the command on `main` after consolidation, diffed against the
  frozen `analysis_preregistered.txt` with only the absolute-path prefix normalised.
  `identical` means zero differing lines.

| family | analysis command (from `main`) | protocol @ commit | T4 check |
|---|---|---|---|
| F11 MLP-S, M - U, 4 baselines | `PY scripts/analyze_confirm_uniform.py $L/dh-uniform-ctrl/results/confirm_uniform_control` | `docs/protocols/confirmatory_uniform_control.md` @ e7a2ece | identical |
| F12 BERT soft-30, M - U, 5 pairs | `PY scripts/analyze_confirm_bert_soft30.py $L/dh-conc2x2/results/confirm_bert_soft30` | `docs/protocols/confirmatory_bert_soft30.md` @ 77ebece | identical |
| F13 LM-410M FFN soft-30, M - U | in repo `ncp` (`cd $L/ncp`): `PY scripts/analyze_f13.py runs/f13_confirm_ffn_soft30` | `ncp: docs/protocols/confirmatory_ffn_soft30.md` @ f8526c8 | identical |
| F14 Qwen-FT hard, M - U | `PY scripts/analyze_f14.py "$L/dh-qwen-f14/results/f14_confirm_qwen_hard/seed*/manifest.json"` | `docs/protocols/confirmatory_qwen_hard.md` @ c495d14 | identical |
| F15 Qwen-FT hard, M - R(re-drawn) | `PY scripts/analyze_f15.py "$L/dh-qwen-f14/results/f15_confirm_qwen_hard_permuted/seed*/manifest.json"` | `docs/protocols/confirmatory_qwen_hard_permuted.md` @ dab50ed | identical |
| F16 Qwen-FT hard, M - R(fixed), REFUTED | `PY scripts/analyze_f16.py "$L/dh-qwen-f14/results/f16_confirm_qwen_hard_random_fixed/seed*/manifest.json"` | `docs/protocols/confirmatory_qwen_hard_random_fixed.md` @ cc81913 | identical |
| F17 Qwen-FT hard, M - R(fixed), 20 seeds | `PY scripts/analyze_f16.py "$L/dh-f17/results/f17_confirm_qwen_hard_random_fixed/seed*/manifest.json"` (F16 script, unchanged) | `docs/protocols/confirmatory_qwen_hard_random_fixed_f17.md` @ 9820421 | identical (+5.25 pp, 19/20) |
| F18 Qwen-FT four arms V/M/U/R | `PY scripts/analyze_qwen_decomp.py "$L/dh-qwen-decomp/results/f18_qwen_decomp_4arms/seed*/manifest.json"`; integrity: `PY scripts/check_f18_integrity.py "<same glob>"` | `docs/protocols/confirmatory_qwen_decomp_4arms.md` @ 3732c52; `scripts/check_f18_integrity.py` @ 5d280f7 | identical (+4.25 pp, 11/12); integrity OK 12/12 |
| F19 UPGD four arms on MLP-S, REFUTED | `PY scripts/analyze_f19.py $L/dh-uniform-ctrl/results/f19_upgd_decomp` | `docs/protocols/confirmatory_f19_upgd_decomp.md` @ 62e2779 | identical |
| T3a LM-410M, M - R + decomposition | in repo `ncp`: `PY scripts/analyze_t3a.py --mu-root runs/f13_confirm_ffn_soft30 --r-root runs/t3a_confirm_random_vanilla --v-root runs/t3a_confirm_random_vanilla --seeds 100 101 102 103 104 105 106 107 108 109` | `ncp: docs/protocols/confirmatory_t3a_random_vanilla.md` @ 6552052 | identical |
| T3b BERT soft-30, M - R, 5 pairs | `PY scripts/analyze_t3b.py $L/dh-conc2x2/results/t3b_bert_random_soft` | `docs/protocols/confirmatory_t3b_bert_random_soft.md` @ 1404837 | identical |
| T3c MLP-S/MLP-P, M - R(fixed) | `PY scripts/analyze_t3c.py $L/dh-uniform-ctrl/results/t3c_random_fixed_mlp/split $L/dh-uniform-ctrl/results/t3c_random_fixed_mlp/permuted` | `docs/protocols/confirmatory_random_fixed_mlp.md` @ ac20479 | identical |
| PM Qwen-LoRA, frozen_A - lr control | `PYTHONPATH=.:src .venv/bin/python scripts/verify_plasticity_matched.py --root results/plasticity_matched` then `PYTHONPATH=.:src .venv/bin/python scripts/analyze_plasticity_matched.py --root results/plasticity_matched` | `goals/protocol_plasticity_matched.md` @ d9b57fc | verify: OK 10 seeds, 8/8 checks (analysis not re-run) |
| RC Qwen-LoRA, exact decomposition | runner `scripts/run_exact_decomposition.py` writes `results/exact_decomposition/seed_*/summary.md`; contrasts in `docs/results/exact_decomposition_results.md` (no standalone analysis script) | `goals/protocol_exact_decomposition.md` @ f5d77ce | not re-run |
| 3b Qwen-LoRA-Gen, U - V (plasticity) | `PY scripts/analyze_3b_confirm.py` (reads `$L/dh-qwen-f14/results/3b_confirm`, hard-coded; rewrites its `analysis_preregistered.txt`; script @ 0e56045, written after the run) | `goals/protocol_3b_confirmatory.md` @ deea8d2 | not re-run (writes in place) |
| 3c Qwen-LoRA-Gen, M - R(fixed) | `PY scripts/analyze_3c.py` (reads `$L/dh-qwen-f14`, hard-coded; rewrites its `analysis_preregistered.txt`); `--dry-lorafa` is the pre-run validation | `goals/protocol_3c_random_fixed.md` @ 842f54f | not re-run (writes in place) |
| RA/RB BERT-crit, importance criterion | runner `scripts/run_criterion_ablation.py` writes `results/criterion_ablation/diagnostic_summary.json` (per-arm aggregates; the paired contrasts with Holm over 2 are in the write-up, no standalone analysis script); write-up `docs/results/criterion_ablation_results.md` | `goals/protocol_importance_criterion_ablation.md` @ a3f5117 | not re-run |
| RD CIFAR-replay, replay selector | per-seed `results/replay_selector_confirmation/split_cifar100/{loss,representative}/seed_*/results.json` from `experiments/replay_selection_sweep.py`; the pre-registered primary (R5, R8, R9) was computed afterwards by `icml-review/appB/rd_check.py`, which is NOT in this repository | `goals/protocol_replay_selector_confirmation.md` @ b12ba31 | not re-run |
| PEN2 MAS vs lr control | `PYTHONPATH=.:src PY scripts/analyze_penalty_pass2.py --results results/penalty_pass2` (writes `aggregate.json` in that directory) | `goals/protocol_penalty_pass2.md` @ 22461f5 | not re-run (writes in place) |

## Paper tables and figure

These scripts live on branch `paper/icml-draft` (worktree `dh-paper`), not on `main`; run
inside that worktree:

```
PY scripts/icml_numbers.py                 # article/icml/numbers.json from every analysis_preregistered.txt
PY scripts/build_icml_tables.py --check    # Table 1 (article/icml/latex/tables/table1.tex)
PY scripts/fig1_decomposition.py           # Figure 1 (article/icml/latex/figures/fig1.pdf)
```

## Code package for review

`bash scripts/make_anon_zip.sh OUT.zip` exports `main` with `git archive` into a temp
directory, drops non-code material, renames method/package names there only, and fails
unless no identifying string is left (`ANON OK`). The repository itself is never edited.
