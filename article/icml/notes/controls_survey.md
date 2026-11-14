# Controls survey (T5 step 2)

Claim under test (07_negative_related_limits.md, Related work, "Parameter
isolation and masking"): "None of these, to our knowledge, reports a
plasticity-matched uniform control."

A plasticity-matched (or learning-rate-matched) uniform control means an arm
that reduces how much the network changes by the same amount as the method,
but with no structure: e.g. plain SGD/Adam with the learning rate scaled by the
method's mean gate, or a uniform soft mask at the same measured E. A random
mask at the same density is NOT such a control (it has a shape), and neither is
a baseline whose learning rate was tuned independently.

Method: full-text extraction of each arXiv PDF/HTML (web_extract), then reading
the experimental setup, baselines and ablation sections.

| paper | controls used | lr-matched or plasticity-matched uniform control? | quote / section |
|---|---|---|---|
| UPGD, Elsayed and Mahmood, ICLR 2024 (arXiv 2404.00781) | SGDW, PGD, Shrink and Perturb, AdamW, Non-protecting UPGD-W, S-EWC, S-MAS, S-SI, S-RWalk (Sec. 4.2-4.4); ablation adding weight decay, perturbation and utility gating step by step from SGD (App. L); random ordering only as a baseline for the utility-approximation correlation (Sec. 4.1) | n | Baselines get their own step size from a grid search ("Our grid search is quite exhaustive and can reach up to 100 configurations per algorithm", App. I.5), not the step size implied by the utility gate. Non-protecting UPGD gates only the perturbation, not the gradient ("We include non-protecting UPGD in our experiments to validate that using the utility information as a gate for both the perturbation and the gradient update is necessary", method section). No arm scales the update uniformly by the mean of (1 - U). |
| AWARe (arXiv 2608.11758) | Full-FT, LoRA, DoRA, DARE, Orth-Reg and other PEFT / anti-forgetting baselines (App. E); CL baselines on MLLM-DCL; ablation: random selection, weight norm, 0.3W+0.7A vs activation selection at the same 30% ratio (Sec. 4.5, Table 3); selection ratio 1% to 90% (Table 4) | n | Only structured or random hard masks at matched ratio: "a baseline using random parameter selection at the same ratio (30%)" (Sec. 4.5). One learning rate for all (2e-5 LLM, 2e-4 projector, App. D); no uniform scaled-update arm. |
| SPARS (arXiv 2610.19876) | Regularization (oEWC and others), isolation (SupSup and others), hybrid, replay (iCaRL, BiC, WA, GEM, a-GEM) and pseudo-replay (DGM, DGR, MeRGAN) methods, JOINT upper bound (Sec. 4.1, App. A); baseline numbers copied from prior work ("All baseline results are reported from [62]", Table 2); ablations on top-k size and neighbour regularization strength (Sec. 4.3) | n | No random or uniform control of any kind; ablations vary only top-k and lambda. |
| Static gradient attribution vs density-matched random mask (arXiv 2610.12744) | Grad-B vs Random-B (same 10% of lora_B, headline D1); Grad-Full (pool-matched, density-unmatched); Random A+B (conventional pool-unmatched random); No mask (plain LoRA); Uniform-B (same budget spread uniformly across modules, "module-concentration control in §6.2") (Sec. 3.3 "Reference and control arms") | n | All arms share one learning rate ("AdamW (lr 2×10^(−4), warmup 0.03)", Sec. 4.1). Controls match pool and parameter count, not plasticity: "The two arms therefore have the same candidate pool and the same number of trainable coordinates; the selection criterion is the only varying factor." "Uniform" there means uniform random coordinate selection, not a uniform update scale. |

Note on coverage: the 2610.12744 extraction was capped at 50k characters (head
and tail of the HTML); the setup section listing every arm (Sec. 3.3, 4.1) was
inside the extracted text. PackNet, HAT and Piggyback are also covered by
"None of these"; they were not re-read here (hard per-task masks with no
plasticity-matched arm is the standard reading, but it was not checked
against the full texts in this task).

## Verdict

All four surveyed papers: n. The 07 sentence is left unchanged.
**Claim VERIFIED** for UPGD, AWARe, SPARS and arXiv 2610.12744 (2026-11-14).
The `[TODO: verify this sentence ...]` marker next to it can be dropped in the
LaTeX port, or kept until PackNet/HAT/Piggyback are checked too.
