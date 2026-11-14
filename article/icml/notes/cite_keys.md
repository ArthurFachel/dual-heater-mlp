# Citation placeholder -> bib key map (T5)

Source of placeholders: `perl` multi-line scan of `article/icml/manuscript/*.md`
(19 `[CITE ...]` placeholders, including the one at 07:34 that spans two lines
and the two bare `[CITE]`). Placeholders are NOT replaced in the markdown; this
map is used in the LaTeX port (`[CITE X]` -> `\citep{key}`). All keys live in
`article/icml/latex/refs.bib`.

| file:line | placeholder | key(s) |
|---|---|---|
| 01_abstract_intro.md:41 | [CITE Biderman et al. 2024] | biderman2024lora |
| 03_controls_decomposition.md:69 | [CITE LoRA-FA arXiv 2308.03303] | zhang2023lorafa |
| 04_setup.md:10 | [CITE ConceptLM] | conceptlm |
| 04_setup.md:13 | [CITE SAPT] | sapt |
| 05_results.md:182 | [CITE arXiv 2608.11758] | aware |
| 05_results.md:222 | [CITE Hsu et al. 2018] | hsu2018reevaluating |
| 06_case_study.md:54 | [CITE LoRA-FA] | zhang2023lorafa |
| 07_negative_related_limits.md:27 | [CITE Biderman et al. 2024, LoRA Learns Less and Forgets Less] | biderman2024lora |
| 07_negative_related_limits.md:29 | [CITE Xu and Zhang, ICML 2024, Random Masking Finds Winning Tickets] | xu2024random |
| 07_negative_related_limits.md:34 | [CITE Mirzadeh et al. 2020, Understanding the role of training regimes in CL] (spans 2 lines) | mirzadeh2020regimes |
| 07_negative_related_limits.md:36 | [CITE Dohare et al. 2024] | dohare2024loss |
| 07_negative_related_limits.md:40 | [CITE] after "PackNet, HAT and Piggyback" | packnet, hat, piggyback |
| 07_negative_related_limits.md:42 | [CITE Elsayed and Mahmood, ICLR 2024, arXiv 2404.00781] | elsayed2024upgd |
| 07_negative_related_limits.md:43 | [CITE arXiv 2608.11758] | aware |
| 07_negative_related_limits.md:51 | [CITE arXiv 2610.12744] | gradattr_random_b |
| 07_negative_related_limits.md:61 | [CITE arXiv 2308.03303] | zhang2023lorafa |
| 07_negative_related_limits.md:62 | [CITE arXiv 2503.02659] | lora_null |
| 07_negative_related_limits.md:63 | [CITE] after "O-LoRA and InfLoRA" | olora, inflora |
| 07_negative_related_limits.md:67 | [CITE pre-registration workshop papers, NeurIPS 2020 / 2021.] | prereg_workshop (2020 edition only, see below) |

Keys with no `[CITE]` placeholder yet (needed by TODOs or the survey):

| key | where it will be used |
|---|---|
| spars | 07:44 `[TODO: SPARS, arXiv 2610.19876, one sentence.]` |
| elsayed2024upgd | also F19 (UPGD decomposition) wherever it is described |

## Verification status per key

Every field was copied from the source named in the comment above each bib
entry (arXiv API record, DBLP record, ACL Anthology .bib, PMLR page).

| key | source | status |
|---|---|---|
| biderman2024lora | DBLP TMLR record + arXiv 2405.09673v2 | verified (no volume/pages: TMLR has none) |
| xu2024random | DBLP + PMLR v235 xu24ag | verified |
| mirzadeh2020regimes | DBLP NeurIPS 2020 + arXiv 2006.06958 | verified; DBLP gives no page numbers, so none in the entry |
| dohare2024loss | DBLP Nature record | verified |
| hsu2018reevaluating | arXiv 1810.12488v4 | verified; arXiv v4 lists 4 authors (incl. Anita Ramasamy), DBLP lists 3; arXiv record used |
| elsayed2024upgd | DBLP ICLR 2024 + arXiv | verified |
| zhang2023lorafa | arXiv 2308.03303v3 | verified; title is the current arXiv v3 title, which differs from v1 ("Memory-efficient Low-rank Adaptation for Large Language Models Fine-tuning"). Check which one the paper should cite |
| lora_null | DBLP AAAI 2026 + arXiv 2503.02659v2 | verified |
| aware | arXiv 2608.11758v1 | verified (preprint, 2026) |
| spars | arXiv 2610.19876v1 | verified (preprint, 2026) |
| gradattr_random_b | arXiv 2610.12744v1 | verified (preprint, 2026) |
| sapt | ACL Anthology 2024.acl-long.625 .bib | verified |
| conceptlm | arXiv 2602.08984v1 (from ncp/README.md) | verified (preprint, 2026) |
| packnet | DBLP CVPR 2018 | verified |
| hat | DBLP ICML 2018 + PMLR v80 | verified |
| piggyback | DBLP ECCV 2018 | verified |
| olora | DBLP (Findings of EMNLP 2023) | verified |
| inflora | DBLP CVPR 2024 | verified |
| prereg_workshop | PMLR v148 preface page | verified for the 2020 workshop |

## UNVERIFIED

- 07:67 asks for "NeurIPS 2020 / 2021" pre-registration workshop papers. Only
  the 2020 workshop has a PMLR volume (v148), cited through its Preface. No
  entry was added for a 2021 edition: no proceedings record was looked up or
  found. Missing: a source page (venue, editors, year) for the 2021 edition,
  or a decision to cite only 2020. Choosing individual workshop papers (if the
  sentence should cite examples rather than the volume) is also still open.
- Booktitle strings for conference entries are the venue names (e.g.
  "International Conference on Machine Learning (ICML)") rather than the full
  ordinal proceedings titles, which were not copied from a source page.
