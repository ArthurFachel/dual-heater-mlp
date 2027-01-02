# Body cut candidates (T9 / TZ)

**Applied on 2027-01-01, see the last section.** The text below is the original menu. This is the measured menu the parent plan (T9) asks for, so
Fachel can decide. Body = everything before the References heading.

## Current measurement (HEAD of the built draft)

- Total PDF: 50 pages.
- References heading starts on **page 11** (vertical metric 10.72 of a page; the
  heading sits at y = 573/792 pt on that page).
- So the body is **~10.4-10.7 pages** against the **8-page** ICML limit: about
  **2.5 pages must go**.

Method: `pdftotext -bbox` gives the page index and the y-position of the
`References` word; the metric is `(page-1) + y/height`. Each candidate was applied
alone to a pristine copy of `article/icml/latex` in `/tmp`, rebuilt with the real
`build.sh` pipeline, and re-measured. Per-candidate page figures below are the
compact source estimate (words removed / ~721 words per body page); the measured
column is the single-cut metric delta. Floats (`table*`) reflow, so the
single-cut deltas are noisy (±0.1 page) and the totals do **not** add linearly;
the cumulative builds in the last section are the reliable read.

## Candidates, least damage first

| # | where (file / section) | what moves | action | est. pages | measured (single cut) |
|---|---|---|---|---|---|
| 1 | `sections/05_results.tex` §5.2, the long Table-1 walk-through paragraph | per-row accounting of Table 1 (banking `+7.25-0.52+3.87`, per-row sums, earlier-band notes) | **move to Appendix A** (it is a prose recap of Table 1); keep a 2-line pointer | 0.32 | ~0 (float reflow) |
| 2 | `sections/05_results.tex` §5.5, the criterion paragraph | matched-capacity BERT criterion numbers and rankings | **move to Appendix A**; keep the verdict sentence | 0.18 | ~0 |
| 3 | `sections/05_results.tex` §5.6, LoRA ranking paragraph | the mean-FAA enumeration of the five variants | **move to Appendix G** (Table `tab:rank` is already there) | 0.14 | 0.17 |
| 4 | `sections/04_setup.tex` §4.3, table `tab:families` | the families-of-runs table | **move to Appendix B** (protocols); it duplicates Appendix A + B | 0.64 | 0.25 |
| 5 | `sections/06_case_study.tex` §6.1, table `tab:rerun` | the re-run evidence table | **move to Appendix J** (already there) | 0.09 | 0.12 |
| 6 | `sections/05_results.tex` §5.3, the "Shape" paragraph | compress the host-by-host list into a 2-sentence summary + pointer | **trim in place** (keep the finding) | 0.27 | ~0 |
| 7 | `sections/05_results.tex` §5.4, four bullets (MLP-S, MLP-P, Qwen-LoRA, Qwen-LoRA-Gen) | descriptive selection-term results | **move to Appendix K / D**; keep BERT-soft, LM-410M, Qwen-FT (the confirmatory set) | 0.35 | 0.47 |
| 8 | `sections/05_results.tex` §5.4, BERT-hard bullet + the closing geometry remark | one exploratory bullet and the untested-geometry aside | **move to Appendix K** / delete the aside | 0.10 | (in #7 build) |
| 9 | `sections/06_case_study.tex` §6.1-§6.2 detail | the "what was wrong" paragraph, the re-run verdict prose and the second episode | **move to Appendix J**; keep the 3-sentence summary and the pointer (subsumes #5) | 0.37 | (single cut 0.49) |
| 10 | `sections/07_negative_related_limits.tex` table `tab:negative`, 3 rows | the BERT-criterion null, the generative-stream null, the timing pilot | **move to an appendix table**; keep the highest-stakes rows (ER-ACE, F16, RD, lr-control) | 0.14 | (not built) |

Estimated total if all ten are taken: **~2.6 pages**, comfortably past the ~2.5
needed. Ranking #1 to #5 alone is ~1.4 pages and removes nothing that is not
already reproduced in an appendix. #6 to #10 are progressively more visible
trims.

## Measured cumulative checks (real rebuilds)

| build | cuts applied | total pages | References metric |
|---|---|---|---|
| base | none | 50 | 10.72 |
| combo A | #1, #7, #6, #2 | 49 | 10.42 |
| combo B | A + #3, #5 | 49 | **9.80 (References on p10)** |
| combo C | B + #4 | 48 | 9.52 |

So the first six low-damage candidates already pull References onto page 10 and
free ~1.2 measured pages; the remaining candidates bring the body toward 8. The
exact split depends on float placement, which is why the recommendation is to
apply them in the order above and rebuild between steps.

Do **not** touch: the negative-results table as a whole (paper thesis), the
Impact Statement, or the decomposition identity (§3.3).

## Applied on 2027-01-01

The body was condensed by rewriting, not only by the ten moves above. Measured with
Tectonic: the Impact Statement now starts on page 8 and so do the References, against
page 12 before.

| cut from the body | where the full text is now |
|---|---|
| description of the score, consolidation, factor and cost; E for penalties; the norm and direction probe | Appendix I |
| devices, language-model stream, LoRA structural variants, full pre-registration procedure | Appendix C |
| walk-through of Table 1, pooled Qwen-FFN replications | Appendix D |
| first case-study episode in full | Appendix J |
| long related-work paragraphs, UPGD in detail | Appendix L |

Kept in the body: the settings table, all ten negative results, the re-run table and the
decomposition identity. The letters are the source file names; the PDF renumbers them.

Wording corrected while condensing:

- Selection is most of the gain *over the matched control* on Split-MNIST, not of the total
  gain. For DER++ it is 1.14 of 3.20 pp of the total.
- The Qwen replication with p = 0.060 is called inconclusive everywhere in the body. The
  abstract and the introduction still said refuted.
- Qwen-FFN is no longer described as full fine-tuning; attention and embeddings are frozen.
