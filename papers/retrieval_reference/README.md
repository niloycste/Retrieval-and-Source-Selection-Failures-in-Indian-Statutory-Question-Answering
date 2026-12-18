# Statutory-reference retrieval paper

The manuscript source is `retrieval-reference.tex`. The bibliography is
`sn-bibliography.bib`, and the five figures are in `plots/`.
[Read the compiled paper](retrieval-reference.pdf).

## Build

From this folder, run:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error retrieval-reference.tex
bibtex retrieval-reference
pdflatex -interaction=nonstopmode -halt-on-error retrieval-reference.tex
pdflatex -interaction=nonstopmode -halt-on-error retrieval-reference.tex
```

Regenerate Figures 1, 3, 4 and 5 from the repository root.

```powershell
python scripts/08_figures/make_retrieval_paper_analysis_figures.py
```

This command checks the plotted values against the retrieval reports
and generates PDF and PNG files for Figures 1, 3, 4 and 5, plus the archived
plot `20`. Figure 2 uses the supplied [Section 77 diagram](plots/pipeline2.pdf).
Include `plots/pipeline2.pdf` when uploading the LaTeX source. To refresh
the repository preview after changing the diagram, run this from the paper folder.

```powershell
pdftoppm -singlefile -scale-to 1900 -png plots/pipeline2.pdf plots/pipeline2
```

Canonical result sources are documented in
`docs/RESULT_PROVENANCE.md` at the repository root.

---

## What this paper owns

The main experiments change retrieval while the reader checkpoint stays fixed.
The post-review checks also vary source selection and the decoding length cap
without retraining the reader. Pretraining composition is not studied here.

The retrieval scripts are in `scripts/04_retrieval/`. The saved predictions,
rankings and audit reports are in `results/experiments/retrieval/`.
The [repository guide](../../README.md) lists the inputs for each experiment.

## Status

**Core learned experiments are frozen.** The canonical model runs and their
artifacts remain unchanged. A locally pre-specified lightweight follow-up audit
adds collision, candidate-restriction, tie-sensitivity, boost--filter, and UK
reference controls via:

- `scripts/04_retrieval/retrieval_followup_controls.py`
- `scripts/04_retrieval/uk_reference_followup_controls.py`
- `docs/RETRIEVAL_FOLLOWUP_CONTROLS_PROTOCOL.md`
- `scripts/04_retrieval/metadata_matched_end_to_end_control.py` (additional post-hoc metadata-matched inference)

The main canonical numbers remain fixed:

| Quantity | Value |
|---|---|
| Gold-context reader (E2′) | 87.37 F1 |
| BM25 retrieval-only R@5 | 22.67 |
| Earlier paragraph-only Hybrid+CE R@5 | 30.23 |
| Title-aware neural retrieval and reranking R@5 | 83.72 |
| Title+paragraph BM25 R@5 / reader F1 | 56.98 / 45.07 |
| Section-aware R@5 | 86.34 |
| Section-aware reader F1 | 57.99 |
| Zero-residual questions, section boost R@5 after reference removal / isolation / replacement (seed 42) | 1.13 / 62.71 / 0.00 |

## Check the manuscript

Run these commands from the repository root. They use the released inputs
and saved results.

```powershell
python scripts/04_retrieval/audit_dataset_statistics.py
python scripts/04_retrieval/audit_retrieval_manuscript.py
python scripts/04_retrieval/audit_retrieval_bibliography.py
```

The first script recomputes dataset statistics. The second compares the
manuscript with saved predictions, rankings and recomputed metrics, including
the section-boosting scores in Section 7.1 and all 12 rows of the metadata
controls table. The third checks citation keys, links from the text to the
bibliography and DOI and URL targets. Run it after the final PDFLaTeX pass.

## Human evaluation update

The manuscript now reports an 80-case audit by two law graduate students, with 20 cases
from each section-filter outcome. Original agreement is calculated separately
from revised source labels and final joint consensus. The appendix includes
raw agreement, nominal Cohen kappa, Gwet AC1, and quadratic weighted materiality
kappa with the relevant paired-case counts and exclusions. The main table
reports final consensus by sampling stratum; pooled counts are not presented
as prevalence estimates for all 344 questions.

Verify the sample, agreement measures and consensus counts from the
80 de-identified records with the public validator.

```powershell
python scripts/04_retrieval/validate_public_human_audit.py
```

The private workbooks are excluded from the release.

The author confirmed that both students knew of and agreed to the research use
of their assessments and were not shown AI-generated audit drafts during
annotation or consensus. This is distinct from the model predictions being
assessed in the forms. The manuscript uses anonymised codes, not their names.
Institutional ethics approval or exemption status requires author
confirmation. This audit does not validate the section parser
or operational question classifier, and the post-hoc partition still has no
independent validation set. The audit checks do not establish legal validity.
