"""Vector illustration of section-filter inference and offline evaluation."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUTPUT = Path(__file__).resolve().parents[2] / "papers/retrieval_reference/plots/pipeline_case.pdf"
INK = "#17324d"
BLUE = "#3e78a8"
GREEN = "#288051"
RED = "#bd4249"


def main():
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(370 / 72, 452 / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 370), ylim=(452, 0))
    ax.axis("off")

    def label(x, y, value, size=8.5, bold=False, colour=INK):
        ax.text(x, y, value, va="center", ha="center", color=colour,
                fontsize=size, weight="bold" if bold else "normal", linespacing=1.15)

    def box(x, y, width, height, title, body, edge=GREEN, fill="#edf8f0"):
        ax.add_patch(FancyBboxPatch((x, y), width, height,
                     boxstyle="round,pad=0,rounding_size=5", linewidth=0.8,
                     edgecolor=edge, facecolor=fill))
        label(x + width / 2, y + 10, title, 8.9, True)
        label(x + width / 2, y + (height + 15) / 2, body, 8.3)

    def arrow(start, end, offline=False):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=9,
                     linewidth=0.9, linestyle="--" if offline else "-",
                     color=BLUE if offline else INK, shrinkA=1, shrinkB=1))

    label(185, 8, "Inference (model pipeline)", 10, True)
    box(2, 20, 366, 36, "Question (pat_v2_000642)",
        "What is laid down in clause (e) of Section 77?", BLUE, "#edf5ff")
    arrow((83, 56), (83, 71))
    box(2, 71, 162, 59, "1. Retrieval (top five)",
        "Match the first section reference.\nRank matching paragraphs\nwith BM25.")
    box(184, 63, 184, 79, "Recorded candidates",
        "1. Trade Marks, s.77 [1030]\n2. Patents, s.77 [540] (annotated)\n"
        "3. Plant Varieties, s.77 [796]\n4. Patents, s.77 [541]\n5. Copyright, s.77 [134]",
        BLUE, "#edf5ff")
    arrow((83, 130), (83, 151))
    box(2, 151, 162, 51, "2. Source selection",
        "Compare raw start and end logit\nsums across spans and windows.")
    box(184, 151, 184, 51, "Selected source",
        "Rank 2, Patents Act, s.77 [540]\nExcerpt: “(e) awarding costs;”", BLUE, "#edf5ff")
    arrow((83, 202), (83, 217))
    box(2, 217, 162, 55, "3. Answer extraction",
        "Return the highest-scoring span\nfrom the selected paragraph.")
    box(184, 217, 184, 55, "System output and annotation",
        "Predicted: “awarding costs”\nAnnotated: “awarding costs”\nNormalised EM = 1", BLUE, "#edf5ff")
    for y in (101, 176, 244):
        arrow((164, y), (184, y))

    label(185, 288, "Evaluation (offline diagnostics)", 10, True)
    checks = [
        ("Retrieval", "Annotated source in the top five?", "Retrieval miss", "Annotated source absent"),
        ("Source selection", "Annotated source selected?", "Source-selection error", "Another paragraph selected"),
        ("Answer extraction", "Normalised answer exact?", "Non-exact extraction", "Answer differs from annotation"),
    ]
    for i, (stage, question, outcome, description) in enumerate(checks):
        top = 301 + i * 43
        box(2, top, 172, 30, stage, question, BLUE, "#edf5ff")
        box(209, top, 159, 30, outcome, description,
            RED if i < 2 else "#bc7420", "#fff1f1" if i < 2 else "#fff6e6")
        arrow((174, top + 15), (209, top + 15), True)
        label(191, top + 8, "No", 8.2, True)
        arrow((88, top + 30), (88, top + 43), True)
        label(103, top + 36, "Yes", 8.2, True)
    box(2, 430, 366, 20, "Exact match from the annotated source", "")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT)
    plt.close(fig)


if __name__ == "__main__":
    main()
