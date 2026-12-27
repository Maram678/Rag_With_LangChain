"""Draw the retrieval hit rate against k from the result files in results/.

Usage: python scripts/plot_results.py
Reads results/<overlap>_<search>_k<k>.json (written by pdf_rag.evaluate) and saves
assets/hit_rate_vs_k.png.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
KS = (1, 2, 4, 8)
SERIES = [
    ("overlap0_mmr", "MMR, overlap 0 (default)", "#1f77b4", "-", "o"),
    ("overlap0_similarity", "Similarity, overlap 0", "#ff7f0e", "-", "s"),
    ("overlap200_mmr", "MMR, overlap 200", "#1f77b4", "--", "o"),
    ("overlap200_similarity", "Similarity, overlap 200", "#ff7f0e", "--", "s"),
]


def load(prefix, k):
    path = RESULTS / f"{prefix}_k{k}.json"
    if prefix == "overlap0_mmr" and k == 2:
        path = RESULTS / "default_mmr_k2.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["k"] == k
    return data["hit_rate"], data["questions"]


def main():
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=110)
    questions = None
    for prefix, label, color, style, marker in SERIES:
        rates = []
        for k in KS:
            rate, questions = load(prefix, k)
            rates.append(rate)
        ax.plot(KS, rates, linestyle=style, marker=marker, color=color, label=label)
    headline, _ = load("overlap0_mmr", 2)
    ax.annotate(
        f"documented default\n{headline:.2f}",
        xy=(2, headline),
        xytext=(2.4, max(headline - 0.2, 0.03)),
        arrowprops={"arrowstyle": "->", "color": "0.3"},
        fontsize=9,
        color="0.2",
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks(KS)
    ax.set_xticklabels([str(k) for k in KS])
    ax.set_ylim(0, 1)
    ax.set_xlabel("k (chunks retrieved per question)")
    ax.set_ylabel("Hit rate (expected page retrieved)")
    ax.set_title(f"Retrieval hit rate on Dive into Deep Learning, {questions} questions")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    out = ROOT / "assets" / "hit_rate_vs_k.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
