"""Render the Vortex architecture diagram for the README and workbench."""

from pathlib import Path
from shutil import copyfile

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
WIDTH, HEIGHT = 1280, 804

INK = "#202124"
MUTED = "#4B5565"
LINE = "#CED6E0"
WHITE = "#FFFFFF"
BLUE = "#185ABC"
GREEN = "#137333"
AMBER = "#854C0F"
CONNECTOR = "#526A85"


def render():
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", "Arial", "sans-serif"],
            "svg.fonttype": "none",
            "svg.hashsalt": "vortex-architecture",
        }
    )
    fig = plt.figure(figsize=(12.8, 8.04), facecolor=WHITE)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.set_axis_off()

    def label(x, y, value, size, *, color=INK, bold=False):
        ax.text(
            x, y, value, fontsize=size, va="center", color=color,
            weight="bold" if bold else "normal", linespacing=1.22, zorder=6,
        )

    def panel(x, y, width, height, *, fill=WHITE, edge=LINE, zorder=2):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), width, height,
                boxstyle="round,pad=0,rounding_size=10",
                facecolor=fill, edgecolor=edge, linewidth=1, zorder=zorder,
            )
        )

    def line(points, *, color=CONNECTOR, width=1.5, dashed=False):
        xs, ys = zip(*points)
        ax.plot(
            xs, ys, color=color, linewidth=width, solid_capstyle="round",
            linestyle=(0, (4, 3)) if dashed else "-", zorder=4,
        )

    def arrow(points, *, color=CONNECTOR, dashed=False):
        if len(points) > 2:
            line(points[:-1], color=color, dashed=dashed)
        ax.add_patch(
            FancyArrowPatch(
                points[-2], points[-1], arrowstyle="-|>", mutation_scale=12,
                linewidth=1.5, color=color, shrinkA=0, shrinkB=1.5,
                linestyle=(0, (4, 3)) if dashed else "-", zorder=5,
            )
        )

    def card(x, y, width, height, title, detail, *, edge=LINE):
        panel(x, y, width, height, edge=edge)
        label(x + 16, y + 23, title, 13.4, bold=True)
        detail_y = y + (58 if "\n" in detail else 55)
        label(x + 16, detail_y, detail, 10.75, color=MUTED)

    label(46, 54, "Vortex retrieval architecture", 28, bold=True)
    label(46, 96, "From document embeddings to ranked evidence and answers", 13, color=MUTED)
    line([(46, 121), (1234, 121)], color=LINE, width=0.8)

    # Colored lane titles separate what Vortex owns from upstream and downstream work.
    label(46, 162, "1  INPUT AND ENCODING", 10.25, color=GREEN, bold=True)
    panel(306, 140, 626, 407, fill="#EEF4FF", edge="#C6D9FA", zorder=1)
    label(330, 162, "2  VORTEX  /  C++20 RETRIEVAL ENGINE", 11, color=BLUE, bold=True)
    label(978, 162, "3  ANSWER PIPELINE", 10.25, color=AMBER, bold=True)

    card(46, 211, 214, 88, "Text inputs", "Document chunks\nor user question", edge="#BADBC5")
    card(46, 343, 214, 92, "Embedding model", "Pretrained model or\noffline hash encoder", edge="#BADBC5")
    arrow([(153, 299), (153, 343)], color=GREEN)
    arrow([(260, 389), (282, 389), (282, 255), (330, 255)], color=GREEN)

    card(330, 211, 578, 88, "Python and C++ API", "Validate vectors and dispatch batch queries to workers")
    card(330, 334, 272, 80, "Exact search", "Score every vector")
    card(636, 334, 272, 80, "IVF search", "Probe selected centroid lists")
    line([(619, 299), (619, 316)], color=BLUE)
    line([(466, 316), (772, 316)], color=BLUE)
    arrow([(466, 316), (466, 334)], color=BLUE)
    arrow([(772, 316), (772, 334)], color=BLUE)
    line([(466, 414), (466, 431), (772, 431), (772, 414)], color=BLUE)
    arrow([(619, 431), (619, 449)], color=BLUE)
    card(330, 449, 578, 76, "Ranked results", "Stable top-k IDs with optional FP32 reranking")

    card(978, 211, 256, 80, "Chunk lookup", "Resolve ranked IDs to text", edge="#E5D2AF")
    card(978, 325, 256, 80, "Generate answer", "Model API or extractive fixture", edge="#E5D2AF")
    card(978, 439, 256, 80, "Answer and evidence", "Log results for each query", edge="#E5D2AF")
    arrow([(908, 487), (955, 487), (955, 251), (978, 251)], color=AMBER)
    arrow([(1106, 291), (1106, 325)], color=AMBER)
    arrow([(1106, 405), (1106, 439)], color=AMBER)

    # The dashed connector shows the backing store, separate from the query flow.
    arrow([(619, 584), (619, 547)], dashed=True)
    label(635, 565, "SNAPSHOT READS", 8.5, color=MUTED, bold=True)
    panel(46, 584, 1188, 88, fill="#F1F4F9")
    label(64, 607, "PERSISTENT STORAGE", 9.1, color=BLUE, bold=True)
    label(64, 643, "Mapped .vtx snapshot", 13.4, bold=True)
    line([(405, 603), (405, 653)], color=LINE, width=0.8)
    label(427, 608, "Vectors and index", 12.45, bold=True)
    label(427, 642, "IDs, FP32 originals, centroids and postings", 10.4, color=MUTED)
    line([(813, 603), (813, 653)], color=LINE, width=0.8)
    label(837, 608, "Encoded reads", 12.45, bold=True)
    label(837, 642, "FP32 / FP16 / INT8 with a bounded LRU cache", 10.4, color=MUTED)

    label(46, 708, "EVALUATION", 10, color=BLUE, bold=True)
    line([(46, 726), (1234, 726)], color=LINE, width=0.8)
    for x, title, detail in (
        (46, "Retrieval quality", "Recall@k and nDCG against labels"),
        (450, "Answer diagnostics", "Token F1 and evidence text overlap"),
        (854, "System benchmarks", "Latency, QPS, RSS and FAISS baselines"),
    ):
        label(x, 747, title, 12.35, bold=True)
        label(x, 775, detail, 10.5, color=MUTED)

    png = ASSETS / "system-architecture.png"
    svg = ASSETS / "system-architecture.svg"
    fig.savefig(png, dpi=200, metadata={"Software": "Vortex"})
    fig.savefig(svg, metadata={"Title": "Vortex retrieval architecture", "Creator": "Vortex", "Date": None})
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_text(
        "".join(line.rstrip() + "\n" for line in lines), encoding="utf-8", newline="\n"
    )
    copyfile(svg, ROOT / "frontend" / "architecture.svg")
    plt.close(fig)


if __name__ == "__main__":
    render()
