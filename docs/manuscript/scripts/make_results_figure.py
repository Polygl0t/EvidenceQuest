"""Figure 2 of the EvidenceQuest paper: three highlight results in one row."""

from pathlib import Path

import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": [
            "Times New Roman",
            "Times",
            "Nimbus Roman",
            "TeX Gyre Termes",
            "DejaVu Serif",
        ],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.8,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#333333",
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.grid": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    }
)
INK, MUTED = "#22303C", "#8A949E"
GREEN, BLUE, AMBER, RED = "#2E8C57", "#2C6E9B", "#B5651D", "#B23A48"

# (a) closed-book vs. with tools (local, answer accuracy over 3 attempts).
# Closed-book: final task file for DeepSeek-V4.1-Flash and GPT-6-Luna, first round otherwise.
A = [
    ("DeepSeek-V4.1-Flash", 0.0, 99.2),
    ("Qwen3.8-27B", 0.0, 99.2),
    ("GPT-6-Luna", 8.3, 94.7),
    ("Qwen3.6-35B-A3B", 0.0, 94.2),
    ("Mistral-Small", 0.0, 81.4),
    ("Qwen3.5-4B", 0.0, 78.3),
    ("GPT-5.4-Nano", 0.0, 53.6),
    ("LFM2.5-24B-A2B", 0.0, 48.6),
    ("Qwen3-4B", 0.0, 33.6),
]
# (b) live vs. local (name, live, local, degraded live search?)
B = [
    ("Qwen3.8-27B", 99.2, 98.3, False),
    ("Qwen3.6-35B-A3B", 94.2, 99.2, False),
    ("S5-Nano", 79.2, 78.3, True),
    ("Qwen3.5-4B", 65.0, 80.0, True),
    ("LFM2.5-24B-A2B", 50.0, 44.2, False),
    ("Qwen3-4B", 35.8, 38.3, False),
    ("Tucano3-4B-Instruct", 28.3, 33.3, True),
    ("AMALIA-9B", 5.0, 4.2, False),
    ("lumi-4B", 0.0, 11.7, True),
    ("Gemma-3-Gaia-PT-BR-4B", 0.0, 1.7, True),
]
# (c) thinking off vs. on (name, off, on)
C = [
    ("Qwen3.6-35B-A3B", 99.2, 92.5),
    ("Qwen3.8-27B", 98.3, 97.5),
    ("Qwen3.5-4B", 80.0, 82.5),
    ("S5-Nano", 78.3, 46.7),
    ("Tucano3-35B-A3B", 66.7, 75.0),
    ("Qwen3-4B", 38.3, 31.7),
    ("Tucano3-4B", 33.3, 24.2),
    ("Qwen3.5-2B", 16.7, 5.8),
    ("Qwen3-1.7B", 10.0, 1.7),
    ("Tucano3-1.5B", 7.5, 1.7),
    ("Qwen3.5-0.8B", 3.3, 0.0),
    ("Tucano3-0.5B", 0.8, 0.8),
    ("Qwen3-0.6B", 0.0, 0.0),
]

fig = plt.figure(figsize=(6.3, 2.5))
axes = [
    fig.add_axes([0.150, 0.17, 0.185, 0.72]),
    fig.add_axes([0.425, 0.17, 0.262, 0.66]),
    fig.add_axes([0.815, 0.17, 0.18, 0.72]),
]

# ---- (a)
ax = axes[0]
for i, (_name, cb, tools) in enumerate(A[::-1]):
    ax.plot([cb, tools], [i, i], color="#C9D1D8", lw=1.6, zorder=1, solid_capstyle="round")
    ax.scatter(cb, i, s=20, color=RED, zorder=3, edgecolor="white", linewidth=0.4)
    ax.scatter(tools, i, s=20, color=GREEN, zorder=3, edgecolor="white", linewidth=0.4)
ax.set_yticks(range(len(A)))
ax.set_yticklabels([a[0] for a in A[::-1]])
ax.set_xlim(-4, 104)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_ylim(-0.7, len(A) - 0.3)
ax.set_xlabel("Accuracy (%)")
ax.set_title("(a) Closed-book vs. tools", loc="left")
ax.scatter([], [], s=20, color=RED, label="closed-book")
ax.scatter([], [], s=20, color=GREEN, label="with tools")
ax.legend(frameon=False, loc="lower right", handletextpad=0.1, borderpad=0.1, labelspacing=0.25)
ax.tick_params(axis="y", length=0)

# ---- (b)
ax = axes[1]
ax.plot([0, 100], [0, 100], color=MUTED, lw=0.7, ls=(0, (4, 3)), zorder=1)
for _name, live, local, deg in B:
    if deg:
        ax.scatter(
            live, local, s=24, facecolor="white", edgecolor=RED, linewidth=1.1, zorder=3, marker="D"
        )
    else:
        ax.scatter(live, local, s=24, color=BLUE, edgecolor="white", linewidth=0.4, zorder=3)
ax.annotate(
    "Qwen3.5-4B\n(search outage)",
    (65.0, 80.0),
    xytext=(27, 62),
    fontsize=6.3,
    color=INK,
    ha="center",
    va="center",
    arrowprops={"arrowstyle": "-", "lw": 0.5, "color": MUTED, "shrinkA": 1, "shrinkB": 3},
)
ax.annotate(
    "lumi-4B\n(irrelevant results)",
    (0.0, 11.7),
    xytext=(20, 12),
    fontsize=6.3,
    color=INK,
    ha="left",
    va="center",
    arrowprops={"arrowstyle": "-", "lw": 0.5, "color": MUTED, "shrinkA": 1, "shrinkB": 3},
)
ax.text(
    101,
    22,
    "Pearson $r=0.99$\nSpearman $\\rho=0.95$",
    fontsize=6.3,
    ha="right",
    va="bottom",
    color=INK,
)
ax.set_xlim(-5, 105)
ax.set_ylim(-5, 105)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_xlabel("Live accuracy (%)")
ax.set_ylabel("Local accuracy (%)", labelpad=1)
ax.set_title("(b) Live vs. local", loc="left", y=1.09)
ax.scatter([], [], s=22, color=BLUE, label="healthy live search")
ax.scatter(
    [],
    [],
    s=22,
    facecolor="white",
    edgecolor=RED,
    linewidth=1.1,
    marker="D",
    label="degraded live search",
)
ax.legend(
    frameon=False,
    loc="upper left",
    bbox_to_anchor=(-0.03, 1.02),
    handletextpad=0.1,
    borderpad=0.1,
    labelspacing=0.25,
)

# ---- (c)
ax = axes[2]
for i, (_name, off, on) in enumerate(C[::-1]):
    col = RED if on < off else (GREEN if on > off else MUTED)
    ax.annotate(
        "",
        xy=(on, i),
        xytext=(off, i),
        zorder=2,
        arrowprops={
            "arrowstyle": "-|>,head_length=0.35,head_width=0.18",
            "lw": 1.0,
            "color": col,
            "shrinkA": 0,
            "shrinkB": 0,
        },
    )
    ax.scatter(off, i, s=16, color=INK, zorder=3, edgecolor="white", linewidth=0.4)
ax.set_yticks(range(len(C)))
ax.set_yticklabels([c[0] for c in C[::-1]])
ax.set_xlim(-4, 104)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_ylim(-0.7, len(C) - 0.3)
ax.set_xlabel("Accuracy (%)")
ax.set_title("(c) Thinking off $\\rightarrow$ on", loc="left")
ax.tick_params(axis="y", length=0)
ax.scatter([], [], s=16, color=INK, label="thinking off")
ax.plot([], [], color=RED, lw=1.0, marker=">", ms=3, label="thinking on")
ax.legend(frameon=False, loc="lower right", handletextpad=0.3, borderpad=0.1, labelspacing=0.25)

out = Path(__file__).resolve().parent.parent / "figs" / "results"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "highlights.pdf")
fig.savefig(out / "highlights.png")
