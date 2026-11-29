"""Static PNG figures (grey first, one accent). The report draws its own charts from the CSV rows."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GREY, ACCENT = "#9aa0a6", "#1a73e8"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def make_all(out, base_rows, exc, single, torn, path, samples):
    # EAL by abuse case and loss event
    fig, ax = plt.subplots(figsize=(7, 3.6))
    labels = [f"{r['ac']} -> {r['loss']}" for r in base_rows]
    vals = [r["eal"] for r in base_rows]
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ax.barh([labels[i] for i in order], [vals[i] for i in order], color=GREY)
    ax.barh(labels[order[-1]], vals[order[-1]], color=ACCENT)
    ax.set_xlabel("Expected annual loss (SEK million)")
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_eal_by_scenario.png"), dpi=160)
    plt.close(fig)

    # loss exceedance curve
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot([r["loss_sek_m"] for r in exc], [100 * r["p_exceed"] for r in exc], color=ACCENT, marker="o")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Annual loss threshold (SEK million)")
    ax.set_ylabel("Probability of exceeding (% per year)")
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_loss_exceedance.png"), dpi=160)
    plt.close(fig)

    # defence benefit-cost ratio
    fig, ax = plt.subplots(figsize=(7, 3.8))
    rows = sorted(single, key=lambda r: r["bcr"])
    ax.barh([r["dp"] for r in rows], [r["bcr"] for r in rows], color=GREY)
    ax.axvline(1, color="black", lw=1, ls="--")
    ax.set_xlabel("3-year benefit / 3-year cost (single package)")
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_defence_bcr.png"), dpi=160)
    plt.close(fig)

    # tornado (top 12)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    top = torn[:12][::-1]
    ax.barh([t["param"] for t in top], [t["swing"] for t in top], color=GREY)
    ax.set_xlabel("Swing in baseline EAL (SEK million)")
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_tornado.png"), dpi=160)
    plt.close(fig)

    # greedy path
    fig, ax = plt.subplots(figsize=(7, 3.8))
    base_eal = sum(r["eal"] for r in base_rows)
    ax.plot([0] + [r["cum_tco3"] for r in path], [base_eal] + [r["eal_steady"] for r in path], color=ACCENT, marker="o")
    for r in path:
        ax.annotate(r["added"], (r["cum_tco3"], r["eal_steady"]), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_xlabel("Cumulative 3-year cost (SEK million)")
    ax.set_ylabel("Steady-state EAL (SEK million/year)")
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_greedy_path.png"), dpi=160)
    plt.close(fig)
