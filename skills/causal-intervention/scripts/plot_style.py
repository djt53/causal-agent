"""
Standardized-but-customizable visuals for causal-impact results.

Engine: matplotlib (pre-installed; full control for the CausalImpact 3-panel
chart). A single house style is applied via rcParams so every chart looks
consistent; every visual knob is overridable through function arguments.

Primary output: plot_causal_impact() -> the canonical 3-panel figure
  (1) observed vs. counterfactual with credible-interval band
  (2) pointwise effect
  (3) cumulative effect
"""
from __future__ import annotations

from typing import Optional

import matplotlib

matplotlib.use("Agg")  # headless sandbox
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

# ---- House style -----------------------------------------------------------
HOUSE = {
    "observed": "#1a1a1a",
    "counterfactual": "#c1440e",   # terracotta
    "band": "#c1440e",
    "band_alpha": 0.15,
    "effect": "#2166ac",           # blue
    "zero_line": "#888888",
    "intervention": "#444444",
}

_RC = {
    "figure.dpi": 130,
    "savefig.dpi": 130,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#cccccc",
    "axes.grid": True,
    "grid.color": "#ececec",
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "legend.frameon": False,
}


def apply_house_style() -> None:
    plt.rcParams.update(_RC)


def plot_causal_impact(
    result: dict,
    *,
    title: str = "Causal impact of the intervention",
    outcome_label: str = "Outcome",
    colors: Optional[dict] = None,
    annotate_effect: bool = True,
    save_path: Optional[str] = "causal_impact.png",
):
    """Render the canonical 3-panel CausalImpact chart from an estimate_impact() dict.

    All colors/labels are overridable. Returns the matplotlib Figure and, if
    save_path is given, writes a PNG (retrieve it via the Files API).
    """
    apply_house_style()
    c = {**HOUSE, **(colors or {})}

    dates = [_to_date(d) for d in result["dates"]]
    k = result["intervention_index"]
    observed = result["observed"]
    predicted = result["predicted"]
    lower, upper = result["predicted_lower"], result["predicted_upper"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(9, 9), sharex=True, gridspec_kw={"hspace": 0.18}
    )

    # Panel 1: observed vs counterfactual
    ax1.plot(dates, observed, color=c["observed"], lw=1.6, label="Observed")
    ax1.plot(dates[k:], predicted[k:], color=c["counterfactual"], lw=1.6,
             ls="--", label="Predicted (counterfactual)")
    ax1.plot(dates[:k], predicted[:k], color=c["counterfactual"], lw=1.0,
             ls="--", alpha=0.5)
    ax1.fill_between(
        dates[k:], lower[k:], upper[k:],
        color=c["band"], alpha=c["band_alpha"],
        label=f"{result['coverage_pct']}% interval",
    )
    ax1.set_title(title)
    ax1.set_ylabel(outcome_label)
    ax1.legend(loc="upper left", ncol=3, fontsize=8)

    # Panel 2: pointwise effect
    pw = result["pointwise_effect"]
    ax2.plot(dates[k:], pw, color=c["effect"], lw=1.4)
    ax2.axhline(0, color=c["zero_line"], lw=1.0, ls=":")
    ax2.set_title("Pointwise effect")
    ax2.set_ylabel("Observed − predicted")

    # Panel 3: cumulative effect
    cum = result["cumulative_effect"]
    clo, chi = result["cumulative_lower"], result["cumulative_upper"]
    ax3.plot(dates[k:], cum, color=c["effect"], lw=1.6)
    ax3.fill_between(dates[k:], clo, chi, color=c["effect"], alpha=0.12)
    ax3.axhline(0, color=c["zero_line"], lw=1.0, ls=":")
    ax3.set_title("Cumulative effect")
    ax3.set_ylabel("Cumulative")

    # Intervention marker across all panels
    inter_x = dates[k]
    for ax in (ax1, ax2, ax3):
        ax.axvline(inter_x, color=c["intervention"], lw=1.0, ls="-", alpha=0.6)
    ax1.text(inter_x, ax1.get_ylim()[1], " intervention", color=c["intervention"],
             va="top", ha="left", fontsize=8)

    if annotate_effect:
        verdict = ("effect detected" if result["significant"]
                   else "no detectable effect")
        rel = result["relative_effect"] * 100
        ax3.text(
            0.99, 0.05,
            f"avg {result['average_effect']:+.2f} ({rel:+.1f}%) · {verdict}",
            transform=ax3.transAxes, ha="right", va="bottom", fontsize=8,
            color=c["effect"],
        )

    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.autofmt_xdate(rotation=0, ha="center")

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def _to_date(s):
    import datetime as _dt
    if isinstance(s, str):
        return _dt.date.fromisoformat(s[:10])
    return s
