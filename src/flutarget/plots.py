"""Static figures (PNG) for the README and results summary.

Style rules: thin marks, hairline grid, values labeled directly, text in ink colors (never
the series color), bars start at zero, and a fixed colorblind-checked color order
(blue, orange, aqua, yellow) with gray for the reference.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
MUTED = "#b9b9b9"
SURFACE = "#ffffff"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
DPI = 200

RULE_NAMES = {
    "untargeted": "No targeting\n(adults chosen at random)",
    "least_vaccinated": "Least likely to be vaccinated first\n(prediction model)",
    "age65_first": "Age 65 and older first",
    "priority_groups": "Age 65+ or a chronic condition first",
    "highest_risk": "Highest hospitalization risk first\n(age and number of conditions)",
    "expected_benefit": "Risk x predicted chance of being\nunvaccinated (adds the model)",
    "registry": "Risk x known vaccination status\n(needs complete records)",
}
RULE_SHORT = {
    "untargeted": "No targeting", "least_vaccinated": "Least-vaccinated first",
    "age65_first": "Age 65+ first", "priority_groups": "Age 65+ or chronic condition",
    "highest_risk": "Highest risk first", "expected_benefit": "Risk x predicted unvaccinated",
    "registry": "Risk x known status",
}
RULE_COLOR = {"untargeted": MUTED, "registry": AQUA}

def _style() -> None:
    have = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Inter", "Helvetica Neue", "Arial", "DejaVu Sans") if f in have), "sans-serif")
    plt.rcParams.update({
        "font.family": family, "font.size": 9.5, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.linewidth": 0.75,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8.5, "ytick.labelsize": 9.5,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "grid.color": GRID, "grid.linewidth": 0.75, "grid.linestyle": "-",
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "legend.frameon": False,
    })


def _axes_size_pts(fig, ax):
    box = ax.get_position()
    w_in, h_in = fig.get_size_inches()
    return box.width * w_in * 72, box.height * h_in * 72


def _barh(fig, ax, y, value, color, thick_pts=11, radius_pts=3.0, x0=0.0):
    """Horizontal bar: square at the baseline, rounded at the data end.
    Call after the axis limits are final."""
    w_pts, h_pts = _axes_size_pts(fig, ax)
    xr = ax.get_xlim()[1] - ax.get_xlim()[0]
    yr = abs(ax.get_ylim()[1] - ax.get_ylim()[0])
    h = thick_pts * yr / h_pts
    rx, ry = radius_pts * xr / w_pts, radius_pts * yr / h_pts
    width = value - x0
    if width <= 0:
        return h
    if width > 2 * rx:
        ax.add_patch(Rectangle((x0, y - h / 2), width - rx, h, color=color, lw=0, zorder=3))
        ax.add_patch(FancyBboxPatch((x0 + rx, y - h / 2 + ry), width - 2 * rx, h - 2 * ry,
                                    boxstyle=f"round,pad={rx},rounding_size={rx}", mutation_aspect=ry / rx,
                                    color=color, lw=0, zorder=3))
    else:
        ax.add_patch(Rectangle((x0, y - h / 2), width, h, color=color, lw=0, zorder=3))
    return h


def _title(fig, title, subtitle, x=0.035, y=0.955):
    fig.text(x, y, title, fontsize=13, fontweight="semibold", color=INK, va="top")
    fig.text(x, y - 0.058, subtitle, fontsize=9.5, color=INK2, va="top")


def _source(fig, text, x=0.035):
    _fit(fig, fig.text(x, 0.022, text, fontsize=7.8, color=INK2, va="bottom"))


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return Path(path)




def _fit(fig, text, right=0.985, smallest=7.0):
    """Shrink a line of figure text until it fits the canvas (fonts differ between machines)."""
    renderer = fig.canvas.get_renderer()
    width = fig.canvas.get_width_height()[0]
    while text.get_window_extent(renderer).x1 > right * width and text.get_fontsize() > smallest:
        text.set_fontsize(text.get_fontsize() - 0.25)
    return text.get_fontsize()


def _heading(fig, title: str, subtitle: str, x=0.035, top=0.968, size=12.5, sub=9.3):
    """Multi-line title with a subtitle under it; returns the y where the text block ends."""
    head = fig.text(x, top, title, fontsize=size, fontweight="semibold", color=INK, va="top", linespacing=1.25)
    size = _fit(fig, head)
    h = fig.get_size_inches()[1] * 72
    y_sub = top - (title.count("\n") + 1) * size * 1.45 / h - 0.012
    under = fig.text(x, y_sub, subtitle, fontsize=sub, color=INK2, va="top", linespacing=1.3)
    sub = _fit(fig, under)
    return y_sub - (subtitle.count("\n") + 1) * sub * 1.3 / h


def _spread(values, min_gap):
    """Label positions for values, pushed apart to at least min_gap, centered on the group."""
    order = np.argsort(values)
    pos = np.array(values, dtype=float)[order]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + min_gap)
    shift = (np.array(values, dtype=float)[order] - pos).mean()
    out = np.empty(len(pos))
    out[order] = pos + shift
    return out


def _legend(ax, entries, x=0.0, y=1.045, gap=0.02):
    """One-row legend of (label, color, filled) above an axis; text stays in ink."""
    handles = [Line2D([], [], marker="o", ls="", ms=6.5, mfc=(c if filled else SURFACE), mec=c, mew=1.4)
               for _, c, filled in entries]
    ax.legend(handles, [e[0] for e in entries], loc="lower left", bbox_to_anchor=(x, y), ncol=len(entries),
              fontsize=8.3, handletextpad=0.2, columnspacing=1.3, borderaxespad=0, labelcolor=INK)


RULE_ORDER = ["untargeted", "least_vaccinated", "age65_first", "priority_groups", "highest_risk",
              "expected_benefit", "registry"]


def fig_rules(base: pd.DataFrame, unc: pd.DataFrame, title, subtitle, source, path) -> Path:
    """Hospital stays prevented by each rule relative to no targeting, with uncertainty intervals."""
    _style()
    b, u = base.set_index("policy"), unc.set_index("policy")
    fig = plt.figure(figsize=(7.8, 5.3))
    _heading(fig, title, subtitle)
    ax = fig.add_axes([0.375, 0.155, 0.41, 0.59])
    top = float(np.ceil(max(u.loc[RULE_ORDER, "relative_to_untargeted_hi"].max(),
                            b.loc[RULE_ORDER, "relative_to_untargeted"].max())))
    ax.set_xlim(0, top)
    ax.set_ylim(len(RULE_ORDER) - 0.5, -0.5)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.axvline(1, color=INK2, lw=0.9, zorder=2)
    for i, p in enumerate(RULE_ORDER):
        v = b.loc[p, "relative_to_untargeted"]
        _barh(fig, ax, i, v, RULE_COLOR.get(p, BLUE), thick_pts=13)
        if p != "untargeted":
            ax.plot([u.loc[p, "relative_to_untargeted_lo"], u.loc[p, "relative_to_untargeted_hi"]], [i, i],
                    color=INK, lw=1.1, zorder=5, solid_capstyle="butt")
        ax.text(1.035, i - 0.13, f"{v:.1f}x", transform=ax.get_yaxis_transform(), fontsize=10.5,
                fontweight="semibold", va="center")
        ax.text(1.035, i + 0.25, f"{b.loc[p, 'hosp_averted_per_100k_contacts']:.1f} per 100,000 contacts",
                transform=ax.get_yaxis_transform(), fontsize=7.6, color=INK2, va="center")
    ax.set_yticks(range(len(RULE_ORDER)))
    ax.set_yticklabels([RULE_NAMES[p] for p in RULE_ORDER], fontsize=8.8, linespacing=1.2, color=INK)
    ax.set_xticks(np.arange(0, top + 1))
    ax.set_xticklabels([f"{int(t)}x" for t in np.arange(0, top + 1)])
    ax.set_xlabel("Hospital stays prevented, relative to no targeting", fontsize=8.8, labelpad=6)
    _source(fig, source)
    return _save(fig, path)


def fig_why(age: pd.DataFrame, title, subtitle, source, path) -> Path:
    """Three small panels by age: who is unvaccinated, what a vaccination prevents, what a contact prevents."""
    _style()
    fig = plt.figure(figsize=(7.8, 4.1))
    _heading(fig, title, subtitle)
    panels = [("share_unvaccinated", 100.0, "{:.0f}%", "Not vaccinated in the\npast 12 months"),
              ("hosp_prevented_per_100k_vaccinations", 1.0, "{:.0f}", "Hospital stays prevented per\n100,000 newly vaccinated"),
              ("hosp_prevented_per_100k_contacts_text", 1.0, "{:.1f}", "Hospital stays prevented per\n100,000 contacted (text reminder)")]
    n = len(age)
    for j, (column, scale, fmt, head) in enumerate(panels):
        ax = fig.add_axes([0.105 + j * 0.305, 0.115, 0.215, 0.47])
        values = age[column].to_numpy() * scale
        ax.set_xlim(0, values.max() * 1.02)
        ax.set_ylim(n - 0.5, -0.5)
        for i, v in enumerate(values):
            _barh(fig, ax, i, v, BLUE, thick_pts=14)
            ax.text(v + values.max() * 0.03, i, fmt.format(v), fontsize=9.5, va="center")
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_yticks(range(n))
        ax.set_yticklabels(age["age_band"] if j == 0 else [""] * n, color=INK)
        ax.text(0, 1.07, head, transform=ax.transAxes, fontsize=8.6, color=INK, va="bottom", linespacing=1.25)
    fig.text(0.035, 0.115 + 0.47 + 0.035, "Age", fontsize=8.6, color=INK2, va="bottom")
    _source(fig, source)
    return _save(fig, path)


def fig_tradeoff(base: pd.DataFrame, title, subtitle, source, path) -> Path:
    """New vaccinations versus hospital stays prevented, one point per rule."""
    _style()
    b = base.set_index("policy")
    fig = plt.figure(figsize=(7.6, 5.4))
    _heading(fig, title, subtitle)
    ax = fig.add_axes([0.095, 0.155, 0.86, 0.645])
    x, y = b["new_vaccinations_per_100k_contacts"], b["hosp_averted_per_100k_contacts"]
    ax.set_xlim(0, x.max() * 1.1)
    ax.set_ylim(0, y.max() * 1.14)
    ax.grid(True)
    ax.set_axisbelow(True)
    place = {"untargeted": (10, 0, "left", "center"), "least_vaccinated": (-11, 0, "right", "center"),
             "age65_first": (-10, 2, "right", "center"), "priority_groups": (10, -2, "left", "center"),
             "highest_risk": (-10, -2, "right", "center"), "expected_benefit": (10, 4, "left", "center"),
             "registry": (-11, 0, "right", "center")}
    for p in RULE_ORDER:
        ax.scatter(x[p], y[p], s=85, color=RULE_COLOR.get(p, BLUE), edgecolor=SURFACE, linewidth=1.6, zorder=3)
        dx, dy, ha, va = place[p]
        ax.annotate(RULE_SHORT[p], (x[p], y[p]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                    fontsize=9, color=INK)
    ax.set_xlabel("New vaccinations per 100,000 adults contacted", fontsize=9, labelpad=6)
    ax.set_ylabel("Hospital stays prevented per 100,000 adults contacted", fontsize=9, labelpad=6)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    _source(fig, source)
    return _save(fig, path)


def fig_curves(curves: pd.DataFrame, title, subtitle, source, path) -> Path:
    """Cumulative hospital stays prevented as more adults are contacted."""
    _style()
    colors = {"registry": AQUA, "highest_risk": BLUE, "age65_first": ORANGE, "least_vaccinated": YELLOW,
              "untargeted": MUTED}
    fig = plt.figure(figsize=(7.8, 4.9))
    _heading(fig, title, subtitle)
    ax = fig.add_axes([0.085, 0.155, 0.665, 0.60])
    ends = {}
    for p, color in colors.items():
        c = curves[curves["policy"] == p]
        ax.plot(100 * c["share_contacted"], c["hosp_averted_per_100k_adults_text"], color=color, lw=2,
                solid_capstyle="round", zorder=3)
        ends[p] = float(c["hosp_averted_per_100k_adults_text"].iloc[-1])
    ymax = max(ends.values()) * 1.08
    ax.set_xlim(0, 50)
    ax.set_ylim(0, ymax)
    ax.grid(True)
    ax.set_axisbelow(True)
    spots = _spread(list(ends.values()), ymax * 0.062)
    for (p, v), s in zip(ends.items(), spots):
        ax.text(51, s, RULE_SHORT[p], fontsize=8.8, va="center", color=INK)
    ax.set_xticks(range(0, 51, 10))
    ax.set_xticklabels([f"{t}%" for t in range(0, 51, 10)])
    ax.set_xlabel("Share of adults contacted", fontsize=9, labelpad=6)
    ax.set_ylabel("Hospital stays prevented per 100,000 adults", fontsize=9, labelpad=6)
    _source(fig, source)
    return _save(fig, path)


def fig_states(by_state: pd.DataFrame, meta: pd.DataFrame, featured: str, title, subtitle, source, path) -> Path:
    """State-by-state discrimination and calibration of the out-of-state model."""
    _style()
    s = by_state.sort_values("oe_ratio").reset_index(drop=True)
    m = meta.set_index("measure")
    n = len(s)
    fig = plt.figure(figsize=(7.8, 9.4))
    _heading(fig, title, subtitle)
    panels = [("c_statistic", "c_lo", "c_hi", "Ranking: C-statistic", 0.095),
              ("oe_ratio", "oe_lo", "oe_hi", "Calibration: observed / predicted share unvaccinated", 0.565)]
    for column, lo, hi, head, left in panels:
        ax = fig.add_axes([left, 0.07, 0.395, 0.765])
        ax.set_ylim(n - 0.4, -0.6)
        ax.axvspan(m.loc[column, "prediction_lo"], m.loc[column, "prediction_hi"], color="#eef4fc", zorder=0)
        ax.axvline(m.loc[column, "pooled"], color=INK2, lw=0.9, zorder=1)
        if column == "oe_ratio":
            ax.axvline(1, color=AXIS, lw=0.9, ls=(0, (3, 2)), zorder=1)
        for i, r in s.iterrows():
            star = r["abbr"] == featured
            ax.plot([r[lo], r[hi]], [i, i], color=INK if star else INK2, lw=1.3 if star else 0.8, zorder=2)
            ax.scatter(r[column], i, s=46 if star else 20, color=ORANGE if star else BLUE,
                       edgecolor=SURFACE, linewidth=0.8, zorder=3)
        ax.set_yticks(range(n))
        if left < 0.3:
            labels = ax.set_yticklabels(s["abbr"], fontsize=7.6, color=INK)
            for lab, abbr in zip(labels, s["abbr"]):
                if abbr == featured:
                    lab.set_fontweight("bold")
        else:
            ax.set_yticklabels([""] * n)
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.text(0, 1.012, head, transform=ax.transAxes, fontsize=8.8, color=INK, va="bottom")
        if column == "c_statistic":
            ticks = np.arange(0.60, 0.76, 0.05)
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{t:.2f}" for t in ticks])
    _source(fig, source)
    return _save(fig, path)


def fig_featured_state(cal: pd.DataFrame, curve: pd.DataFrame, learn: pd.DataFrame, title, subtitle, source,
                       path) -> Path:
    """Left: calibration of the national model in the state. Right: local versus national models."""
    _style()
    fig = plt.figure(figsize=(7.8, 4.7))
    _heading(fig, title, subtitle)
    ax = fig.add_axes([0.085, 0.16, 0.335, 0.52])
    lo = np.floor(min(cal["predicted"].min(), cal["lo"].min()) * 10) * 10
    ax.plot([lo, 100], [lo, 100], color=AXIS, lw=1.0, zorder=1)
    ax.plot(100 * curve["predicted"], 100 * curve["observed_smooth"], color=BLUE, lw=2, zorder=2)
    for _, r in cal.iterrows():
        ax.plot([100 * r["predicted"]] * 2, [100 * r["lo"], 100 * r["hi"]], color=INK2, lw=0.8, zorder=3)
    ax.scatter(100 * cal["predicted"], 100 * cal["observed"], s=34, color=BLUE, edgecolor=SURFACE,
               linewidth=1.0, zorder=4)
    ax.set_xlim(lo, 100)
    ax.set_ylim(lo, 100)
    ax.grid(True)
    ax.set_axisbelow(True)
    ticks = np.arange(lo, 101, 20)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([f"{int(t)}%" for t in ticks])
    ax.set_yticklabels([""] + [f"{int(t)}%" for t in ticks[1:]])      # the corner is labeled once
    ax.set_xlabel("Predicted share unvaccinated", fontsize=8.8, labelpad=5)
    ax.set_ylabel("Observed share unvaccinated", fontsize=8.8, labelpad=5)
    ax.text(0, 1.03, "National model, tenths of predicted risk", transform=ax.transAxes, fontsize=8.8, va="bottom")

    ax2 = fig.add_axes([0.535, 0.16, 0.255, 0.52])
    colors = {"local": ORANGE, "national": MUTED, "recalibrated": BLUE}
    names = {"local": "State-only model", "national": "National model", "recalibrated": "National, recalibrated"}
    ends = {}
    for key, color in colors.items():
        c = learn[learn["model"] == key].sort_values("local_interviews")
        ax2.plot(c["local_interviews"], c["log_loss_mean"], color=color, lw=2, marker="o", ms=5,
                 mec=SURFACE, mew=1.0, zorder=3)
        ends[key] = float(c["log_loss_mean"].iloc[-1])
    span = learn["log_loss_mean"].max() - learn["log_loss_mean"].min()
    spots = _spread(list(ends.values()), span * 0.075)
    xmax = learn["local_interviews"].max()
    for (key, _), spot in zip(ends.items(), spots):
        ax2.text(xmax * 1.045, spot, names[key], fontsize=8.6, va="center")
    ax2.set_xlim(0, xmax * 1.02)
    ax2.grid(True)
    ax2.set_axisbelow(True)
    ax2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax2.set_xlabel("Local interviews used", fontsize=8.8, labelpad=5)
    ax2.set_ylabel("Prediction error (log loss; lower is better)", fontsize=8.8, labelpad=5)
    ax2.text(0, 1.03, "Error on held-out local adults (axis starts above zero)", transform=ax2.transAxes, fontsize=8.8, va="bottom")
    _source(fig, source)
    return _save(fig, path)


def fig_state_budget(base: pd.DataFrame, unc: pd.DataFrame, panels, title, subtitle, source, path) -> Path:
    """Hospital stays prevented by a fixed number of contacts in the featured state."""
    _style()
    fig = plt.figure(figsize=(7.8, 5.2))
    _heading(fig, title, subtitle)
    for j, (scenario, head) in enumerate(panels):
        b = base[base["outreach"] == scenario].set_index("policy")
        u = unc[unc["outreach"] == scenario].set_index("policy")
        ax = fig.add_axes([0.335 + j * 0.335, 0.155, 0.235, 0.53])
        top = u.loc[RULE_ORDER, "hosp_averted_hi"].max() * 1.03
        ax.set_xlim(0, top)
        ax.set_ylim(len(RULE_ORDER) - 0.5, -0.5)
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        for i, p in enumerate(RULE_ORDER):
            v = b.loc[p, "hosp_averted"]
            _barh(fig, ax, i, v, RULE_COLOR.get(p, BLUE), thick_pts=12)
            ax.plot([u.loc[p, "hosp_averted_lo"], u.loc[p, "hosp_averted_hi"]], [i, i], color=INK, lw=1.0,
                    zorder=5, solid_capstyle="butt")
            ax.text(1.04, i, f"{v:,.0f}", transform=ax.get_yaxis_transform(), fontsize=10, fontweight="semibold",
                    va="center")
        ax.set_yticks(range(len(RULE_ORDER)))
        ax.set_yticklabels([RULE_NAMES[p] for p in RULE_ORDER] if j == 0 else [""] * len(RULE_ORDER),
                           fontsize=8.6, linespacing=1.2, color=INK)
        ax.text(0, 1.03, head, transform=ax.transAxes, fontsize=8.8, va="bottom", linespacing=1.25)
        ax.set_xlabel("Hospital stays prevented", fontsize=8.6, labelpad=5)
    _source(fig, source)
    return _save(fig, path)


REACH_ROWS = [("Age 65 and older", "age_band", [2, 3]), ("Income under $35,000", "income3", [1]),
              ("Rural county", "urban", [2]), ("Uninsured", "insurance", [6]),
              ("Black, non-Hispanic", "raceeth", [2]), ("Hispanic", "raceeth", [5]),
              ("Asian, non-Hispanic", "raceeth", [3])]


def fig_reach(dist: pd.DataFrame, regions, title, subtitle, source, path) -> Path:
    """Share of adults versus share of contacts under two rules, by population group."""
    _style()
    fig = plt.figure(figsize=(7.8, 4.9))
    _heading(fig, title, subtitle)
    entries = [("Share of all adults", INK, False), ("Share of contacts: highest risk first", BLUE, True),
               ("Share of contacts: least-vaccinated first", ORANGE, True)]
    for j, region in enumerate(regions):
        d = dist[dist["region"] == region]
        ax = fig.add_axes([0.245 + j * 0.385, 0.125, 0.33, 0.535])
        ax.set_xlim(0, 100)
        ax.set_ylim(len(REACH_ROWS) - 0.5, -0.5)
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        for i, (_, group, levels) in enumerate(REACH_ROWS):
            g = d[(d["group"] == group) & d["level"].isin(levels)]
            adults = 100 * g[g["policy"] == "untargeted"]["share_of_adults"].sum()
            risk = 100 * g[g["policy"] == "highest_risk"]["share_of_contacts"].sum()
            least = 100 * g[g["policy"] == "least_vaccinated"]["share_of_contacts"].sum()
            ax.plot([min(adults, risk, least), max(adults, risk, least)], [i, i], color=GRID, lw=2.2, zorder=1)
            ax.scatter(least, i, s=52, color=ORANGE, edgecolor=SURFACE, linewidth=1.2, zorder=3)
            ax.scatter(risk, i, s=52, color=BLUE, edgecolor=SURFACE, linewidth=1.2, zorder=4)
            ax.scatter(adults, i, s=62, facecolor="none", edgecolor=INK, linewidth=1.3, zorder=5)
        ax.set_yticks(range(len(REACH_ROWS)))
        ax.set_yticklabels([r[0] for r in REACH_ROWS] if j == 0 else [""] * len(REACH_ROWS), fontsize=8.8,
                           color=INK)
        ax.set_xticks(range(0, 101, 25))
        ax.set_xticklabels([f"{t}%" for t in range(0, 101, 25)])
        ax.text(0, 1.03, region, transform=ax.transAxes, fontsize=9, fontweight="semibold", va="bottom")
        if j == 0:
            _legend(ax, entries, x=-0.62, y=1.13)
    _source(fig, source)
    return _save(fig, path)


def fig_seasons(scen: pd.DataFrame, title, subtitle, source, path) -> Path:
    """Each rule relative to no targeting, season by season."""
    _style()
    rows = scen[scen["scenario"].str.startswith("season_") | (scen["scenario"] == "base")]
    order = ["base"] + sorted(k for k in rows["scenario"].unique() if k != "base")
    marks = [("least_vaccinated", "Least-vaccinated first", ORANGE), ("age65_first", "Age 65+ first", YELLOW),
             ("highest_risk", "Highest risk first", BLUE), ("registry", "Risk x known status", AQUA)]
    fig = plt.figure(figsize=(7.8, 5.2))
    _heading(fig, title, subtitle)
    ax = fig.add_axes([0.255, 0.15, 0.705, 0.585])
    table = rows.pivot(index="scenario", columns="policy", values="relative_to_untargeted")
    ax.set_xlim(0, float(np.ceil(table[[m[0] for m in marks]].to_numpy().max())))
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.axvline(1, color=INK2, lw=0.9, zorder=2)
    for i, key in enumerate(order):
        for policy, _, color in marks:
            ax.scatter(table.loc[key, policy], i, s=56, color=color, edgecolor=SURFACE, linewidth=1.2, zorder=3)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(["Average season (base case)"] + [k.replace("season_", "") for k in order[1:]],
                       fontsize=8.8, color=INK)
    ticks = np.arange(0, ax.get_xlim()[1] + 1)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{int(t)}x" for t in ticks])
    ax.set_xlabel("Hospital stays prevented, relative to no targeting", fontsize=8.8, labelpad=6)
    _legend(ax, [(name, color, True) for _, name, color in marks], x=-0.02, y=1.035)
    _source(fig, source)
    return _save(fig, path)
