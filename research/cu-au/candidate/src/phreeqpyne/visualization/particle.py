"""Static vector and standalone, offline views of the same checked trajectory."""
from __future__ import annotations

import json
from pathlib import Path

from ..analysis.particle import write_table
from . import records
from .records import PHASES, COPPER, ELEMENTS, COLORS, digest, history

INK = "#20394a"
GREY = "#526878"
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.labelsize": 7.5,
    "axes.linewidth": .6, "axes.spines.right": False, "axes.spines.top": False,
    "axes.edgecolor": GREY, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK, "xtick.labelsize": 7., "ytick.labelsize": 7.,
    "xtick.major.size": 2.4, "ytick.major.size": 2.4, "pdf.fonttype": 42, "ps.fonttype": 42,
    "svg.fonttype": "none", "svg.hashsalt": "pyneral-trajectory-v1", "path.simplify": False,
    "legend.fontsize": 7., "legend.frameon": False, "legend.handlelength": 1.25,
}


def numbers(rows, key):
    import numpy as np
    return np.array([r[key] for r in rows], dtype=float)


def blocks(ax, x, rows, fields, scale=1.):
    """Stack extensive contributions, preserving signed values and missing intervals."""
    import numpy as np
    base = np.zeros(len(x))
    for phase, field in fields:
        top = base + scale*numbers(rows, field)
        ax.fill_between(x, base, top, step="post", facecolor=COLORS[phase], linewidth=0)
        ax.step(x, top, where="post", color=INK, linewidth=.33)
        base = top
    ax.set_xlim(0, x[-1])


def raster(fig, ax, bar, time, layers, *, relative):
    """Piecewise constant in accepted time and within each spherical shell."""
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    import numpy as np
    if relative:
        field, low, high = "delta_Ccp_Bn_pp", "r_R_low", "r_R_high"
        ends = [COLORS["Bn"], "#f8f7f2", "#d58a00"]
    else:
        field, low, high = "X_Hem", "inner_um", "outer_um"
        ends = ["#286599", "#f8f7f2", "#a43d27"]
    polys, values = [], []
    for x, y, shells in zip(time[:-1], time[1:], layers[:-1], strict=True):
        for row in shells:
            a, b = row[low], row[high]
            polys.append(((x,a), (y,a), (y,b), (x,b)))
            values.append(row[field])
    array = np.ma.masked_invalid(np.asarray(values, dtype=float)) * (1 if relative else 100)
    extent = max(100., float(np.max(np.abs(array.compressed()), initial=0.)))
    cmap = LinearSegmentedColormap.from_list(field, ends, N=1025)
    cmap.set_bad("#8c9ca4")
    mesh = PolyCollection(polys, array=array, cmap=cmap, norm=Normalize(-extent, extent),
                          edgecolors="none", antialiaseds=False, rasterized=len(polys) > 1000)
    ax.add_collection(mesh)
    upper = [s[-1][high] for s in layers]
    ax.step(time, upper, where="post", color=INK, lw=.8)
    ax.set(xlim=(0, time[-1]), ylim=(0, (1 if relative else 1.06)*max(upper)),
           ylabel="Relative radius, r/R(t)" if relative else "Radius (µm)")
    if relative:
        ax.set_yticks([0, .25, .5, .75, 1.])
    cb = fig.colorbar(mesh, cax=bar, orientation="horizontal", ticks=[-extent, 0., extent])
    cb.ax.tick_params(length=1.7, pad=1)
    cb.outline.set_linewidth(.4)
    return int(np.ma.getmaskarray(array).sum())


def figure(data):
    """Journal-width figure. Each chemical result is one deterministic trajectory."""
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator
    import numpy as np
    g, l = data.grain, data.layers
    unit = "d" if g[-1]["t_h"] > 48 else "h"
    x, xlabel = numbers(g, "t_"+unit), f"Time ({unit})"
    fig = Figure(figsize=(178/25.4, 176/25.4), dpi=120, facecolor="white")

    def panel(i, title, ylab, xlab):
        left, bottom = [.094, .589][i % 2], [.713, .416, .105][i//2]
        ax = fig.add_axes((left, bottom, .374, .173))
        ax.text(-.185, 1.14, "abcdef"[i], transform=ax.transAxes, weight="bold", fontsize=10)
        ax.text(0, 1.14, title, transform=ax.transAxes, weight="bold", fontsize=8.3)
        ax.set(xlabel=xlab, ylabel=ylab)
        ax.xaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 3, 4, 5, 10]))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.ticklabel_format(axis="both", style="sci", scilimits=(-2, 3), useOffset=False)
        return ax

    fig.legend(handles=[Patch(facecolor=c, label=k) for k, c in COLORS.items()],
               ncol=len(COLORS), loc="upper center", bbox_to_anchor=(.5, .998),
               columnspacing=1.7, handletextpad=.42)
    a = panel(0, "Whole-grain mineral assemblage", "Five-phase mass (%)", xlabel)
    blocks(a, x, g, [(k, k+"_wt_pct") for k in PHASES[:5]])
    a.set_ylim(0, 100)
    b = panel(1, f"Final profile at {x[-1]:g} {unit}", "Shell volume (%)", "Depth below surface (µm)")
    inward = l[-1][::-1]
    depth = [q["depth_near_um"] for q in inward] + [g[-1]["R_um"]]
    blocks(b, depth, [*inward, inward[-1]], [(k, k+"_vol_pct") for k in COLORS])
    b.set_ylim(0, 100)
    missing = 0
    for idx, title in enumerate(["Local Hem loss (%)", "Ccp − Bn (pp)"]):
        ax = panel(idx+2, title, "", xlabel)
        bar = fig.add_axes((ax.get_position().x1-.132, .621, .132, .008))
        missing += raster(fig, ax, bar, x, l, relative=bool(idx))
    peak = max(sum(q["Cu_in_"+k+"_mol"] for k in COPPER) for q in g)
    scale, mass_unit = (1.e12, "pmol") if 0 < peak < 1.e-10 else (1.e9, "nmol")
    e = panel(4, "Cu held in each solid phase", f"Cu per grain ({mass_unit})", xlabel)
    blocks(e, x, g, [(k, "Cu_in_"+k+"_mol") for k in COPPER], scale=scale)
    e.set_ylim(0., 1.06*peak*scale if peak else 1.)
    f = panel(5, "Element partitioning", "In grain solids (% of vessel)", "Whole-grain Hem loss (%)")
    progress = 100*numbers(g, "X_Hem")
    for key, symbol, color in zip(ELEMENTS, "os^x", ["#2172a0", "#9b4538", "#008371", "#5d4785"]):
        y = 100*numbers(g, key+"_fixed_fraction")
        if np.isfinite(y).any():
            f.scatter(progress, y, color=color, s=5.0, linewidths=.6, marker=symbol, label=key)
    f.set(ylim=(-3, 103))
    if np.ptp(progress) == 0:
        f.set_xlim(progress[0]-.5, progress[0]+.5)
    f.legend(loc="center right", bbox_to_anchor=(1.05, 1.21), ncol=2, columnspacing=.6,
             handletextpad=.1, facecolor="white", frameon=True, edgecolor="none", framealpha=.9)
    label = "1D spherical shells   ·   Accepted states held to the next step   ·   One uncalibrated trajectory"
    if missing:
        label += "   ·   Grey indicates missing values"
    fig.text(.5, .012, label, ha="center", color=GREY, fontsize=7)
    return fig


def publish(folder: Path, output: Path):
    from . import viewer
    import matplotlib as mpl
    data = history(folder)
    output.mkdir(parents=True, exist_ok=False)
    with mpl.rc_context(STYLE):
        fig = figure(data)
        for ext, meta in [("pdf", {"CreationDate": None, "ModDate": None}), ("svg", {"Date": None}),
                          ("png", {"Software": "Pyneral v7"})]:
            fig.savefig(output/("trajectory."+ext), dpi=600, metadata=meta)
        fig.clear()
    write_table(output/"whole_grain.csv", data.grain)
    write_table(output/"shells.csv", [s for layer in data.layers for s in layer])
    (output/"index.html").write_text(viewer.document(data), encoding="utf8", newline="\n")
    info = data.metadata
    files = {p.name: digest(p) for p in sorted(output.iterdir())}
    doc = dict(figure="Pyneral v7", series=info["series"], template=info["template_sha256"],
               database=info["database_sha256"], solver=info["solver_version"], matplotlib=mpl.__version__,
               source=info["source_manifest_sha256"], tables=data.checksums,
               code={Path(p).name: digest(Path(p)) for p in (__file__, records.__file__, viewer.__file__)},
               states=len(data.grain), shells=len(data.layers[0]), final_time_s=data.grain[-1]["t_s"],
               verification=info["verification"], basis=info["phase_basis"], calibration=info["calibration"],
               limits="Shell averages. No smoothing. Intervals show the left accepted state. "
                      "Au is a reservoir balance only. Grey heatmap cells have no defined value.",
               outputs=files)
    (output/"figure.json").write_text(json.dumps(doc, indent=2, allow_nan=False)+"\n", encoding="utf8")
    return doc
