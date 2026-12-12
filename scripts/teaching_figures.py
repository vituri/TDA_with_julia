#!/usr/bin/env python3
"""Rebuild the book's small, deterministic teaching diagrams.

Run from any directory with Python 3, numpy and matplotlib installed:
    python3 scripts/teaching_figures.py
SVGs are committed so rendering the book does not require Python packages.
Use --preview-dir /tmp/tda-figures to also write inspection PNGs.
"""
from pathlib import Path
import argparse
import math
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, Rectangle, ConnectionPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "images" / "teaching"
BLUE, ORANGE, TEAL = "#2563a6", "#bd5b16", "#167d8d"
INK, MUTED, LIGHT = "#193247", "#526675", "#e7edf2"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#91a4b2", "svg.fonttype": "none",
    "svg.hashsalt": "juliatda-teaching-figures", "figure.facecolor": "white",
    "savefig.facecolor": "white",
})
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--preview-dir", type=Path)
ARGS = parser.parse_args()
OUT.mkdir(parents=True, exist_ok=True)
if ARGS.preview_dir:
    ARGS.preview_dir.mkdir(parents=True, exist_ok=True)


def save(fig, name, title, description):
    """Keep accessible SVG text and deterministic metadata."""
    path = OUT / f"{name}.svg"
    fig.savefig(path, bbox_inches="tight", pad_inches=.2,
                metadata={"Date": None, "Title": title, "Description": description})
    tree = ET.parse(path)
    root = tree.getroot()
    ns = "http://www.w3.org/2000/svg"
    ET.register_namespace("", ns)
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    title_el = ET.Element(f"{{{ns}}}title", {"id": f"{name}-title"})
    title_el.text = title
    desc_el = ET.Element(f"{{{ns}}}desc", {"id": f"{name}-desc"})
    desc_el.text = description
    root.insert(0, title_el)
    root.insert(1, desc_el)
    root.set("role", "img")
    root.set("aria-labelledby", f"{name}-title {name}-desc")
    tree.write(path, encoding="utf-8", xml_declaration=True)
    if ARGS.preview_dir:
        fig.savefig(ARGS.preview_dir / f"{name}.png", dpi=140, bbox_inches="tight", pad_inches=.2)
    plt.close(fig)
    print(path.relative_to(ROOT))


def panels(rows=1, cols=2, height=4.0):
    fig, axes = plt.subplots(rows, cols, figsize=(10, height * rows), squeeze=False)
    fig.subplots_adjust(left=.06, right=.97, bottom=.08, top=.9, wspace=.28, hspace=.5)
    return fig, list(axes.flat)


def blank(ax, title):
    ax.set(xlim=(-.25, 1.25), ylim=(-.42, 1.28), aspect="equal")
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=14, weight="bold", color=INK, pad=12)


TRI = np.array([[0., 0.], [1., 0.], [.5, .86]])
SQUARE = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])


def complex_plot(ax, points=TRI, edges=(), faces=(), color=BLUE, labels=None):
    for face in faces:
        ax.add_patch(Polygon(points[list(face)], facecolor=TEAL, alpha=.18, edgecolor="none"))
    for i, j in edges:
        ax.plot(*points[[i, j]].T, color=color, lw=3, zorder=2)
    ax.scatter(*points.T, s=65, color=INK, zorder=3)
    for (x, y), label in zip(points, labels or list("abcd")[:len(points)]):
        ax.text(x, y - .09 if y < .5 else y + .08, label,
                ha="center", va="top" if y < .5 else "bottom", fontsize=14)


def note(ax, s):
    ax.text(.5, -.32, s, ha="center", va="center", fontsize=12, linespacing=1.5)


def simplices():
    fig, axes = panels(2, 2, 3.6)
    configurations = [([], [], "1  Three vertices", "No edges: three components"),
                      ([(0, 1), (1, 2)], [], "2  Two edges", "One connected path"),
                      ([(0, 1), (1, 2), (2, 0)], [], "3  Three edges", "A loop; the interior is absent"),
                      ([(0, 1), (1, 2), (2, 0)], [(0, 1, 2)], "4  Add the 2-simplex", "The loop now has a filling")]
    for ax, (edges, faces, title, text) in zip(axes, configurations):
        blank(ax, title)
        complex_plot(ax, edges=edges, faces=faces)
        note(ax, text)
    save(fig, "simplices", "Vertices, edges, and a filled triangle",
         "Four abstract complexes on a,b,c: points; a path; an unfilled triangular loop; a filled triangle. These are illustrative choices, not successive Rips levels of an equilateral triangle.")


def homology():
    fig, axes = panels(2, 2, 3.8)
    for ax, title in zip(axes, ["1  An open chain", "2  Close the chain", "3  Supply a filling", "4  Shared edges cancel"]):
        blank(ax, title)
    complex_plot(axes[0], edges=[(0, 1), (1, 2)])
    axes[0].scatter(*TRI[[0, 2]].T, s=160, facecolors="none", edgecolors=ORANGE, lw=2, zorder=4)
    note(axes[0], "$u=ab+bc$;  $\\partial u=a+c$")
    complex_plot(axes[1], edges=[(0, 1), (1, 2), (2, 0)], color=ORANGE)
    note(axes[1], "$z=ab+bc+ca$;  $\\partial z=0$\nNo face here: $z$ is not a boundary")
    complex_plot(axes[2], edges=[(0, 1), (1, 2), (2, 0)], faces=[(0, 1, 2)], color=ORANGE)
    note(axes[2], "$z=\\partial(abc)$\nSame edge chain; now a boundary")
    complex_plot(axes[3], SQUARE, [(0, 1), (1, 2), (2, 3), (3, 0)], [(0, 1, 2), (0, 2, 3)], color=ORANGE)
    axes[3].plot([0, 1], [0, 1], color=MUTED, ls="--", lw=2)
    axes[3].text(.5, .43, "$ac+ac=0$", rotation=45, ha="center", fontsize=11,
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
    note(axes[3], "$\\partial(abc+acd)=ab+bc+cd+da$")
    save(fig, "cycles-boundaries", "Cycles and boundaries over F2",
         "An open two-edge chain has two boundary vertices. Closing the third edge gives a cycle. Adding a filled face makes that cycle a boundary. Two filled square triangles cancel their shared diagonal modulo two.")


def nerves():
    fig, axes = panels(height=4.7)
    for ax, title, memberships, filled in zip(axes,
            ["Pairwise overlap only", "One common observation"],
            ["A={1,2}   B={2,3}   C={1,3}", "A={1,2}   B={2,3}   C={2,4}"], [False, True]):
        blank(ax, title)
        complex_plot(ax, edges=[(0, 1), (1, 2), (2, 0)],
                     faces=[(0, 1, 2)] if filled else [], labels=["A", "B", "C"])
        for x, y, label in [(.5, -.09, "2"), (.84, .46, "2" if filled else "3"), (.16, .46, "2" if filled else "1")]:
            ax.text(x, y, label, ha="center", color=ORANGE,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
        ax.text(.5, 1.16, memberships, ha="center", fontsize=11)
        note(ax, "Triple intersection: {2}\nFull nerve includes a filling" if filled else
             "Triple intersection: empty\nFull nerve has an unfilled loop")
    save(fig, "nerve-witnesses", "Identical overlap graphs, different nerves",
         "Numbers on edges identify observations in both endpoint sets. Left: different witnesses for the three pairs, with empty triple intersection. Right: observation 2 is in all three sets and supplies the triangular filling.")


def mapper():
    fig = plt.figure(figsize=(10, 8.0))
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1.8, 1], hspace=.55,
                         left=.12, right=.94, top=.94, bottom=.07)
    a, b, c = [fig.add_subplot(gs[i]) for i in range(3)]
    positions = np.arange(4)
    for ax in [a, b, c]:
        ax.set_xlim(-.35, 3.35)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.set_yticks([])
    a.set_title("1  Filter the observations: f(x) = x", loc="left", weight="bold")
    a.scatter(positions, np.zeros(4), c=INK, s=65)
    a.set(ylim=(-.3, .6), xticks=positions, xlabel="Position = filter value")
    for x, label in enumerate("abcd"):
        a.text(x, .12, label, ha="center", fontsize=14)
    b.set_title("2  Cover the filter range; cluster each pullback", loc="left", weight="bold")
    for y, (lo, hi), members, color, name in zip([2, 1, 0], [(0, 1.5), (.5, 2.5), (1.5, 3)],
            [[0, 1], [1, 2], [2, 3]], [BLUE, TEAL, ORANGE], "ABC"):
        b.plot([lo, hi], [y, y], color=color, lw=20, alpha=.17, solid_capstyle="butt")
        b.plot([lo, hi], [y, y], "|", color=color, ms=24)
        b.scatter(members, [y] * 2, color=color, s=70, zorder=4)
        for x in members:
            b.text(x, y + .19, "abcd"[x], ha="center", fontsize=13)
        b.text(-.2, y, name, ha="right", va="center", color=color, weight="bold", fontsize=14)
    b.set(ylim=(-.5, 2.7), xticks=positions)
    b.set_xlabel("Local radius 1.1 joins each adjacent pair; one node per row.", labelpad=10, fontsize=12)
    c.set_title("3  Join nodes that share observations", loc="left", weight="bold")
    c.axis("off")
    c.plot([.2, 1.5, 2.8], [0, 0, 0], color=MUTED, lw=2)
    for x, color, label in zip([.2, 1.5, 2.8], [BLUE, TEAL, ORANGE], ["A = {a,b}", "B = {b,c}", "C = {c,d}"]):
        c.scatter([x], [0], color=color, s=240, zorder=3)
        c.text(x, -.15, label, ha="center", fontsize=13)
    c.text(.85, .12, "shared b", ha="center", color=MUTED)
    c.text(2.15, .12, "shared c", ha="center", color=MUTED)
    c.set_ylim(-.35, .4)
    save(fig, "mapper-steps", "Four observations through Mapper",
         "The observations a,b,c,d have filter values 0,1,2,3. Three intervals pull back to ab,bc,cd. Radius 1.1 connects each pair. The resulting three nodes form A-B-C, with edges witnessed by b and c. Four observations make six memberships.")


def representations():
    fig, axes = panels(3, 2, 3.25)
    a, b, c, d, e, f = axes
    for ax, title in zip(axes, ["1  Barcode", "2  Birth–death diagram", "3  Betti curve", "4  Landscape layers", "5  Birth–persistence coordinates", "6  Persistence image"]):
        ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=12)
    for y, (birth, death), color in zip([2, 1], [(1, 5), (2, 4)], [BLUE, ORANGE]):
        a.plot([birth, death], [y, y], color=color, lw=4)
        a.scatter(birth, y, color=color, zorder=4)
        a.scatter(death, y, facecolors="white", edgecolors=color, zorder=4)
    a.set(xlim=(0, 6), ylim=(.5, 2.5), yticks=[1, 2], yticklabels=["[2,4)", "[1,5)"], xlabel="Scale t")
    b.plot([0, 6], [0, 6], color=MUTED, ls="--", lw=1)
    for birth, death, color in [(1, 5, BLUE), (2, 4, ORANGE)]:
        b.scatter(birth, death, color=color, s=60)
        b.annotate(f"({birth},{death})", (birth, death), xytext=(8, 0), textcoords="offset points", va="center")
    b.set(xlim=(0, 6), ylim=(0, 6), xlabel="Birth", ylabel="Death")
    c.step([0, 1, 2, 4, 5, 6], [0, 1, 2, 1, 0, 0], where="post", color=TEAL, lw=2.5)
    for x, old, new in [(1, 0, 1), (2, 1, 2), (4, 2, 1), (5, 1, 0)]:
        c.scatter(x, old, facecolor="white", edgecolor=TEAL, zorder=4)
        c.scatter(x, new, color=TEAL, zorder=5)
    c.set(xlim=(0, 6), ylim=(-.15, 2.6), xlabel="Scale t", ylabel="Alive intervals", yticks=[0, 1, 2])
    t = np.linspace(0, 6, 601)
    tent1 = np.maximum(0, np.minimum(t - 1, 5 - t))
    tent2 = np.maximum(0, np.minimum(t - 2, 4 - t))
    d.plot(t, tent1, color=BLUE, lw=2.5, label="First layer")
    d.plot(t, tent2, color=ORANGE, lw=2.5, ls="--", label="Second layer")
    d.set(xlim=(0, 6), ylim=(-.15, 2.6), xlabel="Scale t", ylabel="Tent height")
    d.legend(frameon=False, fontsize=10, loc="upper right")
    for x, y, color in [(1, 4, BLUE), (2, 2, ORANGE)]:
        e.scatter(x, y, color=color, s=60)
        e.annotate(f"({x},{y})", (x, y), xytext=(8, 0), textcoords="offset points")
    e.set(xlim=(0, 6), ylim=(0, 6), xlabel="Birth", ylabel="Persistence = death − birth")
    # Exact integrals of weighted, normalized isotropic Gaussians over pixels.
    edges = np.linspace(0, 6, 13)
    def masses(mean):
        cdf = np.array([.5 * (1 + math.erf((x - mean) / (.4 * math.sqrt(2)))) for x in edges])
        return np.diff(cdf)
    values = 4 * np.outer(masses(4), masses(1)) + 2 * np.outer(masses(2), masses(2))
    im = f.imshow(values, origin="lower", extent=(0, 6, 0, 6), interpolation="nearest", cmap="cividis", aspect="auto")
    f.set(xlabel="Birth", ylabel="Persistence")
    fig.colorbar(im, ax=f, fraction=.05, pad=.03, label="Pixel integral")
    for ax in [c, d]:
        ax.axvline(3, color=MUTED, ls=":", lw=1)
    save(fig, "two-bars", "The same two intervals in six views",
         "Intervals [1,5) and [2,4) become diagram points (1,5),(2,4); Betti count 2 at t=3; landscape heights 2 and 1; and birth-persistence points (1,4),(2,2). The image integrates lifetime-weighted Gaussians with sigma 0.4 over a fixed 12 by 12 grid on [0,6] squared.")


def diagonal():
    fig, axes = panels(height=4.8)
    a, b = axes
    a.set_title("1  Match (1,5) to the diagonal", loc="left", weight="bold")
    a.plot([0, 6], [0, 6], color=MUTED, ls="--")
    a.add_patch(Rectangle((1, 3), 2, 2, facecolor=BLUE, alpha=.1, edgecolor=BLUE))
    a.plot([1, 3, 3], [5, 5, 3], color=BLUE, lw=1.8, ls=":")
    a.plot([1, 3], [5, 3], color=ORANGE, lw=2)
    a.scatter([1, 3], [5, 3], color=[BLUE, ORANGE], s=65, zorder=4)
    a.text(1, 5.65, "(1,5)", ha="center")
    a.annotate("(3,3)", (3, 3), xytext=(8, -12), textcoords="offset points")
    a.text(2, 5.2, "Δ birth = 2", ha="center", fontsize=11)
    a.text(3.15, 4.5, "Δ death = −2", fontsize=11,
           bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
    a.set(xlim=(0, 6), ylim=(0, 6), xlabel="Birth", ylabel="Death", aspect="equal")
    b.axis("off")
    b.set_title("2  Both bars matched to an empty diagram", loc="left", weight="bold", fontsize=12)
    for y, text, color in [(.85, "[1,5): diagonal cost 4/2 = 2", BLUE),
                           (.68, "[2,4): diagonal cost 2/2 = 1", ORANGE),
                           (.44, "Bottleneck: max(2,1) = 2", INK),
                           (.26, "W₁: 2 + 1 = 3", INK),
                           (.08, "W₂: √(2² + 1²) = √5", INK)]:
        b.text(0, y, text, transform=b.transAxes, fontsize=14, color=color)
    save(fig, "diagonal-matching", "Why the diagonal cost is half the lifetime",
         "Matching birth-death point (1,5) to (3,3) changes both coordinates by 2, so its L-infinity cost is 2. Matching two bars of lifetimes 4 and 2 to the empty diagram gives bottleneck 2, W1 3, and W2 square root of 5.")


def delay():
    fig, axes = panels(2, 1, 3.2)
    a, b = axes
    n = np.arange(1, 7)
    a.set_title("1  Select every second measurement", loc="left", weight="bold")
    a.plot(n, n * 10, color=LIGHT, lw=3)
    for ids, color, marker, label in [([1, 3, 5], BLUE, "o", "Window 1"), ([2, 4, 6], ORANGE, "s", "Window 2")]:
        a.plot(ids, np.array(ids) * 10, marker=marker, color=color, ms=8, lw=1.5, label=label)
    a.set(xticks=n, yticks=n * 10, xlabel="Sample index i", ylabel="Measurement xᵢ")
    a.legend(frameon=False, loc="upper left")
    b.axis("off")
    b.set_title("2  Each selected window becomes one point in ℝ³", loc="left", weight="bold")
    for y, color, left, right in [(.72, BLUE, "Indices (1,3,5)", "y₁ = (10,30,50)"),
                                 (.24, ORANGE, "Indices (2,4,6)", "y₂ = (20,40,60)")]:
        b.text(.08, y, left, transform=b.transAxes, color=color, fontsize=17, va="center")
        b.annotate("", xy=(.58, y), xytext=(.43, y), xycoords="axes fraction",
                   arrowprops={"arrowstyle": "->", "color": color, "lw": 2})
        b.text(.61, y, right, transform=b.transAxes, color=color, fontsize=17, va="center")
    save(fig, "delay-windows", "Measurements become delay-window coordinates",
         "For measurements 10,20,30,40,50,60, dimension 3 and delay 2, window 1 selects indices 1,3,5 and window 2 selects 2,4,6. The two resulting points are (10,30,50) and (20,40,60). These two windows use disjoint indices.")

    fig, axes = panels(height=4.4)
    a, b = axes
    t = np.linspace(0, 2 * np.pi, 401)
    a.plot(t, np.sin(t), color=MUTED, lw=2)
    b.plot(np.sin(t), np.cos(t), color=MUTED, lw=2)
    for angle, color, marker, label in [(0, BLUE, "o", "A"), (np.pi / 4, ORANGE, "s", "B")]:
        a.plot([angle, angle + np.pi/2], [np.sin(angle), np.cos(angle)], color=color, ls=":", lw=2)
        a.scatter([angle, angle + np.pi/2], [np.sin(angle), np.cos(angle)], color=color, marker=marker, zorder=4, s=60)
        b.scatter(np.sin(angle), np.cos(angle), color=color, marker=marker, s=80, zorder=5)
        b.annotate(label, (np.sin(angle), np.cos(angle)), xytext=(9, 5), textcoords="offset points", color=color)
        # A connecting arrow maps the complete pair (not one scalar) to its cloud point.
        a.text(angle + np.pi/4, (np.sin(angle) + np.cos(angle))/2 + .1,
               label, color=color, ha="center", fontsize=12)
        fig.add_artist(ConnectionPatch(xyA=(angle + np.pi/4, (np.sin(angle) + np.cos(angle))/2), coordsA=a.transData,
            xyB=(np.sin(angle), np.cos(angle)), coordsB=b.transData, color=color,
            arrowstyle="->", lw=1.4, alpha=.7, connectionstyle="arc3,rad=.15"))
    a.set_title("1  Two highlighted windows", loc="left", weight="bold")
    a.set(xlabel="Time t", ylabel="sin(t)", ylim=(-1.4, 1.3), xticks=[0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi], xticklabels=["0", "π/2", "π", "3π/2", "2π"])
    b.set_title("2  The window point cloud", loc="left", weight="bold")
    b.set(xlabel="First coordinate: sin(t)", ylabel="Second: sin(t + π/2)", aspect="equal", xlim=(-1.3, 1.3), ylim=(-1.3, 1.3))
    # Keep the coordinate label clear of the arrows that join the two panels.
    b.yaxis.tick_right()
    b.yaxis.set_label_position("right")
    b.spines["right"].set_visible(True)
    b.spines["left"].set_visible(False)
    save(fig, "delay-circle", "A quarter-period window traces a circle",
         "Two pairs of measurements separated by pi/2 are highlighted on the sine signal and linked to their points (sin(t),cos(t)) on a circle. Window A gives (0,1); window B gives (square root of 1/2, square root of 1/2). No noise or standardization is used in this illustration.")


def peaks():
    fig, axes = panels(1, 2, 4.7)
    a, b = axes
    heights = [10, 6, 4, 5, 8]
    a.plot(range(1, 6), heights, "o-", color=INK, ms=8, lw=2)
    a.axhline(4, ls="--", color=TEAL, lw=1.5)
    a.axhline(8, ls=":", color=ORANGE, lw=1.5)
    for x, y in enumerate(heights, 1):
        a.annotate(str(y), (x, y), xytext=(0, 10), textcoords="offset points", ha="center")
    a.annotate("", xy=(4.65, 8), xytext=(4.65, 4), arrowprops={"arrowstyle": "<->", "color": ORANGE, "lw": 2})
    a.text(4.5, 6.1, "4", color=ORANGE, ha="right", fontsize=16)
    a.set(title="1  The lower peak meets the saddle", xlabel="Vertex along the fixed path", ylabel="Density score", xticks=range(1, 6), ylim=(2, 11.8))
    b.set_title("2  Lower the density threshold", loc="left", weight="bold")
    for y, level in [(3, 9), (2, 7), (1, 5), (0, 4)]:
        b.scatter(range(1, 6), [y] * 5, facecolor="white", edgecolor=LIGHT, s=80)
        for i in range(4):
            if min(heights[i:i+2]) >= level:
                b.plot([i+1, i+2], [y, y], color=TEAL if level == 4 else BLUE, lw=3)
        present = [i+1 for i, v in enumerate(heights) if v >= level]
        b.scatter(present, [y]*len(present), color=TEAL if level == 4 else BLUE, s=65, zorder=4)
        b.text(5.5, y, "one" if level in [9, 4] else "two", va="center", fontsize=11)
    b.set(xlim=(.5, 6.25), ylim=(-.5, 3.5), xticks=range(1, 6), yticks=[0, 1, 2, 3], yticklabels=["a = 4", "a = 5", "a = 7", "a = 9"], xlabel="Retained vertices and edges")
    b.spines[["left", "bottom"]].set_visible(False)
    fig.text(.5, .015, "Lower peak lifetime = 8 − 4 = 4: retained at τ = 3; merged at τ = 5.", ha="center", fontsize=12)
    fig.subplots_adjust(bottom=.18)
    save(fig, "tomato-peaks", "Peak birth, saddle, and merging",
         "A path with heights 10,6,4,5,8 has peaks born at 10 and 8. Reading superlevels from high to low, their components first join at height 4. The lower peak has lifetime 4. The right panel shows retained graph vertices at levels 9,7,5,4.")


def balls():
    fig, axes = panels(2, 1, 3.1)
    for ax, present, title in zip(axes, [True, False], ["1  Observation 1 witnesses an edge", "2  Remove observation 1"]):
        ax.set_title(title, loc="left", weight="bold")
        ax.plot([-1, 1], [.75, .75], color=BLUE, lw=13, alpha=.25, solid_capstyle="butt")
        ax.plot([1, 3], [.5, .5], color=ORANGE, lw=13, alpha=.25, solid_capstyle="butt")
        ax.plot([-1, 1], [.75, .75], "|", color=BLUE, ms=17)
        ax.plot([1, 3], [.5, .5], "|", color=ORANGE, ms=17)
        ax.scatter([0, 2], [0, 0], color=INK, s=85, marker="s", label="Landmarks")
        ax.scatter([1], [0], facecolors=TEAL if present else "white", edgecolors=TEAL if present else MUTED, s=80)
        ax.text(1, -.2, "observed" if present else "no observation", ha="center", fontsize=11)
        ax.text(-.95, .97, "Closed ball at 0: [−1,1]", color=BLUE, fontsize=11)
        ax.text(1.1, .7, "Ball at 2: [1,3]", color=ORANGE, fontsize=11)
        if present:
            ax.plot([4, 5], [.45, .45], color=INK, lw=2)
        ax.scatter([4, 5], [.45, .45], color=[BLUE, ORANGE], s=160, zorder=4)
        ax.text(4.5, .88, "Ball Mapper graph", ha="center", fontsize=12)
        ax.text(4.5, -.05, "Shared member {1}" if present else "No shared member", ha="center", fontsize=11)
        ax.set(xlim=(-1.2, 5.7), ylim=(-.4, 1.2), xticks=[-1, 0, 1, 2, 3], yticks=[])
        ax.spines[["left", "bottom"]].set_visible(False)
    save(fig, "ball-witness", "Ball Mapper edges need a shared observation",
         "Closed radius-one balls at landmarks 0 and 2 meet at 1 in both panels. With observations 0,1,2 their memberships share 1 and create an edge. After removing observation 1, ambient balls still meet but the graph has no edge.")


def circular():
    fig, axes = panels(2, 2, 3.8)
    edge_pairs = [(0, 1), (1, 2), (2, 0)]
    for ax, title, values in zip(axes[:2], ["1  Integer edge measurement", "2  Add vertex differences"], [["1", "0", "0"], ["1/3", "1/3", "1/3"]]):
        blank(ax, title)
        for (i, j), value in zip(edge_pairs, values):
            start, end = TRI[i], TRI[j]
            ax.annotate("", xy=start*.12+end*.88, xytext=start*.88+end*.12,
                        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 2})
            mid = (start+end)/2
            offset = np.array([0, -.12]) if i == 0 else np.array([.13 if i == 1 else -.13, .02])
            ax.text(*(mid+offset), value, ha="center", color=ORANGE, fontsize=15)
        complex_plot(ax)
        note(ax, "Period = 1; squared sum = 1" if ax is axes[0] else "Period = 1; squared sum = 1/3")
    axes[2].axis("off")
    axes[2].set_title("3  Reduce potentials modulo 1", loc="left", weight="bold", fontsize=13)
    for y, s in [(.8, "a:   0       →  0"), (.57, "b: −2/3  →  1/3"), (.34, "c: −1/3  →  2/3")]:
        axes[2].text(.12, y, s, transform=axes[2].transAxes, fontsize=18)
    axes[2].text(.12, .08, "f = (0, −2/3, −1/3)", transform=axes[2].transAxes, fontsize=13, color=MUTED)
    ax = axes[3]
    blank(ax, "4  Place the phases on a circle")
    ax.add_patch(Circle((.5, .45), .48, fill=False, ec=MUTED, lw=2))
    for phase, label, color in [(0, "a: 0", BLUE), (1/3, "b: 1/3", ORANGE), (2/3, "c: 2/3", TEAL)]:
        ang = phase*2*np.pi
        x, y = .5+.48*np.cos(ang), .45+.48*np.sin(ang)
        ax.scatter(x, y, color=color, s=95, zorder=4)
        ax.text(x+.08 if phase == 0 else x-.1, y + (.13 if phase < .5 else -.16), label, ha="center", fontsize=13)
    note(ax, "Positive phase runs counterclockwise; 0 ≡ 1")
    save(fig, "circular-coordinate", "From an edge cocycle to circle coordinates",
         "On the unfilled triangle oriented a to b to c to a, alpha=(1,0,0). Adding vertex differences for f=(0,-2/3,-1/3) yields (1/3,1/3,1/3), preserving period 1 and reducing squared sum to 1/3. Modulo one, vertex phases 0,1/3,2/3 are evenly spaced on a circle.")


def first_steps():
    fig, ax = plt.subplots(figsize=(8, 1.65))
    ax.scatter([0, 1, 2, 3, 6, 6, 7, 7], [0, 0, 0, 0, -.5, .5, -.5, .5],
               s=105, c=BLUE)
    ax.set(ylim=(-.74, .74), aspect="equal")
    ax.axis("off")
    save(fig, "four-dots", "Which sample contains a loop?",
         "Four isolated points in a row and four at the corners of a square.")

    fig, axes = panels(height=3.6)
    h = np.sqrt(3) / 2
    for ax, r, title in zip(axes, [.5, 1/np.sqrt(3)],
                            ["Radius ½", "Radius 1/√3"]):
        for x, y in [(0, 0), (1, 0), (.5, h)]:
            ax.add_patch(Circle((x, y), r, fc=LIGHT, ec=BLUE, lw=1.8, alpha=.75))
            ax.scatter(x, y, color=INK, s=38, zorder=4)
        ax.set(xlim=(-.65, 1.65), ylim=(-.65, 1.5), aspect="equal", title=title)
        ax.axis("off")
    axes[1].scatter(.5, h/3, c=ORANGE, zorder=5, s=65)
    save(fig, "cech-disks", "Two radii for the same triangle",
         "Pairwise contact leaves a gap. Increasing the radius closes it at the center.")

    fig, (tree, bars) = panels(height=3.2)
    for offset in (0, 2):
        tree.plot(np.array([0, 0, 1, 1])+offset, [0, 1, 1, 0], color=BLUE, lw=2.5)
    tree.plot([.5, .5, 2.5, 2.5], [1, 3, 3, 1], color=ORANGE, lw=2.5)
    tree.set(xticks=range(4), xticklabels=["0", "1", "4", "5"], xlabel="Observation",
             yticks=[0, 1, 2, 3], ylabel="Merge distance", ylim=(0, 3.4), title="Single linkage")
    for i, end in enumerate([1, 1, 3]):
        c = BLUE if end == 1 else ORANGE
        bars.plot([0, end], [i, i], color=c, lw=3)
        bars.scatter([0, end], [i, i], facecolors=[c, "white"], edgecolors=c, s=54, zorder=4)
    bars.set(xticks=range(4), yticks=[], xlim=(-.1, 3.4), ylim=(-.5, 2.5),
             xlabel="Edge length", title="Finite H₀ intervals")
    bars.spines["left"].set_visible(False)
    save(fig, "single-linkage", "One tree and three finite bars",
         "Zero and one merge at one, as do four and five. The two pairs merge at three.")


if __name__ == "__main__":
    first_steps()
    simplices()
    homology()
    nerves()
    mapper()
    representations()
    diagonal()
    delay()
    peaks()
    balls()
    circular()
