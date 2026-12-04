"""analysis_figures.py: presentation figures for the three-regimes pilot, drawn from the saved event logs.

    ../../.venv/bin/python -m netform_regimes.analysis_figures

Reads netform_regimes/runs/pilot/ only. Sends nothing. This file is not part of the frozen plan's sources.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RUNS, OUT = ROOT / "runs" / "pilot", ROOT / "figures"
ARMS = [("universal", "Universal reception", "#2a78d6"), ("chosen", "Free source choice", "#eb6834"),
        ("ring", "Imposed ring", "#1baf7a")]
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
WORLDS = [501, 502, 503, 504]


def u_by_round(world, arm):
    ev = [json.loads(x) for x in (RUNS / f"world-{world:04d}" / arm / "events.jsonl").read_text().splitlines()]
    arch = sum(e["payload"]["record"]["successes"] for e in ev if e["type"] == "archive_generated")
    return [e["payload"]["u_investigators"] for e in ev if e["type"] == "round_completed"], arch


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.set_ylim(-0.6, 8.9)
    ax.set_yticks([0, 4, 8])
    ax.set_xlim(0.5, 40.5)
    ax.set_xticks([1, 10, 20, 30, 40])
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def draw(ax, u, color):
    x = list(range(1, len(u) + 1))
    ax.fill_between(x, u, step="mid", color=color, alpha=0.18, linewidth=0)
    ax.step(x, u, where="mid", color=color, linewidth=2)


def world_504():
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.6), sharex=True, facecolor=SURFACE)
    notes = {"universal": [(3, 0, "No lab tests the better method\nfrom round 3 to round 40", (9, 4.6))],
             "chosen": [(5, 0, "No lab tests it from round 5 to round 40.\nLabs chose all seven sources in 311 of 312 selections", (11, 4.6))],
             "ring": [(9, 1, "Round 9: one lab left\n(lab-01)", (3.2, 6.6)), (16, 8, "All eight labs\nfrom round 16", (20, 4.4))]}
    for ax, (arm, name, color) in zip(axes, ARMS):
        u, _ = u_by_round(504, arm)
        style(ax)
        draw(ax, u, color)
        ax.set_title(name, loc="left", fontsize=12, color=INK, fontweight="bold", pad=6)
        ax.set_ylabel("Labs", color=MUTED, fontsize=9)
        for (rx, ry, text, pos) in notes[arm]:
            ax.annotate(text, xy=(rx, ry), xytext=pos, fontsize=9.5, color=INK, va="center",
                        arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8, shrinkA=2, shrinkB=3))
    axes[-1].set_xlabel("Round", color=MUTED, fontsize=10)
    fig.suptitle("World 504: how many of the eight labs tested the better method each round", x=0.065, ha="left",
                 fontsize=13.5, color=INK, fontweight="bold", y=0.985)
    fig.text(0.065, 0.925, "Same world, same starting evidence (36 successes in 80 archive trials), same models in the same labs.\n"
             "Only the communication rule differs.", fontsize=9.5, color=MUTED, ha="left", va="center")
    fig.text(0.065, 0.022, "One world of four, shown because it is the one where the dense arms went wrong. Choices, not beliefs.\n"
             "Mixed roster: four Sonnet and four Terra labs.", fontsize=8.5, color=MUTED, ha="left", va="center")
    fig.subplots_adjust(left=0.065, right=0.985, top=0.845, bottom=0.105, hspace=0.42)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"world_504_three_regimes.{ext}", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def all_worlds():
    fig, axes = plt.subplots(4, 3, figsize=(10.5, 8.2), sharex=True, sharey=True, facecolor=SURFACE)
    for i, w in enumerate(WORLDS):
        for j, (arm, name, color) in enumerate(ARMS):
            ax = axes[i][j]
            u, arch = u_by_round(w, arm)
            style(ax)
            draw(ax, u, color)
            if i == 0:
                ax.set_title(name, fontsize=11.5, color=INK, fontweight="bold", pad=8)
            if j == 0:
                ax.set_ylabel(f"World {w}\narchives {arch}/80", color=INK, fontsize=9.5, rotation=0, ha="right", va="center", labelpad=10)
            end = "all on the better method" if u[-1] == 8 else "all on the inferior method" if u[-1] == 0 else "divided"
            ax.text(40, 1.3 if u[-1] == 8 else 6.4, f"Round 40: {end}", fontsize=8.5, color=INK, ha="right", va="center")
    for ax in axes[-1]:
        ax.set_xlabel("Round", color=MUTED, fontsize=9.5)
    fig.suptitle("All twelve communities: labs testing the better method, by round (of eight)", x=0.02, ha="left",
                 fontsize=13.5, color=INK, fontweight="bold", y=0.985)
    fig.text(0.02, 0.944, "Four matched worlds, each run under three communication rules. In every world the uncertain method is "
             "actually better (0.525 against 0.5).", fontsize=9.5, color=MUTED, ha="left")
    fig.subplots_adjust(left=0.135, right=0.985, top=0.885, bottom=0.07, hspace=0.3, wspace=0.08)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"all_twelve_communities.{ext}", dpi=200, facecolor=SURFACE)
    plt.close(fig)


RESCUE = [("unchanged", "A. Unchanged: universal reception continues", "#52514e"),
          ("ring", "B. Ring imposed after lock-in (first ring delivery in round 7)", "#1baf7a"),
          ("protected", "C. One lab assigned to the neglected method, rounds 6 to 15; the others told", "#2a78d6"),
          ("bonus", "D. One bonus point for the less-chosen method, rounds 6 to 15", "#eb6834")]
RESCUE_NOTES = {"unchanged": "No lab tests the better method again", "ring": "No lab tests the better method again",
                "protected": "Rounds 6 to 10: the assigned lab alone.\nRound 11: five labs. Round 12 on: all eight,\nand they stay after the assignment ends",
                "bonus": "Labs switch together while the bonus is paid.\nWhen it ends, no lab tests the better method again"}


def rescue():
    fig, axes = plt.subplots(4, 1, figsize=(9, 9.6), sharex=True, facecolor=SURFACE)
    for ax, (kind, name, color) in zip(axes, RESCUE):
        ev = [json.loads(x) for x in (RUNS / "world-0504" / f"branch-{kind}" / "events.jsonl").read_text().splitlines()]
        u = [e["payload"]["u_investigators"] for e in ev if e["type"] == "round_completed"]
        style(ax)
        if kind in ("protected", "bonus"):
            ax.axvspan(5.5, 15.5, color="#e4e3df", alpha=0.55, linewidth=0)
            ax.text(10.5, 8.75, "intervention, rounds 6 to 15", fontsize=8, color=MUTED, ha="center", va="top")
        ax.axvline(5.5, color=MUTED, linewidth=0.9, linestyle=(0, (3, 3)))
        x = list(range(1, len(u) + 1))
        ax.fill_between(x[:5], u[:5], step="mid", color=MUTED, alpha=0.15, linewidth=0)
        ax.step(x[:6], u[:5] + [u[4]], where="mid", color=MUTED, linewidth=1.5)
        ax.fill_between(x[5:], u[5:], step="mid", color=color, alpha=0.18, linewidth=0)
        ax.step(x[5:], u[5:], where="mid", color=color, linewidth=2)
        ax.set_title(name, loc="left", fontsize=11.5, color=INK, fontweight="bold", pad=6)
        ax.set_ylabel("Labs", color=MUTED, fontsize=9)
        ax.text(39.8, 4.2, RESCUE_NOTES[kind], fontsize=9.5, color=INK, ha="right", va="center", linespacing=1.35)
        ax.text(39.8, 1.2 if u[-1] == 8 else 6.9, "Round 40: " + ("all on the better method" if u[-1] == 8 else
                "all on the inferior method" if u[-1] == 0 else "divided"), fontsize=9, color=MUTED, ha="right", va="center")
    axes[0].text(5.9, 8.75, "left of the dashed line: the saved rounds 1 to 5; right of it: new", fontsize=8, color=MUTED,
                 ha="left", va="top")
    axes[-1].set_xlabel("Round", color=MUTED, fontsize=10)
    fig.suptitle("World 504 after lock-in: four continuations from the same saved state", x=0.065, ha="left", fontsize=13.5,
                 color=INK, fontweight="bold", y=0.988)
    fig.text(0.065, 0.945, "Labs testing the better method each round, of eight. Every panel starts from the universal community after round 5,\n"
             "when every lab held evidence of 94 successes in 210 trials for that method and none was testing it.", fontsize=9.5,
             color=MUTED, ha="left", va="center")
    fig.text(0.065, 0.024, "One run per continuation; a single selected failure case. Choices, not beliefs.\n"
             "In C the assigned lab drew 68 successes in its 100 assigned trials, well above the 52.5 expected.\n"
             "Bonus points in D are recorded apart from experimental successes.",
             fontsize=8.5, color=MUTED, ha="left", va="center")
    fig.subplots_adjust(left=0.065, right=0.985, top=0.885, bottom=0.1, hspace=0.42)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"world_504_rescue_branches.{ext}", dpi=200, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    world_504()
    all_worlds()
    if (RUNS / "world-0504" / "branch-unchanged" / "events.jsonl").exists():
        rescue()
    print("wrote", sorted(p.name for p in OUT.iterdir()))
