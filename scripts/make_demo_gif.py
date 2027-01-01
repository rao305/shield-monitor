"""Render the quickstart with Matplotlib and Pillow."""
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch
from PIL import Image

from shield_monitor import Agent, EgoState, Monitor, MonitorConfig, Trajectory


def main():
    cfg = MonitorConfig()
    ego = EgoState(0, 0, 0, 10)
    lead = Agent(25, 0, 0, 0, 0)
    road = np.array([[-5, -2], [40, -2], [40, 2], [-5, 2]])
    plan = Trajectory(controls=np.zeros((cfg.horizon_steps, 2)))
    verdict = Monitor(cfg).check(ego, plan, [lead], road)
    assert verdict.fallback_mode == "lattice_safe"
    hit = next(v.step for v in verdict.violations if v.type == "collision")
    times = np.arange(cfg.horizon_steps + 1) * cfg.dt
    proposed = cfg.rear_to_center + ego.speed * times
    fallback = np.r_[proposed[0], verdict.fallback_trajectory[:, 0]]

    fig = Figure(figsize=(8, 3.6), facecolor="#101923")
    canvas = FigureCanvasAgg(fig)
    fig.subplots_adjust(left=.04, right=.96, bottom=.04, top=.94, hspace=.2)
    frames = []
    for i, t in enumerate(times):
        fig.clear()
        paths = [("Proposed", proposed, "#ff9079"), ("Fallback", fallback, "#53dfc2")]
        for ax, (label, xs, color) in zip(fig.subplots(2), paths):
            ax.set(xlim=(-4, 36), ylim=(-3, 5), aspect="equal")
            ax.axis("off")
            ax.axhspan(-2, 2, color="#324357")
            ax.hlines([-2, 2], -4, 36, color="#95a9be", lw=1)
            ax.text(-4, 3, label, color=color, weight="bold", fontsize=14)
            ax.text(lead.x, 3, "Stopped vehicle", color="white", ha="center")
            ax.text(36, 3, f"{t:.1f} s", color="white", ha="right")
            step = min(i, hit) if xs is proposed else i
            ax.plot(xs, np.zeros_like(xs), "--", color=color, lw=2)
            ax.hlines(0, xs[0], xs[step], color=color, lw=4)
            for x, length, width, fill in [
                (lead.x, lead.length, lead.width, "#dde6ef"),
                (xs[step], cfg.ego_length, cfg.ego_width, color),
            ]:
                ax.add_patch(FancyBboxPatch(
                    (x - length / 2, -width / 2), length, width,
                    boxstyle="round,pad=0,rounding_size=0.45", fc=fill, ec="#101923", zorder=3
                ))
                ax.fill_between([x - 1, x + 1.2], -.74, .74, color="#203044", zorder=4)
            if xs is proposed and i >= hit:
                ax.text(4, 3, "Collision", color=color, weight="bold")
                ax.scatter(lead.x - lead.length / 2, 0, marker="X", s=240,
                           color="#ff493b", edgecolor="white", zorder=5)
        canvas.draw()
        frames.append(Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB"))

    output = Path(__file__).resolve().parents[1] / "docs" / "demo.gif"
    output.parent.mkdir(exist_ok=True)
    frames[0].save(output, save_all=True, append_images=frames[1:], loop=0,
                   duration=[100] * (len(frames) - 1) + [1200])


if __name__ == "__main__":
    main()
