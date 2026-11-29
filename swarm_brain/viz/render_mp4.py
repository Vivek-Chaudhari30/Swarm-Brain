"""Headless MP4 rendering of recorded trajectories with matplotlib (Agg backend + imageio-ffmpeg).

Two panels per world: top view (x-y) with obstacles, goals and trails, and side view (x-z). Drones are drawn
green while alive and red once they have collided.
"""

from __future__ import annotations

from pathlib import Path

import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.patches import Circle

matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()


def render_world(
    npz_path: Path, out_path: Path, world: int = 0, fps: int = 20, trail: int = 30, title: str = ""
) -> Path:
    """Render one recorded world to MP4.

    Args:
        npz_path: file written by ``TrajectoryRecorder.save_npz``.
        out_path: destination ``.mp4``.
        world: index into the recorded worlds.
        fps: frames per second (20 = real time at the 20 Hz policy rate).
        trail: number of past frames drawn as a trail.
    """
    d = np.load(npz_path)
    L = int(d["length"][world]) + 1
    pos, alive, coll = d["pos"][world, :L], d["alive"][world, :L], d["collided"][world, :L]
    goals = d["goals"][world]
    bmin, bmax = d["bounds_min"], d["bounds_max"]
    obstacles = [o for o, m in zip(d["obstacles"][world], d["obstacle_mask"][world], strict=True) if m]
    dt = float(d["dt"])
    N = pos.shape[1]

    # zoom to the region actually used, with a margin
    pts = np.concatenate([pos.reshape(-1, 3), goals], 0)
    lo = np.maximum(pts.min(0) - 0.5, bmin)
    hi = np.minimum(pts.max(0) + 0.5, bmax)

    fig, (ax_top, ax_side) = plt.subplots(1, 2, figsize=(11, 5.5), gridspec_kw={"width_ratios": [1.2, 1]})
    ax_top.set_xlim(lo[0], hi[0])
    ax_top.set_ylim(lo[1], hi[1])
    ax_top.set_aspect("equal")
    ax_top.set_xlabel("x [m]")
    ax_top.set_ylabel("y [m]")
    ax_side.set_xlim(lo[0], hi[0])
    ax_side.set_ylim(0, max(hi[2], 0.5))
    ax_side.set_xlabel("x [m]")
    ax_side.set_ylabel("z [m]")
    for ax in (ax_top, ax_side):
        ax.grid(alpha=0.3)
    for o in obstacles:
        ax_top.add_patch(Circle((o[0], o[1]), o[2], color="0.5", alpha=0.6))
        ax_side.axvspan(o[0] - o[2], o[0] + o[2], color="0.5", alpha=0.2)
    ax_top.scatter(goals[:, 0], goals[:, 1], marker="x", c="tab:blue", s=30, label="goals")
    ax_side.scatter(goals[:, 0], goals[:, 2], marker="x", c="tab:blue", s=30)

    colors = plt.cm.tab20(np.linspace(0, 1, max(N, 2)))[:N]
    trails = [ax_top.plot([], [], lw=0.8, color=colors[i], alpha=0.6)[0] for i in range(N)]
    dots_top = ax_top.scatter(pos[0, :, 0], pos[0, :, 1], s=40, zorder=3)
    dots_side = ax_side.scatter(pos[0, :, 0], pos[0, :, 2], s=40, zorder=3)
    text = ax_top.set_title("")
    fig.suptitle(title or Path(npz_path).stem)
    fig.tight_layout()

    def frame(t: int):
        state = np.where(coll[t], 2, np.where(alive[t], 0, 1))
        c = np.array(["tab:green", "0.4", "tab:red"])[state]
        dots_top.set_offsets(pos[t, :, :2])
        dots_top.set_color(c)
        dots_side.set_offsets(pos[t][:, [0, 2]])
        dots_side.set_color(c)
        s = max(0, t - trail)
        for i, ln in enumerate(trails):
            ln.set_data(pos[s : t + 1, i, 0], pos[s : t + 1, i, 1])
        text.set_text(f"t = {t * dt:5.2f} s   collided: {int(coll[t].sum())}/{N}")
        return [dots_top, dots_side, text, *trails]

    anim = animation.FuncAnimation(fig, frame, frames=L, blit=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(out_path), writer=animation.FFMpegWriter(fps=fps, bitrate=1800))
    plt.close(fig)
    return out_path
