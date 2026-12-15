"""Animated GIF of the leg motion (left) and the torque (right).
Top row: quadriceps, bottom row: hamstrings. The motion is driven by the measured angle.

Usage:  python make_animation.py [Left|Right] [Concentric|Eccentric]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Arc, Circle, Ellipse, Rectangle
from scipy.signal import butter, filtfilt

LEG = sys.argv[1] if len(sys.argv) > 1 else "Left"
MODE = sys.argv[2] if len(sys.argv) > 2 else "Concentric"
SPEED = 0.5                                             # 1 = real time, 0.5 = half speed
FPS = 12.5                                              # pictures per second in the GIF

# same order of tests, signs and offsets as in the notebook
BLOCKS = [("Right", "Quadriceps"), ("Left", "Quadriceps"), ("Right", "Hamstrings"), ("Left", "Hamstrings")]
MODES = ["Familiarization", "Concentric", "Eccentric"]
TRIALS = [(leg, muscle, mode) for leg, muscle in BLOCKS for mode in MODES]
STRAIGHT = {"Quadriceps": -15, "Hamstrings": -110}
SIGN = {"Quadriceps": -1, "Hamstrings": 1}
COLOR = {"Quadriceps": "#c8553d", "Hamstrings": "#2f6f9f"}
BODY, SKIN = "#b8b8b8", "#8a8a8a"


def load(muscle):
    folder = next(Path(".").rglob("26120415.151")).parent
    files = dict(zip(TRIALS, sorted(folder.glob("2612041*"))))
    d = pd.read_csv(files[(LEG, muscle, MODE)], sep=r"\s+", skiprows=100, header=None, encoding="latin1")
    b, a = butter(2, 20 / (2 ** 0.5 - 1) ** 0.25 / 100)                 # 20 Hz filter, as in the notebook
    direction = 1 if (muscle == "Hamstrings") == (MODE == "Concentric") else -1
    return {"t": ((d[0] - d[0][0]) / 1000).to_numpy(),
            "angle": (d[1] / 10 - STRAIGHT[muscle]).to_numpy(),
            "torque": SIGN[muscle] * filtfilt(b, a, d[2] / 10),
            "speed": (d[3] / 10 * direction).to_numpy()}                # positive = test direction


def shank(angle, muscle):
    # direction of the lower leg and of the foot for a given knee bend
    a, up = np.radians(angle), 1 if muscle == "Hamstrings" else -1      # prone: leg goes up, supine: down
    return np.array([np.cos(a), up * np.sin(a)]), np.array([np.sin(a), -up * np.cos(a)])


class Row:
    def __init__(self, ax_leg, ax_plot, muscle, t_end):
        self.m, self.d = muscle, load(muscle)
        d, c = self.d, COLOR[muscle]
        self.top = d["torque"].max()

        # left: the person on the bench (hip at -1, knee at 0, all lengths relative to the thigh)
        ax = ax_leg
        ax.set_aspect("equal"); ax.axis("off")
        ax.set_xlim(-3.05, 1.5); ax.set_ylim(-1.4, 1.75)
        ax.add_patch(Rectangle((-2.95, -0.3), 2.85, 0.13, color="#4a4a4a"))
        ax.add_patch(Rectangle((-2.2, -1.35), 0.12, 1.05, color="#4a4a4a"))
        ax.add_patch(Rectangle((-0.8, -1.35), 0.12, 1.05, color="#4a4a4a"))
        ax.plot([-2.25, -1], [0.02, 0], color=BODY, lw=27, solid_capstyle="round")         # trunk
        ax.plot([-1, 0], [0, 0], color=BODY, lw=19, solid_capstyle="round")                # thigh
        ax.add_patch(Circle((-2.72, 0.05), 0.2, color=BODY))
        nose = 1 if muscle == "Quadriceps" else -1                                         # face up or down
        ax.add_patch(Circle((-2.74, 0.05 + nose * 0.2), 0.045, color=BODY))
        self.muscle = ax.add_patch(Ellipse((-0.52, 0.1), 0.85, 0.16, color=c, zorder=4))   # front/back of thigh = top
        self.low, = ax.plot([], [], color=BODY, lw=15, solid_capstyle="round")
        self.foot, = ax.plot([], [], color=BODY, lw=9, solid_capstyle="round")
        self.arm, = ax.plot([], [], color="#222222", lw=2.5, zorder=5)
        self.pad, = ax.plot([], [], "s", color="#222222", ms=9, zorder=5)
        ax.plot([0, 1.3], [0, 0], color="k", lw=0.8, ls=":", zorder=1)
        ax.add_patch(Circle((0, 0), 0.09, color="#222222", zorder=6))
        self.arc = ax.add_patch(Arc((0, 0), 0.9, 0.9, theta1=0, theta2=1, color=c, lw=2, zorder=6))
        position = "supine" if muscle == "Quadriceps" else "prone"
        if MODE == "Eccentric":                                  # the machine moves the leg, the muscle resists
            move = "resists knee flexion" if muscle == "Quadriceps" else "resists knee extension"
        else:
            move = "knee extension" if muscle == "Quadriceps" else "knee flexion"
        ax.text(-3.0, 1.72, f"{muscle} - {move}, {position}", fontsize=11, weight="bold", color=c, va="top")
        self.angle = ax.text(-3.0, 1.4, "", fontsize=11, va="top")
        self.phase = ax.text(-3.0, 1.12, "", fontsize=10, va="top")

        # right: the torque
        ax = ax_plot
        inside = (d["speed"] > 50) & (d["speed"] < 70)
        ax.fill_between(d["t"], 0, 1, where=inside, color="#2a9d8f", alpha=0.15, lw=0,
                        transform=ax.get_xaxis_transform())
        ax.axhline(0, color="k", lw=0.6)
        ax.plot(d["t"], d["torque"], color="0.82", lw=1)
        self.line, = ax.plot([], [], color=c, lw=2)
        self.dot, = ax.plot([], [], "o", color=c, ms=8, mec="white", zorder=5)
        ax.set_xlim(0, t_end); ax.set_ylim(min(d["torque"].min() * 1.1, -10), self.top * 1.2)
        ax.set_ylabel("torque (Nm)"); ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        self.value = ax.text(0.99, 0.97, "", transform=ax.transAxes, ha="right", va="top", fontsize=11, weight="bold", color=c)

    def update(self, t):
        d, i = self.d, min(int(round(t * 200)), len(self.d["t"]) - 1)
        a, q, v = d["angle"][i], d["torque"][i], d["speed"][i]
        leg, foot = shank(a, self.m)
        ankle = 1.05 * leg
        self.low.set_data([0.05 * leg[0], ankle[0]], [0.05 * leg[1], ankle[1]])
        toe = ankle + 0.3 * foot
        self.foot.set_data([ankle[0], toe[0]], [ankle[1], toe[1]])
        self.arm.set_data([0, 0.85 * leg[0]], [0, 0.85 * leg[1]])
        self.pad.set_data([0.85 * leg[0]], [0.85 * leg[1]])
        self.arc.theta1, self.arc.theta2 = (0, a) if self.m == "Hamstrings" else (-a, 0)
        self.muscle.set_alpha(0.12 + 0.88 * np.clip(q / self.top, 0, 1))     # darker = more torque
        self.angle.set_text(f"knee bend: {a:.0f}°")
        done = t > d["t"][-1]
        self.phase.set_text("test finished" if done else "turning point" if abs(v) < 20 else
                            "test movement (60°/s)" if v > 0 else "return movement (120°/s)")
        self.line.set_data(d["t"][:i + 1], d["torque"][:i + 1])
        self.dot.set_data([d["t"][i]], [q])
        self.value.set_text(f"{q:.0f} Nm")


fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), dpi=80, width_ratios=[1, 1.25])
t_end = max(load(m)["t"][-1] for m in ["Quadriceps", "Hamstrings"])
rows = [Row(*axes[k], m, t_end) for k, m in enumerate(["Quadriceps", "Hamstrings"])]
axes[1, 1].set_xlabel("time (s)")
fig.suptitle(f"{LEG} leg, {MODE.lower()} tests at {SPEED:g} x real speed (green = test movement at 60°/s)", fontsize=12)
fig.tight_layout()


def draw(k):
    for row in rows:
        row.update(k / FPS * SPEED)


out = Path("results/animations")
out.mkdir(parents=True, exist_ok=True)
name = out / f"leg_motion_{LEG.lower()}_{MODE.lower()}.gif"
frames = int(np.ceil((t_end / SPEED + 1) * FPS))                         # 1 s pause at the end
FuncAnimation(fig, draw, frames=frames).save(name, writer=PillowWriter(fps=FPS))
print(name, frames, "frames", round(name.stat().st_size / 1e6, 1), "MB")
