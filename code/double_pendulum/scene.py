r"""
Double pendulum — RTM render (30 s @ 1080p60), v2.

Timeline (no on-screen text — user rule 11-27):
  0-1 s    pendulum held at its IC, pivot at frame centre
  1-6 s    swing
  6-13 s   force diagram: gravity (ink) + rod tensions (gold/cyan) on both bobs
  13-30 s  L-t / V-t / T-t graph panel (right): three stacked scrolling lanes
           (L ink top, V cyan middle, T gold bottom), last 7 s visible with
           "now" pinned at the right edge. Single letters identify the lanes.
  20-30 s  chaos: two ghosts fade in AT the main pendulum's current state
           with theta2 += +-1e-3 (indistinguishable at the add), then diverge.

One master Animation drives every mobject as a pure function of t
(per-frame point writes via set_points_as_corners / put_start_and_end_on;
timed fades via set_opacity ramps).
"""
import ctypes
import os

import numpy as np

import real_time_manim  # noqa: F401  (must be first)
from real_time_manim import (Scene, Text, Line, Circle, VMobject, VGroup,
                             Dot, Animation, RIGHT, DOWN, UP, LEFT)
from real_time_manim.vulkan_bind import MLWindow

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = np.load(os.path.join(HERE, "data", "frames.npz"))
P1, P2 = DATA["P1"], DATA["P2"]           # (3, 1800, 2)
FMAIN = DATA["FMAIN"]                     # (1800, 5, 2)
KE, PE, E0 = DATA["KE"], DATA["PE"], float(DATA["E0"])
LAG = KE - PE
N_FR = P1.shape[1]

# 30 Hz curve sources for the scrolling graph lanes
IDX30 = np.arange(0, N_FR, 2)
TS30 = IDX30 / 60.0
KE30, PE30, LAG30 = KE[IDX30], PE[IDX30], LAG[IDX30]
N30 = len(IDX30)

# ---- style (rtm-style-params table) ----
BG = "#070b14"
INK = "#efe9dc"
DIM = "#7b93a6"
GOLD = "#f2c66d"
CYAN = "#6fd6cd"
WHITE = "#fff6e8"

FPS = 60.0
DUR = 30.0
PIV3 = np.array([0.0, 0.0, 0.0])          # pendulum at frame centre

PEND_COL = [GOLD, WHITE, DIM]             # main, ghost+, ghost-
PEND_W = [5.5, 3.0, 3.0]                  # rod stroke widths

F_SCALE = 0.045
F_CAP = 1.8
F_MIN = 0.05
F_PAD = 0.11
HEAD_L, HEAD_W = 0.22, 0.09

TRAIL_N = 120
TRAIL_CHUNKS = 8
CHUNK_LEN = TRAIL_N // TRAIL_CHUNKS
TRAIL_OP = 0.5            # newest-chunk opacity; older chunks fade to ~0.06

# ---- graph panel geometry (right side): three stacked scrolling lanes ----
GX0, GX1 = 2.8, 6.9
GY0, GY1 = -2.6, 2.6
GW = GX1 - GX0
LANE_H = 1.2             # per-lane height
LANE_GAP = 0.35
PAD = 0.45               # padding inside the border (top/bottom)
L_C = GY1 - PAD - LANE_H / 2.0     # L lane centre (top lane)
V_C = 0.0                          # V lane centre (middle lane)
T_C = GY0 + PAD + LANE_H / 2.0     # T lane centre (bottom lane)
VT_HALF = 0.6           # V/T lanes: 0..E0 maps to +-0.6 around the lane bottom
L_HALF = 0.55           # L lane: -E0..+E0 maps to +-0.55 around the lane centre
G_E_IN = 13.4           # graph panel fade-in start
G_FADE = 0.8            # fade duration
WINDOW = 7.0            # seconds visible, scrolling left
WIN_PTS = int(WINDOW * 30) + 1          # curve points in the visible window
X_NOW = GX1 - 0.05      # "now" pinned at the right edge
X_SCROLL = (GX1 - GX0 - 0.1) / WINDOW   # world units per second


def sstep(x):
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def patch_background(win):
    try:
        if getattr(win, "_set_background", None) is None:
            fn = win.dll.Render_SetBackgroundColor
            fn.restype = None
            fn.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
            win._set_background = fn
        print("[bg] background colour active")
    except Exception as exc:
        print("[bg] patch skipped:", exc)


def make_arrow(color, width=7):
    line = Line(PIV3, PIV3 + np.array([1.0, 0.0, 0.0]), color=color)
    line.set_stroke(color, width)
    head = VMobject()
    head.set_stroke(color, 3.5)
    return VGroup(line, head)


def set_arrow(grp, tail, vec, alpha):
    """Place arrow grp (line + triangle head) from tail along vec."""
    line, head = grp
    L = float(np.hypot(vec[0], vec[1]))
    if L < F_MIN or alpha <= 1e-4:
        grp.set_opacity(0.0)
        return
    u = vec / L
    length = min(L * F_SCALE, F_CAP)
    # clamp tip inside frame (half-extents 7.05 x 3.92)
    for _ in range(60):
        tip = tail + u * length
        if (-7.05 <= tip[0] <= 7.05) and (-3.92 <= tip[1] <= 3.92):
            break
        length *= 0.95
    t3 = np.array([tail[0], tail[1], 0.0])
    tip3 = np.array([tip[0], tip[1], 0.0])
    line.put_start_and_end_on(t3 + np.array([u[0], u[1], 0.0]) * F_PAD, tip3)
    perp = np.array([-u[1], u[0], 0.0])
    head.set_points_as_corners(np.array([
        tip3 - np.array([u[0], u[1], 0.0]) * HEAD_L + perp * HEAD_W,
        tip3,
        tip3 - np.array([u[0], u[1], 0.0]) * HEAD_L - perp * HEAD_W,
        tip3 - np.array([u[0], u[1], 0.0]) * HEAD_L + perp * HEAD_W,
    ]))
    grp.set_opacity(alpha)


class PendAnim(Animation):
    def __init__(self, mobs, **kwargs):
        super().__init__(Dot(point=np.zeros(3), radius=0.001), **kwargs)
        (self.rod, self.bob, self.trail, self.arrows,
         self.panel, self.curves) = mobs

    def write_frame(self, k, t):
        # ---- pendulums (rods, bobs, trails) ----
        ghost_a = sstep((t - 20.0) / 1.0)
        for i in range(3):
            p1 = P1[i, k]
            p2 = P2[i, k]
            a = 1.0 if i == 0 else ghost_a
            self.rod[i][0].put_start_and_end_on(PIV3, np.array([p1[0], p1[1], 0.0]))
            self.rod[i][1].put_start_and_end_on(np.array([p1[0], p1[1], 0.0]),
                                                np.array([p2[0], p2[1], 0.0]))
            self.bob[i][0].move_to(np.array([p1[0], p1[1], 0.0]))
            self.bob[i][1].move_to(np.array([p2[0], p2[1], 0.0]))
            self.rod[i][0].set_opacity(a)
            self.rod[i][1].set_opacity(a)
            self.bob[i][0].set_opacity(a)
            self.bob[i][1].set_opacity(a)
            # trail: last TRAIL_N bob2 positions, pure function of frame k,
            # split into age chunks with per-chunk opacity (RTM ignores
            # stroke opacity; object opacity works and repaints)
            t0 = 1.05 if i == 0 else 20.05
            k0 = int(np.ceil(t0 * FPS))
            for c in range(TRAIL_CHUNKS):
                c_lo = max(k - (c + 1) * CHUNK_LEN + 1, k0)
                c_hi = k - c * CHUNK_LEN
                if c_hi >= c_lo:
                    pts = P2[i, c_lo:c_hi + 1]
                    self.trail[i][c].set_points_as_corners(
                        np.column_stack([pts, np.full(len(pts), 0.05)]))
                    self.trail[i][c].set_opacity(
                        a * TRAIL_OP * (1.0 - c / TRAIL_CHUNKS))
                else:
                    self.trail[i][c].set_opacity(0.0)

        # ---- force diagram (phase 2) ----
        f_a = sstep((t - 6.0) / 0.8) * (1.0 - sstep((t - 12.8) / 0.6))
        for j in range(5):
            f = FMAIN[k, j]
            tail = P1[0, k] if j < 3 else P2[0, k]
            set_arrow(self.arrows[j], tail, f, f_a)

        # ---- L-t / V-t / T-t graph (phase 3): three scrolling lanes ----
        e_a = sstep((t - G_E_IN) / G_FADE)
        self.panel.set_opacity(e_a)
        if e_a > 1e-4:
            hi = min(int(t * 30), N30 - 1)
            lo = max(hi - WIN_PTS + 1, 0)
            sl = slice(lo, hi + 1)
            xs = X_NOW - (t - TS30[sl]) * X_SCROLL
            m = xs >= GX0 + 0.05
            for curve, y30, ymap in self.curve_maps:
                if m.sum() >= 2:
                    pts_x = xs[m]
                    curve.set_points_as_corners(np.column_stack([
                        pts_x,
                        ymap(y30[sl][m]),
                        np.full(pts_x.shape[0], 0.05)]))
                    curve.set_opacity(e_a)
                else:
                    curve.set_opacity(0.0)
        else:
            for curve, _, _ in self.curve_maps:
                curve.set_opacity(0.0)

    def interpolate_mobject(self, alpha):
        t = alpha * self.run_time
        k = int(round(t * FPS))
        if k > N_FR - 1:
            k = N_FR - 1
        self.write_frame(k, t)


class DoublePendulum(Scene):
    def construct(self):
        win = MLWindow(960, 540)
        win.scene = self
        self.play = win.play
        patch_background(win)
        self.camera.background_color = BG

        FONT = "Baskerville"

        # pendulum: 3 x (rod1, rod2), (bob1, bob2)
        rod, bob, trail = [], [], []
        for i in range(3):
            col = PEND_COL[i]
            w = PEND_W[i]
            r1 = Line(PIV3, PIV3 + np.array([0.0, -1.0, 0.0]), color=col)
            r2 = Line(PIV3 + np.array([0.0, -1.0, 0.0]),
                      PIV3 + np.array([0.0, -2.0, 0.0]), color=col)
            r1.set_stroke(col, w)
            r2.set_stroke(col, w)
            rod.append([r1, r2])
            b1 = Circle(radius=0.10, color=col).set_fill(col, 0.9)
            b2 = Circle(radius=0.10, color=col).set_fill(col, 0.9)
            b1.set_stroke(INK if i == 0 else BG, 2.0 if i == 0 else 1.0)
            b2.set_stroke(INK if i == 0 else BG, 2.0 if i == 0 else 1.0)
            bob.append([b1, b2])
            tr = [VMobject() for _ in range(TRAIL_CHUNKS)]
            for tch in tr:
                tch.set_stroke(col, 2.5)
            trail.append(tr)
            self.add(r1, r2, b1, b2)
            for tch in tr:
                self.add(tch)

        pivot = Circle(radius=0.075, color=INK).set_fill(INK, 1.0)
        self.add(pivot)

        # force arrows on the main pendulum: [g1, T1, T21, g2, T2]
        arrows = [make_arrow(c, 5) for c in (INK, GOLD, CYAN, INK, CYAN)]
        for grp in arrows:
            grp.set_opacity(0.0)
            self.add(grp)

        # ---- graph panel (phase 3): L / V / T scrolling lanes ----
        # border as 4 Lines: RTM fills Rectangle even with fill_opacity=0
        border = VGroup(
            Line(np.array([GX0, GY0, 0.0]), np.array([GX0, GY1, 0.0])),
            Line(np.array([GX0, GY1, 0.0]), np.array([GX1, GY1, 0.0])),
            Line(np.array([GX1, GY1, 0.0]), np.array([GX1, GY0, 0.0])),
            Line(np.array([GX1, GY0, 0.0]), np.array([GX0, GY0, 0.0])),
        )
        for ln in border:
            ln.set_stroke(DIM, 1.2)
        # per-lane zero baselines (L baseline = lane centre, V/T = lane bottom)
        baselines = VGroup(
            Line(np.array([GX0 + 0.05, L_C, 0.0]),
                 np.array([GX1 - 0.05, L_C, 0.0])),
            Line(np.array([GX0 + 0.05, V_C - VT_HALF, 0.0]),
                 np.array([GX1 - 0.05, V_C - VT_HALF, 0.0])),
            Line(np.array([GX0 + 0.05, T_C - VT_HALF, 0.0]),
                 np.array([GX1 - 0.05, T_C - VT_HALF, 0.0])),
        )
        for ln in baselines:
            ln.set_stroke(DIM, 0.8)
        # single-letter curve identifiers, left of the border, lane-centred
        letters = [
            Text("L", font=FONT, font_size=22, color=INK),
            Text("V", font=FONT, font_size=22, color=CYAN),
            Text("T", font=FONT, font_size=22, color=GOLD),
        ]
        letters[0].move_to(np.array([GX0 - 0.28, L_C, 0.0]))
        letters[1].move_to(np.array([GX0 - 0.28, V_C, 0.0]))
        letters[2].move_to(np.array([GX0 - 0.28, T_C, 0.0]))
        panel = VGroup(border, baselines, *letters)
        panel.set_opacity(0.0)
        self.add(panel)

        curves = [VMobject() for _ in range(3)]
        for curve, col in zip(curves, (INK, CYAN, GOLD)):
            curve.set_stroke(col, 3.0)
            curve.set_opacity(0.0)
            self.add(curve)

        # 30 Hz curve sources + per-lane y-maps: L (ink), V (cyan), T (gold)
        yL = lambda a: L_C + a / E0 * L_HALF
        yV = lambda a: V_C - VT_HALF + a / E0 * 2.0 * VT_HALF
        yT = lambda a: T_C - VT_HALF + a / E0 * 2.0 * VT_HALF

        mobs = (rod, bob, trail, arrows, panel, curves)
        anim = PendAnim(mobs, run_time=DUR)
        anim.curve_maps = [(curves[0], LAG30, yL), (curves[1], PE30, yV),
                           (curves[2], KE30, yT)]
        anim.write_frame(0, 0.0)
        win.play(anim, run_time=DUR)
        win.close()


if __name__ == "__main__":
    # NOTE: fast_record_scene produced a frozen video for this mobject-only
    # scene (10 unique decoded frames of 1800; stills were fine). Record via
    # the FrameServer render_at loop instead — see record.py.
    from record import render
    render()
