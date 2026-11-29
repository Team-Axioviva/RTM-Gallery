r"""
Double pendulum — RTM render (30 s @ 1080p60), v5.

Timeline (no on-screen text — user rule 11-27):
  0-1 s    pendulum held at its IC, pivot at frame centre
  1-6 s    swing (continuous fading ribbon trails, MeshBatch)
  6-13 s   force diagram: only the NET force on each bob (red arrows,
           one per bob; components not drawn)
  13-30 s  L-t / V-t / T-t graph panel (right): three stacked scrolling lanes
           (L ink top, V cyan middle, T gold bottom), last 7 s visible with
           "now" pinned at the right edge. Single letters identify the lanes.
  20-30 s  chaos: two ghosts fade in AT the main pendulum's current state
           with theta2 += +-1e-3 (indistinguishable at the add), then diverge.

One master Animation drives every mobject and the trail MeshBatch as a pure
function of t (per-frame point writes via set_points_as_corners /
put_start_and_end_on; timed fades via set_opacity ramps; ribbon alphas in
mesh colours).
"""
import ctypes
import os

import numpy as np

import real_time_manim  # noqa: F401  (must be first)
from real_time_manim import (Scene, Text, Line, Circle, VMobject, VGroup,
                             Dot, Animation, RIGHT, DOWN, UP, LEFT)
from real_time_manim.mesh import MeshBatch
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
BG = "#000000"
INK = "#FFFAFB"
DIM = "#828481"
GOLD = "#17B6CF"   # style v2: BLUE1
CYAN = "#FFF000"   # style v2: YELLOW
WHITE = "#FFFFFF"

FPS = 60.0
DUR = 30.0
PIV3 = np.array([0.0, 0.0, 0.0])          # pendulum at frame centre

PEND_COL = [GOLD, WHITE, DIM]             # main, ghost+, ghost-
PEND_W = [5.5, 3.0, 3.0]                  # rod stroke widths

NET_SCALE = 0.07         # net-force arrows only; smaller than the v6 unified scale
NET_CAP = 2.0            # display saturation for whip spikes
F_MIN = 0.05
F_PAD = 0.11
HEAD_L, HEAD_W = 0.22, 0.09

# ---- continuous ribbon trails (MeshBatch) ----
TRAIL_N = 120            # trail length in frames (2 s)
TRAIL_OP = 0.5           # head opacity; tail fades quadratically
TR_FADE = 0.875          # tail keeps (1 - TR_FADE)^2 of head opacity
TR_W = 0.018             # ribbon half-width (world) ~4.9 px full width
TRAIL_RGB = {            # (r, g, b) floats for the mesh colours
    "gold": (0.949, 0.776, 0.427),
    "white": (1.0, 0.965, 0.910),
    "dim": (0.482, 0.576, 0.651),
}
RED = "#ef532c"          # net force arrows (style-table red)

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
    head.set_fill(color, 1.0)   # solid triangle (painter fills closed paths)
    return VGroup(line, head)


def set_arrow(grp, tail, vec, alpha, scale=NET_SCALE, cap=NET_CAP):
    """Place arrow grp (line + triangle head) from tail along vec."""
    line, head = grp
    L = float(np.hypot(vec[0], vec[1]))
    if L < F_MIN or alpha <= 1e-4:
        grp.set_opacity(0.0)
        return
    u = vec / L
    length = min(L * scale, cap)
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
        (self.rod, self.bob, self.mesh, self.arrows,
         self.frame, self.baselines, self.curves) = mobs
        self.trail_col = [TRAIL_RGB["gold"], TRAIL_RGB["white"],
                          TRAIL_RGB["dim"]]
        self.qs = self.mesh.quads
        self.cs = self.mesh.colors

    def write_frame(self, k, t):
        # ---- pendulums (rods, bobs) ----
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

        # ---- continuous ribbon trails (MeshBatch, one quad per segment) ----
        self.cs[:, :, 3] = 0.0
        for i in range(3):
            t0 = 1.05 if i == 0 else 20.05
            k0 = int(np.ceil(t0 * FPS))
            start = max(k0, k - TRAIL_N + 1)
            a_glob = 1.0 if i == 0 else ghost_a
            if k > start and a_glob > 1e-4:
                pts = P2[i, start:k + 1]
                nseg = pts.shape[0] - 1
                d = np.diff(pts, axis=0)
                leng = np.hypot(d[:, 0], d[:, 1]) + 1e-9
                nrm = np.column_stack([-d[:, 1] / leng, d[:, 0] / leng])
                off = nrm * TR_W
                p0 = pts[:-1]
                p1 = pts[1:]
                q0 = i * TRAIL_N
                sl = slice(q0, q0 + nseg)
                self.qs[sl, 0, :2] = p0 - off
                self.qs[sl, 1, :2] = p0 + off
                self.qs[sl, 2, :2] = p1 + off
                self.qs[sl, 3, :2] = p1 - off
                self.qs[sl, :, 2] = 0.0
                u = (np.arange(nseg, 0, -1) - 0.5) / TRAIL_N
                alpha = TRAIL_OP * (1.0 - TR_FADE * np.clip(u, 0.0, 1.0)) ** 2
                self.cs[sl, :, :3] = self.trail_col[i]
                self.cs[sl, :, 3] = (alpha * a_glob)[:, None]

        # ---- force diagram (phase 2): NET force only, one red arrow per bob
        f_a = sstep((t - 6.0) / 0.8) * (1.0 - sstep((t - 12.8) / 0.6))
        f_net1 = FMAIN[k, 0] + FMAIN[k, 1] + FMAIN[k, 2]   # on bob1
        f_net2 = FMAIN[k, 3] + FMAIN[k, 4]                 # on bob2
        set_arrow(self.arrows[0], P1[0, k], f_net1, f_a)
        set_arrow(self.arrows[1], P2[0, k], f_net2, f_a)

        # ---- L-t / V-t / T-t graph (phase 3): three scrolling lanes ----
        e_a = sstep((t - G_E_IN) / G_FADE)
        self.frame.set_opacity(e_a)
        self.baselines.set_opacity(e_a)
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

        FONT = "Times New Roman"

        # ---- trail MeshBatch (continuous ribbons, under the painter) ----
        mesh = MeshBatch()
        mesh.quads = np.zeros((3 * TRAIL_N, 4, 3), dtype=np.float64)
        mesh.colors = np.zeros((3 * TRAIL_N, 4, 4), dtype=np.float32)
        win.set_mesh(mesh)

        # pendulum: 3 x (rod1, rod2), (bob1, bob2)
        rod, bob = [], []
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
            self.add(r1, r2, b1, b2)

        pivot = Circle(radius=0.075, color=INK).set_fill(INK, 1.0)
        self.add(pivot)

        # force arrows on the main pendulum: NET force only — one red
        # arrow per bob
        arrows = [make_arrow(RED, 8) for _ in range(2)]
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
            Text("L", font=FONT, font_size=24, color=INK),
            Text("V", font=FONT, font_size=24, color=CYAN),
            Text("T", font=FONT, font_size=24, color=GOLD),
        ]
        letters[0].move_to(np.array([GX0 - 0.28, L_C, 0.0]))
        letters[1].move_to(np.array([GX0 - 0.28, V_C, 0.0]))
        letters[2].move_to(np.array([GX0 - 0.28, T_C, 0.0]))
        frame = VGroup(border, *letters)
        frame.set_opacity(0.0)
        self.add(frame)

        curves = [VMobject() for _ in range(3)]
        for curve, col in zip(curves, (INK, CYAN, GOLD)):
            curve.set_stroke(col, 3.0)
            curve.set_fill(BG, 1.0)   # invisible closed-chord fill
            curve.set_opacity(0.0)
            self.add(curve)

        # baselines painted AFTER the curves so the BG-coloured curve fills
        # (between curve and chord) cannot erase them
        baselines.set_opacity(0.0)
        self.add(baselines)

        # 30 Hz curve sources + per-lane y-maps: L (ink), V (cyan), T (gold)
        yL = lambda a: L_C + a / E0 * L_HALF
        yV = lambda a: V_C - VT_HALF + a / E0 * 2.0 * VT_HALF
        yT = lambda a: T_C - VT_HALF + a / E0 * 2.0 * VT_HALF

        mobs = (rod, bob, mesh, arrows, frame, baselines, curves)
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
