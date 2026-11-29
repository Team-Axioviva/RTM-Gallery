"""Navier-Stokes finite-time blowup -- 30 s RTM scene, v4: streamlines.

Faithful to OpenAI, "Finite Time Blowup for Navier-Stokes" (manuscript
released 2026-09-08, 166 pp). Reference physics (their Section 2):

  - axisymmetric flow, singularity at the origin at time t = 1;
  - inner core: fluid spirals INWARD and flows AXIAL OUTWARD on opposite
    sides of a dividing layer near z = 0, with a small upward bias
    (u_z != 0 at z = 0) -- the deliberate asymmetry of the paper;
  - |u_theta|, |u_z| ~ tau^-(1/2+h) -> infinity, |u_r| = O(tau^-1/2),
    u_theta vanishes on the axis (regularized swirl);
  - core kinetic energy -> 0 while speeds -> infinity;
  - FORCED equation: du/dt + (u.grad)u - nu Delta u + grad p = f.

Visualisation (v4, per user): the velocity field is drawn as STREAMLINES
(instantaneous integral curves of the frozen direction field; the direction
field is self-similar up to the tiny h drift, so the lines are static while
the flow accelerates along them -- exactly the paper's fixed-profile blowup).
Colour = |u| (sigmoid ramp, saturates as |u| -> infinity); slow parts dim +
transparent. Footprint fixed (user rule), no annulus, no pulses, no FX
(user rule).

Timeline (30.0 s, 60 fps):
  0.0-1.2   forced NS equation fades in at screen centre
  1.2-2.0   hold
  2.0-3.8   equation slides to top-left and shrinks
  4.2-5.2   3D axes fade in; camera orbit starts (28 deg/s)
  5.4-7.4   streamlines reveal along z (tau frozen at 1)
  7.4-25.0  physics time runs tau: 1 -> 0 (t=1 maps to video t=25);
            speeds along the lines grow with the paper's exponents,
            colours run blue -> cyan -> white (sigmoid saturation);
            caption: |u|_inf -> inf while core energy -> 0
  25.0      blowup: the field holds its saturated white-hot state;
            equation pops and fades
  29.4-30.0 global fade to black
"""
import ctypes
import os
import sys

import numpy as np

import real_time_manim  # noqa: F401  (must be first; installs bundled manim)
from real_time_manim import (DEGREES, Animation, MathTex, MeshBatch,
                             MLWindow, Rectangle, Text, ThreeDScene)
from real_time_manim.frames import FrameServer
from real_time_manim.rate_functions import linear
from real_time_manim.record import fast_record_scene

# ----------------------------------------------------------------- knobs ----
T_TOTAL = 30.0
T_EQ_IN = 1.2      # equation fade-in
T_EQ_HOLD = 2.0    # hold at centre
T_EQ_MOVE = 3.8    # done sliding to corner
T_AXES0, T_AXES1 = 4.2, 5.2
T_REV0, T_REV1 = 5.4, 7.4
T_PHY0 = 7.4       # physics time t=0 (tau=1)
T_BLOW = 25.0      # physics time t=1 (tau=0): blowup
T_FADE0 = 29.4

PHI = 70.0         # camera elevation (90 - eps)
THETA0 = -80.0     # start azimuth
ORBIT = 28.0       # deg/s after T_AXES0

# --- self-similar scaling (paper) ---------------------------------------------
H = 0.01           # 0 < h < 1/100
E_TH = 0.5 + H     # swirl/axial speed exponent
E_R = 0.5          # radial speed exponent
TAU_MIN = 2e-3

# --- similarity profiles --------------------------------------------------------
C1 = 2.0           # recirculation correction (in/out split, div-free partner)
C2 = 1.5           # axial outflow strength
J0 = 0.35          # upward bias (u_z != 0 at z=0 -- the paper's asymmetry)
A_SW, B_SW = 0.5, 0.9   # regularized swirl F = (A + B rho^1/5)/(1+z^2)
RHOC = 2.0         # swirl decay radius
LZ0 = 2.8          # axial half-extent (physical z = LZ0*zeta)

# --- streamline seeds / tracing ------------------------------------------------
SEEDS = [          # (rho0, n_angles, [zeta0 ...])
    (0.55, 10, [-0.7, 0.0, 0.7]),
    (0.95, 10, [-0.7, 0.0, 0.7]),
    (1.30, 10, [-0.7, 0.0, 0.7]),
    (1.90, 8, [0.0]),
]
DS = 0.05          # arc-length step
MAX_STEPS = 160
STOP_RHO = 2.35
STOP_Z = 1.03
AXIS_RHO = 0.015
SR = 0.020         # streamline tube radius

AXIS_R = 0.022
AXIS_LEN = 3.4
AXIS_SEG = 60

# --- magnitude response ---------------------------------------------------------
S_REF = 3.4
SIG_K, SIG_X0 = 3.5, 0.30

EQ_CORNER_W = 4.7

# -------------------------------------------------------------- style table --
BG = "#000000"
GOLD = np.array([0.090, 0.714, 0.812])   # style v2: BLUE1
CYAN = np.array([1.000, 0.941, 0.000])   # style v2: YELLOW
INK = np.array([1.000, 0.980, 0.984])
WHITE = np.array([1.0, 1.0, 1.0])
DIM = np.array([0.510, 0.518, 0.506])
AXIS_COL = {0: np.array([0.937, 0.325, 0.173]),   # palette red
            1: np.array([0.196, 0.624, 0.208]),   # palette green
            2: np.array([0.129, 0.478, 0.784])}   # palette deep blue
DEEP = np.array([0.071, 0.227, 0.322])
SHALLOW = np.array([0.090, 0.714, 0.812])
HOT = np.array([1.000, 0.980, 0.984])
CREAM = np.array([1.0, 1.0, 1.0])
RIMC = np.array([0.09, 0.71, 0.81])

LIGHT = np.array([-0.72, -0.28, 0.63]); LIGHT = LIGHT / np.linalg.norm(LIGHT)
AMBIENT, DIFFUSE, SPECULAR, SHININESS, RIM = 0.30, 0.90, 0.12, 32, 0.15
FOCAL = 20.0

GOLD_HEX = "#17B6CF"
WHITE_HEX = "#FFFFFF"
INK_HEX = "#FFFAFB"
DIM_HEX = "#828481"


def ss(t, a, b):
    u = np.clip((np.asarray(t, dtype=float) - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def lerp3(a, b, u):
    return np.asarray(a) * (1.0 - u) + np.asarray(b) * u


def _norm(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 1e-9, n, 1.0)


def _ramp(m):
    """|u| colour ramp: deep blue -> shallow cyan -> white-hot."""
    m = np.atleast_1d(np.clip(np.asarray(m, dtype=float), 0.0, 1.0))
    out = np.empty((m.shape[0], 3))
    lo = m <= 0.5
    out[lo] = lerp3(DEEP, SHALLOW, (m[lo] / 0.5)[:, None])
    hi = ~lo
    out[hi] = lerp3(SHALLOW, HOT, ((m[hi] - 0.5) / 0.5)[:, None])
    return out


def _m_of(mag):
    """Sigmoid response to |u|: [0, inf) -> (0, 1). Saturates at 1, so a
    speed that blows up to infinity is exactly handled (colour/alpha
    saturate) -- no clip, no inf/NaN in geometry."""
    return 1.0 / (1.0 + np.exp(-SIG_K * (mag / S_REF - SIG_X0)))


def field_u(rho, zeta, phi, tau):
    """Exactly divergence-free axisymmetric flow in similarity form.

    u_theta = tau^-E_TH * rho*(A + B rho^1/5)/(1+zeta^2)/(1+(rho/RHOC)^2)
    u_z     = tau^-E_TH * [-2C1(1-rho^2)/(1+rho^2)^3 (zeta^3-zeta)
                            + (C2 zeta + J0) e^-rho^2]
    u_r     = tau^-E_R  * [C1(3 zeta^2-1) rho/(1+rho^2)^2
                            - (C2/2)(1-e^-rho^2)/rho]
    Identically: d_rho(rho U_r) + rho d_zeta(U_z) = 0  ->  div u = 0
    (the C2 partner integrates (1-e^-rho^2), the C1 pair carries the
    in/out split; J0 is the axis bias, invisible to the divergence).
    Returns Cartesian (..., 3) arrays.
    """
    rho = np.asarray(rho, dtype=float)
    z = np.asarray(zeta, dtype=float)
    phi = np.asarray(phi, dtype=float)
    Uth = (rho * (A_SW + B_SW * rho ** 0.2) / (1.0 + z ** 2)
           / (1.0 + (rho / RHOC) ** 2))
    Uz = (-2.0 * C1 * (1.0 - rho ** 2) / (1.0 + rho ** 2) ** 3
          * (z ** 3 - z)
          + (C2 * z + J0) * np.exp(-rho ** 2))
    rr = np.where(rho > 1e-9, rho, 1e-9)
    Ur = (C1 * (3.0 * z ** 2 - 1.0) * rho / (1.0 + rho ** 2) ** 2
          - 0.5 * C2 * (1.0 - np.exp(-rho ** 2)) / rr)
    g_th = tau ** (-E_TH)
    g_r = tau ** (-E_R)
    cph = np.cos(phi)
    sph = np.sin(phi)
    u = np.stack([g_r * Ur * cph - g_th * Uth * sph,
                  g_r * Ur * sph + g_th * Uth * cph,
                  g_th * Uz], axis=-1)
    return u


class _Driver(Animation):
    """One 30 s play; every piece of state is a pure function of t."""

    def __init__(self, scene, carrier, run_time=T_TOTAL):
        super().__init__(carrier, run_time=run_time, rate_func=linear)
        self._scene = scene

    def interpolate_mobject(self, alpha):
        self._scene.write_frame_state(float(alpha) * self.run_time)


class NSBlowup(ThreeDScene):
    def construct(self):
        win = MLWindow(1920, 1080)
        win.scene = self
        self._patch_background(win)
        self.camera.background_color = BG
        self.set_camera_orientation(phi=PHI * DEGREES, theta=THETA0 * DEGREES)

        self._build_hud()
        self._build_mesh()
        win.set_mesh(self.batch)

        self.fade = Rectangle(width=14.5, height=8.3, fill_color="#000000",
                              fill_opacity=1.0, stroke_width=0)
        self.add_fixed_in_frame_mobjects(self.eq, self.fade,
                                         *self.labels.values(),
                                         *self.timer, *self.leg_rects,
                                         self.leg_slow, self.leg_fast,
                                         self.leg_u, self.ke_cap)
        self._tk = -1

        win.play(_Driver(self, carrier=self.fade), run_time=T_TOTAL)
        win.close()

    # ----------------------------------------------------------------- build
    @staticmethod
    def _patch_background(win):
        fn = getattr(win.dll, "Render_SetBackgroundColor", None)
        if fn is not None:
            fn.restype = None
            fn.argtypes = [ctypes.c_float] * 3
            win._set_background = fn

    def _build_hud(self):
        # --- the equation (forced, as in the paper) -------------------------
        self.eq = MathTex(
            r"\frac{\partial u}{\partial t} + (u\cdot\nabla)\,u",
            r"-\nu\,\Delta u + \nabla p",
            r"= f,\qquad \nabla\cdot u = 0",
            font_size=48,
        )
        self.eq_base_colors = [GOLD, CYAN, GOLD]
        for i, sm in enumerate(self.eq):
            sm.set_color(hex_from(self.eq_base_colors[i]))
        self.eq_natw = float(self.eq.width)
        self.eq_scale_corner = EQ_CORNER_W / self.eq_natw
        self.eq.scale_to_fit_width(EQ_CORNER_W)
        self.eq.move_to([0.0, 1.8, 0.0])   # style v2: centred upper, no corner
        self.corner_center = self.eq.get_center()
        self.eq.scale_to_fit_width(self.eq_natw)
        self.eq.move_to([0, 0, 0])

        # --- axis tip labels ------------------------------------------------
        self.tips = {"x": np.array([3.55, 0.0, 0.0]),
                     "y": np.array([0.0, 3.55, 0.0]),
                     "z": np.array([0.0, 0.0, 3.95])}
        self.labels = {}
        for name, tip in self.tips.items():
            lab = Text(name, font_size=26, color=INK_HEX)
            lab.set_opacity(0.0)
            self.labels[name] = lab

        # --- |u| colour legend (bottom, centred) ---------------------------
        self.leg_rects = []
        n_strip, x0, y0, sw, sh = 26, -1.43, -3.3, 0.11, 0.16
        for i in range(n_strip):
            m = i / (n_strip - 1)
            r = Rectangle(width=sw, height=sh,
                          fill_color=hex_from(_ramp(m)[0] * (0.30 + 0.70 * m)),
                          fill_opacity=1.0, stroke_width=0)
            r.move_to([x0 + sw * (i + 0.5), y0, 0])
            r.set_opacity(0.0)
            self.leg_rects.append(r)
        self.leg_slow = Text("slow", font_size=24, color=DIM_HEX)
        self.leg_slow.move_to([x0 - 0.62, y0, 0])
        self.leg_slow.set_opacity(0.0)
        self.leg_fast = Text("fast", font_size=24, color=WHITE_HEX)
        self.leg_fast.move_to([x0 + n_strip * sw + 0.62, y0, 0])
        self.leg_fast.set_opacity(0.0)
        self.leg_u = Text("|u|", font_size=24, color=INK_HEX)
        self.leg_u.move_to([x0 + n_strip * sw / 2, y0 + 0.30, 0])
        self.leg_u.set_opacity(0.0)

        # --- late caption: speeds diverge, core energy dies ------------------
        self.ke_cap = MathTex(
            r"\|u\|_{L^\infty}\to\infty,\qquad E_{core}\to 0",
            font_size=36,
        )
        self.ke_cap.move_to([0.0, -2.6, 0])
        self.ke_cap.set_opacity(0.0)

        # --- timer -----------------------------------------------------------
        self.timer = []
        for k in range(int(T_TOTAL) + 1):
            txt = Text(f"t = {k} s", font_size=28, color=DIM_HEX)
            txt.move_to([0.0, -3.8, 0.0])
            txt.set_opacity(0.0)
            self.timer.append(txt)
        self.timer[0].set_opacity(1.0)

    # ------------------------------------------------------------------ mesh
    def _build_mesh(self):
        self.q_ax = AXIS_SEG * 4 * 3
        self._build_streams()
        self.batch = MeshBatch()
        self.batch.append(
            np.zeros((self.q_ax + self.q_str, 4, 3), dtype=np.float64),
            np.zeros((self.q_ax + self.q_str, 4, 4), dtype=np.float32),
        )
        self._build_axes()
        # streamline geometry is static: write it once
        self.batch.quads[self.q_ax:self.q_ax + self.q_str] = self.str_quads

    def _trace(self, rho0, phi0, zeta0):
        """RK4 integral curve of the unit direction field, arc-length ds."""
        r, p, z = rho0, phi0, zeta0
        rs, ps, zs = [r], [p], [z]
        for _ in range(MAX_STEPS):
            def f(rr, pp, zz):
                u = np.asarray(field_u(rr, zz, pp, 1.0)).reshape(3)
                n = float(np.linalg.norm(u))
                if n < 1e-6:
                    return 0.0, 0.0, 0.0
                v = u / n
                dphi = v[1] / max(rr, 1e-9)
                return float(v[0]), float(dphi), float(v[2])

            k1 = f(r, p, z)
            k2 = f(r + 0.5 * DS * k1[0], p + 0.5 * DS * k1[1],
                   z + 0.5 * DS * k1[2])
            k3 = f(r + 0.5 * DS * k2[0], p + 0.5 * DS * k2[1],
                   z + 0.5 * DS * k2[2])
            k4 = f(r + DS * k3[0], p + DS * k3[1], z + DS * k3[2])
            r += DS / 6.0 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            p += DS / 6.0 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            z += DS / 6.0 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
            if r > STOP_RHO or r < AXIS_RHO or abs(z) > STOP_Z:
                break
            rs.append(r)
            ps.append(p)
            zs.append(z)
        return (np.array(rs), np.array(ps), np.array(zs))

    def _build_streams(self):
        quads, nrm = [], []
        m_rho, m_zet, m_phi, s_z, soft, taper = [], [], [], [], [], []
        zhat = np.array([0.0, 0.0, 1.0])
        xhat = np.array([1.0, 0.0, 0.0])
        for rho0, n_ang, zetas in SEEDS:
            for zeta0 in zetas:
                for k in range(n_ang):
                    phi0 = 2.0 * np.pi * k / n_ang
                    r, p, z = self._trace(rho0, phi0, zeta0)
                    if len(r) < 3:
                        continue
                    xyz = np.stack([r * np.cos(p), r * np.sin(p), LZ0 * z],
                                   axis=1)
                    n_v = xyz.shape[0]
                    d = _norm(xyz[1:] - xyz[:-1])
                    d_v = np.vstack([d, d[-1:]])
                    # parallel-transport the tube frame along the curve so
                    # the cross-section rotates smoothly (no per-segment
                    # reference flips -> continuous surface)
                    e1 = np.cross(d_v[0], zhat)
                    if np.linalg.norm(e1) < 1e-6:
                        e1 = np.cross(d_v[0], xhat)
                    e1 = e1 / np.linalg.norm(e1)
                    e1s = np.empty((n_v, 3))
                    e2s = np.empty((n_v, 3))
                    e1s[0] = e1
                    e2s[0] = np.cross(d_v[0], e1)
                    for i in range(1, n_v):
                        axis = np.cross(d_v[i - 1], d_v[i])
                        s = np.linalg.norm(axis)
                        if s > 1e-9:
                            kk = axis / s
                            th = np.arcsin(min(s, 1.0))
                            e1 = (e1 * np.cos(th)
                                  + np.cross(kk, e1) * np.sin(th)
                                  + kk * (kk @ e1) * (1.0 - np.cos(th)))
                        e1 = e1 - (e1 @ d_v[i]) * d_v[i]
                        n1 = np.linalg.norm(e1)
                        e1 = e1 / n1 if n1 > 1e-9 else e1s[i - 1]
                        e1s[i] = e1
                        e2s[i] = np.cross(d_v[i], e1)
                    ring = (np.stack([e1s, e2s, -e1s, -e2s], axis=1) * SR)
                    A = xyz[:, None, :] + ring          # vertex rings
                    j = np.arange(4)
                    jn = (j + 1) % 4
                    q = np.stack([A[:-1, j], A[:-1, jn], A[1:, jn], A[1:, j]],
                                 axis=2).reshape(-1, 4, 3)
                    n = _norm(np.cross(q[:, 3] - q[:, 0],
                                       q[:, 1] - q[:, 0]))
                    n_seg = n_v - 1
                    quads.append(q)
                    nrm.append(n)
                    mid = 0.5 * (xyz[:-1] + xyz[1:])
                    m_rho.append(np.linalg.norm(mid[:, :2], axis=1))
                    m_zet.append(mid[:, 2] / LZ0)
                    m_phi.append(np.arctan2(mid[:, 1], mid[:, 0]))
                    s_z.append((1.0 - mid[:, 2] / LZ0) / 2.0)
                    soft.append(np.exp(-((m_rho[-1] / 1.85) ** 6
                                         + (np.abs(m_zet[-1]) / 1.25) ** 8)))
                    i_ = np.arange(n_seg)
                    taper.append(np.clip(np.minimum((i_ + 1.0) / 3.0,
                                                    (n_seg - i_) / 4.0),
                                         0.0, 1.0))
        self.str_quads = np.concatenate(quads, axis=0)
        self.str_n = np.concatenate(nrm, axis=0)
        self.m_rho = np.concatenate(m_rho)
        self.m_zet = np.concatenate(m_zet)
        self.m_phi = np.concatenate(m_phi)
        self.s_z = np.concatenate(s_z)
        self.soft = np.concatenate(soft)
        self.taper = np.concatenate(taper)
        self.q_str = self.str_quads.shape[0]
        self.n_seg = self.m_rho.shape[0]
        print(f"[ns] streamlines: {self.n_seg} segments, "
              f"{self.q_str} quads (+{self.q_ax} axes)")

    def _build_axes(self):
        quads, cols, nrm = [], [], []
        for axis, u in enumerate([np.array([1., 0, 0]),
                                  np.array([0., 1, 0]),
                                  np.array([0., 0, 1])]):
            if axis == 0:
                e1, e2 = np.array([0., 1, 0]), np.array([0., 0, 1])
            elif axis == 1:
                e1, e2 = np.array([0., 0, 1]), np.array([1., 0, 0])
            else:
                e1, e2 = np.array([1., 0, 0]), np.array([0., 1, 0])
            ring = np.array([e1, e2, -e1, -e2]) * AXIS_R
            for i in range(AXIS_SEG):
                p = u * (-AXIS_LEN + 2 * AXIS_LEN * i / AXIS_SEG)
                q = u * (-AXIS_LEN + 2 * AXIS_LEN * (i + 1) / AXIS_SEG)
                for j in range(4):
                    a = p + ring[j]
                    b = p + ring[(j + 1) % 4]
                    c = q + ring[(j + 1) % 4]
                    d = q + ring[j]
                    quad = np.array([a, b, c, d])
                    quads.append(quad)
                    cols.append(AXIS_COL[axis])
                    nrm.append(_norm(np.cross(quad[3] - quad[0],
                                              quad[1] - quad[0])))
        self.axis_quads = np.array(quads)
        self.axis_base = np.array(cols)
        self.axis_n = np.array(nrm).reshape(-1, 3)
        self.batch.quads[:self.q_ax] = self.axis_quads

    # -------------------------------------------------------- per-frame state
    def _tau(self, t):
        if t < T_PHY0:
            return 1.0
        return max(1.0 - (t - T_PHY0) / (T_BLOW - T_PHY0), TAU_MIN)

    def write_frame_state(self, t):
        # --- camera ---------------------------------------------------------
        if t >= T_AXES0:
            theta = THETA0 + ORBIT * (t - T_AXES0) * ss(t, T_AXES0,
                                                        T_AXES0 + 1.2)
        else:
            theta = THETA0
        self.camera.set_theta(np.radians(theta))
        fc = np.zeros(3)
        self.camera.frame_center = fc

        rot = self.camera.generate_rotation_matrix()
        vw = rot.T @ np.array([0.0, 0.0, 1.0])
        vw = vw / np.linalg.norm(vw)
        hw = LIGHT + vw
        hw = hw / np.linalg.norm(hw)

        # --- axes ------------------------------------------------------------
        a_ax = ss(t, T_AXES0, T_AXES1)
        self._paint(self.axis_base, self.axis_n, vw, hw, self.q_ax, 0,
                    alpha=0.9 * a_ax)

        # --- streamlines ------------------------------------------------------
        self._write_streams(t, vw, hw)

        # --- HUD --------------------------------------------------------------
        self._write_hud(t, rot, fc)

    def _paint(self, base, normals, vw, hw, n, off, alpha=1.0):
        ndl = np.abs(normals @ LIGHT) ** 0.85
        ndv = np.abs(normals @ vw)
        col = (base * (0.55 + 0.70 * ndl)[:, None]
               + (RIM * 0.8 * (1.0 - ndv) ** 4)[:, None] * RIMC)
        col = np.clip(col, 0.0, 1.0).astype(np.float32)
        c = self.batch.colors[off:off + n]
        c[..., :3] = col[:, None, :]
        c[..., 3] = np.float32(alpha)

    # -------------------------------------------------------------- streams
    def _write_streams(self, t, vw, hw):
        qs = self.batch.quads[self.q_ax:self.q_ax + self.q_str]
        cs = self.batch.colors[self.q_ax:self.q_ax + self.q_str]
        tau = self._tau(t)   # clamps at TAU_MIN for t >= T_BLOW: frozen

        u = field_u(self.m_rho, self.m_zet, self.m_phi, tau)
        mag = np.linalg.norm(u, axis=1)
        m = _m_of(mag)

        # reveal sweep far (+z) -> near (-z), per segment
        s_f = ss(t, T_REV0, T_REV1)
        edge = (np.ones(self.n_seg) if s_f >= 0.999
                else np.clip(ss(s_f, self.s_z, self.s_z + 0.08), 0.0, 1.0))

        # low-speed parts: dimmer colour AND more transparent (with a floor
        # so no streamline ever vanishes completely)
        base = np.clip(_ramp(m) * (0.30 + 0.70 * m)[:, None] + 0.05, 0.0, 1.0)
        base_q = np.repeat(base, 4, axis=0)
        ndl = np.abs(self.str_n @ LIGHT) ** 0.80
        ndv = np.abs(self.str_n @ vw)
        ndh = np.abs(self.str_n @ hw) ** SHININESS
        col = (base_q * (0.55 + 0.65 * ndl)[:, None]
               + (SPECULAR * ndh)[:, None] * CREAM
               + (RIM * (1.0 - ndv) ** 4)[:, None] * RIMC)
        col = np.clip(col, 0.0, 1.0).astype(np.float32)
        alpha = 0.95 * np.repeat(edge * self.soft * self.taper, 4) \
            * np.repeat(0.30 + 0.70 * m ** 1.2, 4)
        if os.environ.get("NS_NO_FIELD"):
            alpha = np.zeros(self.q_str)
        cs[..., :3] = col[:, None, :]
        cs[..., 3] = alpha[:, None].astype(np.float32)

        if os.environ.get("NS_CHECK"):
            pr = field_u(np.array([0.12, 0.4, 0.4]),
                         np.array([0.6, 0.2, 0.9]),
                         np.array([0.0, 0.0, 0.0]), tau)
            print(f"[chk t={t:5.2f} tau={tau:.4f}] uz(0.12,0.6)="
                  f"{pr[0][2]:+.2f} ur(0.4,0.2)={pr[1][0]:+.2f} "
                  f"ur(0.4,0.9)={pr[2][0]:+.2f} max|u|={mag.max():.2f}",
                  file=sys.stderr)

    # -------------------------------------------------------------------- hud
    def _write_hud(self, t, rot, fc):
        intro = ss(t, 0.0, T_EQ_IN)
        u = 0.0 if t < T_EQ_HOLD else ss(t, T_EQ_HOLD, T_EQ_MOVE)
        s_eq = 1.0 - (1.0 - self.eq_scale_corner) * u
        pos = lerp3([0, 0, 0], self.corner_center, u)
        alpha = intro
        b = 0.0
        if t >= T_BLOW:
            b = ss(t - T_BLOW, 0.0, 0.5)
            s_eq *= 1.0 + 0.9 * b
            alpha = intro * (1.0 - b)
        self.eq.scale_to_fit_width(self.eq_natw * s_eq)
        self.eq.move_to(pos)
        self.eq.set_opacity(alpha)
        for i, sm in enumerate(self.eq):
            sm.set_color(hex_from(lerp3(self.eq_base_colors[i], WHITE, b)))

        # fade
        self.fade.set_opacity(ss(t, T_FADE0, T_TOTAL))

        # axis tip labels
        a_lab = ss(t, T_AXES0, T_AXES1)
        for name, lab in self.labels.items():
            q = rot @ (self.tips[name] - fc)
            f = FOCAL / max(FOCAL - q[2], 1e-6)
            lab.move_to([q[0] * f, q[1] * f, 0.0])
            lab.set_opacity(a_lab)

        # |u| legend (with the field reveal)
        a_leg = ss(t, T_REV0, T_REV1)
        for r in self.leg_rects:
            r.set_opacity(a_leg)
        self.leg_slow.set_opacity(a_leg)
        self.leg_fast.set_opacity(a_leg)
        self.leg_u.set_opacity(a_leg)

        # late caption: speeds diverge, core energy dies
        self.ke_cap.set_opacity(ss(t, 20.0, 21.0)
                                * (1.0 - ss(t - T_BLOW, 0.0, 0.6)))

        # timer
        k = min(int(T_TOTAL), int(t))
        if k != self._tk:
            if 0 <= self._tk <= len(self.timer) - 1:
                self.timer[self._tk].set_opacity(0.0)
            self.timer[k].set_opacity(1.0)
            self._tk = k


def hex_from(rgb):
    rgb = np.clip(np.asarray(rgb, dtype=float), 0.0, 1.0)
    return "#" + "".join(f"{int(round(v * 255)):02x}" for v in rgb)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "ns_blowup.mp4")
    if "--stills" in sys.argv:
        i = sys.argv.index("--stills")
        times = [float(x) for x in sys.argv[i + 1].split(",")]
        fs = FrameServer(NSBlowup)
        for t in times:
            p = os.path.join(here, f"still_{t:05.2f}.png")
            fs.save_frame(t, p)
            print("saved", p)
    else:
        r = fast_record_scene(NSBlowup, out, overwrite=True, jobs=None)
        print(r["files"])
