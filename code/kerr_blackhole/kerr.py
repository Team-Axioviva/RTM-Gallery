r"""Kerr black hole -- 30 s RTM film (1920x1080 @ 60), Cartesian-coordinate edition.

Brief:
  0-1 s   create a 2D Cartesian coordinate plane (x/y grid lines, camera
          top-down)
  2-5 s   black hole appears at (0,0) with mass 0, mass ramps to M=1;
          the coordinate grid responds with the isotropic-coordinate
          shift: every grid point at isotropic radius r_iso moves radially
          to r_phys = r_iso (1 + M/2 r_iso)^2 = r_iso + M + M^2/(4 r_iso),
          so the Cartesian lines bend and bunch around the hole; the
          horizon disc grows to r_s = 2M
  5-10 s  go 3D: the Flamm paraboloid extrudes (z = 2 sqrt(r_s (r - r_s)))
          and the Cartesian grid bends down the throat with it; the z-lines
          of the 3D Cartesian lattice grow out of the sheet as embedding
          normals (tilt follows the funnel slope, saturating at 45 deg),
          completing the 3D XYZ Cartesian coordinate deformation; camera
          tilts (phi 0 -> 55 deg) and starts an azimuth sweep
 10-20 s  animate the 3D coordinate grid in the Schwarzschild state:
          rain-frame (Gullstrand-Painleve) -- every grid point falls along
          its own exact radial geodesic r = F(tau_0 - s), v = sqrt(r_s/r),
          accelerating, fading at the horizon and respawning at the rim
          r = 34; camera orbits slowly
 20-30 s  spin-up a: 0 -> 0.9 M. Frame dragging: every grid point winds
          up differentially with the exact Lense-Thirring/ZAMO frequency
          omega(r) = 2 M a / (r^3 + a^2 r + 2 M a^2), integrated along
          the point's own rain trajectory -- the grid lines twist into
          spirals near the hole; the horizon shrinks to
          r_+ = M + sqrt(M^2 - a^2); the disc rotates at the exact
          horizon angular velocity Omega_H = a / (2 M r_+); the grid
          keeps falling

Physics notes:
- The equatorial plane of Kerr is NOT embeddable in E^3 for a > ~0.87 M
  (its Gaussian curvature turns positive near the throat -- checked
  numerically, max K = +0.0015 at a = 0.9), so the sheet keeps the
  Schwarzschild Flamm profile while the spin is carried by the dragging,
  the horizon radius and the disc rotation -- every one of those is the
  exact formula.
- Rain-frame fall: each grid point is a surface of constant GP time along
  its radial line; the rain clock is tau_0 = (2/3) r_0^{3/2}/sqrt(r_s)
  and r(t) = ((3/2) sqrt(r_s) (tau_0 - s))^{2/3}. Points fall and
  respawn independently: when a point crosses the horizon it reappears
  at the rim and falls again, so the respawn front is a circle sweeping
  outward through the grid. Segments straddling the front are collapsed
  (their endpoints already carry zero alpha -- fade-out at the horizon,
  fade-in at the rim), so the cut is invisible.
- Frame dragging dies as 1/r^3 away from the hole; the wind-up is local
  to the throat (by design -- that is the effect). Respawned material
  restarts its wind integral at zero.
- The grid is cropped to base radii [2.5, 32.5] -- no coordinate lines
  cross the horizon disc, and the visible rim stays beyond all four
  frame edges at every camera state.

Geometry: one depth-tested MeshBatch (Cartesian line grid + horizon disc +
collar cone + disc rotation marker). Per-frame state is a pure function
of t (all integrals precomputed on the frame grid), so FrameServer stills
and the fast-record video come from the same function.
"""
import ctypes
import os

import numpy as np

import real_time_manim  # noqa: F401  (must precede any manim import)
from real_time_manim import (Animation, DEGREES, FrameServer, MeshBatch,
                             Mobject, ThreeDScene, fast_record_scene)
from real_time_manim.vulkan_bind import MLWindow

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.expanduser("~/gallary/sample-video/kerr_blackhole.mp4")
STILLS_DIR = os.path.join(HERE, "stills")

# ----------------------------------------------------------------- knobs ---
FPS = 60
DUR = 30.0
N_FR = int(round(DUR * FPS))          # 1800

M_FINAL = 1.0
A_MAX = 0.9
RS = 2.0 * M_FINAL                    # Schwarzschild radius at full mass

R_FLOW = 34.0                         # rain-frame respawn radius
R_STATIC_MIN = 2.5                    # grid inner crop (base radius)
R_COLLAR_TOP = 2.08                   # sheet inner rim (3D phase)
R_GRID_MAX = 32.5                     # grid outer crop (base radius)
JUMP_C = 6.0                          # collapse segments spanning the rain front
L_GRID = 34.0                         # grid lines run x, y in [-L_GRID, L_GRID]
D_LINE = 0.5                          # spacing between grid lines
D_SAMP = 0.5                          # sample spacing along each line

# z-lines (3D Cartesian pillars): embedding normals rising from the sheet,
# one per PIL_EVERY-th node of the x-line sublattice
PIL_EVERY = 3
PIL_H = 4.0                           # pillar length (world)
N_SEG_Z = 12                          # segments per pillar
PIL_TAPER = 0.30                      # top fraction faded out
PIL_QZ_MIN = 10.0                     # pillars closer to the camera fade...
PIL_QZ_FADE = 6.0                     # ...over this many units

N_DISC_SEG = 64
N_DISC_BAND = 2
N_COLLAR_SEG = 64
N_DISCSPOKE = 12

W_LINE = 0.05                         # grid line width (world)
HW = W_LINE / 2.0
W_DS = 0.10                           # disc rotation marker width
HW_DS = W_DS / 2.0

Z_DISC = 0.01
Z_DS = 0.02

# camera: 2D top-down -> tilted 3D
ZOOM_2D = 0.45
ZOOM_3D = 0.50
FOCAL = 40.0                         # camera distance from the frame centre
PHI_3D = 55.0                         # degrees from vertical
TH_TILT = 45.0                        # azimuth swept during the tilt
TH_END = 135.0                        # azimuth at t = 30
FC_Z = 1.0                            # frame-centre z shift in 3D (aim above disc)

# colours (style-params table)
BG = np.array([0.0275, 0.0431, 0.0784])
GRID_C = np.array([0.552, 0.651, 0.722])      # dim blue-grey, the grid itself
GOLD = np.array([0.949, 0.776, 0.427])
DISC_C = np.array([0.0, 0.0, 0.0])           # pure black: no chroma to bleed
                                              # under yuv420 subsampling (the
                                              # old dark-blue smeared to 0.1+
                                              # beside the bright grid)
RIM_C = np.array([0.160, 0.118, 0.068])       # faint warm photon-rim
COLLAR_C = np.array([0.012, 0.018, 0.035])
GRID_ALPHA = 0.88
FADE_COLLAPSE = 0.02                          # below this, quads collapse

# ----------------------------------------------------------------- ease ----
def sstep(x):
    x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def fade_g(t):
    """Grid fade-in over 0-1 s."""
    return sstep(t / 1.0)


def m_t(t):
    return M_FINAL * sstep((t - 2.0) / 3.0)


def a_t(t):
    return A_MAX * sstep((t - 20.0) / 10.0)


def r_hor_t(t):
    return M_FINAL + np.sqrt(M_FINAL * M_FINAL - a_t(t) ** 2)


def r_disc_t(t):
    return 2.0 * m_t(t) if t < 5.0 else r_hor_t(t)


def s_ext(t):
    return sstep((t - 5.0) / 3.0)


def flow_clock(t):
    """Rain-frame clock: integral of the ease-in; t >= 12 runs 1:1."""
    t = np.asarray(t, dtype=float)
    s = np.where(t >= 12.0, t - 11.0, 0.0)
    m = (t >= 10.0) & (t < 12.0)
    v = (t - 10.0) / 2.0
    s = np.where(m, 2.0 * (v ** 3 - v ** 4 / 2.0), s)
    return s


# ------------------------------------------------------- grid geometry -----
def z_fl(r):
    return np.where(r >= RS, 2.0 * np.sqrt(np.maximum(RS * (r - RS), 0.0)), 0.0)


def zp_fl(r):
    return np.where(r >= RS, np.sqrt(RS / np.maximum(r - RS, 1e-9)), 0.0)


# Cartesian grid: lines 0..N_L-1 = y = C_L[i] (swept along x),
#                 lines N_L..    = x = C_L[i] (swept along y)
C_L = np.arange(-L_GRID, L_GRID + 1e-6, D_LINE)       # line constants
U_S = np.arange(-L_GRID, L_GRID + 1e-6, D_SAMP)       # samples along a line
N_L = len(C_L)
N_S = len(U_S)
N_SEG = N_S - 1
N_PTS = 2 * N_L * N_S
NQ_GRID = 2 * N_L * N_SEG

P0 = np.empty((2, N_L, N_S, 2))
P0[0, :, :, 0] = U_S[None, :]
P0[0, :, :, 1] = C_L[:, None]
P0[1, :, :, 0] = C_L[:, None]
P0[1, :, :, 1] = U_S[None, :]
P0 = P0.reshape(N_PTS, 2)
RHO0 = np.hypot(P0[:, 0], P0[:, 1])
RHO0_C = np.maximum(RHO0, 0.25)                       # clamp for the 1/rho term
TH0 = np.arctan2(P0[:, 1], P0[:, 0])
D_RHO = M_FINAL + M_FINAL ** 2 / (4.0 * RHO0_C)       # isotropic shift at M = 1
SQRT_RS = np.sqrt(RS)
TAU0 = (2.0 / 3.0) * RHO0_C ** 1.5 / SQRT_RS          # per-point rain clock
S_HOR = (2.0 / 3.0) * RS ** 1.5 / SQRT_RS             # rain clock at the horizon
S_RIM = (2.0 / 3.0) * R_FLOW ** 1.5 / SQRT_RS         # rain clock at the rim
P_FLOW = S_RIM - S_HOR                                # full transit period

# per-segment base crop: midpoint base radius outside [R_STATIC_MIN, R_GRID_MAX]
RHO0_L = RHO0.reshape(2 * N_L, N_S)
RHO0_MID = 0.5 * (RHO0_L[:, :-1] + RHO0_L[:, 1:])
BASE_BAD = (RHO0_MID < R_STATIC_MIN) | (RHO0_MID > R_GRID_MAX)   # (L, N_SEG)

# pillar sublattice: x-line-family nodes only (one pillar per lattice point)
PIL_I = np.arange(0, N_L, PIL_EVERY)
PIL_J = np.arange(0, N_S, PIL_EVERY)
N_PIL_L = len(PIL_I)
N_PIL_S = len(PIL_J)
N_PIL = N_PIL_L * N_PIL_S
NQ_PIL = N_PIL * N_SEG_Z
IDX_PIL = (PIL_I[:, None] * N_S + PIL_J[None, :]).ravel()   # sample indices
RHO0_PIL = RHO0[IDX_PIL]
BASE_PIL = (RHO0_PIL < R_STATIC_MIN) | (RHO0_PIL > R_GRID_MAX)
F_Z = np.linspace(0.0, 1.0, N_SEG_Z + 1)
F_MID = 0.5 * (F_Z[:-1] + F_Z[1:])
TAPER = sstep(np.clip((1.0 - F_MID) / PIL_TAPER, 0.0, 1.0))   # (N_SEG_Z,)


def F_free(s):
    return ((1.5 * SQRT_RS) * s) ** (2.0 / 3.0)


def rain_tau(s):
    """Per-point rain state: tau (rain time left to the horizon) and the
    generation count n (number of respawns)."""
    s = np.asarray(s, dtype=float)
    if np.ndim(s) == 0:
        n = np.maximum(0.0, np.floor((s - (TAU0 - S_HOR)) / P_FLOW) + 1.0)
        tau = TAU0 + n * P_FLOW - s
    else:
        n = np.maximum(0.0, np.floor((s - (TAU0[:, None] - S_HOR)) / P_FLOW)
                       + 1.0)
        tau = TAU0[:, None] + n * P_FLOW - s
    return np.maximum(tau, S_HOR - 0.02), n


def grid_rho(t):
    """Current Schwarzschild radius of every grid point (pure f(t))."""
    if t < 5.0:
        m = m_t(t)
        return RHO0_C + m + m * m / (4.0 * RHO0_C)
    if t < 8.0:
        w = 1.0 - sstep((t - 5.0) / 3.0)
        return RHO0_C + w * D_RHO
    if t < 10.0:
        return RHO0_C
    tau, _ = rain_tau(flow_clock(t))
    return F_free(tau)


# ----------------------------------------------------------------- tables --
def omega_lt(r, a):
    return 2.0 * M_FINAL * a / (r ** 3 + a * a * r + 2.0 * M_FINAL * a * a)


def build_wind():
    """Per-point Lense-Thirring wind angle integrated along each point's
    own rain trajectory (respawned material restarts at zero)."""
    W = np.zeros((N_PTS, N_FR), dtype=np.float32)
    prev = np.zeros(N_PTS)
    dt = 1.0 / FPS
    CH = 120
    n_last = None
    for k0 in range(1, N_FR, CH):
        k1 = min(k0 + CH, N_FR)
        ts = np.arange(k0, k1) / FPS
        s = flow_clock(ts)
        ak = a_t(ts)
        tau, n = rain_tau(s)                          # (N_PTS, CH)
        rho = F_free(np.maximum(tau, S_HOR - 0.02))
        rlo = np.maximum(rho, r_hor_t(ts)[None, :] + 0.02)
        om = omega_lt(rlo, ak[None, :])
        add = om * dt
        acc = np.empty_like(add)
        run = prev
        for i in range(k1 - k0):
            if i > 0:
                flip = n[:, i] > n[:, i - 1]
            elif n_last is not None:
                flip = n[:, 0] > n_last
            else:
                flip = np.zeros(N_PTS, dtype=bool)
            run = np.where(flip, 0.0, run) + add[:, i]
            acc[:, i] = run
        W[:, k0:k1] = acc
        prev = acc[:, -1]
        n_last = n[:, -1]
    return W


def build_disc_angle():
    ph = np.zeros(N_FR)
    prev = 0.0
    for k in range(1, N_FR):
        t = k / FPS
        ak = a_t(t)
        if ak > 0.0:
            rp = r_hor_t(t)
            prev = prev + (ak / (2.0 * M_FINAL * rp)) / FPS
        ph[k] = prev
    return ph


WIND = build_wind()
PHI_D = build_disc_angle()

# ----------------------------------------------------------------- layers ---
NQ_DISC = N_DISC_SEG * N_DISC_BAND
NQ_COLLAR = N_COLLAR_SEG
NQ_DS = N_DISCSPOKE
NQ = NQ_GRID + NQ_PIL + NQ_DISC + NQ_COLLAR + NQ_DS
S_GRID = 0
S_PIL = S_GRID + NQ_GRID
S_DISC = S_PIL + NQ_PIL
S_COLLAR = S_DISC + NQ_DISC
S_DS = S_COLLAR + NQ_COLLAR

R_DS_FRAC = np.linspace(0.15, 0.92, N_DISCSPOKE + 1)

# angular grids (disc, collar, marker)
TH_DISC = np.linspace(0.0, 2.0 * np.pi, N_DISC_SEG, endpoint=False)
ED_J = np.stack([np.cos(TH_DISC), np.sin(TH_DISC)], axis=1)    # (64, 2)
ED_N = np.stack([np.cos(TH_DISC + 2.0 * np.pi / N_DISC_SEG),
                 np.sin(TH_DISC + 2.0 * np.pi / N_DISC_SEG)], axis=1)


def compose_batch():
    b = MeshBatch()
    b.quads = np.zeros((NQ, 4, 3))
    b.colors = np.zeros((NQ, 4, 4), dtype=np.float32)
    return b


# --------------------------------------------------------------- camera ----
def phi_t(t):
    if t <= 5.0:
        return 0.0
    return PHI_3D * sstep((t - 5.0) / 4.5)


def theta_t(t):
    if t <= 5.0:
        return 0.0
    if t < 10.0:
        return TH_TILT * sstep((t - 5.0) / 4.5)
    return TH_TILT + (TH_END - TH_TILT) * (t - 10.0) / 20.0


def zoom_t(t):
    if t <= 5.0:
        return ZOOM_2D
    return ZOOM_2D + (ZOOM_3D - ZOOM_2D) * sstep((t - 5.0) / 4.5)


def fcz_t(t):
    if t <= 5.0:
        return 0.0
    return FC_Z * sstep((t - 5.0) / 4.5)


# ------------------------------------------------------------- animation ---
def patch_background(win):
    try:
        if getattr(win, "_set_background", None) is None:
            fn = win.dll.Render_SetBackgroundColor
            fn.restype = None
            fn.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
            win._set_background = fn
    except Exception as exc:
        print("[bg] patch skipped:", exc)


class KerrAnim(Animation):
    """Drive mesh + camera from precomputed per-frame state (pure f(t))."""

    def __init__(self, mesh, camera, **kw):
        super().__init__(Mobject(), rate_func=lambda a: a, **kw)
        self.mesh = mesh
        self.camera = camera
        self.q = mesh.quads
        self.c = mesh.colors

    def _write_grid(self, t, k):
        rho = grid_rho(t)
        th = TH0 + WIND[:, k]
        x = rho * np.cos(th)
        y = rho * np.sin(th)
        z = s_ext(t) * z_fl(rho)
        P = np.stack([x, y, z], axis=-1).reshape(2 * N_L, N_S, 3)
        rho_l = rho.reshape(2 * N_L, N_S)
        th_l = th.reshape(2 * N_L, N_S)
        a = np.full(N_PTS, GRID_ALPHA * fade_g(t))
        if t >= 10.0:
            a = a * np.clip((rho - (RS + 0.08)) / 0.40, 0.0, 1.0)
            a = a * np.clip((R_FLOW - rho) / 1.50, 0.0, 1.0)
        a_l = a.reshape(2 * N_L, N_S)
        seg_a = np.minimum(a_l[:, :-1], a_l[:, 1:])          # (L, N_SEG)
        Pi = P[:, :-1]
        Pj = P[:, 1:]
        T = Pj - Pi
        rho_mid = 0.5 * (rho_l[:, :-1] + rho_l[:, 1:])
        zp = s_ext(t) * zp_fl(rho_mid)
        th_mid = 0.5 * (th_l[:, :-1] + th_l[:, 1:])
        N = np.stack([-zp * np.cos(th_mid), -zp * np.sin(th_mid),
                      np.ones_like(th_mid)], axis=-1)
        w = np.cross(T, N)
        w = w / np.maximum(np.linalg.norm(w, axis=-1, keepdims=True), 1e-9)
        q = self.q[S_GRID:S_GRID + NQ_GRID].reshape(2 * N_L, N_SEG, 4, 3)
        q[..., 0, :] = Pi - w * HW
        q[..., 1, :] = Pi + w * HW
        q[..., 2, :] = Pj + w * HW
        q[..., 3, :] = Pj - w * HW
        warm = sstep((3.4 - rho_mid) / 1.4)[..., None]       # (L, N_SEG, 1)
        prog = a_t(t) / A_MAX
        cc = GRID_C[None, None, None, :] + (
            GOLD - GRID_C)[None, None, None, :] * (warm * prog)[..., None]
        col = self.c[S_GRID:S_GRID + NQ_GRID].reshape(2 * N_L, N_SEG, 4, 4)
        col[..., :3] = cc
        col[..., 3] = seg_a[..., None]
        jump = np.abs(rho_l[:, 1:] - rho_l[:, :-1]) > JUMP_C
        bad = BASE_BAD | (seg_a < FADE_COLLAPSE) | jump
        q[bad] = 0.0
        col[bad] = 0.0
        return P, rho_l, th_l, a_l

    def _write_pillars(self, t, P, rho_l, th_l, a_l):
        """z-lines: 3D Cartesian pillars = embedding normals above the sheet.
        Feet ride the falling grid nodes; tilt = funnel slope (capped at
        45 deg); tops taper out; pillars near the camera plane fade."""
        se = s_ext(t)
        P_p = P[PIL_I[:, None], PIL_J[None, :]]              # (PL, PS, 3)
        rho_p = rho_l[PIL_I[:, None], PIL_J[None, :]]
        th_p = th_l[PIL_I[:, None], PIL_J[None, :]]
        a_p = a_l[PIL_I[:, None], PIL_J[None, :]]
        zp = se * zp_fl(rho_p)
        tilt = np.minimum(np.arctan(zp), np.pi / 4.0)
        N = np.stack([-np.sin(tilt) * np.cos(th_p),
                      -np.sin(tilt) * np.sin(th_p),
                      np.cos(tilt)], axis=-1)                # (PL, PS, 3)
        w = np.stack([-np.sin(th_p), np.cos(th_p),
                      np.zeros_like(th_p)], axis=-1) * HW
        disp = (PIL_H * se) * N                              # foot -> top
        Pi = P_p[..., None, :] + F_Z[:-1][None, None, :, None] * disp[..., None, :]
        Pj = P_p[..., None, :] + F_Z[1:][None, None, :, None] * disp[..., None, :]
        q = self.q[S_PIL:S_PIL + NQ_PIL].reshape(N_PIL_L, N_PIL_S, N_SEG_Z, 4, 3)
        q[..., 0, :] = Pi - w[..., None, :]
        q[..., 1, :] = Pi + w[..., None, :]
        q[..., 2, :] = Pj + w[..., None, :]
        q[..., 3, :] = Pj - w[..., None, :]
        warm = sstep((3.4 - rho_p) / 1.4)[..., None, None]   # (PL, PS, 1, 1)
        prog = a_t(t) / A_MAX
        cc = GRID_C[None, None, None, None, :] + (
            GOLD - GRID_C)[None, None, None, None, :] * (warm * prog)[..., None]
        col = self.c[S_PIL:S_PIL + NQ_PIL].reshape(N_PIL_L, N_PIL_S, N_SEG_Z, 4, 4)
        col[..., :3] = cc
        al = a_p[..., None] * se * TAPER[None, None, :]       # (PL, PS, SEG)
        try:
            R = np.asarray(self.camera.generate_rotation_matrix(),
                           dtype=np.float64)
            fc = np.asarray(self.camera.frame_center,
                            dtype=np.float64)[:3]
            top = P_p + disp
            qz = ((top.reshape(-1, 3) - fc) @ R.T)[:, 2].reshape(
                N_PIL_L, N_PIL_S)
            al = al * np.clip((qz - PIL_QZ_MIN) / PIL_QZ_FADE,
                              0.0, 1.0)[..., None]
        except Exception:
            pass
        col[..., 3] = al[..., None]
        bad = BASE_PIL.reshape(N_PIL_L, N_PIL_S)[..., None] | (
            al < FADE_COLLAPSE)
        q[bad] = 0.0
        col[bad] = 0.0

    def _write_disc(self, t):
        rd = r_disc_t(t)
        lo = np.array([0.0, 0.72]) * rd
        hi = np.array([0.72, 1.0]) * rd
        q = self.q[S_DISC:S_DISC + NQ_DISC].reshape(
            N_DISC_BAND, N_DISC_SEG, 4, 3)
        q[..., 0, :2] = lo[:, None, None] * ED_J[None, :, :]
        q[..., 1, :2] = hi[:, None, None] * ED_J[None, :, :]
        q[..., 2, :2] = hi[:, None, None] * ED_N[None, :, :]
        q[..., 3, :2] = lo[:, None, None] * ED_N[None, :, :]
        q[..., 2] = Z_DISC
        col = self.c[S_DISC:S_DISC + NQ_DISC].reshape(
            N_DISC_BAND, N_DISC_SEG, 4, 4)
        col[0, :, :, :3] = DISC_C
        col[1, :, :, :3] = RIM_C
        col[..., 3] = 1.0

    def _write_collar(self, t):
        rd = r_disc_t(t)
        rc_top = rd + 0.08 if t < 5.0 else R_COLLAR_TOP
        zt = s_ext(t) * z_fl(rc_top)
        q = self.q[S_COLLAR:S_COLLAR + NQ_COLLAR].reshape(
            N_COLLAR_SEG, 4, 3)
        q[..., 0, :2] = rd * ED_J
        q[..., 1, :2] = rc_top * ED_J
        q[..., 2, :2] = rc_top * ED_N
        q[..., 3, :2] = rd * ED_N
        q[..., 0, 2] = Z_DISC
        q[..., 1, 2] = zt
        q[..., 2, 2] = zt
        q[..., 3, 2] = Z_DISC
        col = self.c[S_COLLAR:S_COLLAR + NQ_COLLAR].reshape(
            N_COLLAR_SEG, 4, 4)
        col[..., :3] = COLLAR_C
        col[..., 3] = 1.0

    def _write_disc_spoke(self, t, k):
        rd = r_disc_t(t)
        ph = PHI_D[k]
        u = np.array([np.cos(ph), np.sin(ph)])
        w = np.array([-np.sin(ph), np.cos(ph)])
        ri = R_DS_FRAC[:-1] * rd
        rj = R_DS_FRAC[1:] * rd
        q = self.q[S_DS:S_DS + NQ_DS].reshape(N_DISCSPOKE, 4, 3)
        q[..., 0, :2] = ri[:, None] * u[None, :] - w * HW_DS
        q[..., 1, :2] = ri[:, None] * u[None, :] + w * HW_DS
        q[..., 2, :2] = rj[:, None] * u[None, :] + w * HW_DS
        q[..., 3, :2] = rj[:, None] * u[None, :] - w * HW_DS
        q[..., 2] = Z_DS
        col = self.c[S_DS:S_DS + NQ_DS].reshape(N_DISCSPOKE, 4, 4)
        col[..., :3] = GOLD
        al = 0.9 * sstep((t - 20.0) / 4.0)
        col[..., 3] = al
        if al < FADE_COLLAPSE:
            q[:] = 0.0
            col[:] = 0.0

    def write_frame(self, k, t):
        # camera first: the pillar camera-distance fade reads the current
        # rotation matrix, and the near-plane cull must see the final state
        cam = self.camera
        cam.set_phi(phi_t(t) * DEGREES)
        cam.set_theta(theta_t(t) * DEGREES)
        cam.set_zoom(zoom_t(t))
        cam.frame_center[:] = (0.0, 0.0, fcz_t(t))
        P, rho_l, th_l, a_l = self._write_grid(t, k)
        self._write_pillars(t, P, rho_l, th_l, a_l)
        self._write_disc(t)
        self._write_collar(t)
        self._write_disc_spoke(t, k)
        self._cull_near_plane()

    def _cull_near_plane(self):
        """Collapse quads whose corners get within ~1.5 units of the camera
        plane: the mesh pass has no near clipping and would paint them
        mirrored across the focal plane (factor flips sign)."""
        try:
            R = np.asarray(self.camera.generate_rotation_matrix(),
                           dtype=np.float64)
            fc = np.asarray(self.camera.frame_center, dtype=np.float64)[:3]
        except Exception:
            return
        pts = self.q.reshape(-1, 3)
        qz = ((pts - fc) @ R.T)[:, 2].reshape(-1, 4)
        bad = (qz > FOCAL - 1.5).any(axis=1)
        if bad.any():
            self.q[bad] = 0.0
            self.c[bad] = 0.0

    def interpolate_mobject(self, alpha):
        t = alpha * self.run_time
        k = int(round(t * FPS))
        if k > N_FR - 1:
            k = N_FR - 1
        self.write_frame(k, t)


# ----------------------------------------------------------------- scene ----
class KerrBlackHole(ThreeDScene):
    def construct(self):
        win = MLWindow(1920, 1080)
        win.scene = self
        self.play = win.play
        patch_background(win)
        try:
            win._set_background(float(BG[0]), float(BG[1]), float(BG[2]))
        except Exception as exc:
            print("[bg] set skipped:", exc)
        self.camera.background_color = "#070b14"
        self.camera.set_phi(0.0)
        self.camera.set_theta(0.0)
        self.camera.set_zoom(ZOOM_2D)
        # RTM's camera sits at focal_distance from the frame centre (zoom only
        # scales the projection).  The funnel mouth (r=18, z~11) would pass
        # within ~5 units of a focal-20 camera during the tilt and explode in
        # the perspective divide; 40 keeps every quad > ~15 units away.
        self.camera.set_focal_distance(FOCAL)

        mesh = compose_batch()
        win.set_mesh(mesh)
        anim = KerrAnim(mesh, self.camera, run_time=DUR)
        anim.write_frame(0, 0.0)
        win.play(anim, run_time=DUR)
        win.close()


# ------------------------------------------------------------------ main ----
def report():
    print(f"[build] quads: grid {NQ_GRID} + pillars {NQ_PIL} + disc {NQ_DISC} "
          f"+ collar {NQ_COLLAR} + marker {NQ_DS} = {NQ} "
          f"({NQ * 6} verts, cap 524288)")
    print(f"[grid]  lines {2 * N_L} (spacing {D_LINE}) x {N_SEG} seg, "
          f"samples {N_PTS}, base radii {R_STATIC_MIN}..{R_GRID_MAX}")
    print(f"[pil]   z-lines {N_PIL} ({N_PIL_L}x{N_PIL_S} sublattice, spacing "
          f"{PIL_EVERY * D_LINE}) x {N_SEG_Z} seg, height {PIL_H}, "
          f"tilt cap 45 deg")
    print(f"[phys]  r_s = {RS}, r_+ (a=0.9) = {1 + np.sqrt(1 - 0.81):.4f}, "
          f"Omega_H (a=0.9) = {0.9 / (2 * 1.0 * (1 + np.sqrt(1 - 0.81))):.4f}")
    print(f"[phys]  omega_LT(r=2.5, a=0.9) = {omega_lt(2.5, 0.9):.4f}, "
          f"omega_LT(r=4, a=0.9) = {omega_lt(4.0, 0.9):.4f}")
    print("[phys]  wind at t=30 (deg) for base radius r0:")
    rho30 = grid_rho(30.0)
    for r0 in (2.5, 4.0, 6.0, 12.3, 20.0, 32.5):
        i = np.argmin(abs(RHO0_C - r0))
        print(f"        r0={r0:5.1f}: rho(t=30)={rho30[i]:6.2f}, "
              f"wind={np.degrees(WIND[i, -1]):7.2f}")
    i25 = np.argmin(abs(RHO0_C - 2.5))
    s_hit = TAU0[i25] - S_HOR
    ts = np.linspace(10.0, 30.0, 20001)
    t_hit = ts[np.argmin(abs(flow_clock(ts) - s_hit))]
    print(f"[phys]  rain: innermost grid point reaches the horizon at clock "
          f"s={s_hit:.3f} -> t = {t_hit:.2f} s, respawns at r={R_FLOW}")
    print(f"[phys]  isotropic shift at M=1: r={R_STATIC_MIN} -> "
          f"{R_STATIC_MIN + M_FINAL + M_FINAL ** 2 / (4 * R_STATIC_MIN):.2f}, "
          f"r={R_GRID_MAX} -> "
          f"{R_GRID_MAX + M_FINAL + M_FINAL ** 2 / (4 * R_GRID_MAX):.2f}")
    print(f"[phys]  disc marker angle at t=30: "
          f"{np.degrees(PHI_D[-1]):.1f} deg")
    print(f"[cam]   zoom {ZOOM_2D} -> {ZOOM_3D}, phi 0 -> {PHI_3D}, "
          f"theta {TH_TILT} -> {TH_END}, frame_center z -> {FC_Z}")


def stills():
    os.makedirs(STILLS_DIR, exist_ok=True)
    srv = FrameServer(KerrBlackHole)
    for t in (0.3, 1.5, 3.0, 4.5, 6.5, 9.0, 12.0, 16.0, 22.0, 26.0, 29.5):
        p = os.path.join(STILLS_DIR, f"t{t:05.2f}.png")
        srv.save_frame(t, p)
        print("still", p, flush=True)
    srv.close()


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        report()
    elif len(sys.argv) > 1 and sys.argv[1] == "stills":
        stills()
    else:
        report()
        r = fast_record_scene(KerrBlackHole, OUT, overwrite=True)
        print("files:", r["files"])
