r"""
Double pendulum — RK4 simulation + per-frame render data (v2).

Physics: m1 = m2 = L1 = L2 = 1 (SI), g = 9.81.
Angles theta measured from the downward vertical, positive CCW.
ICs: theta1 = 120 deg, theta2 = 0, omega = 0.
Pivot at the world origin (pendulum centred in frame).

Main pendulum integrates sim t = 0..29 s (video t = 1..30 s).
Ghosts SPAWN at video t = 20 s from the main pendulum's state at that
instant with theta2 += +-delta, then integrate to t = 30 s. Before the
spawn their stored positions equal the main's (invisible during the
fade-in), so the added instances differ from the original by only
+-delta in theta2 AT the moment of adding, then diverge chaotically.

Per 60 fps frame k: positions, rod geometry, forces on each bob
(gravity, rod tensions along the rods), KE/PE of the main pendulum.
Lagrangian L = KE - PE is derived in the scene.

Diagnostics printed: RK4 energy drift, rod-force perpendicular residue
(EOM sanity), ghost divergence after the spawn.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
os.makedirs(DATA, exist_ok=True)

G = 9.81
M1 = M2 = 1.0
L1 = L2 = 1.0

TH1_0 = np.deg2rad(120.0)
TH2_0 = 0.0
DELTA = 0.001            # ghost perturbation in theta2 at the spawn

FPS = 60
DUR = 30.0               # video duration
N_FR = int(DUR * FPS)    # 1800 frames, t = k/60
RELEASE_T = 1.0          # video time of release
SIM_S = DUR - RELEASE_T  # 29 s of dynamics
DT = 1.0 / 2400.0        # 4 RK4 substeps per frame
N_STEP = int(round(SIM_S / DT))

SPAWN_T = 20.0           # video time the ghosts are added
K_SPAWN = int(round(SPAWN_T * FPS))
N_STEP_G = int(round((DUR - SPAWN_T) / DT))

PIVOT = np.array([0.0, 0.0])   # world origin: pendulum at frame centre
DS = 1.0                       # display scale (world units per metre)

# force-arrow display params
F_SCALE = 0.03          # world units per newton
F_CAP = 1.15            # max arrow length (world)
F_MIN = 0.05            # hide shorter arrows


def deriv(y):
    """EOM rhs from the Lagrangian. y = [th1, w1, th2, w2]."""
    th1, w1, th2, w2 = y
    d = th1 - th2
    c = np.cos(d)
    s = np.sin(d)
    den = 2.0 - c * c
    a1 = (-w1 * w1 * s * c + G * np.sin(th2) * c
          - w2 * w2 * s - 2.0 * G * np.sin(th1)) / den
    a2 = -c * a1 + w1 * w1 * s - G * np.sin(th2)
    return np.array([w1, a1, w2, a2])


def rk4_step(y, dt):
    k1 = deriv(y)
    k2 = deriv(y + 0.5 * dt * k1)
    k3 = deriv(y + 0.5 * dt * k2)
    k4 = deriv(y + dt * k3)
    return y + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


# ---------------- main pendulum ---------------- 
y0 = np.array([TH1_0, 0.0, TH2_0, 0.0])
states = np.zeros((N_STEP + 1, 4))
states[0] = y0
y = y0.copy()
for n in range(N_STEP):
    y = rk4_step(y, DT)
    states[n + 1] = y
print("main RK4 done:", N_STEP, "steps")

# ---------------- ghosts: spawned at t=20 from the main state +- delta ----
spawn_idx = int(round((SPAWN_T - RELEASE_T) / DT))
s_spawn = states[spawn_idx].copy()
print(f"spawn state (video t=20): {s_spawn}")
states_g = np.zeros((2, N_STEP_G + 1, 4))
for i, dth2 in enumerate((DELTA, -DELTA)):
    y = s_spawn.copy()
    y[2] += dth2
    states_g[i, 0] = y
    for n in range(N_STEP_G):
        y = rk4_step(y, DT)
        states_g[i, n + 1] = y
print("ghost RK4 done:", N_STEP_G, "steps x 2")

# ---------------- per-frame geometry / forces / energy ----------------
P1 = np.zeros((3, N_FR, 2))
P2 = np.zeros((3, N_FR, 2))
FMAIN = np.zeros((N_FR, 5, 2))   # [g1, T1on1, T2on1, g2, T2on2]
KE = np.zeros(N_FR)
PE = np.zeros(N_FR)

e_drift = 0.0
perp_max = 0.0
g_vec = np.array([0.0, -G])

for k in range(N_FR):
    t = k / FPS
    s = t - RELEASE_T
    if s <= 0.0:
        y_main = y0.copy()
        a_main = np.zeros(2)
    else:
        idx = int(round(s / DT))
        idx = min(idx, N_STEP)
        y_main = states[idx]
        a_main = deriv(y_main)[1::2]   # (a1, a2)

    ys = [y_main, y_main, y_main]
    as_ = [a_main, a_main, a_main]
    if k >= K_SPAWN:
        ig = int(round((t - SPAWN_T) / DT))
        ig = min(ig, N_STEP_G)
        for gi in range(2):
            yg = states_g[gi, ig]
            ys[gi + 1] = yg
            as_[gi + 1] = deriv(yg)[1::2]

    for i in range(3):
        th1, w1, th2, w2 = ys[i]
        a1, a2 = as_[i]
        p1 = PIVOT + DS * np.array([L1 * np.sin(th1), -L1 * np.cos(th1)])
        p2 = p1 + DS * np.array([L2 * np.sin(th2), -L2 * np.cos(th2)])
        P1[i, k] = p1
        P2[i, k] = p2

        if i == 0:
            e1t = np.array([np.cos(th1), np.sin(th1)])
            e1r = np.array([np.sin(th1), -np.cos(th1)])
            e2t = np.array([np.cos(th2), np.sin(th2)])
            e2r = np.array([np.sin(th2), -np.cos(th2)])
            a1v = L1 * a1 * e1t - L1 * w1 * w1 * e1r
            a2v = a1v + L2 * a2 * e2t - L2 * w2 * w2 * e2r
            fg1 = M1 * g_vec
            fg2 = M2 * g_vec
            ft1 = M1 * a1v + M2 * a2v - (M1 + M2) * g_vec   # rod1 on m1
            ft2 = M2 * a2v - M2 * g_vec                      # rod2 on m2
            FMAIN[k] = [fg1, ft1, -ft2, fg2, ft2]
            if s > 0.0:
                u1 = (p1 - PIVOT) / np.linalg.norm(p1 - PIVOT)
                u2 = (p2 - p1) / np.linalg.norm(p2 - p1)
                perp_max = max(perp_max,
                               abs(u1[0] * ft1[1] - u1[1] * ft1[0]),
                               abs(u2[0] * ft2[1] - u2[1] * ft2[0]))
            v1 = L1 * w1 * e1t
            v2 = v1 + L2 * w2 * e2t
            ke = 0.5 * np.dot(v1, v1) + 0.5 * np.dot(v2, v2)
            pe = (-(M1 + M2) * G * L1 * (np.cos(th1) - 1.0)
                  - M2 * G * L2 * (np.cos(th2) - 1.0))
            KE[k] = ke
            PE[k] = pe
            e_drift = max(e_drift, abs(ke + pe - KE[0] - PE[0]))

E0 = KE[0] + PE[0]


def wrap(d):
    return abs((d + np.pi) % (2.0 * np.pi) - np.pi)


print(f"E0 = {E0:.6f} J")
print(f"max |E - E0| = {e_drift:.3e} J   (rel {e_drift/E0:.3e})")
print(f"max rod-force perp residue = {perp_max:.3e} N  (must be ~0)")
km = spawn_idx
for tv in (21.0, 23.0, 25.0, 30.0):
    kg = int(round((tv - SPAWN_T) / DT))
    d = [wrap(states_g[gi, kg, 2] - states[int(round((tv - RELEASE_T) / DT)), 2])
         for gi in range(2)]
    print(f"t={tv:4.1f}  |dtheta2| ghost+: {d[0]:6.3f}  ghost-: {d[1]:6.3f}")
# positional separation of bob2 at add and at the end
for tv in (20.0, 21.0, 30.0):
    kk = min(int(round(tv * FPS)), N_FR - 1)
    dd = [np.linalg.norm(P2[gi + 1, kk] - P2[0, kk]) for gi in range(2)]
    print(f"t={tv:4.1f}  |bob2 - bob2_ghost|: {dd[0]:.4f} / {dd[1]:.4f} world")

np.savez(os.path.join(DATA, "frames.npz"),
         P1=P1, P2=P2, FMAIN=FMAIN, KE=KE, PE=PE, E0=E0)
print("saved", os.path.join(DATA, "frames.npz"))
