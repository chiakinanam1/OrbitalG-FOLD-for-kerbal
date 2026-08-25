"""Offline check of the final-stage single-engine drag-aware G-FOLD.

Solves from a realistic post-slam handoff state (the 3-engine suicide burn
has already shed the bulk of the velocity) in the deep rescaled atmosphere,
then tracks the solution through the same actuator model used elsewhere.
Asserts precision touchdown with continuous descent.
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guidance as gd
from gfold import GfoldGuidance

F1 = 605_900.0
G = 9.81
RHO0, SCALE_H = 1.145, 16_800.0
BC = 2400.0


def rho(h):
    return RHO0 * math.exp(-max(h, 0.0) / SCALE_H)


def drag_fn(r, v, m):
    d = rho(max(float(r[2]), 0.0))
    vv = np.asarray(v, dtype=float)
    sp = float(np.linalg.norm(vv))
    if d <= 0.0 or sp < 0.5:
        return np.zeros(3)
    return -vv / sp * (d * sp * sp / (2.0 * BC))


def run(name, r0, v0, m0):
    guid = GfoldGuidance(rho1=0.03 * F1, rho2=0.95 * F1, isp=306.0,
                         tilt_max_deg=14.0, glide_slope_deg=55.0,
                         v_max=95.0, n_nodes=20)
    import time as _t
    t0 = _t.time()
    sol = guid.solve_initial(np.array(r0), np.array(v0), m0,
                             np.zeros(3), np.array([0.0, 0.0, -1.3]),
                             np.array([0.0, 0.0, -G]), now=0.0,
                             coarse=4, refine=1)
    solve_s = _t.time() - t0
    if sol is None:
        print(f'[{name}] INFEASIBLE'); return False

    r = np.array(r0, dtype=float)
    v = np.array(v0, dtype=float)
    m = m0
    thr_act, tdir = 0.6, np.array([0.0, 0.0, 1.0])
    n_tail = 1
    t, fuel, dt = 0.4, 0.0, 0.04          # solve delay (no drag iter now)
    hover = 0.0
    while r[2] > 0.5 and t < 200.0:
        cmd = guid.command(r, v, t, kp=0.5, kd=1.5)
        if cmd is None:
            # tail: same touchdown law as fly.py, incl. the engine guard
            h = r[2]
            vlat = float(np.linalg.norm(v[0:2]))
            a1c = F1 / m
            need = (v[2] ** 2) / (2.0 * max(h - 5.0, 3.0)) if v[2] < 0 else 0.0
            if n_tail != 1 and need < 0.55 * max(a1c - G, 0.3) and -v[2] < 9.0:
                n_tail = 1
            elif n_tail == 1 and need > 0.90 * max(a1c - G, 0.3):
                n_tail = 3
            f_group = n_tail * F1
            v_tgt = gd.clamp(math.sqrt(2.0 * max(0.85 * a1c - G, 0.3) *
                                       max(h - 6.0, 0.0)), 1.4, 40.0)
            v_tgt = min(v_tgt, 1.4 + 0.5 * max(h - 5.0, 0.0))
            if vlat > 5.0:
                v_tgt = gd.clamp(min(v_tgt, 0.9), 0.7, 40.0)
            elif vlat > 2.5:
                v_tgt = gd.clamp(min(v_tgt, 1.2), 0.8, 40.0)
            acc_z = gd.clamp(G + 2.0 * ((-v_tgt) - v[2]), 0.25 * G,
                             0.98 * f_group / m)
            acc_lat = -0.30 * r[0:2] - 1.05 * v[0:2]
            ml = acc_z * math.tan(math.radians(28.0))
            lm = float(np.linalg.norm(acc_lat))
            if lm > ml:
                acc_lat *= ml / lm
            cmd = np.array([acc_lat[0], acc_lat[1], acc_z])
        else:
            cmd = np.asarray(cmd, dtype=float)
            cmd[2] = max(cmd[2], 0.12)
            lat = float(np.linalg.norm(cmd[0:2]))
            ml = cmd[2] * math.tan(math.radians(20.0))
            if lat > ml:
                cmd[0:2] *= ml / lat
        cd = cmd / max(np.linalg.norm(cmd), 1e-9)
        cthr = gd.clamp(float(np.linalg.norm(cmd)) * m / (n_tail * F1), 0.0, 1.0)
        ang = math.degrees(math.acos(np.clip(np.dot(tdir, cd), -1, 1)))
        f = min(1.0, (14.0 * dt) / max(ang, 1e-6))
        tdir = tdir * (1 - f) + cd * f
        tdir /= np.linalg.norm(tdir)
        thr_act += (cthr - thr_act) * (1 - math.exp(-dt / 0.45))
        thrust = n_tail * F1 * thr_act
        a = np.array([0.0, 0.0, -G]) + tdir * (thrust / m) + \
            drag_fn(r, v, m)
        r = r + v * dt + 0.5 * a * dt * dt
        v = v + a * dt
        mdot = thrust / (306.0 * 9.80665)
        m -= mdot * dt
        fuel += mdot * dt
        t += dt
        if r[2] < 100.0 and -v[2] < 0.15:
            hover += dt

    miss = float(np.linalg.norm(r[0:2]))
    vz, vlat = float(v[2]), float(np.linalg.norm(v[0:2]))
    ok = (abs(vz) < 4.0 and vlat < 1.5 and miss < 2.5 and hover < 1.0 and
          fuel < 9000.0)
    print(f'[{name}] solve={solve_s:.2f}s tf={sol["tf"]:.1f}s | touch: '
          f'miss={miss:.2f} m vz={vz:.2f} vlat={vlat:.2f} fuel={fuel:.0f} kg '
          f'hover={hover:.1f} s {"PASS" if ok else "FAIL"}')
    return ok


if __name__ == '__main__':
    cases = [
        ('nominal', (12.0, -6.0, 360.0), (-2.0, 1.0, -20.0), 46_000.0),
        ('offset',  (40.0, 18.0, 430.0), (-5.0, -2.0, -24.0), 46_500.0),
        ('low',     (6.0, 3.0, 250.0),  (-1.0, 1.0, -16.0), 45_000.0),
        ('drifty',  (25.0, -30.0, 410.0), (4.0, 5.0, -22.0), 46_000.0),
    ]
    res = [run(*c) for c in cases]
    print('ALL PASS' if all(res) else 'FAILURES')
    sys.exit(0 if all(res) else 1)
