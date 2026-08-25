"""Quick offline check of the suicide-burn landing law in a DEEP atmosphere.

Mirrors fly.py's landing_burn math (3 engines retro + cone trim -> downshift
-> single-engine touchdown tail) against the rescaled-Kerbin-like environment
that killed attempts 3/4: rho_SL 1.145, scale height ~16.8 km. Asserts: soft
vertical contact, no residual lateral velocity, no hovering (always
descending), sane fuel.
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guidance as gd

F1_SL = 620_000.0
ISP = 305.0
G = 9.81
RHO0, SCALE_H = 1.145, 16_800.0
BC = 2400.0
FLARE_ALT = 32.0
TILT = math.tan(math.radians(12.0))
FLOOR = 1.4


def rho(h):
    return RHO0 * math.exp(-max(h, 0.0) / SCALE_H)


def run(name, h0, v0, lat_err, m0, miss_lim=5.0):
    r = np.array([lat_err, 0.0, h0])
    v = np.array(v0, dtype=float)
    m = m0
    n = 3
    thr_act, tdir = 0.0, np.array([0.0, 0.0, 1.0])
    t, fuel = 0.0, 0.0
    dt = 0.04
    min_desc_below_flare = 1e9
    max_hover_time = 0.0
    while r[2] > 0.0 and t < 200.0:
        h = max(r[2], 0.5)
        speed = float(np.linalg.norm(v))
        vdown = max(-v[2], 0.0)
        f_now = n * F1_SL
        a_max = f_now / m
        a1 = F1_SL / m
        if h > FLARE_ALT:
            gate_h, gate_v = FLARE_ALT * 0.6, 0.0
            a_net_prof = max(0.70 * (a_max - G), 0.8)
            v_prof = gate_v + math.sqrt(2.0 * a_net_prof * max(h - gate_h, 0.0))
            v_err = vdown - v_prof
            retro = -v / max(speed, 0.1)
            a_net_est = max(a_max * 0.80 - G, 1.0)
            tgo = gd.time_to_go(h, max(vdown, 1.0), a_net_est)

            err = np.array([-r[0], -r[1], 0.0])
            zem = err - np.array([v[0], v[1], 0.0]) * (tgo * 0.65)
            en = float(np.linalg.norm(zem))
            aim = retro.copy()
            if en > 2.0:
                aim = aim + (zem / en) * TILT * min(en / 60.0, 1.0)
            aim[2] = max(aim[2], 0.15)
            aim /= np.linalg.norm(aim)
            a_cmd = G + 2.2 * v_err
            throttle = gd.clamp(a_cmd / max(a_max * max(float(aim[2]), 0.35),
                                            0.1), 0.0, 1.0)
            req_one = (max(v_err, 0.0) * 2.2 + G) / a1
            if n == 3 and req_one < 0.72 and speed < 95.0:
                n = 1
            elif n == 1 and (2.2 * max(v_err, 0.0) + G) > 0.94 * a1:
                n = 3
            cmd_dir, cmd_thr = aim, throttle
        else:
            need = (v[2] ** 2) / (2.0 * max(h - 5.0, 3.0)) if v[2] < 0 else 0.0
            if n != 1 and need < 0.55 * max(a1 - G, 0.3) and vdown < 9.0:
                n = 1
            elif n == 1 and need > 0.90 * max(a1 - G, 0.3):
                n = 3
            vlat = float(np.linalg.norm(v[0:2]))
            a1c = F1_SL / m
            v_tgt = gd.clamp(math.sqrt(2.0 * max(0.85 * a1c - G, 0.3) *
                                       max(h - 6.0, 0.0)), FLOOR, 40.0)
            v_tgt = min(v_tgt, FLOOR + 0.5 * max(h - 5.0, 0.0))
            if vlat > 5.0:
                v_tgt = gd.clamp(min(v_tgt, 0.9), 0.7, 40.0)
            elif vlat > 2.5:
                v_tgt = gd.clamp(min(v_tgt, 1.2), 0.8, 40.0)
            v_err = (-v_tgt) - v[2]
            f_group = n * F1_SL
            acc_z = gd.clamp(G + 2.0 * v_err, 0.25 * G,
                             0.98 * f_group / m)
            acc_lat = -0.30 * r[0:2] - 1.05 * v[0:2]
            max_lat = acc_z * math.tan(math.radians(28.0))
            lm = float(np.linalg.norm(acc_lat))
            if lm > max_lat:
                acc_lat *= max_lat / lm
            acc = np.array([acc_lat[0], acc_lat[1], acc_z])
            cmd_dir = acc / np.linalg.norm(acc)
            cmd_thr = gd.clamp(float(np.linalg.norm(acc)) * m / f_group, 0, 1)
            if -v[2] < min_desc_below_flare:
                min_desc_below_flare = -v[2]
            if -v[2] < 0.2:
                max_hover_time += dt

        # actuator model: slew + spool
        ang = math.degrees(math.acos(np.clip(np.dot(tdir, cmd_dir), -1, 1)))
        f = min(1.0, (14.0 * dt) / max(ang, 1e-6))
        tdir = tdir * (1 - f) + cmd_dir * f
        tdir /= np.linalg.norm(tdir)
        thr_act += (cmd_thr - thr_act) * (1 - math.exp(-dt / 0.45))

        thrust = n * F1_SL * thr_act
        a = np.array([0.0, 0.0, -G]) + tdir * (thrust / m)
        if speed > 0.1:
            a -= (v / speed) * (rho(h) * speed * speed / (2 * BC))
        r = r + v * dt + 0.5 * a * dt * dt
        v = v + a * dt
        mdot = thrust / (ISP * 9.80665)
        m -= mdot * dt
        fuel += mdot * dt
        t += dt

    miss = float(np.linalg.norm(r[0:2]))
    vz, vlat = float(v[2]), float(np.linalg.norm(v[0:2]))
    ok = (abs(vz) < 4.0 and vlat < 2.0 and miss < miss_lim and
          fuel < 13000.0 and max_hover_time < 1.0)
    print(f'[{name}] touch: miss={miss:.2f} m vz={vz:.2f} vlat={vlat:.2f} '
          f'fuel={fuel:.0f} kg t={t:.1f} s minDesc={min_desc_below_flare:.2f} '
          f'hover={max_hover_time:.2f} s {"PASS" if ok else "FAIL"}')
    return ok


if __name__ == '__main__':
    cases = [
        # ignition states the aero glide + trigger will actually produce
        ('clean',     2500.0, (-8.0, 3.0, -300.0), 120.0, 47_000.0),
        ('fast',      3400.0, (-15.0, 0.0, -345.0), 250.0, 48_000.0),
        ('offset',    2600.0, (-25.0, 10.0, -295.0), 420.0, 46_000.0, 40.0),  # double-fallback: survival bar
        ('light',     2200.0, (-5.0, -5.0, -280.0), 80.0, 44_000.0),
    ]
    res = [run(*c) for c in cases]
    print('ALL PASS' if all(res) else 'FAILURES')
    sys.exit(0 if all(res) else 1)
