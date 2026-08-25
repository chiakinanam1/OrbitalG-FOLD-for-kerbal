"""Offline validation of the G-FOLD divert + single-engine touchdown chain.

Simulates the booster as a point mass with drag, engine spool lag and a slewing
thrust vector -- none of which the G-FOLD optimizer knows about -- to prove the
MPC re-solve + PD tracking absorbs reality before we point this at the game.

Scenario: state right after the entry burn / aero glide, deliberately offset
from the pad (that offset IS the tilted glide: G-FOLD flies the inclined
corridor to kill it). Three engines for the divert, center engine alone for
the terminal vertical descent, mirroring the requested 3-then-1 profile. The
terminal phase carries a guard tier: if the required deceleration ever exceeds
what one engine can give, it temporarily re-lights the pair.
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guidance as gd
from gfold import GfoldGuidance

# ------------------------------------------------------------------ vehicle
ENGINE_VAC_THRUST = 676_600.0        # N, one YF-100
ISP_VAC, ISP_SL = 335.0, 300.0
DRY_MASS = 40_000.0                  # kg, after the tank patch
PROP_AT_START = 12_000.0             # kg budgeted for the landing sequence
MIN_THROTTLE = 0.06

KERBIN_G = 9.81
SCALE_H = 5600.0
RHO0 = 1.225
BALLISTIC_COEFF = 4500.0             # m/(Cd*A), engines-first booster

ATT_RATE_DEG_S = 14.0                # max thrust-vector slew
SPOOL_TAU = 0.45                     # engine response, s

GATE_ALT = 180.0                     # G-FOLD handoff gate above pad
GATE_VF = -18.0                      # arrival vertical speed at the gate


def air_density(alt):
    if alt > 70000.0:
        return 0.0
    return RHO0 * math.exp(-max(alt, 0.0) / SCALE_H)


def engine_thrust_isp(alt, n_engines):
    p = air_density(alt) / RHO0
    isp = ISP_VAC + (ISP_SL - ISP_VAC) * min(p, 1.0)
    f_one = ENGINE_VAC_THRUST * isp / ISP_VAC
    return f_one * n_engines, isp


class Sim:
    """Point mass in pad-ENU with drag, spool lag, thrust slew limit."""

    def __init__(self, r0, v0, mass):
        self.r = np.array(r0, dtype=float)
        self.v = np.array(v0, dtype=float)
        self.mass = mass
        self.throttle_actual = 0.0
        self.thrust_dir = np.array([0.0, 0.0, 1.0])
        self.t = 0.0
        self.fuel_used = 0.0

    def step(self, dt, throttle_cmd, dir_cmd, n_engines):
        dc = np.asarray(dir_cmd, dtype=float)
        n = np.linalg.norm(dc)
        if n > 1e-9:
            dc = dc / n
            ang = math.degrees(math.acos(np.clip(np.dot(self.thrust_dir, dc),
                                                 -1, 1)))
            max_step = ATT_RATE_DEG_S * dt
            if ang > 1e-6:
                f = min(1.0, max_step / ang)
                nd = self.thrust_dir * (1 - f) + dc * f
                self.thrust_dir = nd / np.linalg.norm(nd)
        self.throttle_actual += (throttle_cmd - self.throttle_actual) * \
            (1.0 - math.exp(-dt / SPOOL_TAU))

        alt = self.r[2]
        f_max, isp = engine_thrust_isp(alt, n_engines)
        thrust = f_max * self.throttle_actual
        a = np.array([0.0, 0.0, -KERBIN_G])
        a = a + self.thrust_dir * (thrust / self.mass)
        speed = np.linalg.norm(self.v)
        if speed > 0.1:
            rho = air_density(alt)
            a = a - (self.v / speed) * (rho * speed * speed /
                                        (2.0 * BALLISTIC_COEFF))
        self.r = self.r + self.v * dt + 0.5 * a * dt * dt
        self.v = self.v + a * dt
        mdot = thrust / (isp * 9.80665)
        self.mass -= mdot * dt
        self.fuel_used += mdot * dt
        self.t += dt


def run_case(name, r0, v0, verbose=True):
    m0 = DRY_MASS + PROP_AT_START
    sim = Sim(r0, v0, m0)

    f3_lo, _ = engine_thrust_isp(0.0, 3)
    guid = GfoldGuidance(rho1=0.02 * f3_lo, rho2=0.92 * f3_lo, isp=308.0,
                         tilt_max_deg=30.0, glide_slope_deg=42.0,
                         v_max=320.0, n_nodes=30)
    handoff = np.array([0.0, 0.0, GATE_ALT])
    vf = np.array([0.0, 0.0, GATE_VF])
    g_vec = np.array([0.0, 0.0, -KERBIN_G])

    sol = guid.solve_initial(sim.r, sim.v, sim.mass, handoff, vf, g_vec,
                             now=sim.t)
    if sol is None:
        print(f'[{name}] G-FOLD INFEASIBLE from start state'); return None
    if verbose:
        tilt = max(math.degrees(math.acos(min(1, uu[2] /
                                              max(np.linalg.norm(uu), 1e-9))))
                   for uu in sol['u'])
        print(f'[{name}] gfold tf={sol["tf"]:.1f}s '
              f'fuel={sol["fuel_used"]:.0f}kg peak_tilt={tilt:.1f}deg')

    dt = 0.04
    last_solve = sim.t
    gfold_deadline = sim.t + sol['tf'] + 8.0
    while True:
        if sim.t - last_solve > 1.5 and sim.r[2] > 900.0:
            guid.resolve(sim.r, sim.v, sim.mass, handoff, vf, g_vec, sim.t)
            last_solve = sim.t
        cmd = guid.command(sim.r, sim.v, sim.t, kp=0.25, kd=1.1)
        near_gate = (sim.r[2] <= GATE_ALT * 1.25 and
                     np.linalg.norm(sim.r[0:2]) < 60.0 and
                     sim.v[2] > -34.0)
        below_gate = sim.r[2] < GATE_ALT * 0.77
        if cmd is None or near_gate or below_gate or sim.t > gfold_deadline:
            break
        cmd = np.asarray(cmd, dtype=float)
        cmd[2] = max(cmd[2], 0.1)
        lat = np.linalg.norm(cmd[0:2])
        max_lat = cmd[2] * math.tan(math.radians(35.0))
        if lat > max_lat:
            cmd[0:2] *= max_lat / lat
        f3_now, _ = engine_thrust_isp(sim.r[2], 3)
        throttle = gd.clamp(np.linalg.norm(cmd) * sim.mass / f3_now,
                            MIN_THROTTLE, 1.0)
        sim.step(dt, throttle, cmd, 3)
        if sim.r[2] <= 0 or sim.mass <= DRY_MASS:
            break
        if sim.t > 400:
            print(f'[{name}] TIMEOUT in GFOLD'); return None

    # --- terminal: velocity-profile tracking vertically, PD laterally.
    # Center engine, with a guard tier that re-lights the opposed pair when
    # one engine cannot supply the required deceleration.
    n_land = 1
    while sim.r[2] > 0.0:
        h = sim.r[2]
        f1, _ = engine_thrust_isp(h, 1)
        a1_max = f1 / sim.mass
        # engine-count guard with hysteresis
        need = (sim.v[2] ** 2) / (2.0 * max(h - 6.0, 4.0)) if sim.v[2] < 0 \
            else 0.0
        if n_land == 1 and need > 0.85 * (a1_max - KERBIN_G):
            n_land = 3
        elif n_land == 3 and need < 0.45 * (a1_max - KERBIN_G):
            n_land = 1
        f_now, _ = engine_thrust_isp(h, n_land)
        a_max = f_now / sim.mass

        a_net_profile = max(0.85 * a1_max - KERBIN_G, 0.3)
        v_tgt = gd.clamp(math.sqrt(2.0 * a_net_profile * max(h - 4.0, 0.0)),
                         2.0, 85.0)
        v_err = (-v_tgt) - sim.v[2]
        acc_z = KERBIN_G + 1.6 * v_err
        acc_z = gd.clamp(acc_z, 0.25 * KERBIN_G, a_max)
        acc_lat = -0.09 * sim.r[0:2] - 0.65 * sim.v[0:2]
        max_lat = acc_z * math.tan(math.radians(24.0))
        lat = np.linalg.norm(acc_lat)
        if lat > max_lat:
            acc_lat *= max_lat / lat
        acc = np.array([acc_lat[0], acc_lat[1], acc_z])
        throttle = gd.clamp(np.linalg.norm(acc) * sim.mass / f_now, 0.05, 1.0)
        sim.step(dt, throttle, acc, n_land)
        if sim.mass <= DRY_MASS:
            print(f'[{name}] FUEL EXHAUSTED at h={sim.r[2]:.0f}m'); break
        if sim.t > 500:
            print(f'[{name}] TIMEOUT in TERMINAL'); return None

    miss = float(np.linalg.norm(sim.r[0:2]))
    vz = float(sim.v[2])
    vlat = float(np.linalg.norm(sim.v[0:2]))
    ok = miss < 4.0 and abs(vz) < 4.5 and vlat < 2.0 and \
        sim.fuel_used < PROP_AT_START
    print(f'[{name}] touchdown: miss={miss:.2f}m  vz={vz:.2f}m/s  '
          f'vlat={vlat:.2f}m/s  fuel={sim.fuel_used:.0f}kg  t={sim.t:.1f}s  '
          f'{"PASS" if ok else "FAIL"}')
    return ok


if __name__ == '__main__':
    np.set_printoptions(suppress=True)
    cases = [
        ('divert-700m', (700.0, 300.0, 6000.0), (-40.0, -10.0, -170.0)),
        ('divert-1500m', (1500.0, -400.0, 7000.0), (-70.0, 15.0, -190.0)),
        ('near-vertical', (120.0, 80.0, 5200.0), (-5.0, -5.0, -160.0)),
        ('hot-and-low', (900.0, 0.0, 4200.0), (-90.0, 0.0, -210.0)),
    ]
    results = []
    for name, r0, v0 in cases:
        results.append(run_case(name, r0, v0))
    print()
    if all(results):
        print('ALL CASES PASS')
    else:
        print('SOME CASES FAILED')
        sys.exit(1)
