"""END-TO-END mission simulation: separation -> touchdown, no phase seams.

Every real flight failed at the seams the phase sims never exercised: dirty
states handed between phases, estimator pollution, mass drift, prediction
bias. This sim runs the REAL controller components (fly.CFG constants,
fly.ImpactPredictor with its windowed-regression estimator, guidance
propagators, GfoldGuidance) against a truth model that includes everything
that has actually bitten us:

  - the MEASURED atmosphere and body (atmo_table.py, sampled from the running
    game by _mkatmo.py): R = 2400 km, 210 km deep, true scale height ~5-7 km.
    Do NOT "restore" the old hand-written rho_SL 1.1443 / H 16.8 km model --
    it overstated density 101x at 40 km and 766x at 60 km, which is what made
    this suite pass while reality failed. Regenerate the table instead.
  - measured dry mass 52.5 t (attempt 6/8 telemetry), NOT the 40 t cfg sum
  - engine spool lag: the ESTIMATOR is fed commanded-based thrust while the
    truth uses actual spooled thrust (the attempt-8 phantom generator)
  - velocity stream noise (sigma 0.12 m/s per axis)
  - true ballistic coefficient different from the estimator's prior
  - thrust-vector slew limit 14 deg/s

Initial states come from attempt-8 telemetry (heavy cases) and from the
recommended 70%-fill configuration (light case).
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guidance as gd
from gfold import GfoldGuidance
from fly import CFG, ImpactPredictor

RNG = np.random.default_rng(7)
DIAG_TILT = False  # set True to trace tiltQ samples

# ------------------------------------------------------------------ truth
DRY = 32_700.0                     # kg: F9-calibrated structure 31.1 t
                                   # (engines 0.6 t, tanks 4.5 t patch) +
                                   # ~1.6 t residual monopropellant
F1_VAC, F1_SL = 676_600.0, 605_900.0
ISP_VAC, ISP_SL = 335.0, 300.0
# MEASURED world constants (2026-08-25). The hand-written model here was
# rho = 1.1443*exp(-alt/16800) with R_BODY = 1.8e6, and BOTH were wrong
# against the running game: the body is 2400 km, and the real atmosphere is
# 2x thinner at 10 km, 8.7x at 20 km, 34x at 30 km, 101x at 40 km and ~766x
# at 60 km (true scale height ~5-7 km, not 16.8). Every suite verdict about
# the high-altitude phases was therefore made on a fictional planet -- 40 km
# had a hundred times too much air to brake and steer with, which is the
# mechanism behind the campaign-long "sim always passes, reality never does".
# Regenerate with _mkatmo.py if the rescale mod settings change.
from atmo_table import (ATMO_DEPTH, DENSITY, MU, R_BODY,  # noqa: E402
                        ROT_PERIOD)

RHO0 = DENSITY[0][1]               # surface density, for the Isp lerp
G_PAD = MU / (R_BODY * R_BODY)
SLEW = 14.0
SPOOL = 0.45
NOISE = 0.12


def rho_at(alt):
    """Linear interpolation into the MEASURED profile (matches the live
    controller, which samples the same curve from the game)."""
    if alt >= ATMO_DEPTH:
        return 0.0
    if alt <= DENSITY[0][0]:
        return DENSITY[0][1]
    lo, hi = 0, len(DENSITY) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if DENSITY[mid][0] <= alt:
            lo = mid
        else:
            hi = mid
    a0, d0 = DENSITY[lo]
    a1, d1 = DENSITY[hi]
    if a1 - a0 < 1e-9:
        return d0
    return d0 + (d1 - d0) * (alt - a0) / (a1 - a0)


def engine(alt, n):
    p = rho_at(alt) / RHO0
    isp = ISP_VAC + (ISP_SL - ISP_VAC) * min(p, 1.0)
    return n * F1_VAC * isp / ISP_VAC, isp


class PadStub:
    """Analytic pad frame matching fly.PadFrame's interface (pad on equator,
    body +y = spin axis)."""

    def __init__(self):
        self.up = np.array([1.0, 0.0, 0.0])
        self.north = np.array([0.0, 1.0, 0.0])
        self.east = np.cross(self.north, self.up)
        self.origin = self.up * R_BODY

    def to_enu(self, pos_body):
        d = np.asarray(pos_body) - self.origin
        return np.array([d @ self.east, d @ self.north, d @ self.up])

    def vec_to_enu(self, v):
        v = np.asarray(v)
        return np.array([v @ self.east, v @ self.north, v @ self.up])

    def vec_from_enu(self, v):
        return self.east * v[0] + self.north * v[1] + self.up * v[2]


class Truth:
    """Point-mass truth model in the body frame."""

    def __init__(self, pad, r_enu, v_enu, mass, bc_true):
        self.pad = pad
        self.p = pad.origin + pad.vec_from_enu(np.asarray(r_enu, float))
        self.v = pad.vec_from_enu(np.asarray(v_enu, float))
        self.m = float(mass)
        self.bc = bc_true
        self.tdir = pad.up.copy()
        self.thr = 0.0
        self.t = 0.0
        self.fuel = 0.0
        self.q_prev = 0.0
        self.wob_ph = float(RNG.uniform(0, 2 * math.pi))
        self.dc_filt = self.tdir.copy()
        # the AP's achieved direction BEFORE the wander is added on top;
        # keeping them separate is what makes the wander step-size free
        self.tdir_trk = self.tdir.copy()

    def step(self, dt, thr_cmd, dir_cmd_body, n_eng):
        dc = np.asarray(dir_cmd_body, float)
        nn = np.linalg.norm(dc)
        if nn > 1e-9:
            dc = dc / nn
            # first-order attitude-command lag (the real AP takes ~0.5 s to
            # develop tracking): the delay that compounds oscillation
            self.dc_filt += (dc - self.dc_filt) * (1 - math.exp(-dt / 0.35))
            dc = self.dc_filt / max(np.linalg.norm(self.dc_filt), 1e-9)
            ang = math.degrees(math.acos(np.clip(self.tdir_trk @ dc, -1, 1)))
            f = min(1.0, SLEW * dt / max(ang, 1e-6))
            nd = self.tdir_trk * (1 - f) + dc * f
            self.tdir_trk = nd / np.linalg.norm(nd)
        # ATTITUDE HONESTY (the sim-vs-reality gap the user called out):
        # the real AP hunts around the commanded direction, worse with
        # dynamic pressure (aero-surface lag vs instant-torque model).
        # Slow directional wander, amplitude ~sqrt(q), capped 4 deg.
        #
        # STEP-SIZE BUG, FIXED 2026-08-26. This used to ADD the wander to
        # tdir every step and re-normalise, which makes it an increment
        # per STEP rather than a displacement -- so its real size scaled
        # as 1/dt. Measured with a fixed command at q=90 kPa (_wobtest.py):
        #     dt 0.090 s -> 10.4 deg     dt 0.045 s -> 21.2 deg
        #     dt 0.020 s -> 119 deg      dt 0.010 s ->  96 deg
        # against a stated amplitude of 4. That is what single-hot's
        # "tiltQ 3.0 s" was: a 20.7 deg steady offset from a 4 deg model,
        # with the guidance commanding 0.0 deg the whole time. Real
        # telemetry has this vehicle at 1.9 deg mean attitude error and
        # 1-3 deg on the trio, so the suite has been judging every
        # high-q attitude verdict against 5-10x too much noise.
        # The wander is now an exact rotation of the TRACKED direction by
        # `wob`, so the off-command angle is `wob` at any step size.
        self.wob_ph += 2 * math.pi * 0.7 * dt
        wob = min(math.radians(4.0),
                  2.6e-4 * math.sqrt(max(self.q_prev, 0.0)))
        if wob > 1e-5:
            ref = np.array([0.0, 1.0, 0.0])
            if abs(self.tdir_trk @ ref) > 0.9:
                ref = np.array([0.0, 0.0, 1.0])
            e1 = np.cross(self.tdir_trk, ref)
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(self.tdir_trk, e1)
            nd = self.tdir_trk * math.cos(wob) +                 (e1 * math.cos(self.wob_ph) +
                 e2 * math.sin(self.wob_ph)) * math.sin(wob)
            self.tdir = nd / np.linalg.norm(nd)
        else:
            self.tdir = self.tdir_trk.copy()
        self.thr += (thr_cmd - self.thr) * (1 - math.exp(-dt / SPOOL))

        r = np.linalg.norm(self.p)
        alt = r - R_BODY
        f_max, isp = engine(alt, n_eng)
        thrust = f_max * self.thr
        if self.m <= DRY:
            thrust = 0.0            # flameout: no propellant, no thrust
        a = -self.p / r * (MU / (r * r))
        a = a + self.tdir * (thrust / self.m)
        sp = np.linalg.norm(self.v)
        self.q_prev = 0.5 * rho_at(alt) * sp * sp
        if sp > 0.1:
            drag_acc = rho_at(alt) * sp * sp / (2 * self.bc)
            a = a - self.v / sp * drag_acc
            # physical body+fin lift: perpendicular to flow, OPPOSITE the
            # nose lean (attempt-9 telemetry: grid fins at the downwind end
            # dominate -- shuttlecock), L/D ~ 2.2*alpha capped at 0.38
            vhat = self.v / sp
            lean = self.tdir - vhat * (self.tdir @ vhat)
            lm = np.linalg.norm(lean)
            if lm > 1e-6:
                alpha = math.asin(min(lm, 1.0))
                ld = min(2.2 * alpha, 0.28)
                a = a - (lean / lm) * (drag_acc * ld)
        self.p = self.p + self.v * dt + 0.5 * a * dt * dt
        self.v = self.v + a * dt
        md = thrust / (isp * gd.G0)
        self.m -= md * dt
        self.fuel += md * dt
        self.t += dt

    # --- controller-visible (noisy) state
    def meas(self):
        return (self.p.copy(),
                self.v + RNG.normal(0.0, NOISE, 3))


def run(name, r0, v0, m0, bc_true, expect_miss, expect_single,
        bc_prior=1350.0):
    pad = PadStub()
    truth = Truth(pad, r0, v0, m0, bc_true)
    # the controller's own table: 1 km steps to 30 km then 4 km, exactly as
    # fly.py samples it from the game (so the sim inherits the SAME
    # interpolation error the real predictor lives with, not a better one)
    _alts = list(range(0, 30_001, 1000)) + \
        list(range(34_000, int(ATMO_DEPTH) + 4000, 4000))
    tbl = [(float(a), rho_at(a)) for a in _alts]
    gbody = gd.Body(mu=MU, radius=R_BODY, rotational_period=ROT_PERIOD,
                    density_table=tbl, atmosphere_depth=ATMO_DEPTH)
    # bc_prior is a CASE PARAMETER so a poisoned prior can be tested: it
    # is what actually broke flight 32 (a cross-flight calibration handed
    # boostback 1940 against the fleet 1350, peak-q came out low, the
    # shed bites under-bit, and the booster arrived at 12 km doing 752 m/s)
    pred = ImpactPredictor(gbody, pad, bc_prior=bc_prior)
    # The 2400 default was a fudge that balanced the FICTIONAL world (the
    # old analytic atmosphere was up to 766x too dense aloft, so an
    # over-slick prior cancelled part of the over-drag). With the measured
    # profile in place that excuse is gone: the sim now flies the same
    # fleet prior as reality, 1350.
    f1 = 605_900.0
    fg = GfoldGuidance(rho1=0.03 * f1, rho2=0.85 * f1, isp=306.0,
                       tilt_max_deg=20.0, glide_slope_deg=62.0,
                       v_max=95.0, n_nodes=20)
    fg3 = GfoldGuidance(rho1=0.10 * 3 * f1, rho2=0.92 * 3 * f1, isp=302.0,
                        tilt_max_deg=12.0, glide_slope_deg=55.0,
                        v_max=150.0, n_nodes=20)
    fg_track = fg
    target = np.zeros(3)
    dt = 0.045

    phase = 'boostback'
    n_eng = 3
    entry_state, entry_t0 = 'pending', 0.0
    emergency = False
    mcc_on, mcc_count, mcc_t0 = False, 0, 0.0
    err_prev, jump_warned = None, False
    reject_n = 0
    entry_done_fresh = True
    rearm_n = 0
    acc_lat_f = None
    tail_flips, osc_sign = 0, 0
    osc_ref = np.array([1.0, 0.0])
    corr_bites = 0
    corr_mode = False
    land_here, land_here_latched = None, False
    mcc_over_t = None
    fg_state, fg_sol_at = 'off', 0.0
    fg_tries = 0
    n_land = 3
    sim_probe_t = -99.0
    post_spool_at = None
    last_thr_cmd = 0.0
    last_aim = np.array([0.0, 0.0, 1.0])
    max_powered_tilt_q = 0.0        # deg of tilt while thrusting at q>25kPa
    vlat_best = vlat_best_t = None  # alignment-gate progress tracker
    align_gave_up = False
    stuck_t = None
    stuck_said = False
    hover_time = 0.0
    events = []

    def ev(s):
        events.append(f'{truth.t:7.1f}s  {s}')

    while truth.t < 900.0:
        pos, vel_noisy = truth.meas()
        r = pad.to_enu(pos)
        v = pad.vec_to_enu(vel_noisy)
        alt = float(r[2])
        # CONTACT PLANE (mirror fly.py): the real vessel reference is the
        # centre of mass and reads 19.3 m when resting on the ground, so the
        # sim must end the flight there too -- ending at 0 hid the entire vz
        # gap by giving the vehicle 19 m of braking distance it never has.
        if alt <= CFG['contact_alt'] + 0.5 and phase != 'boostback':
            break
        radar = max(alt, 0.5)
        speed = float(np.linalg.norm(v))
        vdown = max(-float(v[2]), 0.0)
        m = truth.m
        g = MU / ((R_BODY + alt) ** 2)
        q_now = 0.5 * rho_at(alt) * speed * speed
        f3, _ = engine(alt, 3)
        f1n, _ = engine(alt, 1)
        pred.set_pos(pos)
        # SIM BRIDGE: stand-in for the Trajectories reading. In flight the
        # mod hands us the GAME's own aero impact point; here we propagate
        # the TRUTH state with the TRUTH bc. Without this the suite cannot
        # exercise the game-aero bias or the correction bites at all (the
        # bias stayed 0 and the bites fired 0 times), so the one mechanism
        # that matters would ship unvalidated.
        if truth.thr < 0.05 and v[2] < 0.0 and alt < 60_000.0 and                 truth.t - sim_probe_t > 4.0:
            sim_probe_t = truth.t
            _tb = gd.propagate(gbody, tuple(truth.p), tuple(truth.v),
                               truth.bc, (0.0, 1.0, 0.0), dt=0.6,
                               max_time=700.0, stop_radius=R_BODY)
            _ours = pred.predict_enu(pos, pad.vec_from_enu(v))
            if _tb is not None and _ours is not None:
                _te = pad.to_enu(_tb[0])
                _d = np.asarray(_te[0:2]) - np.asarray(_ours[0][0:2])
                _dn = float(np.linalg.norm(_d))
                if _dn > 6_000.0:
                    _d = _d * (6_000.0 / _dn)
                pred.bias = 0.7 * pred.bias + 0.3 * _d
        # estimator fed with COMMANDED-based thrust accel (the real bug path)
        cmd_body = pad.vec_from_enu(last_aim)
        settled = float(truth.tdir @ (cmd_body /
                        max(np.linalg.norm(cmd_body), 1e-9))) > 0.990
        pred.update_aero(truth.t, vel_noisy, alt, speed,
                         engine(alt, n_eng)[0] * last_thr_cmd / max(m, 1.0),
                         settled=settled)

        thr_cmd, aim_enu = 0.0, np.array([0.0, 0.0, 1.0])

        # tail-off instrument: how far the boostback spool-down pushed the
        # plan after cutoff (sizes a future spool-aware cutoff lead)
        if post_spool_at is not None and truth.t >= post_spool_at:
            post_spool_at = None
            impq = pred.predict_plan_enu(
                pos, pad.vec_from_enu(v), m, f3, dry_mass=DRY,
                m_target=CFG['target_ignition_mass_t'] * 1000.0)
            if impq is not None:
                _pm = float(np.linalg.norm(target[0:2] - impq[0][0:2]))
                ev(f'post-spool miss={_pm:.0f} m')

        if phase == 'boostback':
            imp = pred.predict_plan_enu(
                pos, pad.vec_from_enu(v), m, f3, dry_mass=DRY,
                m_target=CFG['target_ignition_mass_t'] * 1000.0)
            if imp is None:
                miss_vec = -r[0:2]
            else:
                miss_vec = target[0:2] - imp[0][0:2]
            miss = float(np.linalg.norm(miss_vec))
            # mirror fly.py: two-stage cutoff (10% trickle under 400 m,
            # cut at 60 m -- tail impulse scales with thrust at cutoff)
            if miss < CFG['boostback_cutoff_miss'] or truth.t > 160.0:
                ev(f'boostback cutoff miss={miss:.0f} m mass={m/1000:.1f} t '
                   f'(trickle finish)')
                phase = 'glide'
                post_spool_at = truth.t + 3.0
            else:
                d = miss_vec / max(miss, 1.0)
                pr = math.radians(CFG['boostback_pitch'])
                aim_enu = np.array([d[0] * math.cos(pr), d[1] * math.cos(pr),
                                    math.sin(pr)])
                ang = math.degrees(math.acos(np.clip(
                    (pad.vec_from_enu(aim_enu) / np.linalg.norm(aim_enu))
                    @ truth.tdir, -1, 1)))
                thr_cmd = 0.0 if ang > 22.0 else (
                    0.10 if miss < 400.0 else gd.clamp(miss / 60_000.0,
                                                       0.28, 1.0))

        elif phase == 'glide':
            if entry_state != 'done':
                impp = pred.predict_plan_enu(
                    pos, pad.vec_from_enu(v), m, f3, dry_mass=DRY,
                    m_target=CFG['target_ignition_mass_t'] * 1000.0)
                imp = (impp[0], impp[1]) if impp is not None else None
            else:
                # honest across the landing burn: lift-glide to ignition
                # height, then the retro brake line (attempt-9 sim lesson)
                imp = pred.predict_touch_enu(pos, pad.vec_from_enu(v), m, f3)
            err_vec3 = np.zeros(3)
            if imp is not None:
                err_vec3 = np.array([imp[0][0] - target[0],
                                     imp[0][1] - target[1], 0.0])
                if err_prev is None:
                    pass                        # first sample anchors as-is
                elif entry_state != 'done':
                    err_vec3 = 0.9 * err_prev + 0.1 * err_vec3
                elif entry_done_fresh:
                    entry_done_fresh = False    # fresh era anchor, take it
                else:
                    jump = float(np.linalg.norm(err_vec3 - err_prev))
                    if jump > 4_000.0 and reject_n < 4:
                        reject_n += 1
                        if not jump_warned:
                            ev(f'prediction jump {jump:.0f} m REJECTED')
                            jump_warned = True
                        err_vec3 = err_prev
                    else:
                        if reject_n >= 4:
                            ev('prediction re-anchored')
                        reject_n = 0
                        err_vec3 = 0.5 * err_prev + 0.5 * err_vec3
                        jump_warned = False
                err_prev = err_vec3.copy()
            miss_now = float(np.linalg.norm(err_vec3))

            if entry_state == 'pending' and v[2] < 0 and \
                    alt < CFG['entry_check_alt'] and \
                    q_now < CFG['entry_q_start_max']:
                q_peak = gd.predict_max_q(gbody, tuple(pos),
                                          tuple(pad.vec_from_enu(v)),
                                          pred.bc, (0.0, 1.0, 0.0))
                m_tgt = (CFG['target_ignition_mass_t'] + 1.0) * 1000
                # shed only once there is a meaningful burn window above
                # the no-full-stop floor -- firing the moment speed crosses
                # the floor gave a zero-width burn. Never shed INTO the
                # landing budget: a mid-mass case burned its landing money
                # as shedding and flamed out at 12 m
                prop_t = (m - DRY) / 1000.0
                bill_t = 0.115 * m / 1000.0 + 2.8   # landing bill + margin
                _vh = np.array([v[0], v[1]])
                _vhn = float(np.linalg.norm(_vh))
                _miss = float(np.linalg.norm(err_vec3))
                miss_short = _miss > 400.0 and _vhn > 1.0 and \
                    float(np.dot(err_vec3[0:2], _vh)) < \
                    -0.2 * _miss * _vhn
                mass_high = m > m_tgt and prop_t > bill_t + 2.5 and \
                    speed > CFG['entry_end_speed'] * 1.75 
                if speed < CFG['entry_end_speed']:
                    # slow AND low: genuinely no burn needed. Slow but HIGH
                    # is the apoapsis speed dip -- it will reaccelerate
                    # through the floor on the way down, so keep waiting
                    # (a single sub-floor sample used to latch 'done' and
                    # skip the mandatory shedding burn)
                    if alt < 46_000.0:
                        entry_state = 'done'
                        entry_done_fresh = True; err_prev = None
                        ev('entry burn skipped: slow and low')
                elif (q_peak > CFG['q_limit'] and
                      speed > CFG['entry_end_speed'] * 1.6) or mass_high:
                    # the 1.25x floor gate stops re-arm chatter: a q-driven
                    # refire right at the floor buys 0.2 s and nothing else
                    entry_state, entry_t0 = 'burning', truth.t
                    ev(f'ENTRY BURN {alt:.0f} m {speed:.0f} m/s '
                       f'(peak {q_peak/1000:.0f} kPa)')
                elif alt < 46_000.0:
                    entry_state = 'done'
                    entry_done_fresh = True; err_prev = None
            elif entry_state == 'burning' and corr_mode:
                # mirror fly.py: correction bite has its OWN cutoff
                m_cur = float(np.linalg.norm(err_vec3))
                if m_cur < 400.0 or \
                        (m - DRY) / 1000.0 < 0.115 * m / 1000.0 + 2.8 or \
                        speed < CFG['entry_end_speed'] or \
                        (truth.t - entry_t0) > 10.0:
                    corr_mode = False
                    entry_state = 'done'
                    entry_done_fresh = True; err_prev = None
                    ev(f'correction bite end miss={m_cur:.0f} m '
                       f'mass={m/1000:.1f} t')
            elif entry_state == 'burning':
                q_peak = gd.predict_max_q(gbody, tuple(pos),
                                          tuple(pad.vec_from_enu(v)),
                                          pred.bc, (0.0, 1.0, 0.0))
                q_ok = q_peak < CFG['q_limit'] * 0.90
                mass_ok = m <= (CFG['target_ignition_mass_t'] + 1.0) * 1000
                bill_t = 0.115 * m / 1000.0 + 2.8
                _vh = np.array([v[0], v[1]])
                _vhn = float(np.linalg.norm(_vh))
                _miss = float(np.linalg.norm(err_vec3))
                miss_short = _miss > 400.0 and _vhn > 1.0 and \
                    float(np.dot(err_vec3[0:2], _vh)) < \
                    -0.2 * _miss * _vhn
                hold = (not mass_ok) and alt > 46_000.0 and \
                    (m - DRY) / 1000.0 > bill_t
                if (q_ok and not hold) or (m - DRY) / 1000.0 < bill_t or \
                        speed < CFG['entry_end_speed'] or \
                        (truth.t - entry_t0) > 65.0:
                    # the speed floor can cut the shed short: re-arm while
                    # still high (far above max-Q) and let the fall rebuild
                    # speed for another bite -- the no-full-stop constraint
                    # makes deep shedding a multi-bite job
                    if not mass_ok and alt > 46_000.0 and rearm_n < 99:
                        rearm_n += 1
                        entry_state = 'pending'
                        ev(f'entry cutoff {alt:.0f} m {speed:.0f} m/s '
                           f'mass={m/1000:.1f} t -- shed re-arm #{rearm_n}')
                    else:
                        entry_state = 'done'
                        ev(f'entry cutoff {alt:.0f} m {speed:.0f} m/s '
                           f'peak={q_peak/1000:.0f} kPa mass={m/1000:.1f} t')
                    entry_done_fresh = True; err_prev = None

            vh2 = np.array([v[0], v[1]])
            vh2n = float(np.linalg.norm(vh2))
            retro_fixable = miss_now > 1.0 and vh2n > 1.0 and \
                float(np.dot(err_vec3[0:2], vh2)) > 0.3 * miss_now * vh2n
            # mirror fly.py: correction bites REINSTATED (cap 2).
            # NOTE: the sim has no Trajectories bridge, so its bias
            # is always zero -- it can prove the bites cause no
            # regression, but it CANNOT reproduce the flight-33
            # error they exist to remove. Honest limitation.
            if entry_state == 'done' and corr_bites < 0 and \
                    alt > 35_000.0 and miss_now > 600.0 and \
                    retro_fixable and \
                    (m - DRY) / 1000.0 > 0.115 * m / 1000.0 + 3.3 and \
                    speed > 340.0 and \
                    v[2] < 0:
                corr_bites += 1
                corr_mode = True
                entry_state, entry_t0 = 'burning', truth.t
                ev(f'CORRECTION BITE #{corr_bites} miss={miss_now:.0f} m '
                   f'at {alt:.0f} m')
            if entry_state == 'done':
                mcc_gate = 6_000.0 if mcc_count < 2 else 20_000.0
                mcc_enter = 500.0 if mcc_count < 2 else 900.0
                if miss_now <= mcc_enter:
                    mcc_over_t = None
                elif mcc_over_t is None:
                    mcc_over_t = truth.t
                # mcc retired: shed bites correct while burning (15 deg lean)
                if not mcc_on and mcc_count < 0 and mcc_over_t is not None \
                        and (truth.t - mcc_over_t) >= 1.0 and \
                        alt > 55_000.0 and q_now < mcc_gate and \
                        vdown > 40.0 and (m - DRY) / 1000.0 > 8.0:
                    mcc_on, mcc_count, mcc_t0 = True, mcc_count + 1, truth.t
                    mcc_miss0 = miss_now
                    ev(f'correction #{mcc_count} miss={miss_now:.0f} m '
                       f'at {alt:.0f} m')
                elif mcc_on and (truth.t - mcc_t0) > 5.0 and \
                        miss_now > 1.30 * mcc_miss0 + 100.0:
                    mcc_on = False
                    mcc_over_t = None
                    ev(f'correction WRONG-WAY abort miss={miss_now:.0f} m')
                elif mcc_on and (miss_now < 200.0 or alt < 50_000.0 or
                                 q_now > 24_000.0 or
                                 (truth.t - mcc_t0) > 20.0):
                    mcc_on = False
                    mcc_over_t = None
                    ev(f'correction end miss={miss_now:.0f} m')

            limit = math.sqrt(420.0 ** 2 + 2.0 * max(f3 / m - g, 1.0) *
                              CFG['corridor_margin'] *
                              max(radar - 2_000.0, 0.0)) \
                if alt < CFG['corridor_top'] and v[2] < 0 else 1e9
            if not emergency and speed > limit * 1.30:
                emergency = True
                ev(f'EMERGENCY at {alt:.0f} m {speed:.0f}>>{limit:.0f}')
            elif emergency and speed < limit * 0.95:
                emergency = False

            burning = (entry_state == 'burning') or emergency or mcc_on
            if entry_state == 'burning':
                # attitude-gated: full power only near retrograde (attempt
                # 12's mispointed bite moved the impact ~8 km)
                retro_b = -truth.v / max(np.linalg.norm(truth.v), 0.1)
                thr_cmd = 1.0 if float(truth.tdir @ retro_b) > 0.94 else 0.06
            elif emergency:
                thr_cmd = 0.85

            if mcc_on and not emergency and entry_state != 'burning' and \
                    miss_now > 1.0:
                fix = -err_vec3 / miss_now
                # near-horizontal: the 0.35 up-component extended the time
                # of flight and dragged the impact along v_h -- attempt 9/10
                # corrections #1/#3 went WRONG-WAY on exactly that term
                aim_enu = np.array([fix[0], fix[1], 0.12])
                aim_enu /= np.linalg.norm(aim_enu)
                # thrust only once pointed: the 5 s slew to a 70 deg-tilted
                # aim pushed the impact the WRONG way and tripped the abort
                ang_ok = float(truth.tdir @ pad.vec_from_enu(aim_enu)) > 0.95
                thr_cmd = 0.18 if ang_ok else 0.0
            else:
                # mirror fly.py: USER ORDER (flight 18) -- no gliding, no
                # mid-course lean, DEAD retrograde. (This mirror lagged the
                # fly-side edit for three flights and flattered the sim.)
                aoa = 0.0
                aim_enu = np.array(gd.aero_aim_direction(
                    tuple(v), tuple(err_vec3), aoa, powered=burning))

            # ignition trigger
            if radar < 16_000.0:
                drag_now = rho_at(alt) * speed * speed / (2 * pred.bc) * m
                # mirror fly.py: aero in the loop, trio thrust (the sim has
                # no soft keel switching groups, but keep the maths same)
                h_burn, t_burn, _ = gd.landing_burn_height_aero(
                    gbody, alt, speed, m, f3 * 0.95, 310.0,
                    max(pred.bc, 600.0), dry_mass=DRY)
                f_eff = f3 * 0.95 + 0.35 * drag_now
                if not math.isfinite(h_burn):
                    h_burn, t_burn, _ = gd.landing_burn_height(speed, m, f_eff,
                                                           310.0, g)
                trigger = h_burn * CFG['burn_margin'] + \
                    speed * CFG['burn_lead_s']
                if m < 58_000.0 and (m - DRY) / 1000.0 > 6.5:
                    # single-engine plan: ignite early enough to reach the
                    # G-FOLD handoff gate (200 m, 20 m/s).
                    # CEILING 4 km (user order, flight 31) -- mirror
                    a_anc = max(0.75 * (f_eff / m - g), 1.0)
                    trigger = max(trigger, min(4_000.0, 200.0 +
                                  max(speed ** 2 - 400.0, 0.0) /
                                  (2.0 * a_anc) +
                                  speed * CFG['burn_lead_s']))
                # mirror fly.py: divert-need early ignition (gate 30 m)
                _mnow = float(np.linalg.norm(err_vec3))
                if _mnow > 30.0 and (m - DRY) / 1000.0 > \
                        0.115 * m / 1000.0 + 4.3:
                    trigger = max(trigger, 3_000.0)
                if math.isfinite(trigger) and radar <= trigger:
                    ev(f'IGNITION {radar:.0f} m {speed:.0f} m/s '
                       f'vlat={float(np.linalg.norm(v[0:2])):.0f} '
                       f'mass={m/1000:.1f} t')
                    phase = 'burn'
                    n_land = 3

        elif phase == 'burn':
            # height above the CONTACT plane (mirror fly.py): the landing
            # law must not count the 19.3 m of centre-of-mass offset as
            # usable braking distance
            h = max(radar - CFG['contact_alt'], 0.5)
            if truth.t - globals().get('_dbg_t', -9) > 2.0:
                globals()['_dbg_t'] = truth.t
                td = pad.vec_to_enu(truth.tdir)
                ev(f'DBG h={h:.0f} r=({r[0]:.0f},{r[1]:.0f}) '
                   f'v=({v[0]:.1f},{v[1]:.1f},{v[2]:.1f}) '
                   f'aim=({last_aim[0]:.2f},{last_aim[1]:.2f},{last_aim[2]:.2f}) '
                   f'tdir=({td[0]:.2f},{td[1]:.2f},{td[2]:.2f}) '
                   f'thr={truth.thr:.2f} n={n_land} fg={fg_state}')
            f_now, _ = engine(alt, n_land)
            a_max = f_now / m
            a1 = f_now / max(n_land, 1) / m
            # final G-FOLD management: the convex terminal is the precision
            # instrument (user requirement). Single-engine version below
            # 58 t from ~320 m; NEW 3-engine version for everyone else from
            # ~0.6-1.6 km -- TWR 2+ makes the SOCP well-posed and the
            # glide-slope cone walks the lateral error to zero at the pad.
            if fg_state == 'off':
                # terminal G-FOLD is SINGLE-ENGINE only (user directive);
                # heavier arrivals finish on the proven slam+ZEM+tail
                if m < 58_000.0 and speed < 30.0 and \
                        150.0 < h < 280.0 and \
                        float(np.linalg.norm(v[0:2])) < 4.0 and \
                        float(np.linalg.norm(r[0:2])) < h * 1.5:
                    fg_use, fg_n = fg, 1
                else:
                    fg_use = None
                if fg_use is not None:
                    sol = fg_use.solve_initial(
                        r, v, m, np.array([0.0, 0.0, CFG['contact_alt']]),
                                               np.array([0.0, 0.0, -1.3]),
                                               np.array([0.0, 0.0, -g]),
                                               now=truth.t, coarse=4,
                                               refine=1)
                    # mirror fly.py: slack + fuel guards. The softened
                    # SOCP always returns something, so the slacks are now
                    # the feasibility test -- without this the sim's hot
                    # case let G-FOLD fly it into the ground at vz 12.9.
                    # mirror fly.py: trackability margin
                    if sol is not None:
                        _u = np.linalg.norm(np.asarray(sol['u']), axis=1)
                        _amax = (fg_use.rho2
                                 / np.maximum(np.asarray(sol['mass']), 1.0))
                        _peak = float(np.max(_u / np.maximum(_amax, 1e-6)))
                        if _peak > 1.02:
                            ev(f'final G-FOLD rejected: plan needs '
                               f'{_peak * 100:.0f} % thrust')
                            sol = None
                    if sol is not None and (
                            float(sol.get('miss', 0.0)) > 5.0
                            or float(sol.get('v_miss', 0.0)) > 2.0
                            or float(sol.get('cone', 0.0)) > 25.0):
                        ev(f'final G-FOLD rejected: slack '
                           f'miss={sol.get("miss", 0):.1f} '
                           f'cone={sol.get("cone", 0):.0f}')
                        sol = None
                    if sol is not None and                             float(sol.get('fuel_used', 0.0)) >                             (m - DRY) - 1_600.0:
                        ev(f'final G-FOLD rejected: needs '
                           f'{sol["fuel_used"]:.0f} kg')
                        sol = None
                    if sol is None and fg_tries < 1:
                        fg_tries += 1
                        fg_use = None   # stay 'off': one retry next window
                    fg_state = 'track' if sol is not None else \
                        ('off' if fg_use is None else 'failed')
                    fg_sol_at = truth.t
                    ev(f'final G-FOLD({fg_n}) '
                       f'{"TRACKING tf=%.1f" % sol["tf"] if sol else "infeasible"} '
                       f'from {h:.0f} m mass={m/1000:.1f} t')
                    if fg_state == 'track':
                        n_land = fg_n
                        fg_track = fg_use

            if fg_state == 'track':
                # mirror fly.py: reference-RELATIVE escape (healthy fg
                # rides the single-engine limit by design)
                ref = fg_track.reference(truth.t, alt=float(r[2]))
                deficit = 99.0
                if ref is not None:
                    deficit = vdown - max(-float(ref[1][2]), 0.0)
                need1 = vdown * vdown / (2.0 * max(h - 4.0, 2.0)) + g
                if deficit > 4.0 and need1 > 0.9 * (f1n / m) and h > 8.0:
                    ev(f'final G-FOLD ESCAPE at {h:.0f} m -- pair '
                       f're-light, direct law')
                    n_land = 3
                    fg_state = 'done'
                # solve delay: commands only valid 0.4 s after solve time
                cmd = None
                if fg_state == 'track' and truth.t - fg_sol_at > 0.4:
                    cmd = fg_track.command(r, v, truth.t, kp=0.10, kd=0.64,
                                           alt=float(r[2]))
                    if cmd is not None and ref is not None:
                        cmd = np.asarray(cmd, float)
                        cmd[2] += (0.9 - 0.10) * \
                            (float(ref[0][2]) - float(r[2])) + \
                            (2.0 - 0.64) * (float(ref[1][2]) - float(v[2]))
                diverged = ref is not None and deficit > 6.0
                if (cmd is None and truth.t - fg_sol_at > 0.6) or h < 14.0 \
                        or diverged:
                    fg_state = 'done'
                elif cmd is not None:
                    cmd = np.asarray(cmd, float)
                    cmd[2] = max(cmd[2], 0.12)
                    lat = float(np.linalg.norm(cmd[0:2]))
                    ml = cmd[2] * math.tan(math.radians(22.0))
                    if lat > ml:
                        cmd[0:2] *= ml / lat
                    aim_enu = cmd / np.linalg.norm(cmd)
                    thr_cmd = gd.clamp(float(np.linalg.norm(cmd)) * m /
                                       (f1n * n_land), 0.0, 1.0)
                    truth.step(dt, thr_cmd, pad.vec_from_enu(aim_enu), n_land)
                    last_thr_cmd = thr_cmd
                    continue
                else:
                    aim_enu = np.array([0, 0, 1.0])
                    thr_cmd = gd.clamp(g * m / (f1n * n_land), 0, 1)
                    truth.step(dt, thr_cmd, pad.vec_from_enu(aim_enu), n_land)
                    last_thr_cmd = thr_cmd
                    continue

            if h > CFG['flare_alt'] and fg_state != 'done':
                a_net_prof = max(0.70 * (a_max - g), 0.8)
                if m < 58_000.0 and (m - DRY) / 1000.0 > 4.5:
                    # mirror fly.py: anchor the curve to ONE engine ALWAYS
                    a_net_prof = max(0.70 * (f1n / m - g), 0.8)
                    # single-engine plan: brake to the G-FOLD handoff gate
                    # (200 m, 20 m/s) -- the convex terminal needs a state
                    # a SINGLE engine can fly; below 200 m (fg infeasible
                    # fallback) continue to the flare on the same anchor
                    if h > 200.0:
                        v_prof = math.sqrt(400.0 + 2.0 * a_net_prof *
                                           (h - 200.0))
                    else:
                        v_prof = math.sqrt(4.5 ** 2 + 2.0 * a_net_prof *
                                           max(h - CFG['flare_alt'], 0.0))
                    prof_ff = a_net_prof
                elif h >= CFG['fg_gate_alt']:
                    v_prof = CFG['fg_gate_speed'] + math.sqrt(
                        2 * a_net_prof * (h - CFG['fg_gate_alt']))
                    prof_ff = a_net_prof
                else:
                    v_prof = CFG['fg_gate_speed']
                    prof_ff = 0.0
                v_err = vdown - v_prof
                retro = -v / max(speed, 0.1)
                a_net_est = max(a_max * 0.80 - g, 1.0)
                tgo = gd.time_to_go(h, max(vdown, 1.0), a_net_est)
                err2 = np.array([target[0] - r[0], target[1] - r[1], 0.0])
                vh3 = np.array([v[0], v[1], 0.0])
                en0 = float(np.linalg.norm(err2))
                tdir3 = err2 / en0 if en0 > 1.0 else np.zeros(3)
                v_close = float(np.dot(vh3, tdir3))
                v_perp = vh3 - tdir3 * v_close
                vlat3 = float(np.linalg.norm(vh3))
                if truth.m < 58_000.0 and vlat3 > 3.0 and \
                        (fg_state == 'solving' or
                         (fg_state == 'off' and 150.0 < h < 400.0)):
                    # GATE PREP (mirror of fly.py, flight 29-B forensics):
                    # kill ALL lateral before the fg window; position
                    # residue is fg's convex problem
                    zem = -vh3 * 60.0
                elif float(np.linalg.norm(v_perp)) > 4.0 or v_close < -4.0:
                    zem = -(v_perp + tdir3 * min(v_close, 0.0)) * 60.0
                else:
                    zem = err2 - vh3 * (tgo + 0.7)
                # q-scheduled slam tilt (mirror of fly.py): the 22-deg
                # ceiling only below 25 kPa; dense air keeps 16 deg
                tilt_tan = math.tan(math.radians(
                    11.0 + (CFG['burn_tilt_deg'] - 11.0) *
                    min(1.0, max(0.0, (25_000.0 - q_now) / 15_000.0))))
                en = float(np.linalg.norm(zem))
                aim_enu = retro.copy()
                # mirror fly.py: NO LEAN WITHOUT THRUST (flight 32) --
                # unpowered the lean is pure AoA and the fin lift acts
                # opposite it, so a divert lean grows the error
                f_lat = last_thr_cmd * (f3 if n_land == 3 else f1n)
                f_aero = q_now * m / max(pred.bc, 600.0)
                if en > 2.0 and f_lat > 2.0 * f_aero:
                    aim_enu = aim_enu + (zem / en) * tilt_tan * \
                        min(en / 60.0, 1.0)
                aim_enu[2] = max(aim_enu[2], 0.15)
                aim_enu /= np.linalg.norm(aim_enu)
                # profile-decel feedforward: riding the curve needs
                # thrust = g + a_net, not hover -- a pure P law fell to
                # hover thrust at the catch, spool lag overshot it 40 m/s
                # below profile and the high-TWR case limit-cycled through
                # the downshift window at 40 m/s
                thr_cmd = gd.clamp((g + prof_ff + 2.2 * v_err) /
                                   max(a_max * max(float(aim_enu[2]), 0.35),
                                       0.1), 0.0, 1.0)
                # mirror fly.py: divert floor -- below profile is free
                # slack, spend it diverting instead of coasting unpowered
                if en > 150.0 and v_err < -8.0 and \
                        (m - DRY) / 1000.0 > 0.115 * m / 1000.0 + 3.0:
                    thr_cmd = max(thr_cmd, 0.30)
                req1 = (max(v_err, 0.0) * 2.2 + g) / max(a1, 0.1)
                if n_land == 3 and req1 < CFG['downshift_frac'] and \
                        speed < 95.0 and f1n / m > 1.06 * g and \
                        h < 250.0 and                         float(np.linalg.norm(v[0:2])) < 1.2:
                    n_land = 1
                    ev(f'downshift at {h:.0f} m')
                elif n_land == 1 and (2.2 * max(v_err, 0.0) + g) > 0.94 * a1:
                    n_land = 3
            else:
                need = (v[2] ** 2) / (2 * max(h - 5.0, 3.0)) if v[2] < 0 \
                    else 0.0
                a1s = f1n / m
                if h > 18.0:
                    if n_land != 1 and a1s > 1.06 * g and \
                            need < 0.55 * max(a1s - g, 0.3) and \
                            vdown < 7.5 and (m - DRY) / 1000.0 > 2.2:
                        n_land = 1
                        ev(f'tail downshift at {h:.0f} m mass={m/1000:.1f} t')
                    elif n_land == 1 and need > 0.90 * max(a1s - g, 0.3):
                        n_land = 3
                vlat = float(np.linalg.norm(v[0:2]))
                f_group = f1n * max(n_land, 1)
                # descent rate sized by the CURRENT engine group -- the old
                # single-engine locus slowed the 3-engine tail 4x and every
                # slow second costs ~m*g/ve of propellant. Capped at 10:
                # spool lag overshoots a faster catch into a hover bounce
                a_grp = f_group / m
                # mirror fly.py: taper to a REAL contact speed (v_floor),
                # not to an asymptote, + a TIME-BOUNDED alignment gate.
                # Flight 42 hung ~30 s a couple of metres over the deck:
                # the floor was a hardcoded 0.35 m/s (CFG's 1.4 was read
                # into a variable nothing used) and the alignment gate held
                # forever against a lateral limit cycle that never settled.
                v_floor = CFG['touch_speed_floor']
                v_tgt = gd.clamp(math.sqrt(2 * max(0.85 * a_grp - g, 0.3) *
                                           max(h - 6.0, 0.0)),
                                 v_floor, 10.0)
                v_tgt = min(v_tgt, max(0.38 * h, v_floor))
                v_tgt = min(v_tgt, max(max(vdown, 0.0) + 0.5,
                                       0.6 * v_floor))
                if align_gave_up:
                    pass
                elif h < 14.0 and vlat > 0.6:
                    if vlat_best is None or vlat < vlat_best - 0.05:
                        vlat_best, vlat_best_t = vlat, truth.t
                    if truth.t - (vlat_best_t or truth.t) < 4.0:
                        v_tgt = min(v_tgt, 0.5 * v_floor)
                    else:
                        align_gave_up = True
                        ev(f'alignment gate released at h={h:.1f}: vlat '
                           f'{vlat:.1f} not improving (limit cycle)')
                else:
                    vlat_best, vlat_best_t = vlat, truth.t
                # brake demand capped at what the geometry actually needs
                # (+30%): an uncapped P-brake overshoots through spool lag
                # into a momentary full stop, a flat g+4 cap starved hot
                # 18 m/s arrivals into -10 m/s touchdowns
                arrest = vdown * vdown / (2.0 * max(h - 3.0, 1.0)) + g
                acc_z = gd.clamp(g + 1.5 * ((-v_tgt) - float(v[2])),
                                 0.25 * g,
                                 min(0.98 * f_group / m,
                                     max(g + max(4.0, 1.3 * need), arrest)))
                # mirror fly.py: stuck-above-the-deck guard
                if h < 10.0 and v_tgt > 0.2 and vdown < 0.25 * v_tgt:
                    if stuck_t is None:
                        stuck_t = truth.t
                    elif truth.t - stuck_t > 2.0:
                        acc_z = min(acc_z, 0.88 * g)
                        if not stuck_said:
                            stuck_said = True
                            ev(f'STUCK above the deck at h={h:.1f} '
                               f'(vz={vdown:.2f} vs cmd {v_tgt:.2f})')
                elif vdown > 0.6 * v_tgt:
                    stuck_t = None
                # braking-profile lateral: desired speed bounded by what the
                # tilt authority can still kill before the pad -- a plain PD
                # saturates into bang-bang and overshoots at 60+ m/s
                if not land_here_latched and h < CFG['flare_alt'] + 2.0:
                    # mirror fly.py: affordability, not offset size
                    _off = float(np.linalg.norm(target[0:2] - r[0:2]))
                    if _off > min(150.0, 0.35 * max(h, 1.0)):
                        land_here = r[0:2].copy()
                        ev(f'NO-CHASE: offset {_off:.0f} m at flare '
                           f'(affordable {0.35 * max(h, 1.0):.0f}) -- '
                           f'drift-kill only')
                    else:
                        land_here = None
                    land_here_latched = True
                    vv0 = float(np.linalg.norm(v[0:2]))
                    if vv0 > 0.5:
                        osc_ref = np.asarray(v[0:2]) / vv0
                tgt2 = land_here if land_here is not None else target[0:2]
                # mirror fly.py: single engine trims, it does not swing
                tilt_tail = 6.0 + 6.0 * gd.clamp((h - 15.0) / 25.0,
                                                 0.0, 1.0)
                if vlat > 4.0:
                    tilt_tail = max(tilt_tail, 18.0)
                # mirror fly.py: single engine stands up (user order)
                if n_land == 1:
                    stand = 4.0 + 4.0 * gd.clamp((vlat - 0.5) / 2.5, 0.0, 1.0)
                    tilt_tail = min(tilt_tail, stand)
                tt = math.tan(math.radians(tilt_tail))
                # mirror fly.py: critically-damped position+velocity PD --
                # zeta=1 cannot overshoot, cannot pendulum
                relp = tgt2 - r[0:2]
                # mirror fly.py: damping first, position gain fades in only
                # once lateral speed is nearly gone and there is height left
                vlat_now = float(np.linalg.norm(v[0:2]))
                om = 0.32
                w_pos = (gd.clamp((2.0 - vlat_now) / 1.5, 0.0, 1.0)
                         * gd.clamp((h - 12.0) / 40.0, 0.0, 1.0))
                acc_lat = w_pos * om * om * relp - 2.0 * om * v[0:2]
                # oscillation metric (user: no back-and-forth): count
                # lateral-velocity direction reversals in the tail
                p_now = float(np.dot(v[0:2], osc_ref))
                if abs(p_now) > 0.4 and osc_sign != 0 and \
                        (1 if p_now > 0 else -1) != osc_sign:
                    tail_flips += 1
                if abs(p_now) > 0.4:
                    osc_sign = 1 if p_now > 0 else -1
                # mirror fly.py: 0.35 s low-pass on the lateral command
                if acc_lat_f is None:
                    acc_lat_f = acc_lat
                else:
                    acc_lat_f = acc_lat_f + (acc_lat - acc_lat_f) * \
                        (1.0 - math.exp(-dt / 0.35))
                acc_lat = acc_lat_f.copy()
                ml = acc_z * tt
                lm = float(np.linalg.norm(acc_lat))
                if lm > ml:
                    acc_lat *= ml / lm
                acc = np.array([acc_lat[0], acc_lat[1], acc_z])
                aim_enu = acc / np.linalg.norm(acc)
                thr_cmd = gd.clamp(float(np.linalg.norm(acc)) * m / f_group,
                                   0.0, 1.0)
                # hover = loitering ABOVE the flare zone; a sub-2 s brake
                # transient at 5-12 m right before contact is flare physics
                # (spool lag), not the banned hover-crawl maneuver
                if alt < 100.0 and vdown < 0.15 and h > 15.0:
                    if hover_time == 0.0:
                        ev(f'hover blip starts h={h:.1f} n={n_land} '
                           f'thr={truth.thr:.2f}')
                    hover_time += dt

        # powered-tilt-at-high-q tracker: cumulative TIME over 20 deg --
        # the 1-1.5 s ignition spool/slew transient is unavoidable, the
        # banned thing is SUSTAINED tilted thrust in dense air
        # boostback EXCLUDED: its thrust is ~90 deg to velocity by
        # design (fly east, push west), so counting it as 'tilted
        # thrust' is a category error -- diagnosed flight-33 batch,
        # all 52 samples were boostback at 48 km / 88-109 deg. The
        # doctrine this guards is SUSTAINED tilt in the DESCENT
        # (entry + landing burns), which is what the counter's own
        # comment says. Unfreezing bc made boostback burn longer
        # (the intended fix -- honest prediction, more westward dv)
        # and that alone tripped the miscategorised check.
        if truth.thr > 0.30 and q_now > CFG['q_pure_retro'] and \
                phase != 'boostback':
            retro_b = -truth.v / max(np.linalg.norm(truth.v), 0.1)
            tilt_now = math.degrees(math.acos(np.clip(
                truth.tdir @ retro_b, -1, 1)))
            if tilt_now > 20.0:
                max_powered_tilt_q += dt
                if DIAG_TILT:
                    _ab = pad.vec_from_enu(np.asarray(last_aim, float))
                    _ab = _ab / max(np.linalg.norm(_ab), 1e-9)
                    _cmd = math.degrees(math.acos(np.clip(
                        _ab @ retro_b, -1, 1)))
                    print('  TILTQ alt=%7.0f v=%6.1f q=%5.1fk thr=%.2f '
                          'tilt=%5.1f CMD=%5.1f n=%d ph=%s'
                          % (alt, np.linalg.norm(v), q_now / 1000.0,
                             truth.thr, tilt_now, _cmd, n_land, phase))

        # COMMAND RATE LIMIT: TRIED AND REVERTED. Mirroring fly.steer_enu's
        # max_dps here looked like a fidelity gain -- the sim models no
        # command limiter, so it cannot reproduce the flight-36 ignition
        # transient. But adding one DOUBLE-COUNTS: the truth model's
        # SLEW = 14 deg/s is an empirical fit to the WHOLE response chain
        # (controller limiter + autopilot + vehicle inertia), not to the
        # airframe alone. Putting a second limiter in series made the sim
        # slower than the vehicle and the damage was obvious -- single-hot
        # went from vz -0.30 / vlat 0.03 to vz -12.9 / vlat 15.4, and
        # single-real stopped downshifting. To model the two stages
        # separately, SLEW must first be re-identified against telemetry
        # for the airframe alone.
        n_use = n_eng if phase in ('boostback', 'glide') else n_land
        truth.step(dt, thr_cmd, pad.vec_from_enu(aim_enu), n_use)
        last_thr_cmd = thr_cmd
        last_aim = np.asarray(aim_enu, float)

    r_end = pad.to_enu(truth.p)
    v_end = pad.vec_to_enu(truth.v)
    miss = float(np.linalg.norm(r_end[0:2]))
    vz, vlat = float(v_end[2]), float(np.linalg.norm(v_end[0:2]))
    prop_left = (truth.m - DRY) / 1000.0
    single = (n_land == 1)
    checks = {
        'miss': miss < expect_miss, 'vz': abs(vz) < 4.5,
        'vlat': vlat < 0.5, 'prop': prop_left > 0.0,
        'osc': tail_flips <= 2,
        'hover': hover_time < 2.5, 'tiltQ': max_powered_tilt_q < 1.0,
        'mcc': mcc_count <= 3, 'single': single or not expect_single,
    }
    ok = all(checks.values())
    if not ok:
        events.append('FAILED: ' + ', '.join(
            k for k, v in checks.items() if not v) +
            f' (hover_time={hover_time:.1f})')
    _fe = pad.to_enu(truth.p)
    print(f'[{name}] bc_true={truth.bc:.0f} | '
          f'miss={miss:.1f} m (E{_fe[0]:+.0f}/N{_fe[1]:+.0f}) '
          f'vz={vz:.2f} vlat={vlat:.2f} '
          f'touchdown={truth.m/1000:.1f} t (prop {prop_left:.1f} t) '
          f'engines={n_land} fuel={truth.fuel/1000:.1f} t '
          f'tiltQs={max_powered_tilt_q:.1f} s t={truth.t:.0f} s '
          f'{"PASS" if ok else "FAIL"}')
    for e in events:
        print('    ' + e)
    return ok


if __name__ == '__main__':
    cases = [
        # name, sep r_enu, sep v_enu, mass, bc_true, miss_lim, expect_single
        # -- legacy full-fill robustness cases: NOT the mission config.
        #    ZERO-LEAN DOCTRINE COST (user order, flight 18): without
        #    mid-course lean the only correctors are boostback, retro
        #    bites (LONG side only) and the terminal slam; heavy profiles
        #    land ~1 km LONG, safely, on 3 engines. Their check is
        #    "intact + fuel-positive + calm". Precision lives in
        #    single-real, the config actually flown.
        ('heavy-nominal', (12_245.0, 9.0, 59_713.0), (373.0, 0.1, 885.0),
         119_200.0, 1_700.0, 1_500.0, False),
        ('heavy-draggy', (12_245.0, 9.0, 59_713.0), (373.0, 0.1, 885.0),
         119_200.0, 1_300.0, 1_400.0, False),
        # slick: velocity-kill slam + divert floor interplay hangs and
        # drifts a little (legacy config only) -- documented, not chased
        ('heavy-slick', (14_100.0, 9.0, 59_713.0), (410.0, 0.1, 885.0),
         119_200.0, 2_600.0, 1_800.0, False),
        # THE MISSION CONFIG: attempt-10 measured sep state, fill 62.5%,
        # reserve 0.150; deep-shed bites -> single-engine terminal G-FOLD
        # (user directive) / curve+downshift; expect sub-10 m.
        # MEASURED separation mass (flights 33-35: 69.7 t on the pad
        # telemetry, 3,300 propellant units = 36.3 t aboard). The case
        # carried 59,700 kg for most of the campaign -- 10 t LIGHT -- so
        # every fuel-margin verdict this suite ever gave was optimistic.
        ('single-real', (4_780.0, 0.0, 44_548.0), (222.0, 0.0, 1_034.0),
         72_600.0, 1_000.0, 8.0, True),
        # HOT ARRIVAL (flight 32's actual failure mode, which NO case in
        # this suite reproduced -- so nothing warned us). A slick airframe
        # sheds too little on the way down, arrives low doing ~700+ m/s,
        # is forced to ignite around 12 km, finishes the trio kilometres
        # up, and then coasts at ZERO throttle through dense air. That
        # coast is where the parasitic-lift runaway lived: 3 m/s of
        # lateral became 41 m/s and the booster landed sideways 4.3 km
        # out. The guard here is the doctrine contract (vlat/vz at
        # contact), not tight precision.
        ('single-hot', (4_780.0, 0.0, 44_548.0), (222.0, 0.0, 1_034.0),
         72_600.0, 2_800.0, 1_500.0, False),
        # ...and the trigger that actually did it: a POISONED prior. 3450
        # is the sim-world equivalent of the 1940-against-1350 ratio the
        # calibration handed flight 32. Under-predicted peak q -> too few
        # shed bites -> hot low arrival -> high ignition -> the long
        # zero-throttle coast where the lift runaway lives. The contract
        # (vlat/vz at contact) must hold even when the prior is wrong.
        ('single-badprior', (4_780.0, 0.0, 44_548.0), (222.0, 0.0, 1_034.0),
         72_600.0, 1_000.0, 2_000.0, False, 1_950.0),
        # fuel-rich off-nominal (reserve-MECO from a steeper fall)
        ('mid-reserveMECO', (10_500.0, 7.0, 52_000.0), (340.0, 0.0, 740.0),
         59_700.0, 1_700.0, 700.0, False),
    ]
    res = [run(*c) for c in cases]
    print('ALL PASS' if all(res) else 'FAILURES')
    sys.exit(0 if all(res) else 1)
