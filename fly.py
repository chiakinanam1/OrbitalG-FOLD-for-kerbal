"""Full-mission booster recovery controller for KSP via kRPC.

Flies the 9-engine "1111222222222" booster through a complete RTLS profile:

  WAIT      connect to kRPC, wait for the right vessel on the pad
  ASCENT    all 9 engines, pitch program east, MECO on apoapsis/fuel reserve
  SEP       decouple the upper stack by direct API, switch to the booster
  FLIP      RCS turnaround to the boostback attitude
  BOOSTBACK 3 engines, closes the drag-aware predicted impact onto an aim
            point west of the pad (bias covers descent-braking drift)
  GLIDE     grid fins out (Brakes group); aim-point steering with AoA
            schedule drives the LIFT-AWARE predicted impact onto the pad --
            all targeting happens here; corridor braking keeps the speed
            inside what 3 engines can later arrest (never a full stop)
  BURN      suicide burn: mass-loss-corrected ignition altitude, 3 engines
            retrograde with cone-limited trim, downshift to the center
            engine, short touchdown tail. No hover, no low translation.
  LANDED    safe the vehicle, report

Optional: CFG['landing_mode']='gfold' swaps BURN for the G-FOLD SOCP divert.

Run:  venv\\Scripts\\python.exe fly.py
The script is safe to start before the game is up: it retries the connection
and only ever takes a vessel that is sitting on the pad with 9 YF-100s.
"""

import csv
import json
import math
import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guidance as gd
from gfold import GfoldGuidance

import krpc

# cross-flight drag calibration: written at landing-burn start, applied at
# separation, mass-rescaled (CdA is the airframe invariant, bc = m/(Cd A)
# is not). Delete the file to fall back to the fleet prior.
CAL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'bc_calib.json')
# fleet-measured ballistic coefficient (flights 21-23 CSV mining, true
# range 1100-1600). The cross-flight calibration may shift the prior
# around this anchor but never replace it -- see the load site.
FLEET_BC_PRIOR = 1350.0
# Flight-to-flight LEARNED AIM TRIM. Flights 28/29 landed 161 m and 60 m;
# 31-34 landed 3432/4268/3392/3328 m EAST with a *better* boostback (the
# predicted miss at cutoff went 140 -> 54 m). The telemetry says why:
# 28/29 ended boostback carrying -49.7/-50.2 m/s of WESTWARD velocity,
# 33/34 only -41.9/-42.8. Those 7 m/s are worth ~3 km over the return, and
# the predictor cannot see the difference because it under-models the
# eastward drift by about that much -- so "predicted on target" is really
# "3 km short of enough westward velocity". The early accuracy was two
# large errors cancelling, and the trickle cutoff (which removed the spool
# tail-off overshoot) removed the compensation with it.
# Rather than hand-tune another constant, close the loop: measure the
# signed touchdown offset and walk the ballistic aim into it.
TRIM_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         'aim_trim.json')
TRIM_GAIN = 0.6                 # fraction of the observed miss taken out
TRIM_LIMIT = 4500.0             # hard bound on the learned shift, metres
TRIM_DEADBAND = 150.0           # measured terminal scatter; the learner
                                # only chases the miss BEYOND this

# ============================================================== configuration
CFG = {
    'engine_part_name': 'KCLV.YF100',
    'booster_tank_name': 'TPtank3mL15000',
    'target_apoapsis': 105_000.0,     # m, MECO ceiling
    'reserve_frac': 0.220,            # booster prop kept for the return.
                                      # MEASURED BUDGET (flights 33-35 +
                                      # the suite at the real 69.7 t sep
                                      # mass -- the sim carried 59.7 t for
                                      # most of the campaign and therefore
                                      # understated the bill by ~60 %):
                                      #   available at sep   36.3 t
                                      #   nominal return     32.2 t flown
                                      #                      33.9 t sim
                                      #   slick off-nominal  36.0 t  <-- 0.3 t
                                      # i.e. one bad profile empties the
                                      # tank; attempt 19 died exactly this
                                      # way. 0.150 never bound: MECO fired
                                      # on the 105 km apoapsis with 20.4 %
                                      # still aboard. 0.220 x 16200 u =
                                      # 3,564 u = 39.2 t makes the FUEL
                                      # gate bind first, buying ~3 t: the
                                      # off-nominal keeps ~3 t and the
                                      # nominal ~7 t (22 % of the bill).
                                      # COST: MECO happens below the 105 km
                                      # target, so the upper stage must
                                      # make up that energy.
    'launch_heading': 90.0,           # east
    'turn_start_alt': 900.0,
    'turn_end_alt': 62_000.0,
    'turn_end_pitch': 38.0,           # deg above horizon at turn end
    'turn_shape': 1.35,

    'pad_offset_east': 0.0,           # 0 = land exactly on the liftoff spot
    'pad_offset_north': 0.0,          #   (user request: return to the pad)
    'gfold_aim_offset': 0.0,          # glide aims AT the landing point; all
                                      #   targeting happens in the glide
                                      #   (user: suicide-burn strategy, no
                                      #   deliberate divert, no low slides)

    'boostback_pitch': 10.0,
    'boostback_cutoff_miss': 60.0,    # m predicted miss to end boostback.
                                      #   Two-stage finish: below 400 m the
                                      #   burn drops to a 10% TRICKLE, so
                                      #   the spool-down tail (impulse ~
                                      #   thrust at cutoff) pushes the
                                      #   impact ~50 m, not the 140-650 m
                                      #   measured at the 0.28 taper --
                                      #   worst pushes landed WEST, the
                                      #   side long-only bites can't fix
    'boostback_max_time': 160.0,

    # descent speed envelope: at any altitude the total speed must stay below
    # what a 3-engine retro burn can shed down to the G-FOLD entry speed BY
    # the G-FOLD entry altitude. No full mid-air stop anywhere -- the vehicle
    # keeps descending through the whole envelope (user constraint), and
    # deceleration NEVER uses more than the 3-engine group.
    'corridor_top': 60_000.0,         # start enforcing below this
    'corridor_margin': 0.90,          # usable fraction of 3-engine net decel
    'target_ignition_mass_t': 48.0,   # best-effort mass at landing ignition:
                                      #   TRIED 56 AND REVERTED (2026-08-26).
                                      #   The arithmetic looked right -- one
                                      #   engine hovers 61.9 t at the measured
                                      #   607 kN, the downshift gate binds at
                                      #   58.3 t, so 48 seemed to be buying
                                      #   margin the F9-rebuilt vehicle
                                      #   already had, at 1 t burned per 1 t
                                      #   shed. But the legacy full-fuel
                                      #   cases genuinely need the depth: at
                                      #   56 they arrived at the landing burn
                                      #   at 71.7 t instead of ~58 and landed
                                      #   1924/1963 m out against 1131/1166.
                                      #   This number is load-bearing for the
                                      #   heavy stacks; it does not move
                                      #   without its own validated round.
                                      #   the entry burn keeps burning (above
                                      #   46 km, never below 300 m/s) to shed
                                      #   dead propellant toward this. True
                                      #   single-engine hover needs <=56 t --
                                      #   at full fuel load that is NOT
                                      #   reachable; see DESIGN.md section 4
    'q_limit': 52_000.0,              # Pa: attitude-safe max-Q ceiling; the
                                      #   entry burn is sized to keep the
                                      #   PREDICTED peak q under this
    'entry_check_alt': 102_000.0,     # decel/shed burns start as soon as the
                                      #   fall begins, at 90-102 km where q
                                      #   is sub-kPa and pointing is rock
                                      #   solid (user doctrine: decelerate
                                      #   on the quasi-orbital arc, not in
                                      #   70 km air); multi-bite walks the
                                      #   rest down under the prop floor
    'entry_q_start_max': 22_000.0,    # only START the burn below this q
    'q_pure_retro': 25_000.0,         # above this q: thrust dead-retrograde
    'entry_end_speed': 300.0,         # hard speed floor for the entry burn
                                      #   (never a full stop); mass shedding
                                      #   and peak-q both want depth here
    'aim_west_bias': 800.0,           # aim LONG on purpose: every low
                                      #   corrector (direction-gated corr
                                      #   bites, slam TVC) can only pull the
                                      #   impact BACK along track -- park the
                                      #   residual on the fixable side
    'boostback_overshoot_west': 4_500.0,  # aim past the pad; descent retro
                                          #   burns walk the impact back east
                                          #   (attempt 4 measured ~6 km total
                                          #   shortfall against 1.8 km bias)

    # suicide burn (hoverslam): mass-loss-corrected ignition altitude, single
    # decisive 3-engine burn, downshift to the center engine to touch down.
    'landing_mode': 'hoverslam',      # 'hoverslam' (default) or 'gfold'
    'burn_margin': 1.12,              # ignition altitude safety factor
    'burn_lead_s': 0.55,              # ignition lead: spool 0.45 s + tick
    'burn_tilt_deg': 22.0,            # user order: BOLD 3-engine correction
                                      #   tilt -- the
                                      #   slam's TVC-lean toward the pad is
                                      #   THE error-closer (user doctrine:
                                      #   approach by engine vectoring)
    'downshift_frac': 0.72,           # 3->1 engines when 1 engine reaches this
    'flare_alt': 32.0,                # switch to the touchdown tail below this
    'fg_gate_alt': 320.0,             # slam hands to final G-FOLD around here
    'fg_gate_speed': 18.0,            #   ...at about this speed. Attempt 6
                                      #   proved the real booster lands ~7 t
                                      #   heavier than the early sims: at
                                      #   ~53 t a single engine nets only
                                      #   ~1.3 m/s^2, so the gate must be slow

    'gfold_start_alt': 8_200.0,
    'gfold_start_speed': 330.0,
    'gate_alt': 180.0,                # handoff gate above the landing point
    'gate_vf': -14.0,                 # gentler gate arrival -> softer landing
    'glide_slope_deg': 42.0,
    'tilt_max_deg': 30.0,
    'gfold_nodes': 30,
    'resolve_period': 1.6,            # s between MPC re-solves

    # CONTACT ALTITUDE (measured 2026-08-26, flight 41 resting on the pad):
    # the vessel reference point is the CENTRE OF MASS, and this booster is
    # tall enough that a landed, motionless vehicle still reads 19.31 m.
    # Guidance targeted 0 for the whole campaign -- i.e. it planned to reach
    # zero velocity 19.3 m BELOW the ground, so at real contact it was still
    # flying the plan's 19.3 m entry. Flight 41: plan said -11.5 m/s at 25 m,
    # ~-10 at 19.3, and it touched down at -10.3. That is the whole vz gap.
    'contact_alt': 19.3,
    'legs_alt': 420.0,
    'touch_speed_floor': 1.4,         # target contact speed, m/s
    'loop_hz': 22.0,          # REVERTED from 30 (user: restore the previous
                              #   mid-late scheme). 22 Hz flew flights 23/24
                              #   /29 with zero attitude-guard episodes; the
                              #   community survey says >22 Hz buys nothing
                              #   anyway (kRPC runs in the 50 Hz FixedUpdate
                              #   and the real bottleneck is the ~1 s
                              #   attitude lag, 20-50x slower than the loop)
    'min_pad_mass_t': 35.0,           # physics-ready gate: below this the
                                      #   scene is still loading
    'rescue_pad_lat': -0.09703,       # rescue flies HOME to the real pad
    'rescue_pad_lon': -74.58962,      #   (read from flight-18's own log),
                                      #   not to the point below the take
    'log_file': os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             'flight_log.csv'),
}

G0 = 9.80665


def log_line(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


# ============================================================== frame helpers

class PadFrame:
    """Pad-centered ENU basis built empirically from surface positions,

    immune to any handedness confusion in the game's body-fixed frame.
    """

    def __init__(self, body, ref, lat, lon, target_alt):
        self.body = body
        self.ref = ref
        self.lat = lat
        self.lon = lon
        d = 0.05
        p0 = np.array(body.surface_position(lat, lon, ref))
        pe = np.array(body.surface_position(lat, lon + d, ref))
        pn = np.array(body.surface_position(lat + d, lon, ref))
        self.up = p0 / np.linalg.norm(p0)
        e = pe - p0
        e -= self.up * np.dot(e, self.up)
        self.east = e / np.linalg.norm(e)
        n = pn - p0
        n -= self.up * np.dot(n, self.up)
        n -= self.east * np.dot(n, self.east)
        self.north = n / np.linalg.norm(n)
        # origin at the *landing target* altitude, not sea level
        self.origin = p0 + self.up * max(target_alt -
                                         (np.linalg.norm(p0) -
                                          body.equatorial_radius), 0.0)

    def to_enu(self, pos_body):
        d = np.asarray(pos_body) - self.origin
        return np.array([np.dot(d, self.east), np.dot(d, self.north),
                         np.dot(d, self.up)])

    def vec_to_enu(self, v):
        v = np.asarray(v)
        return np.array([np.dot(v, self.east), np.dot(v, self.north),
                         np.dot(v, self.up)])

    def vec_from_enu(self, v):
        return (self.east * v[0] + self.north * v[1] + self.up * v[2])


# ============================================================== vessel access

class Booster:
    """All kRPC handles and streams for the vehicle under control."""

    def __init__(self, conn, vessel):
        self.conn = conn
        self.sc = conn.space_center
        self.vessel = vessel
        self.body = vessel.orbit.body
        self.ref = self.body.reference_frame
        self.flight = vessel.flight(self.ref)
        self.control = vessel.control
        self.ap = vessel.auto_pilot

        self.s_ut = conn.add_stream(getattr, self.sc, 'ut')
        self.s_pos = conn.add_stream(vessel.position, self.ref)
        self.s_vel = conn.add_stream(vessel.velocity, self.ref)
        self.s_dir = conn.add_stream(vessel.direction, self.ref)
        self.s_mass = conn.add_stream(getattr, vessel, 'mass')
        self.s_thrust_avail = conn.add_stream(getattr, vessel,
                                              'available_thrust')
        self.s_alt = conn.add_stream(getattr, self.flight, 'surface_altitude')
        self.s_mean_alt = conn.add_stream(getattr, self.flight,
                                          'mean_altitude')

        self.engines = []          # (part, engine, enu_radius) list
        self.center = None
        self.pair = []
        self.tanks = []
        self.prop_full = 1.0

    def index_parts(self):
        parts = self.vessel.parts.with_name(CFG['engine_part_name'])
        eng = [(p, p.engine) for p in parts if p.engine is not None]
        if len(eng) < 9:
            raise RuntimeError(f'expected 9 engines, found {len(eng)}')
        vref = self.vessel.reference_frame
        positions = [p.position(vref) for p, _ in eng]
        center_i, ring = gd.classify_engines(positions, (0.0, 1.0, 0.0))
        # user order: the landing trio is CENTER + ring engines #2 and #6
        # in angular order -- a diametrically opposed pair through the CoM
        # (Falcon-9 1-5-9 logic). Falls back to the geometric pick when
        # the ring is not the expected 8.
        if len(ring) >= 6:
            ring_sorted = sorted(
                ring, key=lambda i: math.atan2(positions[i][2],
                                               positions[i][0]))
            pair_i = [ring_sorted[1], ring_sorted[5]]
        else:
            pair_i = gd.opposed_pair(ring)
        self.engines = eng
        self.center = eng[center_i][1]
        self.pair = [eng[i][1] for i in pair_i]
        self.tanks = self.vessel.parts.with_name(CFG['booster_tank_name'])
        self.prop_full = max(self.booster_prop(), 1.0)
        log_line(f'engines indexed: center + {len(pair_i)}-pair + '
                 f'{len(ring) - len(pair_i)} ring; '
                 f'booster prop {self.prop_full:.0f} units')

    def booster_prop(self):
        total = 0.0
        for t in self.tanks:
            try:
                total += t.resources.amount('LiquidFuel')
            except Exception:
                pass
        return total

    def set_engine_group(self, mode):
        """mode: 'all9' | 'three' | 'one'.

        Uses per-engine INDEPENDENT throttle throughout: a mod on this install
        (TCA or AtmosphereAutopilot) zeroes the pilot throttle every frame, so
        the shared control.throttle channel is dead to us. Newly activated
        engines get the current group throttle before ignition so they light
        at the commanded level, not at a stale one.
        """
        want_three = {id(self.center)} | {id(e) for e in self.pair}
        if mode == 'all9':
            want = {id(e) for _, e in self.engines}
        elif mode == 'three':
            want = want_three
        else:
            want = {id(self.center)}
        thr = getattr(self, '_last_thr', 0.0)
        active_now = []
        for _, e in self.engines:
            try:
                if id(e) in want:
                    e.independent_throttle = True
                    e.throttle = thr
                    e.active = True
                    active_now.append(e)
                else:
                    e.active = False
                    e.throttle = 0.0
            except Exception:
                pass
        self.active_engines = active_now

    def set_throttle(self, x, force=False):
        """Command the active engine group via independent throttles."""
        x = gd.clamp(float(x), 0.0, 1.0)
        if not force and abs(x - getattr(self, '_last_thr', -1.0)) < 0.004:
            return
        self._last_thr = x
        for e in getattr(self, 'active_engines', []):
            try:
                e.throttle = x
            except Exception:
                pass

    def trio_max_thrust(self):
        """Max thrust of the landing trio (centre + opposed pair) NO MATTER
        which group happens to be lit.

        ``group_max_thrust`` sums only ACTIVE engines, and the soft keel
        switches the group to 'one' whenever the attitude slips 12 deg.
        Flight 35 made the ignition decision during a keel episode, so the
        suicide-burn height was sized for ONE engine (15,562 m) while the
        burn itself would use THREE -- it lit at 16 km, braked out
        kilometres high on 3x the assumed decel, and then coasted on the
        single engine while the attitude departed to 75 deg and the
        lateral built to 13.9 m/s. The ignition maths must never depend on
        what the keel is doing."""
        want = {id(self.center)} | {id(e) for e in self.pair}
        f = 0.0
        for _, e in self.engines:
            try:
                if id(e) in want:
                    f += e.max_thrust
            except Exception:
                pass
        return f if f > 1.0 else self.group_max_thrust()

    def group_max_thrust(self):
        """Max thrust of currently active engines at current pressure."""
        f = 0.0
        for _, e in self.engines:
            try:
                if e.active:
                    f += e.max_thrust
            except Exception:
                pass
        return f


# ============================================================== impact predict

class ImpactPredictor:
    def __init__(self, gbody, pad: PadFrame, bc_prior=1350.0):
        self.gbody = gbody
        self.pad = pad
        self.bc = float(bc_prior)   # m/(Cd A): REALITY default is the
                                    # FLEET-MEASURED 1350 (flights 21-23
                                    # CSV mining: 1100-1600 across
                                    # regimes) -- the old 2400 prior
                                    # halved the planned drag; every
                                    # boostback under-burned and every
                                    # flight landed chronically EAST.
                                    # The sim passes its own prior: its
                                    # truth-world balance differs (known
                                    # sim-internal west bias, open item).
        self.lift_unit = np.zeros(3)
        self.lift_per_q = 0.0       # lift accel per unit dynamic pressure
        self._prev_v = None
        self._prev_t = None
        self.n_learn = 0            # accepted low-altitude bc estimates
        # GAME-AERO BIAS (flights 31-33): our propagator is systematically
        # SHORT high up and converges on truth only near the ground -- at
        # 60 km it said E+78 while the game's own aero model said E+2409
        # and the booster landed E+3387; by 3 km both agreed within 150 m.
        # The bridge's "frozen" reading was never a bug: a ballistic
        # impact point SHOULD hold steady through ballistic flight. Ours
        # moved because it was wrong. This bias carries the game's answer
        # into every consumer (bites, divert ignition, terminal ZEM) while
        # the error still has leverage, and decays to zero on its own as
        # the two predictions converge.
        self.bias = np.zeros(2)

    def update_aero(self, ut, vel_body, alt, speed, thrust_accel_mag,
                    settled=True):
        """Estimate ballistic coefficient AND glide lift by WINDOWED
        least-squares over ~0.6 s of unpowered samples.

        Adjacent-tick finite differences amplified stream noise and engine
        spool-down straight into guidance (attempt 8: a 16 km phantom impact
        jump from residual thrust read as "lift"). Regression over a window,
        a 2 s post-burn blanking gate, and a physical lift/drag bound
        (grid-fin booster L/D <= 0.35) make the estimator boring -- which is
        the highest virtue an estimator can have.

        ``settled=False`` (attitude still swinging toward the commanded aim)
        blanks learning: the large-AoA lift during a post-burn swing is real
        but transient, and once captured it poisoned every prediction until
        touchdown (end-to-end sim, attempt 9 prep).
        """
        if thrust_accel_mag >= 0.4 or not settled:
            self._last_thrust_t = ut
            self._buf = []
            return
        if (ut - getattr(self, '_last_thrust_t', -1e9)) < 3.0:
            self._buf = []
            return
        buf = getattr(self, '_buf', None)
        if buf is None:
            buf = []
            self._buf = buf
        buf.append((float(ut), np.asarray(vel_body, dtype=float),
                    float(alt)))
        while buf and (ut - buf[0][0]) > 0.9:
            buf.pop(0)
        if len(buf) < 8 or (buf[-1][0] - buf[0][0]) < 0.5:
            return

        ts = np.array([s[0] for s in buf])
        vs = np.stack([s[1] for s in buf])
        tc = ts - ts.mean()
        denom = float(np.dot(tc, tc))
        if denom < 1e-6:
            return
        accel = (tc[:, None] * (vs - vs.mean(axis=0))).sum(axis=0) / denom

        pos = np.asarray(self._pos)
        rmag = np.linalg.norm(pos)
        g = -pos / rmag * self.gbody.gravity_at(rmag)
        aero = accel - g
        v_mid = vs.mean(axis=0)
        sp = float(np.linalg.norm(v_mid))
        if sp < 20.0:
            return
        vn = v_mid / sp
        along = float(np.dot(aero, vn))              # negative = drag
        lift_vec = aero - vn * along
        alt_mid = float(np.mean([s[2] for s in buf]))

        est = gd.estimate_ballistic_coeff(self.gbody, alt_mid, sp,
                                          max(-along, 0.0))
        # FREEZE REMOVED (flights 31-33 verdict -- the freeze WAS the
        # regression). Reasoning it was added on: flights 27/30 landed
        # 2.5 km east and the high-Mach reading (1700-1900 at 50-62 km)
        # was blamed for poisoning the low-altitude propagation. But the
        # descent carries NO prediction-driven steering (zero-lean
        # doctrine), so a stale prediction can only reach the ground
        # through the BOOSTBACK cutoff -- and there the high-altitude bc
        # is the CORRECT one to use. Frozen at the low-altitude fleet
        # 1350, the boostback over-modelled drag up high, believed the
        # impact was already short, cut off early, and every flight since
        # landed ~3.4 km EAST (31/32/33: 3432/4268/3392, no exceptions).
        # The probe proves it: at 60 km ours read E+78 with bc 1350 while
        # the game's own aero said E+2409 and truth was E+3387.
        # Flights 28/29 -- learning unfrozen, no correction bites -- flew
        # 161 m and 60.3 m, the campaign's two best. Flight 30 had the
        # same learning PLUS 4 correction bites and landed 2593 m: the
        # bites were the poison, the learning was never the problem.
        if est and 600.0 < est < 30000.0:
            self.bc = 0.88 * self.bc + 0.12 * est
            self.n_learn = getattr(self, 'n_learn', 0) + 1
        rho = self.gbody.density(alt_mid)
        q = 0.5 * rho * sp * sp
        lm = float(np.linalg.norm(lift_vec))
        if q > 100.0 and lm > 0.02:
            per_q = gd.clamp(lm / q, 0.0, 0.35 / max(self.bc, 600.0))
            self.lift_per_q = 0.8 * self.lift_per_q + 0.2 * per_q
            u = lift_vec / lm
            self.lift_unit = (0.7 * self.lift_unit + 0.3 * u)
            n = np.linalg.norm(self.lift_unit)
            if n > 1e-6:
                self.lift_unit = self.lift_unit / n
        elif q > 400.0:
            # measurable air, no measurable lift: decay toward zero instead
            # of freezing -- a stale saturated estimate steered a phantom
            # 8.7 km impact drift in the end-to-end sim
            self.lift_per_q *= 0.80
        del buf[:len(buf) // 2]

    def set_pos(self, pos_body):
        self._pos = pos_body

    def predict_plan_enu(self, pos_body, vel_body, mass, thrust3,
                         dry_mass=None, m_target=None):
        """Impact in pad ENU with the PLANNED entry burn simulated in.

        Drag-only on purpose: projecting the ESTIMATED lift into the future
        turned the estimator's window-cadence dynamics into +-km prediction
        square waves (plant gain ~14 km of glide displacement from 60 km).
        The closed steering loop kills the lift residual instead, and its
        fixed point is self-consistent: err 0 -> lean 0 -> no lift ->
        drag-only prediction exact."""
        res = gd.plan_descent_impact(
            self.gbody, tuple(pos_body), tuple(vel_body), mass, thrust3,
            310.0, self.bc, (0.0, 1.0, 0.0), CFG['q_limit'],
            CFG['entry_check_alt'], CFG['entry_q_start_max'],
            CFG['entry_end_speed'],
            stop_radius=float(np.linalg.norm(self.pad.origin)),
            dry_mass=dry_mass, m_target=m_target)
        if res is None:
            return None
        p_imp, _, tof, burn_dv = res
        e = self.pad.to_enu(p_imp)
        e[0:2] = e[0:2] + self.bias        # game-aero bias (see __init__)
        return e, tof, burn_dv

    def predict_touch_enu(self, pos_body, vel_body, mass, thrust3,
                          isp=310.0):
        """Impact honest across the landing burn: drag-only coast down to
        the ignition height, then the retro-braking straight line. This is
        what terminal aero steering and corrections must aim at the pad --
        aiming the lift-to-ground arc strands the booster short once the
        burn goes retro (sim attempt 9). Drag-only on purpose: see
        predict_plan_enu."""
        res = gd.glide_brake_impact(
            self.gbody, tuple(pos_body), tuple(vel_body), mass, thrust3,
            isp, self.bc, (0.0, 1.0, 0.0), margin=CFG['burn_margin'],
            gate_speed=CFG['fg_gate_speed'],
            stop_radius=float(np.linalg.norm(self.pad.origin)),
            line_thrust=(thrust3 / 3.0 if mass < 58_000.0 else None))
        if res is None:
            return None
        p_imp, tof = res
        e = self.pad.to_enu(p_imp)
        e[0:2] = e[0:2] + self.bias        # game-aero bias (see __init__)
        return e, tof

    def predict_enu(self, pos_body, vel_body, with_lift=False):
        """Propagate to ground, return impact point in pad ENU (or None).

        RAW -- deliberately unbiased: this is the estimate the bridge probe
        differences against to MEASURE the bias, so biasing it here would
        close a feedback loop on itself."""
        lu = tuple(self.lift_unit) if (with_lift and
                                       self.lift_per_q > 1e-6) else None
        res = gd.propagate(self.gbody, tuple(pos_body), tuple(vel_body),
                           self.bc, (0.0, 1.0, 0.0), dt=0.6, max_time=700.0,
                           stop_radius=np.linalg.norm(self.pad.origin),
                           lift_unit=lu, lift_per_q=self.lift_per_q)
        if res is None:
            return None
        p_imp, _, tof = res
        return self.pad.to_enu(p_imp), tof


# ============================================================== mission

class Mission:
    def __init__(self):
        self.conn = None
        self.b = None
        self.pad = None
        self.gbody = None
        self.pred = None
        self.guid = None
        self.target_enu = np.zeros(3)
        self.aim_enu = np.zeros(3)
        self.log_rows = []
        self._solver_lock = threading.Lock()
        self._solver_busy = False

    # ---------------------------------------------------------- connection

    def connect(self):
        while True:
            try:
                self.conn = krpc.connect(name='booster-rtls')
                log_line(f'kRPC connected: {self.conn.krpc.get_status().version}')
                return
            except Exception:
                time.sleep(3.0)

    def wait_for_vessel(self):
        """Wait for the booster on the pad AND for its physics to be real.

        The vessel object exists while the flight scene is still loading, with
        nonsense mass readings. Acting on it then is how rockets explode on
        the pad, so: require pre_launch situation, plausible mass, and the
        same stable reading twice a second apart before touching anything.
        """
        sc = self.conn.space_center
        self.rescue = False
        announced = False
        stable_reads = 0
        last_mass = -1.0
        fails = 0
        while True:
            try:
                v = sc.active_vessel
                fails = 0
                if v is None:
                    time.sleep(2.0); continue
                n_eng = len([p for p in
                             v.parts.with_name(CFG['engine_part_name'])
                             if p.engine is not None])
                sit = v.situation
                m_t = v.mass / 1000.0
                # MID-AIR RESCUE: a falling booster with our 9 engines and
                # nobody flying it gets taken wherever it is (manual launch,
                # a died controller, ...). Landed wrecks and debris never
                # qualify: needs all 9 engines, real mass, and a real fall.
                if n_eng >= 9 and m_t > 33.0 and \
                        sit in (sc.VesselSituation.flying,
                                sc.VesselSituation.sub_orbital):
                    fl = v.flight(v.orbit.body.reference_frame)
                    if fl.surface_altitude > 1_200.0 and \
                            fl.vertical_speed < -20.0:
                        log_line(f'RESCUE: taking falling booster {v.name} '
                                 f'at {fl.surface_altitude:.0f} m, '
                                 f'vs={fl.vertical_speed:.0f} m/s, '
                                 f'{m_t:.1f} t')
                        self.rescue = True
                        return v
                ready_shape = (n_eng >= 9 and
                               sit == sc.VesselSituation.pre_launch)
                physics_ok = m_t > CFG['min_pad_mass_t']
                if ready_shape and physics_ok:
                    if last_mass > 0 and abs(m_t - last_mass) < \
                            0.005 * last_mass:
                        stable_reads += 1
                    else:
                        stable_reads = 0
                    last_mass = m_t
                    if stable_reads >= 2:
                        log_line(f'vessel ready on pad: {v.name} '
                                 f'({n_eng} engines, {m_t:.1f} t, '
                                 f'physics stable)')
                        return v
                else:
                    stable_reads = 0
                    last_mass = -1.0
                    if not announced:
                        log_line(f'waiting: vessel "{v.name}" sit={sit} '
                                 f'engines={n_eng} mass={m_t:.1f} t '
                                 f'(need 9 engines + pre_launch + '
                                 f'>{CFG["min_pad_mass_t"]} t)')
                        announced = True
            except Exception:
                # dead socket resilience: the game may have been closed and
                # reopened -- rebuild the connection instead of spinning on
                # a corpse forever
                fails += 1
                if fails >= 8:
                    log_line('connection appears dead -- reconnecting')
                    try:
                        self.conn.close()
                    except Exception:
                        pass
                    self.connect()
                    sc = self.conn.space_center
                    fails = 0
                    announced = False
            time.sleep(1.0)

    # ---------------------------------------------------------- setup

    def setup(self, vessel):
        self.b = Booster(self.conn, vessel)
        b = self.b
        b.index_parts()

        body = b.body
        if getattr(self, 'rescue', False) and \
                CFG.get('rescue_pad_lat') is not None:
            # rescued mid-air: target the real pad, not the point below
            lat = float(CFG['rescue_pad_lat'])
            lon = float(CFG['rescue_pad_lon'])
        else:
            lat = body.latitude_at_position(b.s_pos(), b.ref)
            lon = body.longitude_at_position(b.s_pos(), b.ref)
        pad_alt = body.surface_height(lat, lon)

        # landing target = pad + configured offset
        m_per_deg = body.equatorial_radius * math.pi / 180.0
        t_lat = lat + CFG['pad_offset_north'] / m_per_deg
        t_lon = lon + CFG['pad_offset_east'] / (m_per_deg *
                                                math.cos(math.radians(lat)))
        t_alt = body.surface_height(t_lat, t_lon)
        self.pad = PadFrame(body, b.ref, t_lat, t_lon, t_alt)
        self.target_enu = np.zeros(3)
        off = CFG['gfold_aim_offset']
        # MEASURED AIM TRIM (reality only, like the bc prior): flights 24
        # and 25 -- two totally clean, independent profiles -- landed at
        # (+340 E,+38 N) and (+348 E,+1 N): a rock-stable +344 m east
        # systematic. Bias the BALLISTIC aim west by it; every powered
        # terminal (slam ZEM, fg, tail) still aims at the TRUE pad.
        self.aim_enu = np.array([off - 344.0, -19.0, 0.0])
        # ...plus the flight-to-flight learned trim (see TRIM_PATH)
        self.trim_prev = 0.0
        try:
            with open(TRIM_PATH, 'r', encoding='utf-8') as fh:
                _t = json.load(fh)
            _te = gd.clamp(float(_t.get('east', 0.0)),
                           -TRIM_LIMIT, TRIM_LIMIT)
            _tn = gd.clamp(float(_t.get('north', 0.0)),
                           -TRIM_LIMIT, TRIM_LIMIT)
            self.trim_prev = _te
            self.aim_enu[0] += _te
            self.aim_enu[1] += _tn
            log_line(f'learned aim trim applied: E{_te:+.0f} N{_tn:+.0f} m '
                     f'(from {_t.get("n", 0)} flights, last miss '
                     f'E{_t.get("last_east", 0):+.0f})')
        except FileNotFoundError:
            log_line('no learned aim trim yet (first flight of the series)')
        except Exception as exc:
            log_line(f'aim trim load skipped ({exc})')
        log_line(f'landing target: lat={t_lat:.5f} lon={t_lon:.5f} '
                 f'alt={t_alt:.0f} (pad + {CFG["pad_offset_east"]:.0f} m E)')

        # Trajectories bridge (user order: 纳入 trajectory 气动预测) --
        # the game's own aero impact prediction, served over kRPC by our
        # GameData\kRPC.Trajectories DLL. Optional: absent = fly as before.
        self.traj = getattr(self.conn, 'trajectories', None)
        self._traj_t = 0.0
        if self.traj is not None:
            try:
                self.traj.set_retrograde()
                self.traj.set_target(t_lat, t_lon)
                log_line('Trajectories bridge ONLINE: game-aero bc oracle '
                         'armed (retro profile, map target set)')
            except Exception as exc:
                log_line(f'Trajectories bridge present but failed '
                         f'({exc}) -- flying without it')
                self.traj = None
        else:
            log_line('Trajectories bridge not registered (restart KSP '
                     'to load the DLL) -- flying without it')

        # atmosphere table for the propagator (one-time sampling, up to the
        # REAL atmosphere depth -- rescaled systems go far above 70 km)
        depth = int(min(max(body.atmosphere_depth, 1000.0), 400_000.0))
        alts = list(range(0, min(30_000, depth) + 1, 1000))
        if depth > 30_000:
            alts += list(range(34_000, depth + 4000, 4000))
        tbl = []
        for alt in alts:
            p = np.asarray(self.pad.origin) + self.pad.up * float(alt)
            try:
                rho = body.atmospheric_density_at_position(tuple(p), b.ref)
            except Exception:
                rho = 1.225 * math.exp(-alt / 5600.0)
            tbl.append((float(alt), float(rho)))
        log_line(f'atmosphere sampled: {len(tbl)} points to '
                 f'{depth/1000:.0f} km')
        self.gbody = gd.Body(mu=body.gravitational_parameter,
                             radius=body.equatorial_radius,
                             rotational_period=body.rotational_period,
                             density_table=tbl,
                             atmosphere_depth=body.atmosphere_depth)
        self.pred = ImpactPredictor(self.gbody, self.pad)

        # pre-flight truth report: everything below is read LIVE from the game
        m = b.s_mass()
        f_vac = 0.0
        for _, e in b.engines:
            try:
                f_vac += e.max_vacuum_thrust
            except Exception:
                pass
        g_pad = self.gbody.gravity_at(float(np.linalg.norm(self.pad.origin)))
        log_line('PRE-FLIGHT (live game values):')
        log_line(f'  mass          {m/1000:.3f} t')
        log_line(f'  thrust (vac)  {f_vac/1e6:.3f} MN  from '
                 f'{len(b.engines)} engines')
        log_line(f'  TWR vac/SL    {f_vac/(m*g_pad):.3f} / '
                 f'{f_vac*(300.0/335.0)/(m*g_pad):.3f}')
        log_line(f'  booster prop  {b.booster_prop():.0f} units')
        log_line(f'  g at pad      {g_pad:.4f} m/s^2   '
                 f'atmo depth {body.atmosphere_depth/1000:.0f} km   '
                 f'rho_SL {self.gbody.density(0.0):.4f} kg/m^3')
        log_line(f'  pad           lat={lat:.5f} lon={lon:.5f} '
                 f'alt={pad_alt:.1f} m')

        # atmosphere-aware drag model shared by every solver below
        def drag_fn(r_enu, v_enu, mass):
            rho = self.gbody.density(max(float(r_enu[2]), 0.0))
            vv = np.asarray(v_enu, dtype=float)
            sp = float(np.linalg.norm(vv))
            if rho <= 0.0 or sp < 0.5:
                return np.zeros(3)
            return -vv / sp * (rho * sp * sp / (2.0 * self.pred.bc))
        self.drag_fn = drag_fn

        f3 = 3.0 * 605_900.0        # conservative sea-level 3-engine thrust
        self.guid = GfoldGuidance(rho1=0.02 * f3, rho2=0.92 * f3, isp=308.0,
                                  tilt_max_deg=CFG['tilt_max_deg'],
                                  glide_slope_deg=CFG['glide_slope_deg'],
                                  v_max=360.0, n_nodes=CFG['gfold_nodes'],
                                  drag_fn=drag_fn)
        # final precision stage: SINGLE engine, short horizon, drag-aware,
        # terminal constraint = the pad itself (glide-slope cone squeezes the
        # lateral error to zero at touchdown by construction)
        f1 = 605_900.0
        self.final_guid = GfoldGuidance(
            rho1=0.03 * f1, rho2=0.85 * f1, isp=306.0,
            tilt_max_deg=20.0, glide_slope_deg=62.0,
            # user order: if the SOCP accepts a large-angle plan, fly it
            # 55 deg rejected flight 28 by ~10 m (lat 160 vs cone 150 at
            # 213 m); 45 deg accepts lat <= 1.0x altitude -- the measured
            # glide residual scatter (150-350 m) fits from the 240-m gate
            v_max=95.0, n_nodes=20)

        ap = b.ap
        ap.reference_frame = b.ref
        try:
            # kRPC 0.6 wants a 3-tuple; the old scalar threw and left the
            # ascent stack on default (1,1,1) rad/s the whole campaign
            ap.max_angular_velocity = (0.7, 0.7, 0.7)
        except Exception:
            pass
        try:
            self.conn.space_center.physics_warp = 0
        except Exception:
            pass

    # ---------------------------------------------------------- primitives

    def state_enu(self):
        pos = np.array(self.b.s_pos())
        vel = np.array(self.b.s_vel())
        return self.pad.to_enu(pos), self.pad.vec_to_enu(vel), pos, vel

    def steer_enu(self, v_enu, roll_free=True, max_dps=None,
                  deadband_deg=None):
        """Point the vessel. ``max_dps`` rate-limits the COMMANDED aim
        itself (user directive: no flips of any kind -- the AP must never
        even be asked for a large attitude step). ``deadband_deg`` holds
        the previous command STILL when the new one is within the band:
        a 22 Hz micro-wandering target keeps gimbal+RCS twitching forever
        (the user-observed steady-state sway)."""
        want = np.asarray(v_enu, dtype=float)
        wn = float(np.linalg.norm(want))
        if wn < 1e-9:
            return
        want = want / wn
        now = time.time()
        prev = getattr(self, '_steer_cmd_enu', None)
        if deadband_deg is not None and prev is not None:
            ang0 = math.degrees(math.acos(float(np.clip(
                np.dot(prev, want), -1.0, 1.0))))
            if ang0 < deadband_deg:
                self._steer_cmd_t = now
                return
        if max_dps is not None and prev is not None:
            dt_cmd = min(max(now - getattr(self, '_steer_cmd_t', now), 0.0),
                         0.5)
            ang = math.degrees(math.acos(float(np.clip(
                np.dot(prev, want), -1.0, 1.0))))
            step = max_dps * dt_cmd
            if ang > step and ang > 1e-3:
                f = step / ang
                want = prev * (1.0 - f) + want * f
                want = want / max(float(np.linalg.norm(want)), 1e-9)
        self._steer_cmd_t = now
        d = self.pad.vec_from_enu(want)
        n = np.linalg.norm(d)
        if n > 1e-9:
            self.b.ap.target_direction = tuple(d / n)
            self._steer_cmd_enu = want

    def set_gimbal(self, frac):
        """Cap engine thrust-vector authority. The gimbal at full range on
        a light stack (35-45 t, 606 kN engines) whips the attitude through
        the target -- the user-observed overcorrection sway. Typed Engine
        API only: raw module-field writes crash on the zh-cn dup-key bug."""
        n = 0
        for _, e in self.b.engines:
            try:
                e.gimbal_limit = float(frac)
                n += 1
            except Exception:
                pass
        log_line(f'gimbal limit {frac:.2f} ({n} engines)')

    def _att_err_deg(self):
        """Angle between actual facing and the current steering command."""
        cmd_d = getattr(self, '_steer_cmd_enu', None)
        if cmd_d is None:
            return 0.0
        ae = self.pad.vec_to_enu(np.asarray(self.b.s_dir(), dtype=float))
        an2 = float(np.linalg.norm(ae))
        if an2 < 1e-9:
            return 0.0
        return math.degrees(math.acos(gd.clamp(
            float(np.dot(ae, cmd_d)) / an2, -1.0, 1.0)))

    def _att_pair(self):
        """(tilt from vertical, error vs commanded aim) in degrees.

        ADDED after flight 39: the CSV logged att= only in the 'aero'
        phase, so every landing-burn and single-engine tuning round so far
        was flown BLIND to the very quantity being tuned -- the user had to
        point out that the booster was tilting hard after the handover
        while the telemetry could not show it. Lesson 8, re-learned.
        """
        try:
            ae = self.pad.vec_to_enu(np.asarray(self.b.s_dir(), dtype=float))
            n = float(np.linalg.norm(ae))
            if n < 1e-9:
                return 0.0, 0.0
            ae = ae / n
            tilt = math.degrees(math.acos(gd.clamp(float(ae[2]), -1.0, 1.0)))
            cmd = getattr(self, '_steer_cmd_enu', None)
            if cmd is None:
                return tilt, 0.0
            err = math.degrees(math.acos(gd.clamp(
                float(np.dot(ae, cmd)), -1.0, 1.0)))
            return tilt, err
        except Exception:
            return 0.0, 0.0

    def _try_calm(self):
        """Engage the calm-tail actuator set (35 % gimbal, RCS off) ONLY
        once the attitude has converged on the command. Flight 21 entered
        the tail 30+ deg off after a guard episode and the calm settings
        slowed the recovery itself -- it landed on its side still
        converging. Returns True when engaged."""
        ae = self.pad.vec_to_enu(np.asarray(self.b.s_dir(), dtype=float))
        an2 = float(np.linalg.norm(ae))
        cmd_d = getattr(self, '_steer_cmd_enu', None)
        if cmd_d is not None and (an2 < 1e-9 or
                                  float(np.dot(ae, cmd_d)) / an2 < 0.978):
            return False              # >12 deg off: keep full authority
        # NEVER CALM A SINGLE ENGINE (flight 40, measured). The calm set
        # -- 35 % gimbal and RCS off -- was designed for the TRIO, which
        # tracks its command to 1-3 deg. On one engine the gimbal torque
        # is a third and RCS is then the only other actuator; flight 40's
        # first-ever attitude trace shows the command-tracking error going
        # 7 -> 25 -> 46 -> 63 deg right after the downshift while tilt ran
        # 8 -> 28 -> 52 -> 73 deg. The booster was not being TOLD to lean;
        # it had lost the authority to obey. Calming it made that worse.
        if getattr(self, '_single_now', False):
            self.set_gimbal(0.60)
            self.b.control.rcs = True
            try:
                self.b.ap.pitch_yaw_attenuation_angle = 2.0
            except Exception:
                pass
            log_line('tail calm SKIPPED: single engine keeps full gimbal '
                     '+ RCS (authority, not calm)')
            return True
        self.set_gimbal(0.35)
        self.b.control.rcs = False
        try:
            # community survey: attenuation is a SETPOINT deadband (full
            # gain at theta, zero at theta/2) -- 4 deg leaves +/-2 deg of
            # pointing the AP never corrects = g*sin(2deg) ~ 0.34 m/s^2 of
            # unresolved lateral ~ 3 m of touchdown bias. MJ/kOS/kRPC all
            # keep the tracking segment at 1.5-2 deg; stillness on the pad
            # comes from our own command deadband (1 deg) + 35 % gimbal.
            self.b.ap.pitch_yaw_attenuation_angle = 2.0
        except Exception:
            pass
        log_line('tail calm engaged (attitude converged)')
        return True

    def throttle_for(self, accel_mag):
        f = self.b.group_max_thrust()
        if f <= 1.0:
            return 1.0
        return gd.clamp(accel_mag * self.b.s_mass() / f, 0.0, 1.0)

    def local_g(self):
        r = np.linalg.norm(self.b.s_pos())
        return self.gbody.gravity_at(r)

    def log(self, phase, extra=''):
        r, v, _, _ = self.state_enu()
        row = [f'{self.b.s_ut():.2f}', phase,
               f'{r[0]:.1f}', f'{r[1]:.1f}', f'{r[2]:.1f}',
               f'{v[0]:.1f}', f'{v[1]:.1f}', f'{v[2]:.1f}',
               f'{self.b.s_mass():.0f}', f'{getattr(self.b, "_last_thr", 0.0):.2f}',
               extra]
        self.log_rows.append(row)
        if len(self.log_rows) % 200 == 0:
            self.flush_log()

    def flush_log(self):
        new = self.log_rows
        self.log_rows = []
        try:
            first = not os.path.exists(CFG['log_file'])
            with open(CFG['log_file'], 'a', newline='') as f:
                w = csv.writer(f)
                if first:
                    w.writerow(['ut', 'phase', 'e', 'n', 'u',
                                've', 'vn', 'vu', 'mass', 'throttle', 'extra'])
                w.writerows(new)
        except Exception:
            pass

    # ---------------------------------------------------------- phases

    def ignite_and_release(self):
        """Deterministic launch: no blind staging, ever.

        1. Activate the 9 engines directly through the engine API.
        2. Verify real thrust builds (abort + shut down if it does not --
           the rocket stays clamped and intact on an abort).
        3. Release launch clamps through the LaunchClamp API.
        4. If a bottom interstage still ties us to launch hardware, fire that
           one specific decoupler by handle.
        """
        b = self.b
        c = b.control
        c.throttle = 0.0            # pilot channel is hijacked by a mod; unused
        log_line('ignition: 9 engines, independent throttle = 100 %')
        b._last_thr = 1.0
        b.set_engine_group('all9')
        b.set_throttle(1.0, force=True)

        expected = 9 * 605_000.0          # rough sea-level total, N
        t0 = time.time()
        thrust = 0.0
        while time.time() - t0 < 6.0:
            thrust = sum(self._safe(lambda ee=e: ee.thrust, 0.0)
                         for _, e in b.engines)
            if thrust > 0.85 * expected:
                break
            time.sleep(0.2)
        if thrust < 0.60 * expected:
            b.set_throttle(0.0, force=True)
            for _, e in b.engines:
                try:
                    e.active = False
                except Exception:
                    pass
            raise RuntimeError(
                f'ignition abort: thrust {thrust/1000:.0f} kN of expected '
                f'{expected/1000:.0f} kN -- engines shut down, clamps intact')
        log_line(f'thrust confirmed: {thrust/1e6:.2f} MN')

        clamps = []
        try:
            clamps = b.vessel.parts.launch_clamps
        except Exception:
            pass
        if clamps:
            log_line(f'releasing {len(clamps)} launch clamp(s)')
            for cl in clamps:
                try:
                    cl.release()
                except Exception:
                    pass
        else:
            log_line('no launch clamps found via API -- release manually '
                     '(spacebar) if the rocket does not lift')

        # bottom interstage to the launch base, if still attached
        time.sleep(0.5)
        for p in b.vessel.parts.with_name('TPdecoupler3m'):
            try:
                if p.decoupler is not None and not p.decoupler.decoupled:
                    p.decoupler.decouple()
                    log_line('bottom interstage decoupled')
            except Exception:
                pass

    @staticmethod
    def _safe(fn, default):
        try:
            return fn()
        except Exception:
            return default

    def rebind(self):
        """Re-acquire the active vessel after a stale-handle fault."""
        sc = self.conn.space_center
        for _ in range(10):
            try:
                v = sc.active_vessel
                n = len([p for p in v.parts.with_name(CFG['engine_part_name'])
                         if p.engine is not None])
                if n >= 1:
                    self.b = Booster(self.conn, v)
                    self.b.index_parts() if n >= 9 else None
                    ap = self.b.ap
                    ap.reference_frame = self.b.ref
                    ap.engaged = True
                    log_line(f'rebound to vessel: {v.name} ({n} engines)')
                    return True
            except Exception:
                pass
            time.sleep(1.0)
        return False

    def ascent(self):
        b = self.b
        c = b.control
        c.sas = False
        c.rcs = False
        c.brakes = False
        c.gear = False
        b.ap.engaged = True
        self.steer_enu((0.0, 0.0, 1.0))
        time.sleep(1.5)                    # let the autopilot take the stick

        log_line('LAUNCH')
        self.ignite_and_release()
        t0 = time.time()
        while self.state_enu()[1][2] < 1.0:
            if time.time() - t0 > 25.0:
                raise RuntimeError('no liftoff 25 s after clamp release')
            time.sleep(0.2)
        log_line('liftoff confirmed')

        heading = math.radians(CFG['launch_heading'])
        east_north = np.array([math.sin(heading), math.cos(heading), 0.0])
        while True:
            try:
                r, v, _, _ = self.state_enu()
                alt = b.s_alt()
                ap_alt = b.vessel.orbit.apoapsis_altitude
                prop = b.booster_prop() / b.prop_full
            except ValueError:
                log_line('stale vessel handle in ascent -- rebinding')
                if not self.rebind():
                    raise
                b = self.b
                c = b.control
                continue

            if ap_alt >= CFG['target_apoapsis']:
                log_line(f'MECO: apoapsis {ap_alt/1000:.1f} km')
                break
            if prop <= CFG['reserve_frac']:
                log_line(f'MECO: booster prop at reserve '
                         f'({prop*100:.1f} %), ap {ap_alt/1000:.1f} km')
                break

            if alt < CFG['turn_start_alt']:
                pitch = 90.0
            elif alt > CFG['turn_end_alt']:
                pitch = CFG['turn_end_pitch']
            else:
                f = ((alt - CFG['turn_start_alt']) /
                     (CFG['turn_end_alt'] - CFG['turn_start_alt']))
                pitch = 90.0 - (90.0 - CFG['turn_end_pitch']) * \
                    (f ** CFG['turn_shape'])
            pr = math.radians(pitch)
            aim = east_north * math.cos(pr) + np.array([0, 0, math.sin(pr)])
            self.steer_enu(aim)

            # ease off approaching the apoapsis target
            band = 12000.0
            if ap_alt > CFG['target_apoapsis'] - band:
                b.set_throttle(gd.clamp((CFG['target_apoapsis'] - ap_alt) /
                                        band, 0.15, 1.0))
            else:
                b.set_throttle(1.0)
            self.log('ascent', f'ap={ap_alt:.0f} prop={prop:.3f}')
            time.sleep(1.0 / CFG['loop_hz'])
        b.set_throttle(0.0, force=True)

    def separate(self):
        b = self.b
        sc = self.conn.space_center
        time.sleep(0.8)

        # fire the specific interstage decoupler by handle -- never "next
        # stage", which is what destroyed the first attempt. The upper-stage
        # engine is deliberately NOT ignited; the stack coasts ballistic.
        fired = False
        for p in b.vessel.parts.with_name('castor.decoupler.s3.1'):
            try:
                if p.decoupler is not None and not p.decoupler.decoupled:
                    p.decoupler.decouple()
                    fired = True
                    break
            except Exception:
                pass
        if not fired:
            # generic fallback: the topmost non-decoupled decoupler above CoM
            try:
                cands = [p for p in b.vessel.parts.decouplers
                         if not p.decoupled]
                if cands:
                    vref = b.vessel.reference_frame
                    top = max(cands, key=lambda d: d.part.position(vref)[1])
                    top.decouple()
                    fired = True
            except Exception:
                pass
        if not fired:
            n_here = len([p for p in
                          b.vessel.parts.with_name(CFG['engine_part_name'])
                          if p.engine is not None])
            if n_here >= 9:
                # booster-only test stack: nothing to separate -- the
                # vehicle we are flying IS the booster (user hop tests)
                log_line('booster-only stack: no decoupler, skipping '
                         'separation')
                self.setup_booster_after_sep(b.vessel)
                return
            raise RuntimeError('no separation decoupler found')
        log_line('upper stack separated (direct decoupler API)')
        time.sleep(1.2)

        booster = None
        upper = None
        for v in sc.vessels:
            try:
                n = len([p for p in v.parts.with_name(CFG['engine_part_name'])
                         if p.engine is not None])
                if n >= 9:
                    booster = v
                elif v == sc.active_vessel:
                    upper = v
            except Exception:
                continue
        if booster is None:
            raise RuntimeError('booster vessel not found after separation')

        if upper is not None and upper != booster:
            try:
                upper.control.throttle = 0.0
                upper.control.sas = True
                upper.name = upper.name + ' [upper]'
            except Exception:
                pass
            try:
                upper.physics_range = 100_000
                log_line('upper stage physics_range set to 100 km')
            except Exception:
                log_line('upper stage physics_range not settable (ok)')

        if sc.active_vessel != booster:
            sc.active_vessel = booster
            time.sleep(1.0)
        log_line(f'control switched to booster: {booster.name}')

        # rebuild every handle against the new active vessel
        self.setup_booster_after_sep(booster)

    def setup_booster_after_sep(self, vessel):
        self.b = Booster(self.conn, vessel)
        self.b.index_parts()
        ap = self.b.ap
        ap.reference_frame = self.b.ref
        # kRPC 0.6 REWROTE the autopilot (krpc#882): stopping_time,
        # deceleration_time and attenuation_angle NO LONGER EXIST -- the
        # dynamic proxy swallowed our old "tuning" silently and attempts
        # 10-12 flew on defaults. The real 0.6 knobs, set per the docs'
        # large-craft guidance (aero surfaces lag the instant-actuator
        # torque model, so the auto-tuner over-gains -> the limit cycle
        # the user watched): slow the inner loop, widen attenuation,
        # smooth the 22 Hz target feed, cap commanded rates.
        for name, val in (('max_angular_velocity', (0.25, 0.25, 0.25)),
                          ('time_to_peak', (2.0, 2.0, 2.0)),
                          ('overshoot', (0.01, 0.01, 0.01)),
                          ('pitch_yaw_attenuation_angle', 2.0),
                          ('roll_attenuation_angle', 3.0),
                          ('target_smoothing_time', 0.3)):
            try:
                setattr(ap, name, val)
            except Exception as exc:
                log_line(f'AP tune: {name} not settable ({exc})')
        # roll stays FREE (rate-damped, never angle-locked): locking made
        # the fins roll-servo in dense air and fed the wobble. MechJeb
        # lands with the roll channel off; kOS only rolls within 5 deg.
        try:
            ap.target_roll = float('nan')
        except Exception:
            pass
        ap.engaged = True
        self.b.control.rcs = True
        self.b.control.sas = False
        # RCS AUTHORITY MAX: REVERTED (user order after flight 31, "restore
        # the previous mid-late scheme"). Maxing all 24 blocks was this
        # session's only new actuator change in the marginal band, and the
        # band promptly departed: attitude ran 20 -> 43 deg at 31 deg/s
        # (tumble guard at 20.8 km) after flights 23/24/29 flew it with
        # ZERO guard episodes on stock limits. Stronger bang-bang jets do
        # not stabilise an aero-torque-dominated coast -- they chatter
        # harder against it, exactly as MechJeb/kOS warn. The blocks keep
        # their part-level limits; if this ever comes back it must be
        # POWERED PHASES ONLY, never the unpowered band.
        # cross-flight drag calibration: previous flight's converged bc,
        # rescaled to today's mass. Hard-clamped so a stale file cannot
        # poison the boostback aim; loud so a bad number is visible.
        if getattr(self, 'pred', None) is not None:
            try:
                with open(CAL_PATH, 'r', encoding='utf-8') as fh:
                    cal = json.load(fh)
                if cal.get('n_learn', 0) >= 10 and cal.get('bc', 0) > 0 \
                        and cal.get('mass', 0) > 0:
                    # LOG-ONLY (flight 32 verdict). Two failures at once:
                    #  1. REGIME: the pair is measured transonic at ~13 km
                    #     / 47 t; the rescale to the 70 t separation state
                    #     handed boostback 1940 vs the fleet 1350. High
                    #     prior = under-modelled drag = fewer shed bites
                    #     = arrived at 12 km doing 752 m/s (vs 405 the
                    #     flight before) = forced 12.4 km ignition.
                    #  2. SCATTER: flights 31/32 measured CdA 35.9 and
                    #     32.8 m^2 -- same airframe, same config, 9 %
                    #     apart. One sample cannot move a prior when the
                    #     measurement noise floor is that wide.
                    # Keep accumulating the pairs; re-enable only with a
                    # Mach-regime model AND a multi-flight baseline (the
                    # correction-bite lesson: infer quietly, act late).
                    bc_would = self.b.s_mass() / cal['mass'] * cal['bc']
                    log_line(f"bc calib seen (LOG-ONLY): would be "
                             f"{bc_would:.0f} from prev bc={cal['bc']:.0f} "
                             f"@ {cal['mass'] / 1000:.1f} t "
                             f"n={cal['n_learn']}; flying fleet prior "
                             f"{self.pred.bc:.0f}")
            except FileNotFoundError:
                pass
            except Exception as exc:
                log_line(f'bc calib load skipped ({exc})')

    def boostback(self):
        b = self.b
        c = b.control
        b.set_engine_group('three')
        b.set_throttle(0.0, force=True)
        log_line('FLIP + BOOSTBACK (3 engines)')

        t0 = time.time()
        cutoff = CFG['boostback_cutoff_miss']
        pitch = math.radians(CFG['boostback_pitch'])
        # two-stage cutoff: rate-lead x fixed tail constant was tried and
        # the effective tail constant scattered 0.12-0.46 s across
        # profiles (single-real cut 620 m early and pancaked; mid landed
        # 0.0). Making the tail SMALL beats predicting it: finish the
        # last 400 m of miss at a 10% trickle, then cut at 60 m.
        while True:
            r, v, pos, vel = self.state_enu()
            self.pred.set_pos(pos)
            # burn-aware prediction: the planned entry burn is simulated
            # inside, so no hand-tuned overshoot bias is needed (chasing that
            # constant cost attempts 6 and 7 kilometres in opposite ways)
            imp = self.pred.predict_plan_enu(
                pos, vel, b.s_mass(), b.group_max_thrust(),
                dry_mass=b.s_mass() - b.booster_prop() * 11.0,
                m_target=CFG['target_ignition_mass_t'] * 1000.0)
            if imp is None:
                miss_vec = -r[0:2]
            else:
                imp_enu, _, _ = imp
                miss_vec = (self.aim_enu[0:2] - imp_enu[0:2])
            miss = float(np.linalg.norm(miss_vec))

            if miss < cutoff:
                log_line(f'boostback cutoff: burn-aware predicted miss '
                         f'{miss:.0f} m (trickle finish)')
                # mission fuel ledger: settle the whole return budget here
                m_now = b.s_mass()
                if imp is not None:
                    # honest plan projection: the shed bites burn the
                    # propellant down to the 9.2 t floor (or the mass
                    # target), the landing chain ends with ~2.1 t aboard
                    # (measured, attempts 13-14)
                    prop_t = b.booster_prop() * 0.011
                    m_touch = m_now / 1000.0 - max(prop_t - 2.1, 0.0)
                    log_line(f'FUEL LEDGER: now {m_now/1000:.1f} t, prop '
                             f'{prop_t:.1f} t | bites shed to mass-aware '
                             f'bill floor '
                             f'| projected touchdown {m_touch:.1f} t '
                             f'(single-engine tail needs <58.3)')
                break
            if time.time() - t0 > CFG['boostback_max_time']:
                log_line(f'boostback TIME LIMIT, miss still {miss:.0f} m')
                break

            d = miss_vec / max(miss, 1.0)
            aim = np.array([d[0] * math.cos(pitch), d[1] * math.cos(pitch),
                            math.sin(pitch)])
            self.steer_enu(aim)

            # gate throttle on pointing error so the burn doesn't smear
            try:
                ang = b.ap.error
            except Exception:
                ang = 0.0
            if ang > 22.0:
                b.set_throttle(0.0)
            else:
                taper = 0.10 if miss < 400.0 else \
                    gd.clamp(miss / 60_000.0, 0.28, 1.0)
                b.set_throttle(taper)
            self.log('boostback', f'miss={miss:.0f} bc={self.pred.bc:.0f}')
            time.sleep(1.0 / CFG['loop_hz'])
        b.set_throttle(0.0, force=True)

    def corridor_speed_limit(self, alt_agl):
        """ANOMALY envelope: max speed from which a 3-engine retro burn can
        still reach landing-ignition conditions (~420 m/s at 2 km).

        Anchored to landing-burn feasibility, not the (much slower) G-FOLD
        gate -- the old anchor made the "emergency" fire on every single
        flight, quietly doing undesigned braking. This one trips only on a
        genuine runaway; the nominal profile flies far below it.
        """
        b = self.b
        g = self.local_g()
        a3 = b.group_max_thrust() / max(b.s_mass(), 1.0)
        a_net = max(a3 - g, 1.0)
        h_above = max(alt_agl - 2_000.0, 0.0)
        return math.sqrt(420.0 * 420.0 +
                         2.0 * a_net * CFG['corridor_margin'] * h_above)

    def aero_descent(self):
        """Unpowered glide with ONE discrete entry burn.

        The entry burn fires high, while dynamic pressure is still low, at
        full 3-engine thrust, and is sized by physics: it ends as soon as the
        PREDICTED peak dynamic pressure of the remaining coast drops inside
        the attitude-safe envelope. Max-Q itself is flown unpowered with a
        q-scheduled angle of attack -- burning through max-Q with tilted
        thrust is what destabilized attempt 5. The old continuous corridor
        remains as a silent emergency brake only.
        """
        b = self.b
        c = b.control
        c.brakes = True            # grid fins deploy on the Brakes group
        c.rcs = True               # thin air first: fins have no authority
        log_line('AERO DESCENT: grid fins out, entry-burn logic armed')

        rcs_on = True
        burning_prev = False
        rate_kill_until = 0.0      # hold attitude after burn cutoffs
        rearm_n = 0                # extra shed bites taken
        corr_bites = 0             # drift-correction bites taken
        corr_mode = False          # current burn is a correction bite
        self._keel_on = False      # fresh flight: no stale actuator state
        self._att_deg = 0.0
        self._tumble_t0 = None
        # TERMINAL STATE, CLEARED PER FLIGHT. This controller is resident
        # and flies mission after mission in one process, so anything kept
        # on self outlives the vehicle it was measured on. _legs is the
        # dangerous one: it caches kRPC part handles, and a handle from the
        # PREVIOUS booster must never be allowed to report contact for
        # this one. The rest would silently mis-arm the alignment gate or
        # swallow a diagnostic.
        self._legs = None
        self._vlat_best = None
        self._vlat_best_t = None
        self._align_gave_up = False
        self._stuck_t = None
        self._stuck_said = False
        entry_state = 'pending'    # pending -> burning -> done
        emergency = False
        mcc_on = False             # mid-course correction burn active
        mcc_count = 0
        mcc_over_t = None          # debounce: when miss first exceeded 500 m
        err_prev = None            # last accepted impact-error prediction
        # HOTFIX (flight 36, in-flight): the ignition block reads err_vec3
        # before the prediction block assigns it, so the FIRST loop pass
        # raised UnboundLocalError and released controls in mid-descent.
        err_vec3 = np.zeros(3)
        pre_ign = False            # set inside the ignition block, read by
                                   # the steering block (same lesson as
                                   # above: bind it before the loop)
        self._bias_seen = False   # fresh flight: adopt the first bridge read
        jump_warned = False
        reject_n = 0
        entry_done_fresh = True
        while True:
            r, v, pos, vel = self.state_enu()
            alt = float(r[2])
            radar = min(alt, float(b.s_alt()))
            speed = float(np.linalg.norm(v))
            rho_now = self.gbody.density(max(alt, 0.0))
            q_now = 0.5 * rho_now * speed * speed
            # RCS only where the fins are dead (thin air) or a burn needs
            # attitude authority: in dense air the thrusters just chatter
            # against the aero torque -- attempt 8/9 drained ~15 t of
            # monopropellant doing exactly that, and the bang-bang torque
            # fed the attitude hunt the user watched
            burn_actv = (entry_state == 'burning') or emergency or mcc_on
            # ...plus the MARGINAL-STABILITY BAND: after the F9 dry-mass cut
            # the static margin shrank, and the drag-capped fall is so slow
            # (95-150 m/s, q 3-7 kPa) that fins alone cannot hold retro --
            # flights 20-22 all cycled the tumble guard on a clean 14-15 s
            # period exactly here. RCS carries the band.
            want_rcs = burn_actv or q_now < 1_500.0 or \
                b.s_ut() < rate_kill_until or \
                (alt < 25_000.0 and q_now < 45_000.0)
            if want_rcs != rcs_on and (want_rcs or q_now > 2_500.0):
                rcs_on = want_rcs
                c.rcs = rcs_on
            # TRAJECTORIES bc ORACLE: every ~3 s of unpowered fall,
            # compare the game's own aero impact with our drag-only
            # propagation and trim bc until they agree -- every
            # predictor (plan, touch, max-q) inherits the calibration
            # ROLLBACK (flight 27, user order): the bridge's impact
            # conversion is WRONG-SIGNED (oracle said LONG/west, vehicle
            # landed +2,580 EAST) -- the bc nudges poisoned every
            # prediction and the corrections chased phantoms. DISABLED
            # pending frame validation; bridge stays as map marker only.
            if False and getattr(self, 'traj', None) is not None and \
                    not burn_actv and v[2] < 0.0 and \
                    alt < 60_000.0 and \
                    b.s_ut() - self._traj_t > 3.0:
                self._traj_t = b.s_ut()
                try:
                    ll = self.traj.impact_lat_lon()
                    if len(ll) == 2:
                        p_t = np.array(self.b.body.surface_position(
                            ll[0], ll[1], self.b.ref))
                        traj_enu = self.pad.to_enu(p_t)
                        ours = self.pred.predict_enu(pos, vel)
                        vh_o = np.array([v[0], v[1]])
                        vhn_o = float(np.linalg.norm(vh_o))
                        if ours is not None and vhn_o > 5.0:
                            d_t = float(np.dot(
                                np.asarray(traj_enu[0:2]) -
                                np.asarray(ours[0][0:2]),
                                vh_o / vhn_o))
                            # ours SHORT of the game's (d_t>0): our drag
                            # too strong -> raise bc, and vice versa
                            if abs(d_t) > 80.0:
                                self.pred.bc = gd.clamp(
                                    self.pred.bc *
                                    (1.0 + gd.clamp(d_t / 3000.0,
                                                    -0.06, 0.06)),
                                    700.0, 3000.0)
                except Exception:
                    pass
            # GAME-AERO BIAS (was log-only for flights 31-33; three paired
            # traces convicted our own propagator instead): measure the
            # game's impact point against our RAW one and carry the
            # difference as a bias on every guided prediction. Bounded,
            # low-passed, and self-cancelling -- the two agree within
            # ~150 m by 3 km, so the bias fades as the vehicle descends.
            if getattr(self, 'traj', None) is not None and \
                    not burn_actv and v[2] < 0.0 and alt < 60_000.0 and \
                    b.s_ut() - getattr(self, '_probe_t', 0.0) > 4.0:
                self._probe_t = b.s_ut()
                try:
                    ll = self.traj.impact_lat_lon()
                    ours = self.pred.predict_enu(pos, vel)
                    if len(ll) == 2 and ours is not None:
                        p_t = np.array(self.b.body.surface_position(
                            ll[0], ll[1], self.b.ref))
                        te = self.pad.to_enu(p_t)
                        oe = ours[0]
                        d = np.asarray(te[0:2]) - np.asarray(oe[0:2])
                        dn = float(np.linalg.norm(d))
                        if dn > 6_000.0:      # nonsense: frame/terrain
                            d = d * (6_000.0 / dn)
                        # FIRST SAMPLE TAKEN WHOLE (flight 34 forensics):
                        # ramping from zero at 0.3 gain, the bias only
                        # reached +715 of a true +2382 at 60 km and did
                        # not converge until ~30 km -- i.e. exactly the
                        # altitudes where a corrector still has authority
                        # were fed the uncorrected number. An offline
                        # replay of our own propagator on the verified
                        # 60 km state returns E+3166 against the bridge's
                        # E+3194 and a true E+3328, so the bridge is the
                        # trustworthy anchor; adopt it at once, then
                        # smooth.
                        if not getattr(self, '_bias_seen', False):
                            self._bias_seen = True
                            self.pred.bias = d
                        else:
                            self.pred.bias = 0.7 * self.pred.bias + 0.3 * d
                        log_line(f'traj_probe alt={alt / 1000:.1f}km '
                                 f'traj=(E{te[0]:+.0f}/N{te[1]:+.0f}) '
                                 f'ours=(E{oe[0]:+.0f}/N{oe[1]:+.0f}) '
                                 f'bias=(E{self.pred.bias[0]:+.0f}/'
                                 f'N{self.pred.bias[1]:+.0f})')
                except Exception:
                    pass
            self.pred.set_pos(pos)
            thrust_acc = (b.group_max_thrust() * getattr(b, '_last_thr', 0.0) /
                          max(b.s_mass(), 1.0))
            settled = True
            cmd = getattr(self, '_steer_cmd_enu', None)
            if cmd is not None:
                act = self.pad.vec_to_enu(b.s_dir())
                den = float(np.linalg.norm(act) * np.linalg.norm(cmd))
                if den > 1e-9:
                    settled = float(np.dot(act, cmd)) / den > 0.990
            self.pred.update_aero(b.s_ut(), vel, alt, speed, thrust_acc,
                                  settled=settled)

            if alt < CFG['gfold_start_alt'] and \
                    speed < CFG['gfold_start_speed'] and \
                    CFG['landing_mode'] == 'gfold':
                log_line(f'handoff to G-FOLD at {alt:.0f} m, {speed:.0f} m/s')
                return
            if radar < 16_000.0:
                # mass-loss-corrected suicide-burn ignition altitude, with
                # half-credit for the measured drag (atmosphere-aware: drag
                # keeps braking during the burn, full credit would be unsafe)
                f3 = b.trio_max_thrust()        # never the keel's 1 engine
                m_now = b.s_mass()
                drag_now = float(np.linalg.norm(
                    self.drag_fn((0.0, 0.0, alt), v, m_now))) * m_now
                # AERO IN THE LOOP, not a flat 0.35 of it: the closed form
                # asked for 12,819 m on flight 32 where the vehicle braked
                # in 4,809 (the air was doing 2.15x the engines' work) and
                # 15,562 m on flight 35. The integrator reproduces the
                # flight-32 measurement to 4 % (5,001 vs 4,809 m) and is
                # SAFER, not bolder: it knows drag decays as speed bleeds
                # off, where a flat fraction has to guess.
                h_burn, t_burn, _ = gd.landing_burn_height_aero(
                    self.gbody, alt, speed, m_now, f3 * 0.95, 310.0,
                    max(self.pred.bc, 600.0),
                    dry_mass=m_now - b.booster_prop() * 11.0)
                # HOTFIX (flight 36, in-flight): f_eff was only bound on
                # the fallback path, but the single-engine anchor below
                # reads it unconditionally -- when the aero integrator
                # SUCCEEDED the name was unbound and the descent raised
                # UnboundLocalError, releasing controls at 12.7 km. The
                # rescue gate then re-took the booster and hit the same
                # line, over and over, all the way down.
                f_eff = f3 * 0.95 + 0.35 * drag_now
                if not math.isfinite(h_burn):
                    h_burn, t_burn, _ = gd.landing_burn_height(
                        speed, m_now, f_eff, 310.0, self.local_g())
                trigger = h_burn * CFG['burn_margin'] + \
                    speed * CFG['burn_lead_s']
                # MEASURED, NOT YET FIXED (flight 36 tilt diagnostic):
                # every tiltQ violation runs CMD = 0.0 deg (the guidance
                # is asking for dead retrograde) while the vehicle FLIES
                # 20-21 deg off it, for ~1.3 s on the slick case and
                # ~2.7 s on the hot one. So the doctrine breach is not a
                # divert lean -- it is the ignition slew transient: the
                # booster is still ~19 deg off retrograde when the engines
                # light in dense air (the soft keel logged exactly that at
                # 2190 m on flight 36), and it cannot rotate faster than
                # the slew limit while thrusting at 78 kPa.
                # The obvious fix -- lift the command rate limit on the
                # run-in so the attitude converges BEFORE ignition -- was
                # written and then REVERTED: the sim models no command
                # rate limiter at all (its own 20 deg comes from the truth
                # model's 14 deg/s), so the suite cannot validate it, and
                # loosening a slew limit near the ground is exactly the
                # kind of unvalidated change that cost flight 36. Needs a
                # sim that models the limiter first.
                pre_ign = math.isfinite(trigger) and radar <= trigger * 1.8
                if m_now < 58_000.0 and \
                        b.booster_prop() * 0.011 > 6.5:
                    # single-engine plan: ignite early enough to reach the
                    # G-FOLD handoff gate (200 m, 20 m/s).
                    # CEILING 4 km (USER ORDER, flight 31): unclamped this
                    # lit at 13.2 km / 405 m/s, the trio finished by 8.4 km
                    # and 8 km of single-engine coast followed with no
                    # divert authority -- the residual grew 1.9 -> 3.5 km.
                    # The correction burn belongs low, where the lean
                    # still moves the impact point.
                    a_anc = max(0.75 * (f_eff / m_now - self.local_g()), 1.0)
                    trigger = max(trigger, min(4_000.0, 200.0 +
                                  max(speed ** 2 - 400.0, 0.0) /
                                  (2.0 * a_anc) +
                                  speed * CFG['burn_lead_s']))
                # DIVERT-NEED ignition: a drag-capped low slam (450 m, 3 s)
                # has ~30 m of TVC divert -- useless against the ~1 km
                # residual the estimator reveals below the bite window.
                # Igniting early stretches the burn at ride throttle and
                # the 16-deg ZEM lean closes it (SpaceX-style divert;
                # user doctrine: approach errors by engine vectoring).
                _mnow = float(np.linalg.norm(err_vec3))
                if _mnow > 30.0 and b.booster_prop() * 0.011 > \
                        0.115 * m_now / 1000.0 + 4.3:
                    # user (twice): advance the 3-engine correction --
                    # ANY meaningful miss ignites at 3 km for a full
                    # ZEM window; the ~1.5 t ride cost fits the 7 t
                    # residuals of flights 24-28. Gate 60->30 (user:
                    # maximum closeness): sub-60 residuals now also get
                    # the full divert window instead of the short slam.
                    trigger = max(trigger, 3_000.0)
                if math.isfinite(trigger) and radar <= trigger:
                    if radar > 5_000.0:
                        # user order: the 3-engine correction burn belongs
                        # BELOW 5 km. The anchor and divert terms are
                        # capped (4 km / 3 km); only the suicide-burn
                        # physics itself can breach this, and only after
                        # arriving hot. Make that visible instead of
                        # silent -- it means the descent shed too little.
                        log_line(f'WARNING high ignition {radar:.0f} m > '
                                 f'5 km: physics-forced at {speed:.0f} m/s '
                                 f'(h_burn={h_burn:.0f}) -- descent under-shed')
                    log_line(f'IGNITION POINT: {radar:.0f} m at '
                             f'{speed:.0f} m/s (h_burn={h_burn:.0f} m, '
                             f't_burn={t_burn:.1f} s, drag credit '
                             f'{drag_now/1000:.0f} kN)')
                    return

            # burn-aware prediction until the entry burn is done: the burn
            # legitimately moves the impact by kilometres, and feeding that
            # step into the jump filter as a "transient" froze guidance on a
            # stale target (found by the end-to-end sim, not in flight logs)
            if entry_state != 'done':
                impp = self.pred.predict_plan_enu(
                    pos, vel, b.s_mass(), b.group_max_thrust(),
                    dry_mass=b.s_mass() - b.booster_prop() * 11.0,
                    m_target=CFG['target_ignition_mass_t'] * 1000.0)
                imp = (impp[0], impp[1]) if impp is not None else None
            else:
                # honest across the landing burn: lift-glide coast to the
                # ignition height, then the retro brake line. Aiming the
                # lift-to-ground arc at the pad strands the booster short
                # once the burn goes retro (end-to-end sim, attempt 9 prep).
                imp = self.pred.predict_touch_enu(pos, vel, b.s_mass(),
                                                  b.group_max_thrust())
            err_vec3 = np.zeros(3)
            if imp is not None:
                imp_enu, _ = imp
                err_vec3 = np.array([imp_enu[0] - self.aim_enu[0],
                                     imp_enu[1] - self.aim_enu[1], 0.0])
                # trust eras: before the entry burn is done the burn-aware
                # plan is a DISCONTINUOUS map of the noisy state (a 0.1 m/s
                # velocity wiggle moves the planned burn timing, jumping the
                # impact km-scale) -- smooth hard, never reject, use for
                # pointing only. After entry-done, the coast prediction is
                # continuous: filter with rejection + recovery.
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
                            log_line(f'prediction jump {jump:.0f} m REJECTED')
                            jump_warned = True
                        err_vec3 = err_prev
                    else:
                        if reject_n >= 4:
                            log_line('prediction re-anchored')
                        reject_n = 0
                        err_vec3 = 0.5 * err_prev + 0.5 * err_vec3
                        jump_warned = False
                err_prev = err_vec3.copy()

            # MISS-SIGN MODULATION of the optional shed bites: a SHORT
            # (impact behind the target along-track) miss is made WORSE by
            # every extra retro bite -- the fix for short is to bite LESS
            # and carry the closing velocity longer. Retro corrections can
            # only fix LONG. (Honest zero-lean sim: all heavy cases landed
            # 1.3-1.8 km short exactly like flight 21 until this.)
            _vh = np.array([v[0], v[1]])
            _vhn = float(np.linalg.norm(_vh))
            _miss = float(np.linalg.norm(err_vec3))
            miss_short = _miss > 400.0 and _vhn > 1.0 and \
                float(np.dot(err_vec3[0:2], _vh)) < -0.2 * _miss * _vhn

            # ---- discrete entry burn, sized by predicted peak q ----------
            if entry_state == 'pending' and v[2] < 0.0 and \
                    alt < CFG['entry_check_alt'] and \
                    q_now < CFG['entry_q_start_max']:
                q_peak = gd.predict_max_q(self.gbody, tuple(pos), tuple(vel),
                                          self.pred.bc, (0.0, 1.0, 0.0))
                m_tgt = (CFG['target_ignition_mass_t'] + 1.0) * 1000.0
                prop_t = b.booster_prop() * 0.011  # t per LF unit (measured)
                bill_t = 0.115 * b.s_mass() / 1000.0 + 2.8
                # shed only with a meaningful burn window above the
                # no-full-stop floor (a floor-crossing trigger gives a
                # zero-width burn), and never INTO the landing budget --
                # shedding the landing money flamed a sim case out at 12 m
                mass_high = b.s_mass() > m_tgt and \
                    prop_t > bill_t + 2.5 and \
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
                        log_line('entry burn skipped: slow and low')
                elif (q_peak > CFG['q_limit'] and
                      speed > CFG['entry_end_speed'] * 1.6) or mass_high:
                    # 1.6x floor (480): each bite sheds ~180 m/s. The old
                    # 1.25x re-trigger made nine 75 m/s nibbles whose spool
                    # overhead burned the flight-20 landing margin
                    entry_state = 'burning'
                    entry_t0 = b.s_ut()
                    why = f'max-Q {q_peak/1000:.0f} kPa' if \
                        q_peak > CFG['q_limit'] else \
                        f'mass {b.s_mass()/1000:.1f} t (shedding)'
                    log_line(f'ENTRY BURN at {alt:.0f} m, {speed:.0f} m/s: '
                             f'{why}')
                elif alt < 46_000.0:
                    entry_state = 'done'
                    entry_done_fresh = True; err_prev = None
                    log_line(f'no entry burn needed: predicted max-Q '
                             f'{q_peak/1000:.0f} kPa within limits')
            elif entry_state == 'burning' and corr_mode:
                # CORRECTION BITE has its OWN cutoff: burn until the miss
                # is eaten (or a guard trips). Reusing the shed burn's q
                # criterion made corrections no-ops once q was already
                # inside the envelope (honest sim: four 0.1 s blips).
                prop_t = b.booster_prop() * 0.011
                bill_t = 0.115 * b.s_mass() / 1000.0 + 2.8
                m_cur = float(np.linalg.norm(err_vec3))
                if m_cur < 400.0 or prop_t < bill_t or \
                        speed < CFG['entry_end_speed'] or \
                        (b.s_ut() - entry_t0) > 10.0:
                    corr_mode = False
                    entry_state = 'done'
                    entry_done_fresh = True; err_prev = None
                    log_line(f'correction bite end: miss {m_cur:.0f} m, '
                             f'{b.s_mass()/1000:.1f} t')
            elif entry_state == 'burning':
                # cutoff needs BOTH: remaining-coast peak q inside the
                # envelope AND ignition-mass target reached (mass shedding is
                # the entry burn's second job -- dead return propellant is
                # what made landings heavy, see DESIGN.md 4). Mass extension
                # only applies in thin air above 46 km; speed floor 300 m/s
                # (no full stop) and a 65 s cap bound everything.
                q_peak = gd.predict_max_q(self.gbody, tuple(pos),
                                          tuple(vel), self.pred.bc,
                                          (0.0, 1.0, 0.0))
                q_ok = q_peak < CFG['q_limit'] * 0.90
                mass_ok = b.s_mass() <= \
                    (CFG['target_ignition_mass_t'] + 1.0) * 1000.0
                prop_t = b.booster_prop() * 0.011
                bill_t = 0.115 * b.s_mass() / 1000.0 + 2.8
                hold_for_mass = (not mass_ok) and alt > 46_000.0 and \
                    prop_t > bill_t
                # prop floor CUTS the burn directly: in this deep atmosphere
                # q_ok is often unreachable, so the burn otherwise always
                # runs to the speed floor -- attempt 11's second bite burned
                # 10.2 t of propellant down to 3.6 and the landing ran dry
                if (q_ok and not hold_for_mass) or prop_t < bill_t or \
                        speed < CFG['entry_end_speed'] or \
                        (b.s_ut() - entry_t0) > 65.0:
                    # the speed floor cuts the shed short: re-arm while far
                    # above max-Q and let the fall rebuild speed for another
                    # bite -- the no-full-stop constraint makes deep
                    # shedding a multi-bite job
                    # NO COUNTER: the mass-aware bill floor is the budget
                    # police (a count of 3 killed flight 19 at 75 km, 8 was
                    # still the wrong shape). Fuel + altitude bound this.
                    if not mass_ok and prop_t > bill_t and \
                            alt > 46_000.0 and rearm_n < 99:
                        rearm_n += 1
                        entry_state = 'pending'
                        log_line(f'entry cutoff at {alt:.0f} m, '
                                 f'{speed:.0f} m/s, '
                                 f'{b.s_mass()/1000:.1f} t -- shed '
                                 f're-arm #{rearm_n}')
                    else:
                        entry_state = 'done'
                        log_line(f'entry burn cutoff at {alt:.0f} m, '
                                 f'{speed:.0f} m/s: predicted max-Q '
                                 f'{q_peak/1000:.0f} kPa, mass '
                                 f'{b.s_mass()/1000:.1f} t')
                    entry_done_fresh = True; err_prev = None

            # mid-course correction: close the predicted miss while the air
            # is thin and corrections are cheap (MechJeb-style). Low throttle,
            # tilt toward the fix; the landing burn then only trims metres.
            miss_now = float(np.linalg.norm(err_vec3))
            vdown_now = max(-float(v[2]), 0.0)
            # CORRECTION BITE: the calm replacement for mcc -- a short
            # retro+18deg-lean burn re-lit at 48-70 km when the predicted
            # miss drifts past 800 m during the long unpowered ride
            # (attempt 14: 450 m at 76 km grew to 1,200 m by ignition)
            vh2 = np.array([v[0], v[1]])
            vh2n = float(np.linalg.norm(vh2))
            # DIRECTION GATE: a pure-retro bite only pulls the impact
            # BACKWARD along the ground track -- fire only when the impact
            # overshoots the target that way (flight 19's bite #1 on a
            # sideways miss drove 813 m -> 1,621 m)
            retro_fixable = miss_now > 1.0 and vh2n > 1.0 and \
                float(np.dot(err_vec3[0:2], vh2)) > \
                0.3 * miss_now * vh2n
            # CORRECTION BITES REINSTATED (flights 31-33 verdict). They
            # were retired after flights 27/30 for chasing a phantom
            # 'long' -- but the phantom's source was the bc estimator
            # extrapolating high-Mach readings downward, and that was
            # fixed at the root (learning frozen above 45 km). The bites
            # were convicted by association. The evidence for reinstating
            # them: flights 28/29 flew WITH them and landed 161 m / 60 m
            # (the campaign best, and the only flight to reach the fg
            # gate); flights 31/32/33 flew WITHOUT them and landed 3432 /
            # 4268 / 3392 m -- every single one long to the EAST, which is
            # precisely the error a retro bite removes. Flight 33 proved
            # the rest of the chain is healthy (boostback 52 m, ignition
            # 3.0 km, downshift 470 m) and still lost 3.4 km, because
            # nothing corrects the descent any more.
            # This pairs with the game-aero bias: a bite needs a
            # TRUSTWORTHY residual to fire on (unbiased, our propagator
            # read +78 m at 60 km when the truth was +3387), and the bias
            # supplies it. Neither half works alone.
            # DISABLED, now on measured grounds rather than by association.
            # Flight 34 flew them: both bites fired (the game-aero bias
            # lifted the residual over the 600 m gate, so the mechanism
            # works) but each moved the impact only ~148 m for ~0.7 t --
            # and each cut off after ONE second, because a bite inherits
            # the SHED cutoff (speed < 300 m/s) while 60 km is exactly
            # where shedding just left the vehicle at 300 (LESSONS #26,
            # the same 空放 defect). 1.4 t for 300 m is a bad trade in
            # the real atmosphere, where the corrected world model shows
            # fuel margins 10-20 % tighter than the old sim claimed.
            # To reinstate: give them their OWN cutoff (burn to miss <
            # 400 m, or a 10 s / dv cap), then re-measure.
            if entry_state == 'done' and corr_bites < 0 and \
                    alt > 35_000.0 and miss_now > 600.0 and \
                    retro_fixable and \
                    b.booster_prop() * 0.011 > \
                    0.115 * b.s_mass() / 1000.0 + 3.3 and \
                    speed > 340.0 and v[2] < 0.0:
                corr_bites += 1
                corr_mode = True
                entry_state = 'burning'
                entry_t0 = b.s_ut()
                log_line(f'CORRECTION BITE #{corr_bites}: miss '
                         f'{miss_now:.0f} m at {alt:.0f} m')
            if entry_state == 'done':
                mcc_q_gate = 6_000.0 if mcc_count < 2 else 20_000.0
                # the third correction must be worth its reversal risk:
                # attempts 10/11 both saw #3 fire on ~550 m and go
                # WRONG-WAY; sub-900 residuals are cheaper to leave to the
                # aero lean + landing-burn ZEM
                mcc_enter = 500.0 if mcc_count < 2 else 900.0
                if miss_now <= mcc_enter:
                    mcc_over_t = None
                elif mcc_over_t is None:
                    mcc_over_t = b.s_ut()
                # vdown gate: a correction fired at the ballistic apex is
                # ill-conditioned (the up-component stretches the time of
                # flight more than the fix-ward push moves the impact) --
                # the end-to-end sim watched one drive miss 2 km -> 5.8 km
                # mcc RETIRED (mcc_count < 0 never fires): three flights in
                # a row its ~80 deg attitude swings were the visible
                # "wandering" and its late burns reversed the miss. The
                # shed bites correct while they burn (15 deg powered lean
                # toward the fix) -- one mechanism, high up, calm attitude.
                if not mcc_on and mcc_count < 0 and mcc_over_t is not None \
                        and (b.s_ut() - mcc_over_t) >= 1.0 and \
                        alt > 55_000.0 and q_now < mcc_q_gate and \
                        vdown_now > 40.0 and \
                        b.booster_prop() * 0.011 > 8.0:
                    mcc_on = True
                    mcc_count += 1
                    mcc_t0 = b.s_ut()
                    mcc_miss0 = miss_now
                    log_line(f'course correction #{mcc_count} at {alt:.0f} m:'
                             f' predicted miss {miss_now:.0f} m')
                elif mcc_on and (b.s_ut() - mcc_t0) > 5.0 and \
                        miss_now > 1.30 * mcc_miss0 + 100.0:
                    mcc_on = False
                    mcc_over_t = None
                    log_line(f'course correction WRONG-WAY abort: '
                             f'miss {miss_now:.0f} m')
                elif mcc_on and (miss_now < 200.0 or alt < 50_000.0 or
                                 q_now > 24_000.0 or
                                 (b.s_ut() - mcc_t0) > 20.0):
                    mcc_on = False
                    mcc_over_t = None
                    log_line(f'course correction end: miss {miss_now:.0f} m '
                             f'at {alt:.0f} m')

            # emergency envelope: a true last resort now (x1.30)
            limit = self.corridor_speed_limit(radar) if \
                alt < CFG['corridor_top'] and v[2] < 0.0 else 1e9
            if not emergency and speed > limit * 1.30:
                emergency = True
                log_line(f'EMERGENCY corridor burn at {alt:.0f} m: '
                         f'{speed:.0f} >> {limit:.0f} m/s')
            elif emergency and speed < limit * 0.95:
                emergency = False

            burning = (entry_state == 'burning') or emergency or mcc_on
            if entry_state == 'burning':
                # attitude-gated: attempt 12's second bite lit while the
                # vessel was still swinging (rate-kill/aero transition) and
                # 4 s of mispointed full thrust moved the impact ~8 km.
                # Full power only within ~20 deg of surface retrograde.
                act = self.pad.vec_to_enu(np.asarray(b.s_dir(), dtype=float))
                retro_enu = -np.asarray(v) / max(speed, 0.1)
                da = float(np.dot(act, retro_enu)) / \
                    max(float(np.linalg.norm(act)), 1e-9)
                b.set_throttle(1.0 if da > 0.94 else 0.06)
            elif emergency:
                b.set_throttle(0.85)
            elif mcc_on:
                pass                         # attitude-gated, set below
            else:
                b.set_throttle(0.0)

            # rate-kill hold: at a burn cutoff the attitude authority
            # collapses ~10x (gimbal gone, fins dead in thin air) while the
            # vehicle still carries the burn's angular rate -- attempt 10
            # tumbled at ~70 km on exactly this. Hold the CURRENT direction
            # for 2 s so the AP only damps rates, then swing to glide aim.
            if burning_prev and not burning:
                rate_kill_until = b.s_ut() + 2.0
            burning_prev = burning
            if not burning and b.s_ut() < rate_kill_until:
                self.steer_enu(self.pad.vec_to_enu(
                    np.asarray(b.s_dir(), dtype=float)))
                self.log('aero', f'rate-kill hold q={q_now/1000:.1f}')
                time.sleep(1.0 / CFG['loop_hz'])
                continue

            # q-scheduled AoA: full authority in thin air, shrink through
            # max-Q so the fins are not fighting the airflow. Powered flight
            # above q_pure_retro goes DEAD retrograde -- tilted thrust in
            # dense air is what tumbled the earlier attempts.
            if mcc_on and not emergency and entry_state != 'burning' and \
                    miss_now > 1.0:
                # course correction thrusts TOWARD the fix (mostly
                # horizontal), not retro+tilt: a retro-dominated correction
                # moves the impact point the wrong way on a shortfall
                fix = -err_vec3 / miss_now
                # near-horizontal: the 0.35 up-component extended the time
                # of flight and dragged the impact along v_h -- attempt 9/10
                # corrections #1/#3 went WRONG-WAY on exactly that term
                aim = np.array([fix[0], fix[1], 0.12])
                aim = aim / np.linalg.norm(aim)
                self.steer_enu(aim)
                # thrust only once pointed: the ~5 s slew to a 70 deg-tilted
                # aim pushes the impact the WRONG way while swinging
                aim_body = self.pad.vec_from_enu(aim)
                act = np.asarray(b.s_dir(), dtype=float)
                den = float(np.linalg.norm(act) *
                            np.linalg.norm(aim_body))
                ang_ok = den > 1e-9 and \
                    float(np.dot(act, aim_body)) / den > 0.95
                b.set_throttle(0.18 if ang_ok else 0.0)
            else:
                # USER ORDER (flight 18): no gliding, no mid-course lean.
                # The whole aero descent flies DEAD retrograde; targeting
                # is boostback + retro-burn timing + terminal G-FOLD only.
                aoa = 0.0
                aim = gd.aero_aim_direction(tuple(v), tuple(err_vec3), aoa,
                                            powered=burning)
                glide_dps = 6.0 if alt > 25_000.0 else 15.0
                self.steer_enu(aim,
                               max_dps=12.0 if burning else glide_dps)
            # NO-TUMBLE WATCHDOG (user: no flips of any kind). If the
            # actual attitude departs >35 deg from the command for >2 s,
            # drop everything: pure retrograde, RCS on, until recaptured.
            cmd_now = getattr(self, '_steer_cmd_enu', None)
            if cmd_now is not None:
                act = self.pad.vec_to_enu(np.asarray(b.s_dir(), dtype=float))
                an = float(np.linalg.norm(act))
                ang_cos = float(np.dot(act, cmd_now)) / an if an > 1e-9 \
                    else 1.0
                self._att_deg = math.degrees(
                    math.acos(gd.clamp(ang_cos, -1.0, 1.0)))
                # roll-rate telemetry: the user-observed "horizontal
                # rotation" is a precession cone -- free roll + weak
                # restoring moment; measure the driver to convict it
                if alt < 30_000.0 and not burning:
                    try:
                        w_b = np.asarray(
                            b.vessel.angular_velocity(b.ref), dtype=float)
                        d_raw = np.asarray(b.s_dir(), dtype=float)
                        dn = float(np.linalg.norm(d_raw))
                        if dn > 1e-9:
                            self._roll_dps = math.degrees(
                                float(np.dot(w_b, d_raw / dn)))
                    except Exception:
                        pass
                # SOFT KEEL: in the marginal band don't wait for the 35-deg
                # trip -- a 5 % center-engine trickle brings the gimbal
                # online the moment tracking slips past 12 deg, and lets go
                # below 6 deg. This is what actually prevents the broadside
                # episodes (and their bc collapse = the east-short misses).
                keel_on = getattr(self, '_keel_on', False)
                if not burning and alt < 20_000.0 and radar > 300.0:
                    if ang_cos < 0.978 and not keel_on:
                        b.set_engine_group('one')
                        b.set_throttle(0.05)
                        self._keel_on = True
                        log_line(f'soft keel ON at {alt:.0f} m '
                                 f'(att {self._att_deg:.0f} deg)')
                    elif keel_on and ang_cos > 0.9945:
                        b.set_throttle(0.0, force=True)
                        b.set_engine_group('three')
                        self._keel_on = False
                        log_line(f'soft keel off at {alt:.0f} m')
                elif keel_on:
                    b.set_throttle(0.0, force=True)
                    b.set_engine_group('three')
                    self._keel_on = False
                dev_ok = ang_cos > 0.819                       # < 35 deg
                if dev_ok:
                    self._tumble_t0 = None
                elif getattr(self, '_tumble_t0', None) is None:
                    self._tumble_t0 = b.s_ut()
                elif b.s_ut() - self._tumble_t0 > 2.0 and alt > 1_200.0:
                    # below 1,200 m the guard must NOT block the loop --
                    # the ignition check lives here, and a 12 s hold at
                    # 1.5 km nearly carried flight 21 through its ignition
                    # point (thrust-borne authority fixes attitude anyway)
                    log_line(f'TUMBLE GUARD at {alt:.0f} m: attitude '
                             f'departed, forcing pure retro + RCS')
                    c.rcs = True
                    rcs_on = True
                    b.set_throttle(0.0)
                    # CONTROL THRUST: unpowered fins (30 %) + RCS could not
                    # recapture retro at low q -- flight 20 cycled the guard
                    # five times, fell broadside and built the 27 m/s
                    # lateral drift that killed it. A 6 % center-engine
                    # trickle brings the gimbal online: authority that
                    # actually recaptures.
                    trim = alt < 32_000.0 and q_now < 40_000.0
                    if trim:
                        b.set_engine_group('one')
                        b.set_throttle(0.06)
                    t_guard = b.s_ut()
                    while b.s_ut() - t_guard < 12.0:
                        if float(b.s_alt()) < 2_000.0:
                            break   # ignition envelope: hand back NOW
                        rr, vv, _, _ = self.state_enu()
                        retro = -vv / max(float(np.linalg.norm(vv)), 0.1)
                        self.steer_enu(retro)   # unlimited: recapture fast
                        act = self.pad.vec_to_enu(
                            np.asarray(b.s_dir(), dtype=float))
                        an = float(np.linalg.norm(act))
                        if an > 1e-9 and \
                                float(np.dot(act, retro)) / an > 0.985:
                            break               # within 10 deg: recaptured
                        time.sleep(1.0 / CFG['loop_hz'])
                    if trim:
                        b.set_throttle(0.0, force=True)
                        b.set_engine_group('three')
                    self._tumble_t0 = None
            self.log('entry' if burning else 'aero',
                     f'spd={speed:.0f} q={q_now/1000:.1f} '
                     f'bc={self.pred.bc:.0f} '
                     f'miss={np.linalg.norm(err_vec3):.0f} '
                     f'att={getattr(self, "_att_deg", 0.0):.0f} '
                     f'roll={getattr(self, "_roll_dps", 0.0):.1f}')
            time.sleep(1.0 / CFG['loop_hz'])

    def _solve_async(self, r, v, m, rf, vf, g, now):
        if self._solver_busy:
            return
        self._solver_busy = True

        def work():
            try:
                self.guid.resolve(r, v, m, rf, vf, g, now)
            finally:
                self._solver_busy = False
        threading.Thread(target=work, daemon=True).start()

    def gfold_descent(self):
        b = self.b
        c = b.control
        b.set_engine_group('three')
        gate = np.array([self.target_enu[0], self.target_enu[1],
                         CFG['gate_alt']])
        vf = np.array([0.0, 0.0, CFG['gate_vf']])
        g_vec = np.array([0.0, 0.0, -self.local_g()])

        r, v, _, _ = self.state_enu()
        if float(np.linalg.norm(v)) > self.guid.v_max * 0.98:
            log_line(f'skipping G-FOLD: {np.linalg.norm(v):.0f} m/s exceeds '
                     f'solver envelope -> terminal guard tiers')
            return
        log_line(f'G-FOLD solve from r=({r[0]:.0f},{r[1]:.0f},{r[2]:.0f}) '
                 f'v=({v[0]:.0f},{v[1]:.0f},{v[2]:.0f})')
        t_solve0 = time.time()
        sol = self.guid.solve_initial(r, v, b.s_mass(), gate, vf, g_vec,
                                      now=b.s_ut())
        if sol is None:
            log_line('G-FOLD infeasible -> plain hoverslam fallback')
            return
        log_line(f'G-FOLD tf={sol["tf"]:.1f} s '
                 f'fuel={sol["fuel_used"]:.0f} kg '
                 f'(solved in {time.time()-t_solve0:.2f} s)')

        last_solve = b.s_ut()
        while True:
            r, v, pos, vel = self.state_enu()
            now = b.s_ut()
            if now - last_solve > CFG['resolve_period'] and r[2] > 900.0:
                self._solve_async(r, v, b.s_mass(), gate, vf, g_vec, now)
                last_solve = now

            cmd = self.guid.command(r, v, now, kp=0.25, kd=1.1)
            near_gate = (r[2] <= CFG['gate_alt'] * 1.3 and
                         float(np.linalg.norm(r[0:2] - gate[0:2])) < 60.0 and
                         v[2] > -34.0)
            below = r[2] < CFG['gate_alt'] * 0.77
            if cmd is None or near_gate or below:
                log_line(f'gate handoff at {r[2]:.0f} m, vz={v[2]:.1f}, '
                         f'lat miss {np.linalg.norm(r[0:2]):.1f} m')
                return

            cmd = np.asarray(cmd, dtype=float)
            cmd[2] = max(cmd[2], 0.1)
            lat = np.linalg.norm(cmd[0:2])
            max_lat = cmd[2] * math.tan(math.radians(35.0))
            if lat > max_lat:
                cmd[0:2] *= max_lat / lat
            self.steer_enu(cmd)
            b.set_throttle(self.throttle_for(float(np.linalg.norm(cmd))))
            if c.gear is False and r[2] < CFG['legs_alt'] and \
                    float(np.linalg.norm(v)) < 90.0:
                c.gear = True
            self.log('gfold', f'tgo={self.guid.time_remaining(now):.1f}')
            time.sleep(1.0 / CFG['loop_hz'])

    def landing_burn(self):
        """Suicide burn as the main deceleration, G-FOLD as the finisher.

        3 engines retrograde with cone-limited trim kill the bulk of the
        velocity; once slow enough, a short-horizon SINGLE-ENGINE drag-aware
        G-FOLD is solved from the live state with the pad itself as the
        terminal constraint and tracked to touchdown -- the glide-slope cone
        squeezes the lateral error to zero at the ground by construction.
        Solver failure at any point falls back to the proven direct law.
        """
        b = self.b
        c = b.control
        sc = self.conn.space_center
        b.set_engine_group('three')
        b.set_throttle(0.0, force=True)
        c.rcs = True              # burn + tail want full attitude authority
        n_land = 3
        land_here, land_here_latched = None, False
        fg_state = 'off'          # off -> solving -> track -> done / failed
        self._fg_busy = False
        self.set_gimbal(0.60)     # slam: real authority, no whip
        tail_calmed = False
        self._acc_lat_f = None
        self._handover_until = 0.0
        self._single_now = False
        log_line('LANDING BURN: 3 engines, suicide-burn law')
        # persist the converged drag calibration for the NEXT flight's
        # boostback prior (saved with its mass so the pair rescales)
        if getattr(self.pred, 'n_learn', 0) >= 10:
            try:
                with open(CAL_PATH, 'w', encoding='utf-8') as fh:
                    json.dump({'bc': round(float(self.pred.bc), 1),
                               'mass': round(float(b.s_mass()), 1),
                               'n_learn': int(self.pred.n_learn),
                               'ut': round(float(b.s_ut()), 1)}, fh)
                log_line(f'bc calib saved: bc={self.pred.bc:.0f} @ '
                         f'{b.s_mass() / 1000:.1f} t '
                         f'(n={self.pred.n_learn})')
            except Exception as exc:
                log_line(f'bc calib save failed ({exc})')

        while True:
            sit = b.vessel.situation
            if sit in (sc.VesselSituation.landed,
                       sc.VesselSituation.splashed):
                break
            r, v, _, _ = self.state_enu()
            now = b.s_ut()
            h = max(min(float(r[2]), float(b.s_alt()))
                    - CFG['contact_alt'], 0.5)
            # WEIGHT ON LEGS BEATS ARITHMETIC. Everything else here is
            # height derived from contact_alt, a single measured constant;
            # the legs report the ground itself. Only consulted in the last
            # few metres and below a sane sink rate, so a spurious read
            # cannot cut the engines in flight -- and only as an EXTRA way
            # to declare arrival, never as a way to keep flying.
            if h < 12.0 and float(-v[2]) < 6.0:
                if getattr(self, '_legs', None) is None:
                    try:
                        self._legs = list(b.vessel.parts.legs)
                        log_line(f'landing legs: {len(self._legs)} found'
                                 if self._legs else
                                 'landing legs: none on this vehicle '
                                 '(altitude is the only contact signal)')
                    except Exception:
                        self._legs = []
                try:
                    if any(L.is_grounded for L in self._legs):
                        log_line(f'CONTACT: leg grounded at h={h:.2f} m, '
                                 f'vz={v[2]:.2f} -- cutting thrust')
                        break
                except Exception:
                    self._legs = []
            g = self.local_g()
            m = b.s_mass()
            speed = float(np.linalg.norm(v))
            vdown = max(-float(v[2]), 0.0)
            f_now = b.group_max_thrust()
            if f_now <= 1.0:
                f_now = n_land * 620_000.0
            a_max = f_now / m
            f_one = f_now / max(n_land, 1)
            a1 = f_one / m
            # q-scheduled slam tilt: the 22-deg ceiling (user order) only
            # where thrust dominates aero, 22 -> 11 deg through the dense
            # band. The high-q floor was 16 deg while the sim ran a
            # fictional atmosphere (100x too thick at 40 km); on the
            # MEASURED profile the hot case rode past the 20-deg powered
            # line for 5.7 s -- a real violation the old world hid. The
            # commanded angle is not the flown angle: ~4 deg of AP wobble
            # plus slew lag sits on top, so the dense-air command has to
            # be ~11 deg for the vehicle to stay under 20.
            q_now = 0.5 * self.gbody.density(max(float(r[2]), 0.0)) \
                * speed * speed
            tilt_tan = math.tan(math.radians(
                11.0 + (CFG['burn_tilt_deg'] - 11.0) *
                gd.clamp((25_000.0 - q_now) / 15_000.0, 0.0, 1.0)))

            if c.gear is False and h < CFG['legs_alt'] and speed < 130.0:
                c.gear = True

            # ---- final-stage G-FOLD management -------------------------
            # ENTRY WINDOW, measured not guessed (2026-08-26). The old gate
            # admitted lateral < 1.5*h while the SOCP's 45 deg cone allowed
            # only 1.0*h, so a whole admitted band was rejected BY
            # CONSTRUCTION -- flight 28 asked three times from 237/226/213 m
            # and got "infeasible" three times. The cone is now 62 deg
            # (1.88*h) so the two finally agree. The speed/height ceiling
            # comes from a direct solve sweep, not a guess: a single engine
            # at ~46 t has TWR 1.27 (2.7 m/s^2 net), so 55 m/s needs 560 m to
            # arrest and any entry above ~300 m / 40 m/s only "solves" by
            # burning 9-10 t to make itself light enough -- more than the
            # reserve. 300 m / 40 m/s / 200 m lateral solves clean in 2.5-5 t.
            # GATE REVERTED to the proven window (2026-08-26). Widening it
            # to 300 m / 40 m/s was MY error: the softened SOCP happily
            # returns a low-slack plan for those entries, but the suite
            # showed the vehicle cannot TRACK it -- single-hot took over at
            # 250 m and arrived at vz 12.9 / vlat 15.4, where the narrow
            # gate had landed it at 0.1 m. Solvable on paper is not the same
            # as flyable: spool lag, attitude lag and a 5 % thrust margin
            # eat the plan. The solver fixes (soft terminals, matched cone,
            # physical tf bracket) STAY -- they are what makes the states
            # inside this window solve at all, where flight 28 got three
            # spurious "infeasible" verdicts. Re-widen only with a
            # trackability test to back it.
            if fg_state == 'off' and speed < 30.0 and \
                    150.0 < h < 280.0 \
                    and float(np.linalg.norm(r[0:2])) < h * 1.5 \
                    and float(np.linalg.norm(v[0:2])) < 4.0 \
                    and m < 58_000.0 and not self._fg_busy:
                fg_state = 'solving'
                self._fg_busy = True
                snap_r, snap_v, snap_m, snap_t = r.copy(), v.copy(), m, now
                g_vec = np.array([0.0, 0.0, -g])

                def work():
                    try:
                        self.final_guid.solve_initial(
                            snap_r, snap_v, snap_m,
                            np.array([0.0, 0.0, CFG['contact_alt']]),
                            np.array([0.0, 0.0, -1.3]), g_vec,
                            now=snap_t, coarse=4, refine=1)
                    finally:
                        self._fg_busy = False
                threading.Thread(target=work, daemon=True).start()
                log_line(f'final G-FOLD solving from h={h:.0f} m, '
                         f'{speed:.0f} m/s (burn continues)')
            elif fg_state == 'solving' and not self._fg_busy:
                # PHASE-TRANSITION STABILITY GATE (user order): hand the
                # steering to G-FOLD only with the attitude converged --
                # tracking from a swinging start re-excites the pendulum
                # FUEL GUARD (2026-08-26): the solver now carries soft
                # terminal slacks, and its objective values a metre of miss
                # above kilograms of propellant -- so on a marginal entry it
                # will happily buy precision by burning itself light (the
                # sweep showed 9-10 t solutions at 400 m / 55 m/s). Refuse
                # anything the tanks cannot actually pay for.
                _sol = self.final_guid.solution
                # SLACK GUARD (2026-08-26, same day as the softening). Making
                # the SOCP always-feasible removed a safety property: an
                # "infeasible" verdict used to MEAN "do not attempt this".
                # The suite proved the cost immediately -- single-hot let
                # G-FOLD take over at 250 m and it flew the booster into the
                # ground at vz 12.9 / vlat 15.4 (flight 26's death). The
                # slacks ARE the feasibility measure now, so read them: a
                # plan that only closes by conceding tens of metres is not a
                # plan. Clean entries score 0.0 here; unreachable ones scored
                # 226-784 in the sweep, so the separation is wide.
                # TRACKABILITY MARGIN -- the discriminator the slack test
                # could not provide. All three sim entries had tiny slack,
                # yet one landed clean (0.1 m, single engine), one had to
                # escape at 104 m and one flew into the ground at vz 12.9.
                # What separates them is how hard the PLAN leans on the
                # engine: a profile that commands near-maximum thrust has
                # no room left for the 0.45 s spool lag and 0.35 s attitude
                # lag, so the vehicle falls behind and never recovers. A
                # plan is only flyable if it holds a reserve everywhere.
                if _sol is not None:
                    try:
                        _u = np.linalg.norm(np.asarray(_sol['u']), axis=1)
                        _amax = (self.final_guid.rho2
                                 / np.maximum(np.asarray(_sol['mass']), 1.0))
                        _peak = float(np.max(_u / np.maximum(_amax, 1e-6)))
                    except Exception:
                        _peak = 0.0
                    # 0.85 of the PLANNER's ceiling, which is itself 0.85
                    # of real thrust -- so this only fires on plans that
                    # blow through the built-in margin, not on the normal
                    # bang-bang optimum that saturates it by construction.
                    if _peak > 1.02:
                        log_line(f'final G-FOLD rejected: plan needs '
                                 f'{_peak * 100:.0f} % of thrust -- no room '
                                 f'for spool/attitude lag, direct law')
                        self.final_guid.solution = None
                        _sol = None
                if _sol is not None and (
                        float(_sol.get('miss', 0.0)) > 5.0
                        or float(_sol.get('v_miss', 0.0)) > 2.0
                        or float(_sol.get('cone', 0.0)) > 25.0):
                    log_line(f'final G-FOLD rejected: slack too large '
                             f'(miss {_sol.get("miss", 0):.1f} m, '
                             f'v {_sol.get("v_miss", 0):.1f} m/s, '
                             f'cone {_sol.get("cone", 0):.0f}) -- direct law')
                    self.final_guid.solution = None
                    _sol = None
                _afford = b.booster_prop() * 11.0 - 1_600.0
                if _sol is not None and                         float(_sol.get('fuel_used', 0.0)) > _afford:
                    log_line(f'final G-FOLD rejected: needs '
                             f'{_sol["fuel_used"]:.0f} kg, affordable '
                             f'{_afford:.0f} kg -- direct law finish')
                    self.final_guid.solution = None
                    _sol = None
                if _sol is not None and \
                        self._att_err_deg() < 15.0:
                    fg_state = 'track'
                    if n_land != 1:
                        n_land = 1
                        b.set_engine_group('one')
                    sol = self.final_guid.solution
                    log_line(f'final G-FOLD TRACKING: tf={sol["tf"]:.1f} s, '
                             f'fuel={sol["fuel_used"]:.0f} kg, single engine')
                else:
                    # one retry: mass keeps dropping during the burn and a
                    # borderline-infeasible solve often clears 2-3 s later
                    if getattr(self, '_fg_tries', 0) < 2:
                        self._fg_tries = getattr(self, '_fg_tries', 0) + 1
                        fg_state = 'off'
                        log_line('final G-FOLD infeasible -- will retry')
                    else:
                        fg_state = 'failed'
                        log_line('final G-FOLD infeasible -- direct law '
                                 'finish')

            if fg_state == 'track':
                # ESCAPE HATCH FIRST (flight 26: tracking fell 10 m/s
                # behind the reference at full single-engine throttle and
                # pancaked at 15 m/s -- single-engine net decel at these
                # masses is ~3 m/s^2, a deficit is unrecoverable within
                # the mode): if single-engine arrest is no longer
                # physically feasible, re-light the pair NOW and finish
                # on the direct law's 3-engine arrest.
                ref = self.final_guid.reference(now, alt=float(r[2]))
                deficit = 99.0
                if ref is not None:
                    deficit = vdown - max(-float(ref[1][2]), 0.0)
                need1 = vdown * vdown / (2.0 * max(h - 4.0, 2.0)) + g
                # the healthy fg profile RIDES the single-engine limit by
                # design (fuel-optimal), so the discriminator must be
                # reference-RELATIVE: behind the plan AND near the limit
                if deficit > 4.0 and need1 > 0.9 * a1 and h > 8.0:
                    log_line(f'final G-FOLD ESCAPE at {h:.0f} m '
                             f'(deficit {deficit:.1f} m/s, need '
                             f'{need1:.1f} vs single {a1:.1f}): '
                             f'pair re-light, direct-law finish')
                    n_land = 3
                    b.set_engine_group('three')
                    self._grp_sw_t = time.time()
                    fg_state = 'done'
                    continue
                # CHANNEL SPLIT (user: the single-engine phase still
                # pendulums): LATERAL tracks critically damped at the
                # tail's proven omega=0.32 (kp=w^2, kd=2w -- cannot
                # overshoot, cannot pendulum); VERTICAL alone is tightened
                # on top (flight 26 died of vertical deficit, not lateral)
                cmd = self.final_guid.command(r, v, now, kp=0.10, kd=0.64,
                                              alt=float(r[2]))
                if cmd is not None and ref is not None:
                    cmd = np.asarray(cmd, dtype=float)
                    cmd[2] += (0.9 - 0.10) * \
                        (float(ref[0][2]) - float(r[2])) + \
                        (2.0 - 0.64) * (float(ref[1][2]) - float(v[2]))
                diverged = deficit > 6.0 and ref is not None
                if cmd is None or h < 14.0 or diverged:
                    if diverged:
                        log_line(f'final G-FOLD divergence at {h:.0f} m -- '
                                 f'direct law finish')
                    fg_state = 'done'
                else:
                    cmd = np.asarray(cmd, dtype=float)
                    cmd[2] = max(cmd[2], 0.12)
                    lat = float(np.linalg.norm(cmd[0:2]))
                    max_lat = cmd[2] * math.tan(math.radians(22.0))
                    if lat > max_lat:
                        cmd[0:2] *= max_lat / lat
                    if not tail_calmed:
                        tail_calmed = self._try_calm()
                    self.steer_enu(cmd, max_dps=25.0,
                                   deadband_deg=0.8 if tail_calmed else None)
                    b.set_throttle(gd.clamp(
                        float(np.linalg.norm(cmd)) * m / f_one, 0.0, 1.0))
                    _tl, _te = self._att_pair()
                    self.log('gfinal', f'att={_tl:.0f} aerr={_te:.0f} ' +
                             f'h={h:.0f} tgo='
                             f'{self.final_guid.time_remaining(now):.1f}')
                    time.sleep(1.0 / CFG['loop_hz'])
                    continue

            if h > CFG['flare_alt'] and fg_state != 'done':
                # velocity-PROFILE tracking, not should-be decel: attempt 6
                # arrived below profile, the old law throttled to hover and
                # crawled for 2 minutes -- draining the tanks dry before
                # touchdown. Tracking the profile descends at max-efficiency
                # speed whether above OR below it.
                a_net_prof = max(0.70 * (a_max - g), 0.8)
                prop_t_burn = b.booster_prop() * 0.011
                if m < 58_000.0 and prop_t_burn > 4.5:
                    # single-engine plan: brake to the G-FOLD handoff gate
                    # (200 m, 20 m/s) -- the convex terminal needs a state
                    # a SINGLE engine can fly; below 200 m (fg infeasible
                    # fallback) continue to the flare on the same anchor.
                    # ANCHOR TO ONE ENGINE ALWAYS: anchoring to the CURRENT
                    # group re-shaped the curve at every switch and drove
                    # the one<->three limit cycle of flight 18
                    a_net_prof = max(0.70 * (a1 - g), 0.8)
                    if h > 200.0:
                        v_prof = math.sqrt(400.0 + 2.0 * a_net_prof *
                                           (h - 200.0))
                    else:
                        v_prof = math.sqrt(4.5 ** 2 + 2.0 * a_net_prof *
                                           max(h - CFG['flare_alt'], 0.0))
                    prof_ff = a_net_prof
                elif fg_state in ('off', 'solving') and \
                        h >= CFG['fg_gate_alt']:
                    v_prof = CFG['fg_gate_speed'] + math.sqrt(
                        2.0 * a_net_prof * (h - CFG['fg_gate_alt']))
                    prof_ff = a_net_prof
                else:
                    v_prof = CFG['fg_gate_speed']
                    prof_ff = 0.0
                v_err = vdown - v_prof            # >0: too fast, brake
                retro = -np.asarray(v) / max(speed, 0.1)
                # lateral ZEM: position error MINUS the closing velocity that
                # will eat it anyway (raw-error trim built a runaway slide).
                a_net_est = max(a_max * 0.80 - g, 1.0)
                tgo = gd.time_to_go(h, max(vdown, 1.0), a_net_est)

                err = np.array([self.target_enu[0] - r[0],
                                self.target_enu[1] - r[1], 0.0])
                vh3 = np.array([v[0], v[1], 0.0])
                en0 = float(np.linalg.norm(err))
                tdir3 = err / en0 if en0 > 1.0 else np.zeros(3)
                v_close = float(np.dot(vh3, tdir3))
                v_perp = vh3 - tdir3 * v_close
                vlat3 = float(np.linalg.norm(vh3))
                if m < 58_000.0 and vlat3 > 3.0 and \
                        (fg_state == 'solving' or
                         (fg_state == 'off' and 150.0 < h < 400.0)):
                    # GATE PREP (flight 29-B forensics): the fg gate wants
                    # vlat<4 but the law below happily CLOSES at 5-10 m/s
                    # straight through the 150-280 m window -- the gate
                    # never opened and the campaign best fell through to
                    # the direct law (60.3 m). User doctrine, mechanized:
                    # the 3-engine slam kills ALL lateral before the
                    # window; the position residue is exactly the convex
                    # problem fg exists to close. On fg failure the classic
                    # law below resumes closing position.
                    zem = -vh3 * 60.0
                elif float(np.linalg.norm(v_perp)) > 4.0 or v_close < -4.0:
                    # kill ONLY the useless drift: the perpendicular part
                    # and any OUTBOUND part. The blind kill (flight 23)
                    # braked the perfectly good CLOSING velocity, stopped
                    # 650 m short, and the overshoot pushed it 250 m
                    # further out during the tail
                    zem = -(v_perp + tdir3 * min(v_close, 0.0)) * 60.0
                else:
                    # +0.7 s lead: command for where the vehicle will be
                    # when the attitude develops -- lag was compounding
                    # FULL-tgo ZEM: the 0.65 discount chased POSITION and
                    # pushed the wrong way on overshoots (slick regression)
                    zem = err - vh3 * (tgo + 0.7)
                en = float(np.linalg.norm(zem))
                aim = retro.copy()
                # NO LEAN WITHOUT THRUST (flight 32, the runaway): below
                # the velocity profile the throttle drops to zero, and a
                # divert lean then buys no thrust vector at all -- only
                # angle of attack. Unpowered, the grid fins dominate and
                # the lift acts OPPOSITE the lean (flight-9 measurement,
                # lesson 13), so leaning west to fix an eastward error
                # pushed the booster FURTHER east: 3 m/s of lateral at
                # 7 km became 41 m/s by 3 km, +2.1 km of drift, and it
                # touched down sideways at 23 m/s. Same rule MechJeb and
                # BoosterGuidance reached independently (thrust-vs-aero
                # dominance; Patrykz94 inverts the command under 50 %
                # throttle). Powered: lean. Unpowered: dead retrograde.
                # Dominance test, not a throttle threshold: a flat 0.25
                # gate also muted the legitimate near-ground trim (suite:
                # single-real fell to 19.7 m, vz -6.2). Compare the two
                # forces directly -- thrust vs aero, where the aero force
                # is q*CdA and CdA = m/bc, both already measured. Lean
                # only where thrust wins by 2x (BoosterGuidance's rule).
                f_lat = getattr(b, '_last_thr', 0.0) * f_now
                f_aero = q_now * m / max(self.pred.bc, 600.0)
                if en > 2.0 and f_lat > 2.0 * f_aero:
                    aim = aim + (zem / en) * tilt_tan * min(en / 60.0, 1.0)
                aim[2] = max(aim[2], 0.15)
                aim = aim / np.linalg.norm(aim)
                # gravity + profile-decel feedforward + proportional speed
                # tracking; below profile this drops under hover thrust and
                # the booster keeps falling -- no crawl, no hover. The
                # profile-decel term keeps thrust at ride level through the
                # catch (a pure P law fell to hover thrust there and spool
                # lag limit-cycled the high-TWR case 40 m/s under profile)
                a_cmd = g + prof_ff + 2.2 * v_err
                throttle = gd.clamp(
                    a_cmd / max(a_max * max(float(aim[2]), 0.35), 0.1),
                    0.0, 1.0)
                # DIVERT FLOOR: an early divert ignition arriving BELOW the
                # profile zeroed the throttle -- flight 22's "58 s burn"
                # was a 50 s unpowered coast and the 16-deg ZEM never
                # acted. Below profile = free slack: spend it diverting.
                if en > 150.0 and v_err < -8.0 and \
                        b.booster_prop() * 0.011 > \
                        0.115 * m / 1000.0 + 3.0:
                    throttle = max(throttle, 0.30)
                # engine count management: decel never above 3, land on 1.
                # DWELL TIMES kill the one<->three limit cycle (flight 18
                # thrashed groups every tick around the hysteresis band):
                # downshift only after 2 s settled, re-light after 0.5 s
                # (safety direction stays fast).
                req_one = (max(v_err, 0.0) * 2.2 + g) / max(a1, 0.1)
                now_grp = time.time()
                since_sw = now_grp - getattr(self, '_grp_sw_t', 0.0)
                # DOWNSHIFT FLOOR 250 m (flight 40): the trio holds its
                # command to 1-3 deg, the single engine lost it to 63.
                # Every metre flown on three engines is a metre with
                # three times the torque -- 38/39/40 all switched at
                # 445-482 m and then had ~450 m of single-engine
                # descent in which to fall over.
                if n_land == 3 and req_one < CFG['downshift_frac'] and \
                        speed < 95.0 and a1 > 1.06 * g and \
                        since_sw > 2.0 and h < 250.0 and \
                        float(np.linalg.norm(v[0:2])) < 1.2:
                    n_land = 1
                    b.set_engine_group('one')
                    self._single_now = True
                    self._grp_sw_t = now_grp
                    # HANDOVER LATCH (user, flight 38): the switch is a
                    # genuine discontinuity, not a smooth transition. The
                    # trio was riding at 0.18 throttle; one engine has to
                    # produce the same acceleration at 0.85 -- a 3x step
                    # the chamber needs ~0.45 s to deliver, during which
                    # gimbal torque has ALSO dropped to a third. Feeding
                    # lateral commands into that window is what tips the
                    # vehicle. For the next second the single engine does
                    # ONE job: stand the booster up. No lean, no chase.
                    self._handover_until = now + 1.0
                    log_line(f'downshift to center engine at {h:.0f} m, '
                             f'{speed:.0f} m/s -- handover hold 1.0 s '
                             f'(attitude only, no lateral)')
                elif n_land == 1 and \
                        (2.2 * max(v_err, 0.0) + g) > 0.94 * a1 and \
                        since_sw > 0.5:
                    n_land = 3
                    b.set_engine_group('three')
                    self._single_now = False
                    self._grp_sw_t = now_grp
                    log_line(f'pair re-light at {h:.0f} m (demand spike)')
                # HANDOVER HOLD: pure vertical, lateral commands muted
                # while the chamber spools and the gimbal re-authorises.
                if n_land == 1:
                    # one engine = one third of the torque and, once the
                    # old calm-tail fired, no RCS at all. Keep both.
                    self.set_gimbal(0.60)
                    if not c.rcs:
                        c.rcs = True
                _ho = now < getattr(self, '_handover_until', 0.0)
                if _ho:
                    aim = np.array([0.0, 0.0, 1.0])
                    throttle = max(throttle, 0.55)   # meet the step early
                    # ONE engine has a THIRD of the trio's gimbal torque at
                    # the exact moment it must both absorb a 3x thrust step
                    # and re-point. Give it every degree of deflection --
                    # the calm-tail 35 % setting is for a settled vehicle,
                    # not for a handover.
                    self.set_gimbal(0.60)
                # ...and ease the aim across rather than snapping it: the
                # trio may have been leaning for the ZEM, and a step change
                # to vertical is itself a whip through the gimbal.
                self.steer_enu(aim, max_dps=10.0 if _ho else 25.0)
                b.set_throttle(throttle)
                _tl, _te = self._att_pair()
                self.log('burn', f'att={_tl:.0f} aerr={_te:.0f} '
                                 f'n={n_land} h={h:.0f} vprof={v_prof:.0f} '
                                 f'n={n_land} err={en:.0f}')
            else:
                # touchdown tail: track a descent profile to contact speed.
                # Still descending the whole way -- the lateral interlock only
                # slows (never zeroes) the sink rate while the last metres of
                # drift are killed.
                need = (v[2] ** 2) / (2.0 * max(h - 5.0, 3.0)) \
                    if v[2] < 0 else 0.0
                # engine switching frozen in the last metres (attempt 7
                # chattered 1<->3 at 11-13 m); downshift additionally
                # requires the single engine to be able to HOVER this mass
                if h > 18.0:
                    since_sw2 = time.time() - getattr(self, '_grp_sw_t', 0.0)
                    if n_land != 1 and a1 > 1.06 * g and \
                            need < 0.55 * max(a1 - g, 0.3) and \
                            vdown < 7.5 and since_sw2 > 2.0 and \
                            b.booster_prop() * 0.011 > 2.2:
                        n_land = 1
                        b.set_engine_group('one')
                        self._grp_sw_t = time.time()
                        log_line(f'tail downshift at {h:.0f} m, '
                                 f'{m/1000:.1f} t')
                    elif n_land == 1 and \
                            need > 0.90 * max(a1 - g, 0.3) and \
                            since_sw2 > 0.5:
                        n_land = 3
                        b.set_engine_group('three')
                        self._grp_sw_t = time.time()
                        log_line(f'tail guard: pair re-light at {h:.0f} m')
                vlat = float(np.linalg.norm(v[0:2]))
                f_group = f_one * max(n_land, 1)
                v_floor = CFG['touch_speed_floor']
                # descent rate sized by the CURRENT engine group (the old
                # single-engine locus slowed the 3-engine tail 4x); capped
                # at 10 -- spool lag overshoots a faster catch into a hover
                a_grp = f_group / m
                # SMOOTH TERMINAL PROFILE: one continuous taper down to a
                # REAL touchdown speed.
                #
                # THE HOVER, FIXED 2026-08-26 (flight 42). CFG says land at
                # touch_speed_floor = 1.4 m/s; v_floor read it and then
                # NOTHING used it -- the profile floored at a hardcoded
                # 0.35. A landing profile whose floor is 0.35 m/s does not
                # land, it ASYMPTOTES: the last 6 m take 17 s at 0.35, and
                # flight 42 only achieved 0.20, so ~30 s of hanging over
                # the deck burning propellant (752 -> 587 units of residual
                # against flight 41). Contact at v_floor instead: the last
                # 6 m take 4.3 s, and 1.4 m/s carries 1/54 the energy of
                # the 10.3 m/s this vehicle survived on every flight of the
                # campaign. There is no margin argument for 0.35.
                v_tgt = gd.clamp(
                    math.sqrt(2.0 * max(0.85 * a_grp - g, 0.3) *
                              max(h - 6.0, 0.0)), v_floor, 10.0)
                v_tgt = min(v_tgt, max(0.38 * h, v_floor))
                # CONTINUITY: never step the commanded sink rate up by more
                # than 0.5 m/s at once -- but never let that clamp pin the
                # command near zero either. Reading vdown ~ 0 and therefore
                # commanding ~ 0 is a fixed point: the vehicle hovers, so
                # vdown stays 0, so the command stays 0. The floor breaks
                # the fixed point while leaving the ramp intact for the
                # fast arrivals it was written for.
                v_tgt = min(v_tgt, max(vdown + 0.5, 0.6 * v_floor))
                # ALIGNMENT GATE, WITH BOUNDED AUTHORITY. Slowing the sink
                # to let the lateral PD finish is only worth doing while it
                # IS finishing. Flight 42 deadlocked: the gate held at
                # h<14 whenever vlat>0.6, the lateral loop sat in a limit
                # cycle swinging 0 <-> 2.5 m/s every 4.5 s, so vlat was
                # never below 0.6 for long and the gate never released.
                # Waiting cost 1.8 t and bought nothing. So the gate now
                # holds only while waiting is MEASURABLY paying: track the
                # best vlat seen, and give up if it has not been beaten in
                # 4 s (~1.3 lateral time constants at omega=0.32).
                # Once given up, STAY given up for this flight: re-arming
                # on a transient dip is how a gate becomes a dither source.
                if self._align_gave_up:
                    pass
                elif h < 14.0 and vlat > 0.6:
                    _vb = self._vlat_best
                    if _vb is None or vlat < _vb - 0.05:
                        self._vlat_best = vlat
                        self._vlat_best_t = now
                    if now - (self._vlat_best_t or now) < 4.0:
                        v_tgt = min(v_tgt, 0.5 * v_floor)
                    else:
                        self._align_gave_up = True
                        log_line(f'alignment gate released at h={h:.1f} m: '
                                 f'vlat {vlat:.1f} m/s has not improved in '
                                 f'4 s (limit cycle, not convergence) -- '
                                 f'committing to contact')
                else:
                    self._vlat_best = vlat
                    self._vlat_best_t = now
                v_err = (-v_tgt) - float(v[2])
                # brake demand capped at what the geometry needs (+30%):
                # an uncapped P-brake overshoots through spool lag into a
                # momentary stop, a flat cap starves hot 18 m/s arrivals
                # ARREST OVERRIDE: the flat cap starved flight 20's flare
                # (needed 28 m/s^2 at h=8/vdown=15, cap gave 13.8 -- 15 m/s
                # pancake). Geometry's own arrest demand lifts the cap.
                arrest = vdown * vdown / (2.0 * max(h - 3.0, 1.0)) + g
                acc_z = gd.clamp(g + 1.5 * v_err, 0.25 * g,
                                 min(0.98 * f_group / m,
                                     max(g + max(4.0, 1.3 * need), arrest)))
                # STUCK-ABOVE-THE-DECK GUARD (flight 42). h is derived from
                # ONE measured constant -- contact_alt, the resting
                # centre-of-mass height. If the true contact plane differs
                # by a metre (a different spot on the pad, legs compressed
                # differently, terrain), the profile will happily hold
                # station just above it and never arrive. The symptom is
                # unambiguous and healthy flight cannot produce it: low,
                # thrusting, COMMANDED to descend, and not descending.
                # Answer with the smallest sufficient action -- demand a
                # hair under hover, so it sinks at ~1.2 m/s^2 and the
                # condition clears itself as soon as it is moving again.
                if h < 10.0 and v_tgt > 0.2 and vdown < 0.25 * v_tgt:
                    if getattr(self, '_stuck_t', None) is None:
                        self._stuck_t = now
                    elif now - self._stuck_t > 2.0:
                        acc_z = min(acc_z, 0.88 * g)
                        if not getattr(self, '_stuck_said', False):
                            self._stuck_said = True
                            log_line(
                                f'STUCK above the deck at h={h:.1f} m '
                                f'(vz={vdown:.2f} vs commanded {v_tgt:.2f} '
                                f'for 2 s) -- contact plane is off, '
                                f'demanding sub-hover thrust to arrive')
                elif vdown > 0.6 * v_tgt:
                    self._stuck_t = None
                # braking-profile lateral: desired closing speed bounded by
                # what the tilt authority can still kill before the pad -- a
                # plain PD saturates into bang-bang and crossed the pad at
                # 60+ m/s in the end-to-end sim
                if not tail_calmed:
                    tail_calmed = self._try_calm()
                if not land_here_latched and h < CFG['flare_alt'] + 2.0:
                    off_now = float(np.linalg.norm(
                        self.target_enu[0:2] - r[0:2]))
                    # NO-CHASE, rewritten on flight 37 (user's reading of
                    # the telemetry): the old test asked "is the offset
                    # big?" and let a SMALL one through -- so the tail
                    # spent 22 m/s of lateral speed to walk the last 16 m
                    # and hit at vlat 27.6. The question is not how far the
                    # pad is, it is what the walk COSTS. Below the flare a
                    # single engine has seconds; anything it cannot close
                    # while still arriving upright is not worth closing.
                    _afford = 0.35 * max(h, 1.0)      # m closable per the
                    #                                   remaining seconds
                    if off_now > min(150.0, _afford):
                        land_here = r[0:2].copy()
                        log_line(f'NO-CHASE: offset {off_now:.0f} m at '
                                 f'flare (affordable {_afford:.0f} m) -- '
                                 f'landing here, drift-kill only')
                    else:
                        land_here = None
                    land_here_latched = True
                tgt2 = land_here if land_here is not None \
                    else self.target_enu[0:2]
                # tilt authority TAPERS with height, scaled up by NEED
                # SINGLE-ENGINE AUTHORITY (flight 37). Doctrine has always
                # been "the trio kills the lateral, the single engine does
                # vertical plus a light trim" -- but the tail was handed up
                # to 28 deg, which on one engine at 40 t is 5 m/s^2 of
                # sideways acceleration. Fed through a 0.35 s filter and
                # ~1 s of attitude lag, the damping term arrives late
                # enough to act as drive: flight 37 grew vlat from under
                # 3 m/s at the downshift to 22.6 m/s at 15 m, exactly the
                # left-right swinging the user watched. Cap the single
                # engine where it can trim but cannot swing.
                tilt_tail = 6.0 + 6.0 * gd.clamp((h - 15.0) / 25.0,
                                                 0.0, 1.0)
                if vlat > 4.0:
                    # ...unless there is real lateral speed to KILL, which
                    # is a damping job, not a chase
                    tilt_tail = max(tilt_tail, 14.0)
                # USER ORDER (flight 35): once the TRIO has done the
                # correcting, the vehicle must stand up -- single-engine
                # descent flies near-zero lateral AND near-zero tilt, no
                # more hunting the pad with the body angled over. The trio
                # already gates its handover on vlat < 3 m/s, so anything
                # the single engine still has to do is trim, not divert.
                if n_land == 1:
                    stand = 4.0 + 4.0 * gd.clamp((vlat - 0.5) / 2.5,
                                                 0.0, 1.0)
                    tilt_tail = min(tilt_tail, stand)
                tt = math.tan(math.radians(tilt_tail))
                # ONE SMOOTH LAW (user: solve the coupled oscillation, no
                # back-and-forth): critically-damped position+velocity PD
                # at ~1/3 of the attitude bandwidth. zeta=1 cannot
                # overshoot, so it cannot pendulum; saturation (the tilt
                # cap) only shortens the approach and hands over to the
                # linear region with the velocity already small. Replaces
                # the cone + interlock stack whose five switching surfaces
                # WERE the oscillation.
                relp = tgt2 - r[0:2]
                # SINGLE-ENGINE LAW, RESTRUCTURED (user, flight 38): a
                # fixed-bandwidth PD asks for the SAME correction whether
                # there are 20 seconds left or 2 -- and with ~1 s of
                # attitude lag the position term keeps commanding after
                # the vehicle should already be standing up, which is the
                # instability at handover. Two changes:
                #   1. DAMPING FIRST. Lateral speed is what ruins a
                #      landing; position is only worth chasing once the
                #      speed is nearly gone. Below 2 m/s the position term
                #      fades in, above it the law is pure velocity kill.
                #   2. AUTHORITY SHRINKS WITH TIME LEFT. Near the ground
                #      there is no time for a position correction to pay
                #      off, so the position gain tapers with height while
                #      the damping stays full.
                vlat_now = float(np.linalg.norm(v[0:2]))
                om = 0.32
                w_pos = gd.clamp((2.0 - vlat_now) / 1.5, 0.0, 1.0)                     * gd.clamp((h - 12.0) / 40.0, 0.0, 1.0)
                acc_lat = w_pos * om * om * relp - 2.0 * om * v[0:2]
                # low-pass (0.35 s): velocity-stream noise passed straight
                # into the aim direction kept gimbal+RCS micro-twitching
                if self._acc_lat_f is None:
                    self._acc_lat_f = acc_lat
                else:
                    kf = 1.0 - math.exp(-(1.0 / CFG['loop_hz']) / 0.35)
                    self._acc_lat_f = self._acc_lat_f + \
                        (acc_lat - self._acc_lat_f) * kf
                acc_lat = self._acc_lat_f.copy()
                max_lat = acc_z * tt
                lm = float(np.linalg.norm(acc_lat))
                if lm > max_lat:
                    acc_lat *= max_lat / lm
                acc = np.array([acc_lat[0], acc_lat[1], acc_z])
                self.steer_enu(acc,
                               max_dps=14.0 if tail_calmed else 25.0,
                               deadband_deg=1.0 if tail_calmed else None)
                b.set_throttle(gd.clamp(
                    float(np.linalg.norm(acc)) * m / f_group, 0.0, 1.0))
                _tl, _te = self._att_pair()
                self.log('tail', f'att={_tl:.0f} aerr={_te:.0f} '
                                 f'tcmd={tilt_tail:.0f} h={h:.0f} '
                                 f'vtgt={v_tgt:.1f} vlat={vlat:.1f}')
            time.sleep(1.0 / CFG['loop_hz'])

        b.set_throttle(0.0, force=True)
        b.set_engine_group('one')
        b.ap.engaged = False
        c.sas = True
        c.rcs = False
        r, v, _, _ = self.state_enu()
        log_line(f'TOUCHDOWN  miss={np.linalg.norm(r[0:2]):.1f} m from '
                 f'target (E{r[0]:+.0f}/N{r[1]:+.0f}), residual prop '
                 f'{b.booster_prop():.0f} units')
        self.learn_aim_trim(r, v)
        self.flush_log()

    # ---------------------------------------------------- trim learning

    def learn_aim_trim(self, r, v):
        """Walk the ballistic aim into the measured touchdown offset.

        This is the only honest way to carry a systematic model error the
        propagator cannot see: measure where the vehicle actually lands and
        move the aim. CONTAMINATION GATE (lesson 34): a flight that arrived
        sideways, cratered or flamed out did not measure the trajectory
        bias, it measured its own failure -- those samples are discarded.
        """
        try:
            vlat = float(np.linalg.norm(v[0:2]))
            vz = abs(float(v[2]))
            if vlat > 6.0 or vz > 8.0:
                log_line(f'aim trim NOT updated: contaminated landing '
                         f'(vlat={vlat:.1f} vz={vz:.1f})')
                return
            # DEADBAND: once an axis is inside the terminal's own ~200 m
            # authority, further "learning" is chasing scatter, and a 0.6
            # gain on noise oscillates. The east error is a proven
            # systematic (3392/3328 m, 2 % apart); north has looked like
            # scatter, so it must earn its trim the same way.
            # CHASE ONLY THE PART THAT EXCEEDS THE TERMINAL'S AUTHORITY.
            # The 150 m figure is not a threshold, it is a measurement of
            # this vehicle's own terminal scatter -- inside it the miss is
            # noise, not trajectory bias. Subtracting it (rather than
            # gating on it) does two things: a 3 km systematic still gets
            # ~0.57 effective gain, while a 300 m residual gets 0.30, and
            # the correction goes to zero CONTINUOUSLY at the edge instead
            # of jumping to 90 m the instant the miss crosses 150.
            # This matters right now: the contact-plane fix drops vz below
            # the vz>8 contamination gate, so learning re-arms after being
            # frozen at E-3000 since flight 33/34. The first clean sample
            # in eight flights must not be taken at full gain.
            def _excess(x):
                x = float(x)
                return 0.0 if abs(x) <= TRIM_DEADBAND else                     math.copysign(abs(x) - TRIM_DEADBAND, x)

            east_now = _excess(r[0])
            north_now = _excess(r[1])
            if east_now == 0.0 and north_now == 0.0:
                log_line(f'aim trim held: both axes inside the '
                         f'{TRIM_DEADBAND:.0f} m terminal scatter band '
                         f'(landed E{r[0]:+.0f}/N{r[1]:+.0f})')
                return
            try:
                with open(TRIM_PATH, 'r', encoding='utf-8') as fh:
                    cur = json.load(fh)
            except Exception:
                cur = {}
            new_e = gd.clamp(float(cur.get('east', 0.0)) -
                             TRIM_GAIN * east_now, -TRIM_LIMIT, TRIM_LIMIT)
            new_n = gd.clamp(float(cur.get('north', 0.0)) -
                             TRIM_GAIN * north_now, -TRIM_LIMIT, TRIM_LIMIT)
            with open(TRIM_PATH, 'w', encoding='utf-8') as fh:
                json.dump({'east': round(new_e, 1),
                           'north': round(new_n, 1),
                           'n': int(cur.get('n', 0)) + 1,
                           'last_east': round(east_now, 1),
                           'last_north': round(north_now, 1)}, fh)
            log_line(f'aim trim learned: E{new_e:+.0f} N{new_n:+.0f} m '
                     f'(was E{cur.get("east", 0.0):+.0f}; landed '
                     f'E{float(r[0]):+.0f}/N{float(r[1]):+.0f}, chased '
                     f'excess E{east_now:+.0f}/N{north_now:+.0f})')
        except Exception as exc:
            log_line(f'aim trim update failed ({exc})')

    # ---------------------------------------------------------- run

    def run(self):
        """RESIDENT: fly missions forever. After a touchdown or a fault the
        controller goes back to waiting -- and a booster still falling after
        a fault is re-taken by the rescue gate and flown to the ground."""
        log_line('booster RTLS controller starting (resident)')
        self.connect()
        while True:
            try:
                vessel = self.wait_for_vessel()
                self.setup(vessel)
                if self.rescue:
                    log_line('RESCUE FLIGHT: descent stack only, landing '
                             'at the best reachable point below')
                    self.setup_booster_after_sep(vessel)
                    self.b.set_engine_group('three')
                    self.aero_descent()
                    self.landing_burn()
                    log_line('rescue complete')
                else:
                    self.ascent()
                    self.separate()
                    self.boostback()
                    self.aero_descent()
                    if CFG['landing_mode'] == 'gfold':
                        self.gfold_descent()
                    self.landing_burn()
                    log_line('mission complete')
            except KeyboardInterrupt:
                log_line('interrupted: throttle zero, releasing controls')
                try:
                    self.b.set_throttle(0.0, force=True)
                    self.b.ap.engaged = False
                    self.b.control.sas = True
                except Exception:
                    pass
                break
            except Exception as e:
                log_line(f'FAULT: {type(e).__name__}: {e} -- controls '
                         f'released, back to waiting (rescue re-arms)')
                try:
                    self.b.set_throttle(0.0, force=True)
                    self.b.ap.engaged = False
                    self.b.control.sas = True
                except Exception:
                    pass
            finally:
                self.flush_log()
            time.sleep(5.0)


if __name__ == '__main__':
    Mission().run()
