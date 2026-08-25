"""Guidance and trajectory math for first-stage propulsive recovery.

Deliberately free of any kRPC dependency so it can be exercised against the
offline simulator in sim_test.py. Everything here is plain Python floats and
3-tuples; the only state is what you pass in.

Frame convention: all vectors are expressed in the body-fixed ROTATING frame
(kRPC's ``body.reference_frame``). The landing pad is stationary in that frame,
which is why the propagator below carries explicit Coriolis and centrifugal
terms instead of the longitude-shift approximation most scripts use. Over a
200 s booster coast from 100 km that difference is tens of kilometres.
"""

import math

G0 = 9.80665

# ---------------------------------------------------------------- vector math

def vadd(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def vsub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vscale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def vdot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vcross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def vmag(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def vnorm(a):
    m = vmag(a)
    if m < 1e-12:
        return (0.0, 0.0, 0.0)
    return (a[0] / m, a[1] / m, a[2] / m)


def vangle(a, b):
    """Angle between two vectors, in degrees."""
    ma, mb = vmag(a), vmag(b)
    if ma < 1e-12 or mb < 1e-12:
        return 0.0
    c = vdot(a, b) / (ma * mb)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def vproj_out(v, axis):
    """Component of v perpendicular to axis (kOS's VXCL)."""
    u = vnorm(axis)
    return vsub(v, vscale(u, vdot(v, u)))


def clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


# ---------------------------------------------------------------- environment

class Body:
    """Static properties of the body being landed on, plus a cached density profile.

    ``density_table`` is a list of (altitude_m, density_kg_m3) sampled bottom-up.
    We cache it because sampling it live would cost one RPC round trip per
    integration step, and the propagator takes thousands of steps.
    """

    def __init__(self, mu, radius, rotational_period, density_table,
                 atmosphere_depth):
        self.mu = mu
        self.radius = radius
        self.rotational_period = rotational_period
        self.density_table = density_table
        self.atmosphere_depth = atmosphere_depth
        self.omega = 2.0 * math.pi / rotational_period

    def gravity_at(self, r_mag):
        return self.mu / (r_mag * r_mag)

    def density(self, altitude):
        """Linear interpolation into the cached profile."""
        tbl = self.density_table
        if altitude <= tbl[0][0]:
            return tbl[0][1]
        if altitude >= tbl[-1][0]:
            return 0.0
        lo, hi = 0, len(tbl) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if tbl[mid][0] <= altitude:
                lo = mid
            else:
                hi = mid
        a0, d0 = tbl[lo]
        a1, d1 = tbl[hi]
        if a1 - a0 < 1e-9:
            return d0
        f = (altitude - a0) / (a1 - a0)
        return d0 + (d1 - d0) * f


# ------------------------------------------------------- trajectory propagator

def propagate(body, pos, vel, ballistic_coeff, north_axis,
              dt=0.5, max_time=600.0, stop_radius=None,
              lift_unit=None, lift_per_q=0.0):
    """Integrate a coasting booster forward until it reaches ``stop_radius``.

    ``pos``/``vel`` are relative to the body centre in the body-fixed rotating
    frame. ``ballistic_coeff`` is m/(Cd*A) in kg/m^2 -- larger means less drag.
    ``north_axis`` is the body's rotation axis as a unit vector in the same frame.

    ``lift_unit``/``lift_per_q`` model the glide: a lift acceleration of
    ``lift_per_q * q`` (q = dynamic pressure) applied perpendicular to the
    velocity, in the plane of ``lift_unit``. Callers estimate both from the
    measured aero acceleration, so the prediction reflects the glide policy
    actually being flown.

    Returns (impact_pos, impact_vel, time_of_flight) or None if it never gets
    there inside ``max_time``. RK2 (midpoint) -- with dt=0.5 s the error over a
    200 s coast is metres, and it costs half what RK4 does.
    """
    if stop_radius is None:
        stop_radius = body.radius
    omega_vec = vscale(north_axis, body.omega)
    has_lift = lift_unit is not None and lift_per_q > 1e-9

    def accel(p, v):
        r = vmag(p)
        if r < 1.0:
            return (0.0, 0.0, 0.0)
        a = vscale(p, -body.gravity_at(r) / r)                  # gravity
        a = vsub(a, vscale(vcross(omega_vec, v), 2.0))          # Coriolis
        a = vsub(a, vcross(omega_vec, vcross(omega_vec, p)))    # centrifugal
        alt = r - body.radius
        if alt < body.atmosphere_depth:
            rho = body.density(alt)
            if rho > 0.0:
                speed = vmag(v)
                if speed > 0.1 and ballistic_coeff > 1e-6:
                    # a_drag = rho*v^2/(2*BC), opposing velocity
                    a = vsub(a, vscale(vnorm(v),
                                       rho * speed * speed / (2.0 * ballistic_coeff)))
                if has_lift and speed > 0.1:
                    lu = vproj_out(lift_unit, v)
                    lum = vmag(lu)
                    if lum > 1e-6:
                        q = 0.5 * rho * speed * speed
                        a = vadd(a, vscale(vnorm(lu), lift_per_q * q))
        return a

    t = 0.0
    p, v = pos, vel
    while t < max_time:
        r = vmag(p)
        if r <= stop_radius:
            return p, v, t
        # adaptive-ish: fine steps low down where drag and terrain matter
        step = dt if (r - body.radius) < 20000.0 else dt * 4.0
        a1 = accel(p, v)
        pm = vadd(p, vscale(v, step * 0.5))
        vm = vadd(v, vscale(a1, step * 0.5))
        a2 = accel(pm, vm)
        p = vadd(p, vscale(vm, step))
        v = vadd(v, vscale(a2, step))
        t += step
    return None


def predict_max_q(body, pos, vel, ballistic_coeff, north_axis,
                  dt=1.0, max_time=500.0):
    """Peak dynamic pressure along the coasting trajectory from here down.

    Coarse forward integration (same physics as ``propagate``); used to size
    the entry burn: burn high, before q builds, until the predicted peak is
    inside the attitude-safe envelope, then ride max-Q unpowered.
    """
    omega_vec = vscale(north_axis, body.omega)
    p, v = tuple(pos), tuple(vel)
    t = 0.0
    q_max = 0.0
    while t < max_time:
        r = vmag(p)
        alt = r - body.radius
        if alt <= 0.0:
            break
        rho = body.density(alt) if alt < body.atmosphere_depth else 0.0
        speed = vmag(v)
        q = 0.5 * rho * speed * speed
        if q > q_max:
            q_max = q
        a = vscale(p, -body.gravity_at(r) / r)
        a = vsub(a, vscale(vcross(omega_vec, v), 2.0))
        a = vsub(a, vcross(omega_vec, vcross(omega_vec, p)))
        if rho > 0.0 and speed > 0.1 and ballistic_coeff > 1e-6:
            a = vsub(a, vscale(vnorm(v),
                               rho * speed * speed / (2.0 * ballistic_coeff)))
        p = vadd(p, vadd(vscale(v, dt), vscale(a, 0.5 * dt * dt)))
        v = vadd(v, vscale(a, dt))
        t += dt
        # once past the peak and low, stop early
        if alt < 8000.0 and q < 0.7 * q_max:
            break
    return q_max


def plan_descent_impact(body, pos, vel, mass, thrust, isp, ballistic_coeff,
                        north_axis, q_limit, entry_top_alt, entry_q_max,
                        v_floor, stop_radius=None, lift_unit=None,
                        lift_per_q=0.0, dt=1.0, max_time=900.0,
                        dry_mass=None, m_target=None,
                        rearm_floor_alt=46_000.0):
    """Impact prediction that SIMULATES the planned entry-burn SCHEDULE.

    Integrates the same policy the controller flies. With ``dry_mass``
    given it models the REAL multi-bite scheduler (trigger at 1.6x floor
    on q / 1.75x on mass-shedding, cutoff at the floor or the mass-aware
    bill, re-arm above ``rearm_floor_alt``): flights 18-20 all landed
    kilometres EAST because the boostback converged a ONE-burn plan while
    the real descent bit 5-11 times -- every extra retro bite kills more
    horizontal velocity and strands the booster short. Without
    ``dry_mass`` it keeps the legacy single-burn model.

    Returns (impact_pos, impact_vel, time_of_flight, burn_dv) or None.
    """
    if stop_radius is None:
        stop_radius = body.radius
    omega_vec = vscale(north_axis, body.omega)
    mdot = thrust / (isp * G0)
    p, v, m = tuple(pos), tuple(vel), float(mass)
    t = 0.0
    mode_burn = False
    entry_done = False
    burn_dv = 0.0
    last_peek = -10.0
    has_lift = lift_unit is not None and lift_per_q > 1e-9
    multi = dry_mass is not None

    while t < max_time:
        r = vmag(p)
        alt = r - body.radius
        if r <= stop_radius:
            return p, v, t, burn_dv
        rho = body.density(alt) if alt < body.atmosphere_depth else 0.0
        speed = vmag(v)
        q = 0.5 * rho * speed * speed

        if multi:
            prop_t = max(m - dry_mass, 0.0) / 1000.0
            bill_t = 0.115 * m / 1000.0 + 2.8
            mass_high = (m_target is not None and m > m_target and
                         prop_t > bill_t + 2.5 and
                         speed > v_floor * 1.75)
        else:
            prop_t, bill_t, mass_high = 1e9, 0.0, False

        vertical = vdot(v, vnorm(p))
        if not entry_done and not mode_burn and vertical < 0.0 and \
                alt < entry_top_alt and q < entry_q_max and \
                speed > v_floor * 1.05:
            if t - last_peek > 2.0:
                last_peek = t
                trig_speed = v_floor * (1.6 if multi else 1.0)
                q_hot = predict_max_q(body, p, v, ballistic_coeff,
                                      north_axis, dt=2.0) > q_limit
                if (q_hot and speed > trig_speed) or mass_high:
                    mode_burn = True
                elif alt < (rearm_floor_alt if multi
                            else entry_top_alt * 0.45):
                    entry_done = True
        elif mode_burn:
            stop = speed <= v_floor or (multi and prop_t < bill_t)
            if not stop and t - last_peek > 2.0:
                last_peek = t
                q_ok = predict_max_q(body, p, v, ballistic_coeff,
                                     north_axis, dt=2.0) < 0.90 * q_limit
                hold = (multi and m_target is not None and
                        m > m_target + 1000.0 and
                        alt > rearm_floor_alt and prop_t > bill_t)
                stop = q_ok and not hold
            if stop:
                mode_burn = False
                # multi-bite: stay armed above the floor -- the trigger
                # above re-lights when speed rebuilds (the real re-arm)
                if not multi or alt < rearm_floor_alt or \
                        prop_t < bill_t:
                    entry_done = True

        def acc(p_, v_, m_):
            r_ = vmag(p_)
            alt_ = r_ - body.radius
            rho_ = body.density(alt_) if alt_ < body.atmosphere_depth \
                else 0.0
            sp_ = vmag(v_)
            a_ = vscale(p_, -body.gravity_at(r_) / r_)
            a_ = vsub(a_, vscale(vcross(omega_vec, v_), 2.0))
            a_ = vsub(a_, vcross(omega_vec, vcross(omega_vec, p_)))
            if rho_ > 0.0 and sp_ > 0.1 and ballistic_coeff > 1e-6:
                a_ = vsub(a_, vscale(vnorm(v_),
                                     rho_ * sp_ * sp_ /
                                     (2.0 * ballistic_coeff)))
            if has_lift and rho_ > 0.0 and sp_ > 0.1:
                lu_ = vproj_out(lift_unit, v_)
                if vmag(lu_) > 1e-6:
                    a_ = vadd(a_, vscale(vnorm(lu_),
                                         lift_per_q * 0.5 * rho_ *
                                         sp_ * sp_))
            if mode_burn and sp_ > 0.5:
                a_ = vsub(a_, vscale(vnorm(v_),
                                     thrust / max(m_, 1000.0)))
            return a_

        # RK2 midpoint, fine steps: the old Euler at 2 s was a systematic
        # ~1.5 km short bias even on the bc-MATCHED case -- the boostback
        # then converged a wrong plan and every flight landed east
        step = dt * 0.5 if alt < 25_000.0 else dt
        a1 = acc(p, v, m)
        pm = vadd(p, vscale(v, step * 0.5))
        vm = vadd(v, vscale(a1, step * 0.5))
        a2 = acc(pm, vm, m)
        p = vadd(p, vscale(vm, step))
        v = vadd(v, vscale(a2, step))
        if mode_burn and speed > 0.5:
            a_thr = thrust / max(m, 1000.0)
            m_floor = dry_mass if multi else mass * 0.35
            m = max(m - mdot * step, m_floor)
            burn_dv += a_thr * step
        t += step
    return None


def glide_brake_impact(body, pos, vel, mass, thrust, isp, ballistic_coeff,
                       north_axis, margin=1.08, gate_speed=18.0,
                       stop_radius=None, lift_unit=None, lift_per_q=0.0,
                       dt=0.6, max_time=700.0, line_thrust=None):
    """Touchdown prediction that is honest ACROSS the landing-burn ignition.

    Attempt-9 sim lesson: predicting 'lift steering continues to the ground'
    converges the wrong quantity -- the burn goes retro, the lift arc dies,
    and the closing velocity gets braked away, stranding the booster short.
    This coasts with drag+lift only down to the height where the controller
    will actually light (margin * landing_burn_height), then replaces the
    powered stretch with its braking straight line: pure-retro profile
    tracking scales the velocity vector down, so the powered path is ~a line
    along v-hat of length (v^2 - gate^2) / (2 * a_net).

    Returns (impact_pos, time_of_flight) or None.
    """
    if stop_radius is None:
        stop_radius = body.radius
    omega_vec = vscale(north_axis, body.omega)
    g_pad = body.gravity_at(stop_radius)
    has_lift = lift_unit is not None and lift_per_q > 1e-9
    p, v = tuple(pos), tuple(vel)
    t = 0.0
    last_gate = -10.0
    h_burn = None
    while t < max_time:
        r = vmag(p)
        alt = r - stop_radius
        if r <= stop_radius:
            return p, t                      # never lit: ballistic impact
        speed = vmag(v)
        vertical = vdot(v, vnorm(p))
        if vertical < 0.0 and alt < 30_000.0 and t - last_gate > 0.5:
            last_gate = t
            h_burn, _, a_net = landing_burn_height(speed, mass, thrust,
                                                   isp, g_pad)
            if math.isfinite(h_burn) and alt <= margin * h_burn:
                # the braking LINE follows the anchor the vehicle will
                # actually ride: the <58 t mission config tracks the
                # SINGLE-engine curve, ~3x longer than the 3-engine line
                # this used to assume (tens-to-200 m of terminal aim bias)
                f_line = line_thrust if line_thrust is not None else thrust
                a_prof = max(0.70 * (f_line / mass - g_pad), 0.8)
                span = max(speed * speed - gate_speed * gate_speed, 0.0)
                line = span / (2.0 * a_prof)
                p_imp = vadd(p, vscale(vnorm(v), line))
                return p_imp, t + speed / max(a_prof, 0.5)
        rho = body.density(alt) if alt < body.atmosphere_depth else 0.0
        a = vscale(p, -body.gravity_at(r) / r)
        a = vsub(a, vscale(vcross(omega_vec, v), 2.0))
        a = vsub(a, vcross(omega_vec, vcross(omega_vec, p)))
        if rho > 0.0 and speed > 0.1:
            if ballistic_coeff > 1e-6:
                a = vsub(a, vscale(vnorm(v),
                                   rho * speed * speed /
                                   (2.0 * ballistic_coeff)))
            if has_lift:
                lu = vproj_out(lift_unit, v)
                if vmag(lu) > 1e-6:
                    q = 0.5 * rho * speed * speed
                    a = vadd(a, vscale(vnorm(lu), lift_per_q * q))
        step = dt if alt < 20_000.0 else dt * 3.0
        p = vadd(p, vadd(vscale(v, step), vscale(a, 0.5 * step * step)))
        v = vadd(v, vscale(a, step))
        t += step
    return None


def estimate_ballistic_coeff(body, altitude, speed, measured_aero_accel):
    """Back out m/(Cd*A) from a measured aerodynamic deceleration.

    a_drag = rho * v^2 / (2 * BC)  ->  BC = rho * v^2 / (2 * a_drag)
    Returns None when the measurement is too weak to be meaningful.
    """
    if measured_aero_accel < 0.05 or speed < 30.0:
        return None
    rho = body.density(altitude)
    if rho <= 1e-9:
        return None
    return rho * speed * speed / (2.0 * measured_aero_accel)


# ------------------------------------------------------------- landing burn

def landing_burn_time(dv, mass, thrust, isp, g0=9.80665):
    """Burn duration for ``dv`` including mass loss (inverted rocket equation).

    t = g0*m*Isp/F * (1 - exp(-dv/(g0*Isp)))
    """
    if thrust <= 1.0 or isp <= 1.0:
        return float('inf')
    ve = isp * g0
    return (mass * ve / thrust) * (1.0 - math.exp(-dv / ve))


def landing_burn_height(speed, mass, thrust, isp, g, g0=9.80665):
    """Altitude at which a full-thrust burn arrives at zero velocity.

    Iterates because the gravity loss depends on the burn time, which depends
    on the total dv, which includes the gravity loss. Converges in 2-3 passes.
    Returns (height_m, burn_time_s, avg_net_decel).
    """
    if speed <= 0.1:
        return 0.0, 0.0, 0.0
    dv = speed
    t = 0.0
    for _ in range(6):
        t = landing_burn_time(dv, mass, thrust, isp, g0)
        if not math.isfinite(t):
            return float('inf'), float('inf'), 0.0
        new_dv = speed + g * t
        if abs(new_dv - dv) < 0.05:
            dv = new_dv
            break
        dv = new_dv
    t = landing_burn_time(dv, mass, thrust, isp, g0)
    if t <= 1e-6:
        return 0.0, 0.0, 0.0
    a_avg = dv / t                      # mass-loss-corrected average accel
    net = a_avg - g
    if net <= 0.01:
        return float('inf'), t, net
    return (speed * speed) / (2.0 * net), t, net


def landing_burn_height_aero(gbody, alt, speed, mass, thrust, isp, bc,
                             dry_mass=None, dt=0.25, g0=9.80665):
    """Braking distance with the REAL atmosphere in the loop.

    ``landing_burn_height`` models the air as a flat fraction of the
    instantaneous drag force (fly.py credited 0.35). Measured against
    telemetry that is badly wrong where it matters: on flight 32 the air
    was doing 45.6 m/s^2 against the engines' 21.2 -- 2.15x the thrust --
    and the closed-form call returned 12,819 m where the vehicle actually
    braked in 4,809 m. Flight 35 repeated it (15,562 m demanded at 608
    m/s), which forced a 16 km ignition, a 51 s burn, the trio finishing
    kilometres up, and a long single-engine coast that let the attitude
    depart to 75 deg and the lateral build to 13.9 m/s.

    Integrating instead of guessing is both more accurate AND safer: drag
    falls off as the vehicle slows, and only an integration knows by how
    much. Returns (height_m, burn_time_s, avg_net_decel).
    """
    if speed <= 0.1:
        return 0.0, 0.0, 0.0
    if thrust <= 1.0 or mass <= 0.0:
        return float('inf'), float('inf'), 0.0
    m = float(mass)
    v = float(speed)
    h = float(alt)
    t = 0.0
    drop = 0.0
    mdot = thrust / max(isp * g0, 1.0)
    floor = float(dry_mass) if dry_mass else 0.0
    for _ in range(20000):
        if v <= 0.0:
            break
        r = gbody.radius + max(h, 0.0)
        g = gbody.gravity_at(r)
        # retrograde thrust + drag both oppose the descent
        a = thrust / max(m, 1.0)
        rho = gbody.density(max(h, 0.0))
        a += rho * v * v / (2.0 * max(bc, 1.0)) if rho > 0.0 else 0.0
        net = a - g
        if net <= 0.05:
            return float('inf'), t, net
        v_next = v - net * dt
        step = max(v, 0.0) * dt - 0.5 * net * dt * dt
        if v_next < 0.0:                       # partial last step
            frac = v / (net * dt)
            step = v * frac * dt * 0.5
            v_next = 0.0
        drop += max(step, 0.0)
        h -= max(step, 0.0)
        t += dt
        if floor and m - mdot * dt < floor:    # flameout: no more braking
            return float('inf'), t, 0.0
        m -= mdot * dt
        v = v_next
        if h <= 0.0:
            break
    net_avg = (speed * speed) / (2.0 * drop) if drop > 1.0 else 0.0
    return drop, t, net_avg


def landing_throttle(speed_down, height, a_max, g, cos_tilt=1.0,
                     flare_margin=6.0, gain=1.02):
    """Physically-correct 'should-be-throttle' for a vertical decel to zero.

    a_des = v^2 / (2h)  ->  throttle = (a_des + g) / (a_max * cos_tilt)

    Note this is the (a_des+g)/a_max form, not the stopDist/h ratio the common
    hoverslam snippet uses. Both equal 1.0 exactly at the ideal burn start, but
    this one stays correct through the rest of the burn.
    """
    if a_max <= 1e-6:
        return 1.0
    h_eff = max(height - flare_margin, 1.0)
    a_des = (speed_down * speed_down) / (2.0 * h_eff)
    ct = max(0.35, cos_tilt)
    return clamp(((a_des + g) / (a_max * ct)) * gain, 0.0, 1.0)


def descent_speed_profile(height, a_net, floor=2.0, ceiling=260.0):
    """Target descent rate at a given height for a velocity-tracking burn.

    v_target = sqrt(2 * a_net * h) is the suicide-burn locus; the floor keeps
    the last few metres gentle.
    """
    if a_net <= 0.01 or height <= 0.0:
        return floor
    return clamp(math.sqrt(2.0 * a_net * max(height, 0.0)), floor, ceiling)


# -------------------------------------------------------- terminal guidance

def zem_zev(pos_err, vel, vel_target, tgo, gravity_vec):
    """Zero-Effort-Miss / Zero-Effort-Velocity optimal terminal guidance.

    Energy-optimal acceleration command that nulls both position and velocity
    error at t=tgo:

        ZEM = r_f - (r + v*tgo + 0.5*g*tgo^2)
        ZEV = v_f - (v + g*tgo)
        a   = 6/tgo^2 * ZEM - 2/tgo * ZEV

    ``pos_err`` is r_f - r (target minus current). Returns the commanded
    acceleration vector, gravity NOT included (add thrust to cancel gravity
    separately, or feed this straight to a thrust-direction solver).
    """
    tgo = max(tgo, 0.35)
    zem = vsub(pos_err, vadd(vscale(vel, tgo),
                             vscale(gravity_vec, 0.5 * tgo * tgo)))
    zev = vsub(vel_target, vadd(vel, vscale(gravity_vec, tgo)))
    return vsub(vscale(zem, 6.0 / (tgo * tgo)), vscale(zev, 2.0 / tgo))


def time_to_go(height, speed_down, a_net):
    """Time until touchdown under a constant net deceleration.

    Solves h = v*t - 0.5*a*t^2 for the positive root; falls back to the
    ballistic estimate when there is no deceleration to speak of.
    """
    if height <= 0.0:
        return 0.35
    if a_net <= 0.05:
        return max(0.35, height / max(speed_down, 1.0))
    disc = speed_down * speed_down - 2.0 * a_net * height
    if disc < 0.0:
        # cannot stop in this distance: use the time to bleed all speed
        return max(0.35, speed_down / a_net)
    return max(0.35, (speed_down - math.sqrt(disc)) / a_net)


# ------------------------------------------------------ aerodynamic steering

def aero_aim_direction(vel_surface, pos_err, aoa_limit_deg, powered=False):
    """Aim-point rotation with an angle-of-attack clamp.

    Points essentially retrograde, leaned by at most ``aoa_limit_deg``.

    SIGN, measured (attempt 9 telemetry, 42->10 km, lift 0.5-7.5 m/s^2
    consistently opposite the commanded lean): this airframe descends
    engines-first with the grid fins at the DOWNWIND end -- the fins are
    the dominant lifting surface, so the net aero path force points to the
    side the fins swing to, which is OPPOSITE the nose lean (shuttlecock).
    Unpowered therefore leans the nose TOWARD the miss vector so the fin
    force pushes the trajectory AWAY from it. Powered flight is thrust-
    dominated (5-30 m/s^2 vs a few of aero): nose toward the fix.
    """
    base = vscale(vnorm(vel_surface), -1.0)          # surface retrograde
    if vmag(pos_err) < 1e-3 or vmag(base) < 1e-9:
        return base
    lateral = vproj_out(pos_err, base)
    if vmag(lateral) < 1e-6:
        return base
    tilt = math.tan(math.radians(abs(aoa_limit_deg)))
    sign = -1.0 if powered else 1.0
    aim = vadd(base, vscale(vnorm(lateral), sign * tilt))
    return vnorm(aim)


def aoa_schedule(altitude):
    """Angle-of-attack authority as a function of altitude.

    Aggressive where there is dynamic pressure to work with -- the glide has
    to do ALL the targeting work (the landing burn only trims) -- tightening
    down low so the booster is not fighting its own attitude near the burn.
    """
    if altitude > 12000.0:
        return 14.0
    if altitude > 7000.0:
        return 9.0
    if altitude > 2000.0:
        return 6.0
    return 3.5


# ---------------------------------------------------------- engine scheduling

def classify_engines(positions, axis):
    """Split engines into (center_indices, ring_indices_by_angle).

    ``positions`` are engine positions in the vessel frame, ``axis`` is the
    vessel's thrust axis (unit). Returns the index of the most central engine
    and the ring engines sorted by azimuth, so a caller can pick diametrically
    opposed pairs.
    """
    radii = []
    for i, p in enumerate(positions):
        lateral = vproj_out(p, axis)
        radii.append((vmag(lateral), i, lateral))
    radii.sort(key=lambda t: t[0])
    center = radii[0][1]
    ring = radii[1:]
    if not ring:
        return center, []
    # build an azimuth basis from the first ring engine
    ref = vnorm(ring[0][2])
    side = vnorm(vcross(axis, ref))
    def azimuth(lat):
        return math.degrees(math.atan2(vdot(lat, side), vdot(lat, ref))) % 360.0
    ordered = sorted(((azimuth(lat), idx) for _, idx, lat in ring),
                     key=lambda t: t[0])
    return center, [idx for _, idx in ordered]


def opposed_pair(ring_indices):
    """Pick two ring engines as close to 180 degrees apart as the ring allows."""
    n = len(ring_indices)
    if n < 2:
        return list(ring_indices)
    half = n // 2
    return [ring_indices[0], ring_indices[half]]
