"""G-FOLD: fuel-optimal powered descent guidance via lossless convexification.

Implements the SOCP relaxation of the soft-landing problem from
Acikmese & Ploen 2007 / Blackmore, Acikmese & Scharf 2010 ("Lossless
Convexification of Nonconvex Control Bound and Pointing Constraints of the
Soft Landing Optimal Control Problem").

The point of using this instead of a plain hoverslam: the glide-slope cone
constraint shapes the approach into an inclined gliding corridor toward the
pad (the divert), and the solution is fuel-optimal subject to it. We fly it
as an MPC: solve, track with feedforward + PD, re-solve every couple of
seconds from the live state.

Frame: pad-centered ENU. x = east, y = north, z = up. Gravity = (0,0,-g).
All units SI (m, m/s, kg, N).

The problem solved (discretized, first-order hold on u):

    max  z_N                    (final log-mass -> min fuel)
    s.t. r_{k+1} = r_k + v_k dt + dt^2 (2 a_k + a_{k+1})/6,  a_k = u_k + g_vec
         v_{k+1} = v_k + dt (a_k + a_{k+1})/2
         z_{k+1} = z_k - dt (s_k + s_{k+1}) / (2 ve)
         ||u_k|| <= s_k                                   (SOC)
         mu1_k (1 - dz_k + dz_k^2/2) <= s_k <= mu2_k (1 - dz_k)
             where dz_k = z_k - z0_k,  z0_k = ln(m0 - alpha rho2 t_k),
             mu_i = rho_i exp(-z0_k)                      (thrust bounds)
         u_z,k >= cos(theta_tilt) s_k                     (pointing/tilt)
         ||(r_x, r_y)_k|| <= tan(theta_gs) r_z,k          (glide-slope cone)
         ||v_k|| <= v_max
         r_0, v_0, z_0 fixed;  r_N = r_f, v_N = v_f
"""

import math
import time

import numpy as np
import cvxpy as cp

G0 = 9.80665


class GfoldProblem:
    """One G-FOLD problem instance with fixed node count.

    Building the cvxpy problem is the expensive part, so we build it once with
    Parameters and re-solve with new numbers each MPC update.
    """

    def __init__(self, n_nodes=32):
        self.N = n_nodes
        N = n_nodes

        self.r = cp.Variable((N, 3))          # position ENU
        self.v = cp.Variable((N, 3))          # velocity
        self.u = cp.Variable((N, 3))          # thrust accel T/m
        self.s = cp.Variable(N)               # slack >= ||u||
        self.z = cp.Variable(N)               # ln(mass)
        # SOFT TERMINAL + SOFT CONE (2026-08-26). Hard equality at the last
        # node plus a hard glide cone made this an all-or-nothing solver:
        # flight 28 asked three times from 237/226/213 m and got
        # "infeasible" every time, so G-FOLD has essentially never flown.
        # Worse, the two gates disagreed by construction -- fly.py admits
        # lateral < 1.5*h while a 45 deg cone permits only 1.0*h, so a
        # whole admitted band was guaranteed to be rejected. Slacks make
        # the problem ALWAYS solvable and let the optimiser hand back the
        # best reachable landing instead of nothing; the penalties are set
        # so that a metre of miss outranks kilograms of fuel.
        self.e_r = cp.Variable(3)             # terminal position slack
        self.e_v = cp.Variable(3)             # terminal velocity slack
        self.e_c = cp.Variable(N, nonneg=True)  # glide-cone slack

        self.p_dt = cp.Parameter(nonneg=True)
        self.p_r0 = cp.Parameter(3)
        self.p_v0 = cp.Parameter(3)
        self.p_rf = cp.Parameter(3)
        self.p_vf = cp.Parameter(3)
        self.p_z0 = cp.Parameter()
        # per-node known acceleration: gravity PLUS the drag evaluated along
        # the previous solution. Drag-blind G-FOLD loses its whole divert to
        # aerodynamics in a dense atmosphere.
        self.p_g = cp.Parameter((N, 3))
        self.p_inv_ve = cp.Parameter(nonneg=True)       # 1/ve
        self.p_mu1 = cp.Parameter(N, nonneg=True)       # rho1 * exp(-z0_k)
        self.p_mu2 = cp.Parameter(N, nonneg=True)
        self.p_zlb = cp.Parameter(N)                    # z0_k lower bound traj
        self.p_zub = cp.Parameter(N)
        self.p_cos_tilt = cp.Parameter(nonneg=True)
        self.p_tan_gs = cp.Parameter(nonneg=True)
        self.p_vmax = cp.Parameter(nonneg=True)

        dt = self.p_dt
        cons = [
            self.r[0] == self.p_r0,
            self.v[0] == self.p_v0,
            self.z[0] == self.p_z0,
            self.r[N - 1] == self.p_rf + self.e_r,
            self.v[N - 1] == self.p_vf + self.e_v,
        ]
        for k in range(N - 1):
            ak = self.u[k] + self.p_g[k]
            ak1 = self.u[k + 1] + self.p_g[k + 1]
            cons += [
                self.v[k + 1] == self.v[k] + dt * (ak + ak1) / 2.0,
                self.r[k + 1] == self.r[k] + dt * self.v[k]
                + dt * dt * (2.0 * ak + ak1) / 6.0,
                self.z[k + 1] == self.z[k]
                - dt * (self.s[k] + self.s[k + 1]) / 2.0 * self.p_inv_ve,
            ]
        dz = self.z - self.p_zlb
        cons += [
            cp.norm(self.u, axis=1) <= self.s,
            # convexified thrust bounds (Taylor of rho*exp(-z) about z0_k)
            self.s >= cp.multiply(self.p_mu1,
                                  1.0 - dz + 0.5 * cp.square(dz)),
            self.s <= cp.multiply(self.p_mu2, 1.0 - dz),
            self.z >= self.p_zlb,
            self.z <= self.p_zub,
            # thrust pointing: mostly-up thrust, bounded tilt
            self.u[:, 2] >= self.p_cos_tilt * self.s,
            # glide-slope cone about the landing point
            cp.norm(self.r[:, 0:2] - cp.reshape(self.p_rf[0:2], (1, 2),
                                                order='C'),
                    axis=1)
            <= self.p_tan_gs * (self.r[:, 2] - self.p_rf[2]) + 1e-3
            + self.e_c,
            cp.norm(self.v, axis=1) <= self.p_vmax,
        ]
        # objective: burn little, but land ON the pad first. z is ln(mass),
        # so 2 t of propellant is worth ~0.045 -- the 0.05/m and 0.10/(m/s)
        # weights therefore make a 1 m miss cost more than a tonne of fuel,
        # and the cone slack is charged lightly so a start outside the cone
        # flies back INTO it instead of failing.
        self.problem = cp.Problem(cp.Maximize(
            self.z[N - 1]
            - 0.05 * cp.norm(self.e_r)
            - 0.10 * cp.norm(self.e_v)
            - 0.002 * cp.sum(self.e_c)), cons)

    def solve(self, tf, r0, v0, m0, rf, vf, g, rho1, rho2, isp,
              tilt_max_deg, glide_slope_deg, v_max):
        """Fill parameters and solve for one time-of-flight. Returns dict or None."""
        N = self.N
        dt = tf / (N - 1)
        tgrid = np.arange(N) * dt
        ve = isp * G0
        alpha = 1.0 / ve

        m_lb = m0 - alpha * rho2 * tgrid          # burning flat-out
        m_ub = m0 - alpha * rho1 * tgrid          # burning at floor
        if m_lb[-1] <= 0:
            return None
        z_lb = np.log(np.maximum(m_lb, 1.0))
        z_ub = np.log(np.maximum(m_ub, 1.0))

        self.p_dt.value = dt
        self.p_r0.value = np.asarray(r0, dtype=float)
        self.p_v0.value = np.asarray(v0, dtype=float)
        self.p_rf.value = np.asarray(rf, dtype=float)
        self.p_vf.value = np.asarray(vf, dtype=float)
        self.p_z0.value = math.log(m0)
        g_arr = np.asarray(g, dtype=float)
        if g_arr.shape == (3,):
            g_arr = np.tile(g_arr.reshape(1, 3), (N, 1))
        self.p_g.value = g_arr
        self.p_inv_ve.value = 1.0 / ve
        self.p_mu1.value = rho1 * np.exp(-z_lb)
        self.p_mu2.value = rho2 * np.exp(-z_lb)
        self.p_zlb.value = z_lb
        self.p_zub.value = z_ub
        self.p_cos_tilt.value = math.cos(math.radians(tilt_max_deg))
        self.p_tan_gs.value = math.tan(math.radians(glide_slope_deg))
        self.p_vmax.value = v_max

        try:
            self.problem.solve(solver=cp.CLARABEL, ignore_dpp=True)
        except (cp.SolverError, Exception):
            return None
        if self.problem.status not in ('optimal', 'optimal_inaccurate'):
            return None

        m_final = math.exp(float(self.z.value[N - 1]))
        return {
            'tf': tf,
            't': tgrid,
            'r': np.array(self.r.value),
            'v': np.array(self.v.value),
            'u': np.array(self.u.value),
            'sigma': np.array(self.s.value),
            'mass': np.exp(np.array(self.z.value)),
            'fuel_used': m0 - m_final,
            'miss': float(np.linalg.norm(self.e_r.value)),
            'v_miss': float(np.linalg.norm(self.e_v.value)),
            'cone': float(np.sum(self.e_c.value)),
            'status': self.problem.status,
        }


class GfoldGuidance:
    """Time-of-flight search + trajectory storage + tracking interpolation.

    ``drag_fn(r_enu, v_enu, mass) -> accel3`` makes the solve drag-aware:
    each solve is repeated once with the drag evaluated along the previous
    solution folded into the per-node known acceleration. In a dense
    atmosphere a drag-blind solution loses its whole divert to aerodynamics.
    """

    def __init__(self, rho1, rho2, isp, tilt_max_deg=27.0,
                 glide_slope_deg=35.0, v_max=280.0, n_nodes=32,
                 drag_fn=None):
        self.rho1 = rho1
        self.rho2 = rho2
        self.isp = isp
        self.tilt_max_deg = tilt_max_deg
        self.glide_slope_deg = glide_slope_deg
        self.v_max = v_max
        self.drag_fn = drag_fn
        self.prob = GfoldProblem(n_nodes)
        self.solution = None
        self.t_anchor = None          # wall/sim time corresponding to t=0

    # ------------------------------------------------------------- solving

    def _solve_one(self, tf, state):
        r0, v0, m0, rf, vf, g = state
        sol = self.prob.solve(tf, r0, v0, m0, rf, vf, g,
                              self.rho1, self.rho2, self.isp,
                              self.tilt_max_deg, self.glide_slope_deg,
                              self.v_max)
        if sol is None or self.drag_fn is None:
            return sol
        # drag iteration: evaluate aero along the solution, re-solve with it
        N = self.prob.N
        g_arr = np.tile(np.asarray(g, dtype=float).reshape(1, 3), (N, 1))
        for k in range(N):
            try:
                g_arr[k] += np.asarray(
                    self.drag_fn(sol['r'][k], sol['v'][k], sol['mass'][k]),
                    dtype=float)
            except Exception:
                pass
        sol2 = self.prob.solve(tf, r0, v0, m0, rf, vf, g_arr,
                               self.rho1, self.rho2, self.isp,
                               self.tilt_max_deg, self.glide_slope_deg,
                               self.v_max)
        return sol2 if sol2 is not None else sol

    def tf_bounds(self, r0, v0, m0, g_mag):
        """Physical bracket for time of flight.

        The old bracket mixed two unrelated times (speed/a_net and the
        from-rest fall time) and took the max, which for a booster already
        descending fast pushed t_min ABOVE the natural arrival time -- the
        grid then started past the feasible window. Anchor on the actual
        braking solution instead: from height h falling at vz, a constant
        net decel a_net arrests at t = (vz + sqrt(vz^2 + 2*a_net*h))/a_net.
        """
        height = max(float(r0[2]), 5.0)
        vz = max(-float(v0[2]), 0.0)              # descent rate, m/s
        vlat = float(np.linalg.norm(np.asarray(v0)[0:2]))
        lat = float(np.linalg.norm(np.asarray(r0)[0:2]))
        a_max = self.rho2 / m0
        a_net = max(a_max - g_mag, 0.5)
        t_ref = (vz + math.sqrt(vz * vz + 2.0 * a_net * height)) / a_net
        # a lateral leg cannot be flown faster than the tilt allows
        a_lat = max(a_max * math.sin(math.radians(self.tilt_max_deg)), 0.5)
        t_lat = 2.0 * math.sqrt(max(lat, 1.0) / a_lat) + vlat / a_lat
        t_min = max(0.6 * t_ref, 3.0)
        t_max = max(2.5 * t_ref, t_lat * 1.3, t_min + 8.0)
        return t_min, t_max

    def solve_initial(self, r0, v0, m0, rf, vf, g, now, coarse=7, refine=2):
        """Coarse grid + local refinement over tf. Returns solution or None."""
        g_mag = abs(float(g[2]))
        t_lo, t_hi = self.tf_bounds(np.asarray(r0) - np.asarray(rf),
                                    v0, m0, g_mag)
        state = (r0, v0, m0, rf, vf, g)

        # Rank by a COMPOSITE cost, not fuel alone: with soft terminals a
        # solve always returns something, so "cheapest" would happily pick
        # a trajectory that saves propellant by missing the pad. Precision
        # first, then fuel -- same weights as the objective.
        def cost(sol):
            return (sol['fuel_used'] / max(m0, 1.0)
                    + 0.05 * sol['miss'] + 0.10 * sol['v_miss']
                    + 0.002 * sol['cone'])

        best = None
        grid = np.linspace(t_lo, t_hi, coarse)
        for tf in grid:
            sol = self._solve_one(float(tf), state)
            if sol and (best is None or cost(sol) < cost(best)):
                best = sol
        if best is None:
            return None
        # golden-section refinement around the winner (the old code probed
        # +-step blindly and halved regardless of what it learned)
        span = (t_hi - t_lo) / max(coarse - 1, 1)
        a, b = best['tf'] - span, best['tf'] + span
        phi = 0.6180339887
        for _ in range(max(refine, 1) * 2):
            if b - a < 0.4:
                break
            c1 = b - phi * (b - a)
            c2 = a + phi * (b - a)
            s1 = self._solve_one(float(max(c1, 1.0)), state)
            s2 = self._solve_one(float(max(c2, 1.0)), state)
            k1 = cost(s1) if s1 else float('inf')
            k2 = cost(s2) if s2 else float('inf')
            for cand in (s1, s2):
                if cand and cost(cand) < cost(best):
                    best = cand
            if k1 <= k2:
                b = c2
            else:
                a = c1
        self.solution = best
        self.t_anchor = now
        return best

    def resolve(self, r0, v0, m0, rf, vf, g, now):
        """MPC update: re-solve with remaining time of flight.

        A shrinking-horizon re-solve can go infeasible when the tracked state
        has drifted off the cone; falling back to a fresh time-of-flight search
        re-anchors guidance instead of flying a stale reference.
        """
        if self.solution is None:
            return self.solve_initial(r0, v0, m0, rf, vf, g, now)
        elapsed = now - self.t_anchor
        tf_rem = self.solution['tf'] - elapsed
        if tf_rem < 3.0:
            return self.solution
        state = (r0, v0, m0, rf, vf, g)
        sol = self._solve_one(float(tf_rem), state)
        if sol is None:
            fresh = self.solve_initial(r0, v0, m0, rf, vf, g, now,
                                       coarse=5, refine=1)
            return fresh if fresh is not None else self.solution
        self.solution = sol
        self.t_anchor = now
        return sol

    # ------------------------------------------------------------ tracking

    def reference(self, now, alt=None):
        """Interpolated (r*, v*, u*) along the plan. None when expired.

        ALTITUDE-INDEXED when ``alt`` is given (flight 41). Indexing by wall
        time assumes the vehicle is where the plan says at that instant, but
        the plan is born stale: the state snapshot is taken, the SOCP solves
        asynchronously for ~1 s, and the booster falls ~30 m in the meantime.
        Flight 41 tracked its command to 0-1 deg the whole way and still
        touched down at 10.3 m/s because it reached the ground 3.9 s BEFORE
        the plan expected -- it was always lower than the reference, so the
        commands it obeyed were the ones meant for a higher, slower vehicle.
        Height is the honest independent variable for a landing: look up
        where the plan wanted to BE at this altitude, not at this clock.
        """
        if self.solution is None:
            return None
        sol = self.solution
        if alt is not None:
            z = np.asarray(sol['r'])[:, 2]
            # the plan descends, so z is monotonically decreasing: walk it
            k = int(np.argmin(np.abs(z - alt)))
            if 0 < k < len(z) - 1:
                lo = k if z[k] >= alt else k - 1
            else:
                lo = max(0, min(k, len(z) - 2))
            span = z[lo] - z[lo + 1]
            f = 0.0 if abs(span) < 1e-9 else (z[lo] - alt) / span
            f = float(min(max(f, 0.0), 1.0))
            r = sol['r'][lo] * (1 - f) + sol['r'][lo + 1] * f
            v = sol['v'][lo] * (1 - f) + sol['v'][lo + 1] * f
            u = sol['u'][lo] * (1 - f) + sol['u'][lo + 1] * f
            return r, v, u
        t = now - self.t_anchor
        sol = self.solution
        if t >= sol['tf']:
            return None
        tg = sol['t']
        i = int(np.searchsorted(tg, t, side='right')) - 1
        i = max(0, min(i, len(tg) - 2))
        f = (t - tg[i]) / max(tg[i + 1] - tg[i], 1e-9)
        r = sol['r'][i] * (1 - f) + sol['r'][i + 1] * f
        v = sol['v'][i] * (1 - f) + sol['v'][i + 1] * f
        u = sol['u'][i] * (1 - f) + sol['u'][i + 1] * f
        return r, v, u

    def command(self, r_now, v_now, now, kp=0.16, kd=0.9, alt=None):
        """Feedforward + PD tracking command: thrust acceleration vector (ENU).

        Falls back to None when the reference is exhausted (caller hands off
        to terminal guidance).
        """
        # altitude-indexed when the caller supplies it (see reference())
        ref = self.reference(now, alt=alt)
        if ref is None:
            return None
        r_ref, v_ref, u_ref = ref
        err_r = r_ref - np.asarray(r_now)
        err_v = v_ref - np.asarray(v_now)
        return u_ref + kp * err_r + kd * err_v

    def time_remaining(self, now):
        if self.solution is None:
            return 0.0
        return max(0.0, self.solution['tf'] - (now - self.t_anchor))
