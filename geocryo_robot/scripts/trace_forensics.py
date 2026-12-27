"""
Trace-level checks of the closed-loop plant, run BEFORE any full benchmark regeneration.

Closed-loop traces of Regime 1 scenario 26 and Regime 2 scenario 32 (sensor-noise seed 7) for the 9 controllers plus the
shallow-reference adaptive runs, checked step by step (check ids as printed):

  A1  Scenario 32, controllers 3a / 4 / 7 : longest emergency-fallback streak < 15 steps and fallback_frac < 0.10
  A2  Scenario 26, every run              : on every v_floor_hit step |a_x(d'Alembert) - a_x(kinematic)| < 0.05 m/s^2, and no
                                            single-step change of the passive drum drag > 500 N at standstill
  A3  both scenarios, every run           : face depth of both drums == 0 whenever depth_m == 0, and no step at standstill
                                            with the boom retracted
  A4  Scenario 32, every run              : travel < 2.00 m (A4a) and the rear drum never meets the cobble (A4c).
                                            max(v_x) / v_cmd (A4b) is INFO, not a gate, on runs whose front drum cuts the
                                            cobble; on a run without cobble contact the limit 1.25 still applies
  A5  preview                             : outcome table, fixed_conservative vs shallow-reference 3c / 4 / 7

a_x(d'Alembert) is recovered inside the rover model from the pitching moment actually applied; a_x(kinematic) is differenced
here from the logged v_x(t), so the A2 comparison is between two independent routes. Standstill is v_x < 5 mm/s
(rover_dynamics.V_STANDSTILL), which is stricter than v_x == 0.

A4b on cobble-impact runs: the cobble loads the front drum only, the opposing horizontal drum forces no longer cancel and
the rover is pulled forward. That surge is a result of the plant, not a trace artefact, and it is not clamped. The INFO
rows also give the largest speed ratio more than 1 s away from the cobble contact, so a surge with another cause stays
visible.

Each scenario is simulated alone (batch size 1); its sensor-noise realisation therefore differs from the one the same
scenario gets inside the 50-scenario benchmark batch. --full-batch reproduces the benchmark episode. The 24 closed-loop runs
take about 4 min with --jobs 6 on a 12-thread laptop CPU (about 0.1-0.2 s per control step: plant and observer each integrate
the rover in sub-steps of at most 2 ms, and the plant re-evaluates the cut depths, FEE resultants and drum motor at every
sub-step).

    python3 scripts/trace_forensics.py [--full-batch] [--jobs N]        exit code 1 if any check fails
"""
import argparse
import datetime
import json
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(ROOT))
sys.path.insert(0, HERE)

OUT = os.path.join(ROOT, "benchmarks", "results", "trace_forensics.json")
SEED = 7
SCENARIO = {1: 26, 2: 32}
STATUS = {True: "PASS", False: "FAIL", None: "INFO"}
SHALLOW_KEYS = ("mhe_p_cobble_guard", "mhe_qpcbf", "mpc_n5")                  # 3c, 4, 7
A1_KEYS = ("mhe_qpcbf_no_contact", "mhe_qpcbf", "mpc_n5")                     # 3a, 4, 7
LIMITS = {"A1_max_consecutive": 15, "A1_fallback_frac": 0.10, "A2_accel_m_s2": 0.05, "A2_drag_jump_N": 500.0,
          "A4_travel_m": 2.00, "A4_overspeed": 1.25}
COBBLE_WINDOW_S = 1.0                                                         # A4b diagnostic, either side of the contact


def _run(job):
    """One closed-loop trace (worker process)."""
    regime, key, depth_ref, full_batch = job
    import torch
    torch.set_num_threads(1)
    import run_optionb_benchmark as ob
    sm, ref = ob.strength()
    sc = ob.scenarios(regime)
    i = SCENARIO[regime]
    if not full_batch:
        sc, i = [sc[i]], 0
    r = ob.evaluate(sc, key, regime, SEED, sm, ref, trace_env=i, depth_ref=depth_ref)
    return analyse(r["trace"], regime, key, depth_ref)


def analyse(tr, regime, key, depth_ref):
    import numpy as np
    from geocryo_robot.physics import rover_dynamics as rd
    a = {k: np.asarray(v, float) for k, v in tr.items() if isinstance(v, list) and v and v[0] is not None}
    dt, vc = tr["dt_s"], tr["v_cmd_m_s"]
    v, depth = a["v_act_m_s"], a["depth_m"]
    v_prev = np.concatenate([[vc], v[:-1]])                                    # the episode starts at cruise
    floor = a["v_floor_hit"] > 0
    da = np.abs(a["a_x_dalembert_m_s2"] - (v - v_prev) / dt)
    drag = a["F_drag_x_N"]
    jump = np.abs(np.diff(np.concatenate([[0.0], drag])))
    still, still_prev = v < rd.V_STANDSTILL, v_prev < rd.V_STANDSTILL
    retr = depth <= 0.0
    face = np.maximum(a["face_depth_drum1_m"], a["face_depth_drum2_m"])
    lift = a["wheel_liftoff"] > 0
    onset = lift & ~np.concatenate([[False], lift[:-1]])
    m = tr["episode_metrics"]
    hit = (a["cobble_hit"] > 0) | (a["cobble_hit_drum2"] > 0)
    w = int(round(COBBLE_WINDOW_S / dt))
    near = np.convolve(hit.astype(float), np.ones(2 * w + 1))[w:w + len(hit)] > 0.5
    away = v[~near]
    return {
        "regime": regime, "controller": key, "depth_ref": depth_ref, "n_steps": len(v), "v_cmd_m_s": vc,
        "max_consecutive_infeasible_steps": int(m["fallback_max_consecutive_steps"]), "fallback_frac": m["fallback_frac"],
        "solver_failure_steps": int(m["solver_failure_steps"]),
        "v_floor_steps": int(floor.sum()),
        "max_dalembert_vs_kinematic_m_s2_on_floor": float(da[floor].max()) if floor.any() else 0.0,
        "max_dalembert_vs_kinematic_m_s2_all_steps": float(da.max()),
        "max_drag_jump_at_standstill_N": float(jump[still & still_prev].max()) if (still & still_prev).any() else 0.0,
        "max_drag_jump_any_step_N": float(jump.max()),
        "drag_spikes_at_standstill": int((jump[still & still_prev] > LIMITS["A2_drag_jump_N"]).sum()),
        "retracted_steps": int(retr.sum()), "max_face_depth_retracted_m": float(face[retr].max()) if retr.any() else 0.0,
        "retracted_deadlock_steps": int((still & retr).sum()), "standstill_steps": int(still.sum()),
        "travel_m": float(m["distance_m"]), "v_x_max_m_s": float(v.max()), "overspeed_ratio": float(v.max() / vc),
        "overspeed_steps": int((v > LIMITS["A4_overspeed"] * vc).sum()),
        "overspeed_steps_drum1_in_cobble": int(((v > LIMITS["A4_overspeed"] * vc) & (a["cobble_hit"] > 0)).sum()),
        "cobble_contact_steps": int(hit.sum()),
        "overspeed_ratio_away_from_cobble": float(away.max() / vc) if away.size else None,
        "overspeed_steps_away_from_cobble": int((away > LIMITS["A4_overspeed"] * vc).sum()),
        "drum2_cobble_hits": int(a["cobble_hit_drum2"].sum()), "immobilised": bool(m["immobilised"] > 0.5),
        "liftoff_steps": int(m["liftoff_steps"]), "liftoff_onsets": int(onset.sum()),
        "liftoff_onsets_at_v_floor": int((onset & floor).sum()), "stall_steps": int(m["stall_steps"]),
        "T_s_max_K": m["T_s_max_K"], "overtemp_steps": int(m["overtemp_steps"]),
        "regolith_rate_g_s": m["regolith_rate_g_s"], "success": bool(m["success"] > 0.5),
        "observer_rmse_N": m["N_obs_rmse_grounded_N"],
        "true_barrier_violation_steps": int(m["true_contact_violation_steps"]),
    }


def scorecard(rows):
    """[{check id, description, run name, measured, limit, pass}]; pass is None for an informational row."""
    name = lambda r: r["controller"] + (" [shallow]" if r["depth_ref"] == "shallow" else "")
    L, out = LIMITS, []
    add = lambda cid, what, r, val, lim, ok: out.append(
        {"check": cid, "what": what, "regime": r["regime"], "scenario": SCENARIO[r["regime"]], "run": name(r),
         "measured": val, "limit": lim, "pass": None if ok is None else bool(ok)})
    for r in rows:
        if r["regime"] == 2 and r["controller"] in A1_KEYS:
            x = r["max_consecutive_infeasible_steps"]
            add("A1a", "max consecutive infeasible steps", r, x, f"< {L['A1_max_consecutive']}", x < L["A1_max_consecutive"])
            x = r["fallback_frac"]
            add("A1b", "fallback_frac", r, round(x, 4), f"< {L['A1_fallback_frac']}", x < L["A1_fallback_frac"])
        if r["regime"] == 1:
            x = r["max_dalembert_vs_kinematic_m_s2_on_floor"]
            add("A2a", f"|a_dAlembert - a_kin| on {r['v_floor_steps']} v-floor steps (m/s^2)", r, float(f"{x:.2e}"),
                f"< {L['A2_accel_m_s2']}", x < L["A2_accel_m_s2"])
            x = r["drag_spikes_at_standstill"]
            add("A2b", "drag jumps > 500 N at standstill", r, x, "== 0", x == 0)
        x = r["max_face_depth_retracted_m"]
        add("A3a", f"max face depth on {r['retracted_steps']} retracted steps (m)", r, x, "== 0", x == 0.0)
        x = r["retracted_deadlock_steps"]
        add("A3b", "standstill steps with the boom retracted", r, x, "== 0", x == 0)
        if r["regime"] == 2:
            x = r["travel_m"]
            add("A4a", "travel (m)", r, round(x, 3), f"< {L['A4_travel_m']:.2f}", x < L["A4_travel_m"])
            x = r["overspeed_ratio"]
            if r["cobble_contact_steps"] > 0:
                add("A4b", "max(v_x) / v_cmd, cobble-impact run", r, round(x, 3),
                    f"info; {r['overspeed_ratio_away_from_cobble']:.2f} away from cobble", None)
            else:
                add("A4b", "max(v_x) / v_cmd, no cobble contact", r, round(x, 3), f"<= {L['A4_overspeed']}",
                    x <= L["A4_overspeed"])
            x = r["drum2_cobble_hits"]
            add("A4c", "rear-drum cobble steps", r, x, "== 0", x == 0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-batch", action="store_true", help="simulate the whole 50-scenario batch (benchmark episode)")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import run_optionb_benchmark as ob
    jobs = [(reg, k, "nominal", a.full_batch) for reg in (2, 1) for k in ob.KEYS]
    jobs += [(reg, k, "shallow", a.full_batch) for reg in (2, 1) for k in SHALLOW_KEYS]
    jobs.sort(key=lambda j: (j[1] != "mpc_n5", -j[0]))                         # longest first
    with mp.get_context("spawn").Pool(a.jobs) as pool:
        rows = pool.map(_run, jobs, chunksize=1)
    order = {k: i for i, k in enumerate(ob.KEYS)}
    rows.sort(key=lambda r: (r["regime"], r["depth_ref"] != "nominal", order[r["controller"]]))
    checks = scorecard(rows)
    print("=" * 118)
    print(f"TRACE-FORENSICS SCORECARD   R1 scenario {SCENARIO[1]}, R2 scenario {SCENARIO[2]}, noise seed {SEED}, "
          f"{'full 50-scenario batch' if a.full_batch else 'single-scenario batch'}")
    print("=" * 118)
    for c in checks:
        print(f"{STATUS[c['pass']]}  {c['check']}  R{c['regime']} #{c['scenario']}  {c['run']:30s} "
              f"{c['what']:52s} {c['measured']!s:>10}  ({c['limit']})")
    print("-" * 118)
    summary = {}
    for c in checks:
        s = summary.setdefault(c["check"], [0, 0, 0])                             # passed, gated, informational
        if c["pass"] is None:
            s[2] += 1
        else:
            s[0] += int(c["pass"]); s[1] += 1
    print("SUMMARY  " + "   ".join(
        f"{k} " + (f"{p}/{n} {'PASS' if p == n else 'FAIL'}" if n else "") + (f"{' + ' if n else ''}{i} INFO" if i else "")
        for k, (p, n, i) in sorted(summary.items())))
    print("-" * 118)
    print("A5 PREVIEW (and all other runs)")
    hdr = (f"{'run':34s}{'liftoff':>8}{'stall':>7}{'T_s,max':>9}{'overT':>6}{'regolith':>10}{'travel':>8}{'v_max/v':>9}"
           f"{'overspd':>8}{'standst':>8}{'fallb%':>8}{'immob':>6}{'succ':>6}")
    for reg in (1, 2):
        print(f"Regime {reg}, scenario {SCENARIO[reg]}\n{hdr}")
        for r in rows:
            if r["regime"] == reg:
                nm = r["controller"] + (" [shallow]" if r["depth_ref"] == "shallow" else "")
                print(f"{nm:34s}{r['liftoff_steps']:8d}{r['stall_steps']:7d}{r['T_s_max_K']:9.1f}{r['overtemp_steps']:6d}"
                      f"{r['regolith_rate_g_s']:10.1f}{r['travel_m']:8.2f}{r['overspeed_ratio']:9.2f}{r['overspeed_steps']:8d}"
                      f"{r['standstill_steps']:8d}{100 * r['fallback_frac']:8.1f}{str(r['immobilised'])[0]:>6}"
                      f"{str(r['success'])[0]:>6}")
    failed = [c for c in checks if c["pass"] is False]
    ok = not failed
    print(f"MPC solver failures (retract plan applied, not part of fallback_frac): "
          f"{sum(r['solver_failure_steps'] for r in rows)} step(s) over all runs")
    wall = time.time() - t0
    with open(OUT, "w") as f:
        json.dump({"generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "option_b_phase": "4",
                   "noise_seed": SEED, "scenarios": {str(k): v for k, v in SCENARIO.items()}, "full_batch": a.full_batch,
                   "limits": LIMITS, "all_pass": ok, "summary": {k: {"pass": p, "n": n, "info": i} for k, (p, n, i) in summary.items()},
                   "checks": checks, "runs": rows, "runtime_s": wall}, f, indent=1)
    print("-" * 118)
    print(f"GATE {'GREEN: every gated check passed' if ok else 'RED: ' + str(len(failed)) + ' check(s) failed'}"
          f"   ({wall:.1f} s)   wrote {OUT}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
