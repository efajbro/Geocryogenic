"""
Manuscript figures of the deterministic controller benchmark (no learned policy, no legacy benchmark data).

Reads ONLY benchmarks/results/*.json and the MuJoCo renders in paper/figures/:
  calibration_report.json, longfox_crosscheck.json     -> fig2_empirical_calibration.pdf  (unchanged calibration data)
  identifiability_fim.json (canonical 2.0 s lag cases) -> fig3_fim_crlb_observability.pdf
  optionb_benchmark.json, optionb_benchmark_draw2.json -> fig4_optionb_controllers.pdf
  optionb_fig5_trace.json                              -> fig5_cobble_trace.pdf
  multibody_crosscheck.json + fig_multibody_render_*   -> fig6_multibody_crossval.pdf
  optionb_scale_transfer_sensitivity.json              -> fig7_scale_transfer.pdf
  shallow_start_governor.json                           -> fig8_phase_map.pdf
Fig. 1 is drawn in TikZ in paper/main.tex.

Usage: python3 scripts/generate_optionb_figures.py [fig2 fig3 ...]
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import generate_paper_figures as gpf          # shared style (rcParams, palette, save) and the calibration figure

OI, load, save, OUT = gpf.OI, gpf.load, gpf.save, gpf.OUT

# fixed neutral order, label and style for the nine deterministic controllers (same keys as the JSONs)
ORDER = ["fixed_conservative", "pid_baseline", "mhe_qpcbf_no_contact", "continuous_mhe_p", "mhe_p_cobble_guard",
         "mhe_qpcbf", "true_state_qpcbf", "full_state_rule", "mpc_n5"]
SHORT = {"fixed_conservative": "1 Fixed", "pid_baseline": "2 PID", "mhe_qpcbf_no_contact": "3a QP-CBF, no contact",
         "continuous_mhe_p": "3b MHE-P", "mhe_p_cobble_guard": "3c MHE-P + guard", "mhe_qpcbf": "4 QP-CBF",
         "true_state_qpcbf": "5 True-state QP-CBF", "full_state_rule": "6 Full-state rule", "mpc_n5": "7 MPC"}
COL = {"fixed_conservative": OI["black"], "pid_baseline": OI["orange"], "mhe_qpcbf_no_contact": "#9E9E9E",
       "continuous_mhe_p": "#8C564B", "mhe_p_cobble_guard": OI["purple"], "mhe_qpcbf": OI["blue"],
       "true_state_qpcbf": OI["green"], "full_state_rule": OI["sky"], "mpc_n5": OI["verm"]}


def fig2():
    gpf.fig2()


# controller class -> colour of the bar charts (identity is carried by the row labels, the colour only marks the class)
CLASS = {"fixed_conservative": OI["black"], "true_state_qpcbf": OI["green"], "full_state_rule": OI["green"]}
CLASS_COL = lambda k: CLASS.get(k, OI["blue"])


# ---------------------------------------------------------------------------
def fig3():
    """Canonical float64 FIM: benchmark plant, 2001-angle failure-plane grid, 2.0 s lag, installed sensors."""
    fim = load("identifiability_fim.json")
    C, num = fim["cases"], fim["numerics"]
    assert num["beta_grid_size"] == 2001 and "float64" in num["dtype"]
    inst = lambda p, k: C[p]["installed"][k]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.4, 2.9), gridspec_kw=dict(width_ratios=[1, 1.15, 0.95]))
    idx = np.arange(1, 4)
    floor = 1e-6
    for off, (p, k), col, lab in ((-0.27, ("dwell_3s", "single_depth"), OI["orange"], "single, 3 s"),
                                  (0.0, ("pulse_0p15s", "multi_depth"), OI["sky"], "multi, 0.15 s"),
                                  (0.27, ("dwell_3s", "multi_depth"), OI["blue"], "multi, 3 s")):
        d = inst(p, k)
        ev = np.maximum(np.array(d["eigenvalues_descending"]), floor)
        a.bar(idx + off, ev, width=0.25, color=col, log=True, label=f"{lab} (rank {d['rank']})")
        if d["rank"] < 3:
            a.text(3 + off, floor * 1.6, "0", ha="center", va="bottom", fontsize=7)
    a.set_xticks(idx)
    a.set_xticklabels([r"$\lambda_1$", r"$\lambda_2$", r"$\lambda_3$"])
    a.set_ylabel("Eigenvalue of effective FIM")
    a.set_ylim(floor, 1e8)
    a.set_title("(a) FIM spectrum (2.0 s lag)", loc="left")
    a.legend(frameon=False, loc="upper right", fontsize=6.5)

    names = [r"$c$", r"$\phi$", r"$w_i$"]
    x = np.arange(3)
    for off, p, col, lab in ((-0.18, "pulse_0p15s", OI["sky"], "0.15 s pulse"), (0.18, "dwell_3s", OI["blue"], "3 s dwell")):
        r = np.array(inst(p, "multi_depth")["crlb_relative_pct"], dtype=float)
        b.bar(x + off, r, width=0.34, color=col, label=lab, log=True)
        for i, v in enumerate(r):
            b.annotate(f"{v:.0f}", (x[i] + off, v), textcoords="offset points", xytext=(0, 2), ha="center", fontsize=7)
    b.axhline(30.0, color="0.3", lw=0.8, ls="--")
    b.text(2.46, 30.0, "30 %", fontsize=6.5, va="center", ha="left",
           bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"), zorder=5)
    b.set_xlim(-0.5, 2.95)
    b.set_xticks(x)
    b.set_xticklabels(names)
    b.set_ylabel(r"CRLB $\sigma_\theta/\theta_{\mathrm{nom}}$ (%)")
    b.set_ylim(10, 2e5)
    b.set_title("(b) CRLB, multi-depth", loc="left")
    b.legend(frameon=False, loc="upper right", fontsize=6.5)

    lab, val = [], []
    for p, pl in (("pulse_0p15s", "0.15 s"), ("dwell_3s", "3 s")):
        for k, kl in (("single_depth", "single"), ("multi_depth", "multi")):
            lab.append(f"{kl}, {pl}")
            val.append(inst(p, k)["numerics"]["max_rel_diff_h_vs_half_h"])
    y = np.arange(len(val))[::-1]
    c.barh(y, val, color=OI["blue"], height=0.55, log=True)
    for yi, v in zip(y, val):
        c.text(v * 1.3, yi, f"{v:.1e}", va="center", fontsize=6.5)
    c.set_yticks(y)
    c.set_yticklabels(lab, fontsize=7)
    c.set_xlim(1e-9, 1e-4)
    c.set_xlabel(r"max rel. change, $h$ vs $h/2$")
    c.set_title("(c) Step-size convergence", loc="left")
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig3_fim_crlb_observability.pdf")


# ---------------------------------------------------------------------------
def fig4():
    """primary draw (bars, 5 noise seeds) and the second scenario draw (open diamonds, noise seed 7)"""
    B, D = load("optionb_benchmark.json"), load("optionb_benchmark_draw2.json")
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 4.3), gridspec_kw=dict(width_ratios=[1, 1, 1, 0.95]))
    y = np.arange(len(ORDER))[::-1]
    dia = dict(marker="D", ms=3.6, mfc="white", mec=OI["verm"], mew=0.9, ls="none", zorder=4)
    for row, reg in enumerate(("1", "2")):
        C, C2 = B["regimes"][reg]["controllers"], D["regimes"][reg]["controllers"]
        cols = [CLASS_COL(k) for k in ORDER]
        a, b, c, d = axes[row]
        succ = [C[k]["success_rate_pct"] for k in ORDER]
        a.barh(y, succ, color=cols, height=0.62)
        a.plot([C2[k]["success_rate_pct"] for k in ORDER], y, **dia)
        for yi, k, v in zip(y, ORDER, succ):
            a.text(max(v, C2[k]["success_rate_pct"]) + 5, yi, f"{v:.1f}", va="center", fontsize=6.5)
        a.set_xlim(-3, 135)
        a.set_xticks([0, 50, 100])
        a.set_xlabel("Strict success (%)")
        lift = [100.0 - C[k]["liftoff_free_pct"] for k in ORDER]
        l2 = [100.0 - C2[k]["liftoff_free_pct"] for k in ORDER]
        b.barh(y, lift, color=cols, height=0.62)
        b.plot(l2, y, **dia)
        xm = 135.0
        for yi, v, v2 in zip(y, lift, l2):
            b.text(max(v, v2) + 0.05 * xm, yi, f"{v:.1f}", va="center", fontsize=6.5)
        b.set_xlim(-0.02 * xm, xm)
        b.set_xticks([0, 50, 100])
        b.set_xlabel("Episodes with lift-off (%)")
        thr = [C[k]["regolith_rate_g_s"]["mean_over_seeds"] / 1000 for k in ORDER]
        c.barh(y, thr, xerr=[C[k]["regolith_rate_g_s"]["sd_over_seeds"] / 1000 for k in ORDER], color=cols, height=0.62,
               error_kw=dict(lw=0.6))
        c.plot([C2[k]["regolith_rate_g_s"] / 1000 for k in ORDER], y, **dia)
        cap = 30.0 / B["regimes"][reg]["episode_duration_s"]
        c.axvline(cap, color="0.35", lw=0.8, ls="--")
        c.set_xlim(0, 1.12 * cap)
        c.set_xlabel("Regolith rate (kg/s)")
        Tm = [C[k]["T_s_max_K"]["mean_over_seeds"] for k in ORDER]
        Tx = [C[k]["T_s_max_K"]["max_over_all_episodes"] for k in ORDER]
        for yi, k, m, x in zip(y, ORDER, Tm, Tx):
            d.plot([m, x], [yi, yi], color=CLASS_COL(k), lw=1.4, solid_capstyle="butt")
            d.plot([m], [yi], "o", ms=3.8, color=CLASS_COL(k))
            d.plot([x], [yi], "|", ms=7, mew=1.4, color=CLASS_COL(k))
        Ts = B["regimes"][reg]["T_safe_K"]
        d.axvline(Ts, color="0.35", lw=0.8, ls="--")
        d.set_xlim((85, 162) if reg == "1" else (185, 282))
        d.set_xlabel(r"Peak $T_s$, hotter drum (K)")
        for ax in (a, b, c, d):
            ax.set_yticks(y)
            ax.set_yticklabels([SHORT[k] for k in ORDER] if ax is a else [], fontsize=7)
            ax.tick_params(axis="y", length=0)
            ax.set_ylim(-0.6, len(ORDER) - 0.4)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        let = "abcd" if row == 0 else "efgh"
        a.set_title(f"({let[0]}) Regime {reg}", loc="left", fontsize=8.5)
        for ax, l, t in ((b, let[1], ""), (c, let[2], " dashed: hopper cap"), (d, let[3], r" dashed: $T_{\mathrm{safe}}$")):
            ax.set_title(f"({l}){t}", loc="left", fontsize=8)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=OI["black"], label="open loop"), Patch(color=OI["blue"], label="sensor feedback"),
                        Patch(color=OI["green"], label="true-state reference"),
                        Line2D([], [], label="second scenario draw", **dia)],
               loc="lower center", ncol=4, frameon=False, fontsize=7.5)
    fig.tight_layout(h_pad=1.4, w_pad=0.6, rect=(0, 0.035, 1, 1))
    save(fig, "fig4_optionb_controllers.pdf")


# ---------------------------------------------------------------------------
def fig5():
    """Regime 1 scenario 26: down-cutting FEE, payload, sliding heat, zero motor torque at omega_cmd = 0, VO observer"""
    T = load("optionb_fig5_trace.json")
    C = T["regimes"]["1"]["controllers"]
    ref = C["mhe_qpcbf"]
    t = np.array(ref["t_s"])
    k1 = int(np.argmax(np.array(ref["cobble_hit"]) > 0))
    sl = slice(max(0, k1 - 24), min(len(t), k1 + 108))
    fig, axs = plt.subplots(2, 3, figsize=(7.4, 4.3), sharex=True)
    ax = axs.ravel()
    A = lambda c, key: np.array(C[c][key], dtype=float)[sl]
    ts = t[sl]
    off = A("mhe_qpcbf", "omega_cmd") == 0.0
    sets = [("fixed_conservative", "-"), ("mhe_qpcbf_no_contact", "-"), ("mhe_qpcbf", "-")]
    col = {"fixed_conservative": OI["black"], "mhe_qpcbf_no_contact": OI["orange"], "mhe_qpcbf": OI["blue"]}
    for c, ls in sets:
        ax[0].plot(ts, A(c, "tau_motor_drum1_Nm"), color=col[c], lw=1.1, ls=ls, label=SHORT[c])
        ax[1].plot(ts, A(c, "v_act_m_s"), color=col[c], lw=1.1, ls=ls)
        ax[2].plot(ts, A(c, "pitch_deg"), color=col[c], lw=1.1, ls=ls)
        ax[4].plot(ts, A(c, "payload_drum1_kg") + A(c, "payload_drum2_kg"), color=col[c], lw=1.1, ls=ls)
        ax[5].plot(ts, A(c, "q_slide_W"), color=col[c], lw=1.1, ls=ls)
    ax[0].fill_between(ts, 0, 1, where=off, transform=ax[0].get_xaxis_transform(), color=OI["blue"], alpha=0.10, lw=0,
                       step="post")
    ax[0].set_ylabel("Drum-1 motor torque (N m)")
    ax[0].set_title(r"(a) Torque; shaded: $\omega_{\mathrm{cmd}}$ = 0 (4)", loc="left", fontsize=8.5)
    ax[0].set_ylim(-6, 236)
    ax[0].legend(frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, fontsize=6.5, loc="upper left",
                 ncol=2, columnspacing=0.8, handlelength=1.3, borderpad=0.15)
    ax[1].set_ylabel("Advance speed (m/s)")
    ax[1].set_title("(b) Advance speed", loc="left", fontsize=8.5)
    ax[2].set_ylabel("Pitch (deg, nose down +)")
    ax[2].set_title("(c) Chassis pitch", loc="left", fontsize=8.5)
    for s, c in (("front", OI["blue"]), ("rear", OI["verm"])):
        ax[3].plot(ts, A("mhe_qpcbf", f"N_true_now_{s}_N"), color=c, lw=1.1, label=f"{s}, plant")
        ax[3].plot(ts, A("mhe_qpcbf", f"N_hat_{s}_N"), color=c, lw=1.0, ls=":", label=f"{s}, observer")
    ax[3].axhline(17.5, color="0.35", lw=0.7, ls="--")
    ax[3].set_ylim(-8, 420)
    ax[3].set_ylabel("Axle load (N)")
    ax[3].set_title("(d) Axle loads, controller 4", loc="left", fontsize=8.5)
    ax[3].legend(frameon=False, fontsize=6.5, loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.5)
    ax[4].set_ylabel("Payload, both drums (kg)")
    ax[4].set_title("(e) Captured payload", loc="left", fontsize=8.5)
    ax[5].set_ylabel(r"$-\eta F_x v_x$, both drums (W)")
    ax[5].set_title("(f) Heat from the horizontal force", loc="left", fontsize=8.5)
    for a in ax:
        a.axvline(t[k1], color="0.5", lw=0.7, ls=":")
        a.set_xlim(ts[0], ts[-1])
    for a in axs[1]:
        a.set_xlabel("Time (s)")
    fig.tight_layout(h_pad=1.0, w_pad=1.0)
    save(fig, "fig5_cobble_trace.pdf")


# ---------------------------------------------------------------------------
def fig6():
    from PIL import Image
    mb = load("multibody_crosscheck.json")
    A = mb["trajectories"]["A_regime1_cobble_emergency_retraction"]
    B = mb["trajectories"]["B_regime2_sustained_warm_rim_cut"]
    rows = mb["batch_validation"]["rows"]
    fig = plt.figure(figsize=(7.4, 4.9))
    g0 = fig.add_gridspec(1, 2, wspace=0.04, left=0.07, right=0.985, top=0.95, bottom=0.53)
    gs = fig.add_gridspec(1, 6, wspace=1.5, left=0.07, right=0.985, top=0.45, bottom=0.1)
    for j, (fname, title) in enumerate((("fig_multibody_render_iso.png", "(a) MuJoCo model, opposing drums"),
                                        ("fig_multibody_render_side.png", "(b) Side view, $y_d$ = 0"))):
        ax = fig.add_subplot(g0[0, j])
        im = np.asarray(Image.open(os.path.join(OUT, fname)).convert("RGB"))
        h = int(0.62 * im.shape[1] * 0.80)                       # crop the empty border, same window in both views
        y0 = int(0.12 * im.shape[0]) if j == 0 else int(0.10 * im.shape[0])
        ax.imshow(im[y0:y0 + h], interpolation="lanczos")
        ax.set_axis_off()
        ax.set_title(title, loc="left")
    for j, (T, title) in enumerate(((A, "(c) A: R1 sc. 26, 3c"), (B, "(d) B: R2 sc. 32, 4"))):
        ax = fig.add_subplot(gs[0, 2 * j:2 * j + 2])
        tr = T["traces"]
        t = np.array(tr["t_s"])
        fr = T["multibody"]["free_6dof"]
        ax.plot(t, tr["pitch_deg_batched"], color=OI["blue"], lw=1.0, label="batched planar")
        ax.plot(t, tr["pitch_deg_multibody_free_6dof"], color=OI["verm"], lw=0.9, ls="--", label="MuJoCo 6-DOF")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.18 * (hi - lo), hi + 0.22 * (hi - lo))
        ax.text(0.97, 0.03, f"RMSE {fr['pitch_rmse_deg']:.3f}°, r = {fr['pitch_pearson_r']:.3f}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7)
        ax.set_xlabel("Time (s)")
        if j == 0:
            ax.set_ylabel("Pitch (deg, nose down +)")
            ax.legend(frameon=False, fontsize=6.5, loc="upper right")
        ax.set_title(title, loc="left")
    ax = fig.add_subplot(gs[0, 4:6])
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        back = r["distance_m_multibody"] < 0
        ax.barh(yi, r["pitch_pearson_r"], color=OI["orange"] if back else OI["blue"], height=0.6)
        ax.text(r["pitch_pearson_r"] + 0.03, yi, f"{r['axle_load_rmse_N']:.0f} N", va="center", fontsize=6.5)
    ax.set_yticks(y)
    ax.set_yticklabels([f"R{r['regime']} #{r['scenario']}" for r in rows], fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1.3)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xlabel("Pitch correlation $r$")
    ax.set_title("(e) Batch of 10, axle RMSE", loc="left")
    save(fig, "fig6_multibody_crossval.pdf")


# ---------------------------------------------------------------------------
def fig7():
    S = load("optionb_scale_transfer_sensitivity.json")
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 4.5), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.05]))
    hi = {"fixed_conservative": (OI["black"], "s"), "mhe_p_cobble_guard": (OI["verm"], "^"), "mhe_qpcbf": (OI["blue"], "o")}
    ms = ("0.3", "1.0", "3.0")
    xs = np.arange(3)
    for i, reg in enumerate(("1", "2")):
        Rg = S["regimes"][reg]
        summ = lambda k, m: Rg["points"][m][k]["summary"]
        panels = (("Strict success (%)", lambda s: s["success_rate_pct"]),
                  ("Episodes with lift-off (%)", lambda s: 100.0 - s["liftoff_free_pct"]),
                  ("Regolith rate (kg/s)", lambda s: s["regolith_rate_g_s"] / 1000.0))
        for j, (lab, fn) in enumerate(panels):
            ax = axes[i, j]
            for k in ORDER:
                v = [fn(summ(k, m)) for m in ms]
                if k in hi:
                    ax.plot(xs, v, color=hi[k][0], marker=hi[k][1], ms=4, lw=1.4, zorder=3)
                else:
                    ax.plot(xs, v, color="0.72", lw=0.9, marker="o", ms=2, zorder=2)
            ax.set_xticks(xs)
            ax.set_xticklabels(["×0.3", "×1", "×3"])
            ax.set_ylabel(lab, fontsize=8)
            ax.set_ylim(*((-4, 104) if j < 2 else (0, 6.4 if reg == "1" else 1.07)))
            ax.set_title(f"({'abcd'[j] if i == 0 else 'efgh'[j]}) Regime {reg}", loc="left", fontsize=8.5)
            if i == 1:
                ax.set_xlabel("Cohesion multiplier", fontsize=8)
        ax = axes[i, 3]
        An = Rg["analysis"]
        mets = (("success_rate_pct", "success"), ("regolith_rate_g_s", "regolith"),
                ("water_rate_g_s", "water"))
        for yi, (m, lab) in zip((2, 1, 0), mets):
            r = An["spearman_controller_ranking"][m]["x0.3_vs_x3.0"]
            lo, up = r["bootstrap"]["ci95"]
            ax.plot([lo, up], [yi, yi], color=OI["blue"], lw=1.3)
            ax.plot([r["value"]], [yi], "o", color=OI["blue"], ms=4)
            ax.text(1.12, yi, str(An["rank_flips_tie_tolerant"][m]["n_flips"]), fontsize=7, va="center", ha="left")
        ax.text(1.12, 2.5, "flips", fontsize=7, ha="left", va="center")
        ax.axvline(0, color="0.5", lw=0.6, ls=":")
        ax.set_yticks((2, 1, 0))
        ax.set_yticklabels([l for _, l in mets], fontsize=7)
        ax.set_xlim(-0.3, 1.45)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_ylim(-0.5, 2.8)
        ax.set_title(f"({'d' if i == 0 else 'h'}) Ranking", loc="left", fontsize=8.5)
        ax.set_xlabel(r"Spearman $\rho$, ×0.3 vs ×3 [95 % CI]", fontsize=7.5)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=c, marker=m, ms=4, lw=1.4, label=SHORT[k]) for k, (c, m) in hi.items()]
               + [Line2D([], [], color="0.72", marker="o", ms=2, lw=0.9, label="2, 3a, 3b, 5, 6, 7")],
               loc="lower center", ncol=4, frameon=False, fontsize=7.5)
    fig.tight_layout(h_pad=1.0, w_pad=0.6, rect=(0, 0.045, 1, 1))
    save(fig, "fig7_scale_transfer.pdf")


def fig8():
    """phase map: constant depths against the governors (a, d), cobble sweep (b, e), cohesion sweep (c, f)"""
    J = load("shallow_start_governor.json")
    st = {"1": (OI["black"], "s", "-", "1 fixed schedule"), "4": (OI["blue"], "o", "--", "4 at target depth"),
          "4-shallow": (OI["green"], "^", ":", "4-shallow"), "4-RG": (OI["orange"], "D", "-", "4-RG"), "4-RG2": (OI["verm"], "P", "-", "4-RG2")}
    depths = {"1": (6, 8, 10, 12, 15, 20, 25, 30, 35), "2": (6, 8, 10, 12, 15, 20)}
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.7), gridspec_kw=dict(width_ratios=[1.45, 1, 0.75]))
    for i, reg in enumerate(("1", "2")):
        pts = J["draws"][reg]["draw1"]["table"]
        a, b, c = axes[i]
        if reg == "1":                                             # the same runs with a hopper of three times the capacity
            big = J["r1_boundary"]["enlarged"]["table"]
            for k in ("1", "4"):
                q = [big[f"{k}@{d}mm"] for d in depths["1"] if d >= 15]
                a.plot([p["water_rate_g_s"] for p in q], [p["strict_success_pct"] for p in q], color="0.65", marker=st[k][1], ls=st[k][2],
                       ms=3, lw=0.9, zorder=1)
            for d in (25, 30, 35):
                p = big[f"4@{d}mm"]
                a.annotate(str(d), (p["water_rate_g_s"], p["strict_success_pct"]), textcoords="offset points", xytext=(5, 3), fontsize=6.5, color="0.45")
            a.text(905, 42, "3× hopper", fontsize=6.5, color="0.45", ha="right")
        for k in ("1", "4"):
            q = [pts[f"{k}@{d}mm"] for d in depths[reg]]
            x, y = [p["water_rate_g_s"] for p in q], [p["strict_success_pct"] for p in q]
            a.plot(x, y, color=st[k][0], marker=st[k][1], ls=st[k][2], ms=4, lw=1.0, mfc="white", zorder=2)
            for d, xi, yi in zip(depths[reg], x, y):
                if reg == "1" and (d >= 20 if k == "4" else d <= 20):
                    continue                                        # R1: the controllers coincide up to 20 mm; the cliff is labelled on controller 1
                dx, dy, ha, va = (0, -7 if k == "1" else 5, "center", "top" if k == "1" else "bottom")
                if reg == "1" and k == "1" or reg == "2" and d == 20:
                    dx, dy, ha, va = -6, 0, "right", "center"
                a.annotate(str(d), (xi, yi), textcoords="offset points", xytext=(dx, dy), ha=ha, va=va, fontsize=6.5, color="0.25")
        for k in ("4-RG", "4-RG2"):
            g = pts[k]
            gx, gy = g["water_rate_g_s"], g["strict_success_pct"]
            a.errorbar([gx], [gy], xerr=[[gx - g["water_rate_ci95_g_s"][0]], [g["water_rate_ci95_g_s"][1] - gx]],
                       yerr=[[gy - g["strict_success_ci95_pct"][0]], [g["strict_success_ci95_pct"][1] - gy]], color=st[k][0], marker=st[k][1],
                       ms=5 if k == "4-RG" else 6, lw=0.9, zorder=4)
        h = pts["4-shallow"]
        a.plot([h["water_rate_g_s"]], [h["strict_success_pct"]], "^", color=OI["green"], ms=5, ls="none", zorder=3)
        a.set_ylim(*((38, 108) if reg == "1" else (26, 114)))
        a.set_xlabel("Water rate (g/s)", fontsize=8)
        a.set_ylabel("Strict success (%)", fontsize=8)
        a.set_title(f"({'ad'[i]}) Regime {reg}: constant depth (mm)", loc="left", fontsize=8.5)
        b.axvspan(2.5, 3.5, color="0.92", lw=0, zorder=0)
        S = J["stress"][reg]
        for ax, tab, keys, xs in ((b, S["cobble"], ("1.0", "1.5", "2.0", "2.5", "3.5", "4.5"), None), (c, S["cohesion"], ("0.3", "1.0", "3.0"), (0, 1, 2))):
            xs = [float(v) for v in keys] if xs is None else xs
            for k, (col, mk, ls, _) in st.items():
                ax.plot(xs, [tab[v][k]["strict_success_pct"] for v in keys], color=col, marker=mk, ls=ls, ms=5 if k == "4-RG2" else 4, lw=1.3,
                        zorder=5 if k == "4-RG2" else 3)
            ax.set_ylim(-4, 106)
        c.set_xticks((0, 1, 2))
        c.set_xticklabels(["×0.3", "×1", "×3"])
        c.set_xlim(-0.2, 2.2)
        b.set_xlabel("Cobble factor", fontsize=8)
        c.set_xlabel("Cohesion multiplier", fontsize=8)
        b.set_title(f"({'be'[i]}) Cobble strength", loc="left", fontsize=8.5)
        c.set_title(f"({'cf'[i]}) Cohesion", loc="left", fontsize=8.5)
        for ax in (a, b, c):
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=v[0], marker=v[1], ls=v[2], ms=4, lw=1.3, label=v[3]) for v in st.values()]
               + [Line2D([], [], color="0.4", marker="o", mfc="white", ls="--", ms=4, lw=1.0, label="open: constant depth")],
               loc="lower center", ncol=6, frameon=False, fontsize=7.2, columnspacing=1.2)
    fig.tight_layout(h_pad=1.0, w_pad=0.8, rect=(0, 0.045, 1, 1))
    save(fig, "fig8_phase_map.pdf")


INPUTS = {"fig2_empirical_calibration.pdf": ["calibration_report.json", "longfox_crosscheck.json"],
          "fig3_fim_crlb_observability.pdf": ["identifiability_fim.json"],
          "fig4_optionb_controllers.pdf": ["optionb_benchmark.json", "optionb_benchmark_draw2.json"],
          "fig5_cobble_trace.pdf": ["optionb_fig5_trace.json"],
          "fig6_multibody_crossval.pdf": ["multibody_crosscheck.json"],
          "fig7_scale_transfer.pdf": ["optionb_scale_transfer_sensitivity.json"],
          "fig8_phase_map.pdf": ["shallow_start_governor.json"]}
FIG_OF = {"fig2": "fig2_empirical_calibration.pdf", "fig3": "fig3_fim_crlb_observability.pdf",
          "fig4": "fig4_optionb_controllers.pdf", "fig5": "fig5_cobble_trace.pdf", "fig6": "fig6_multibody_crossval.pdf",
          "fig7": "fig7_scale_transfer.pdf", "fig8": "fig8_phase_map.pdf"}
MANIFEST = os.path.join(OUT, "optionb_figures_manifest.json")


def sha256(path):
    import hashlib
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def write_manifest(done):
    """content hashes of every input of each regenerated figure (content-based freshness, see tests/test_cobble_bound_and_manuscript.py)"""
    man = json.load(open(MANIFEST)) if os.path.isfile(MANIFEST) else {}
    for name in done:
        fig = FIG_OF[name]
        man[fig] = {"script_sha256": sha256(os.path.abspath(__file__)),
                    "inputs_sha256": {j: sha256(os.path.join(gpf.RES, j)) for j in INPUTS[fig]},
                    "pdf_sha256": sha256(os.path.join(OUT, fig))}
    with open(MANIFEST, "wb") as fh:
        fh.write(json.dumps(man, indent=1, sort_keys=True).encode())


if __name__ == "__main__":
    todo = sys.argv[1:] or ["fig2", "fig3", "fig4", "fig5", "fig6", "fig7", "fig8"]
    for name in todo:
        globals()[name]()
    write_manifest(todo)
