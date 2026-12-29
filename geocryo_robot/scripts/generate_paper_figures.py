"""
Generate the data-driven figures of the learned-policy study as vector PDFs.

Reads ONLY result files in benchmarks/results/ and the MuJoCo renders in paper/figures/:
  calibration_report.json, longfox_crosscheck.json         -> fig2_empirical_calibration.pdf
  identifiability_fim.json                                 -> fig3_fim_crlb_observability.pdf
  gate5_baseline_comparison.json, regime2_thermal_stress.json -> fig4_regime1_regime2_pareto.pdf
  fig5_trace.json                                          -> fig5_intervention_trace.pdf
  multibody_crosscheck.json, trench_geometry.json,
  fig_multibody_render_{iso,side}.png                      -> fig6_multibody_crossval.pdf
  trench_geometry.json                                     -> fig_trench_geometry.pdf
  training_curves.json                                     -> fig_training_curves.{pdf,png}
Fig. 1 is drawn in TikZ in paper/main.tex. Raster elements are embedded at 300 dpi.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "benchmarks", "results")
OUT = os.path.join(ROOT, "paper", "figures")

# Okabe-Ito colorblind-safe palette
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "yellow": "#F0E442", "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7"}
# one fixed style per controller key (main comparison + ablation 3d), used by every figure
CTRL_STYLE = {
    "fixed_conservative": (OI["black"], "s"),
    "pid_feedback": (OI["orange"], "o"),
    "rppo_heuristic_shield": (OI["sky"], "^"),
    "ppo_non_recurrent": (OI["purple"], "v"),
    "rppo_mhe_qpcbf": (OI["blue"], "D"),
    "cbf_rppo_mhe_qpcbf": (OI["verm"], "X"),
    "oracle_rule": (OI["green"], "P"),
    "receding_horizon_mpc": ("#7F7F7F", "h"),
    "rppo_continuous_mhe_p": ("#8C564B", "*"),
}
# Display-label overrides (manuscript terminology). The JSON "controller_name" fields are
# left untouched; only the figure legend text is remapped by controller_key.
DISPLAY_NAMES = {"oracle_rule": "6. Full-state rule (true state)",
                 "cbf_rppo_mhe_qpcbf": "5c. CBF-RPPO + MHE + QP-CBF",
                 "receding_horizon_mpc": "7. Receding-horizon MPC ($N_p$ = 5)",
                 "rppo_continuous_mhe_p": "3d. RPPO + continuous MHE-P (ablation)"}


def display_name(c):
    return DISPLAY_NAMES.get(c["controller_key"], c["controller_name"])

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.0,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "figure.dpi": 150,
})


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, format="pdf", dpi=300, bbox_inches="tight")
    preview = os.environ.get("FIG_PREVIEW_DIR")       # optional raster preview for layout review
    if preview:
        os.makedirs(preview, exist_ok=True)
        fig.savefig(os.path.join(preview, name.replace(".pdf", ".png")), dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


# ---------------------------------------------------------------------------
def fig2():
    cal = load("calibration_report.json")
    lf = load("longfox_crosscheck.json")
    bts = cal["bts_fit"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.4))

    w = np.array(bts["w_grid"]) * 100.0
    styles = {"77.2": (OI["blue"], "-"), "130.0": (OI["orange"], "--"), "143.2": (OI["verm"], "-.")}
    for T, (col, ls) in styles.items():
        a.plot(w, bts["curves"][T]["BTS_bilinear_MPa"], color=col, ls=ls, label=f"bilinear, {float(T):.1f} K")
    a.plot(w, bts["curves"]["77.2"]["BTS_powerlaw_MPa"], color=OI["green"], ls=":", label="power law, 77.2 K")
    for p in bts["data_points"]:
        col = OI["blue"] if p["T_K"] < 100 else OI["verm"]
        a.plot(p["ice_wt_pct"], p["BTS_measured_MPa"], ls="none", marker="o", mfc="white", mec=col, ms=5, mew=1.0)
    a.plot([], [], ls="none", marker="o", mfc="white", mec="0.3", label="Liu et al. (2024) data")
    a.set_xlabel(r"Ice content $w_i$ (wt%)")
    a.set_ylabel("Brazilian tensile strength (MPa)", labelpad=8)
    a.set_title("(a) Cryogenic strength calibration", loc="left")
    a.legend(frameon=False, loc="upper left")
    a.set_xlim(0, 18.5)
    a.set_ylim(bottom=0)

    d = np.array(lf["depths_m"]) * 1000.0
    meas = np.array(lf["measured_mean_N"])
    fb = lf["fixed_beta"]
    series = [
        (meas, None, OI["black"], "Measured mean (Green et al. 2013)"),
        (np.array(fb["predicted_N"]), fb["relative_error_pct"], OI["purple"],
         r"Long-Fox inputs, fixed $\beta$ = " + "/".join(f"{x:.0f}" for x in fb["beta_deg"]) + r"$^\circ$"),
        (np.array(lf["predicted_N"]), lf["relative_error_pct"], OI["sky"], r"Long-Fox inputs, least-work $\beta^*$"),
        (np.array(cal["holdout_prediction"]["all_depths_descriptive"]["predicted_N"]),
         cal["holdout_prediction"]["all_depths_descriptive"]["relative_error_pct"], OI["orange"],
         "2-point fit (30, 70 mm); 50 mm held out"),
    ]
    width = 3.6
    offs = (-1.5, -0.5, 0.5, 1.5)
    ymax = max(s[0].max() for s in series)
    for (vals, err, col, lab), o in zip(series, offs):
        b.bar(d + o * width, vals, width=width, color=col, label=lab)
        if err is not None:
            for x, v, e in zip(d, vals, err):
                b.annotate(f"{e:+.0f}%", (x + o * width, v), textcoords="offset points", xytext=(0, 2),
                           ha="center", fontsize=7.5, rotation=90, color="0.25")
    b.set_xticks(d)
    b.set_xticklabels([f"{int(x)}" for x in d])
    b.set_xlabel("Cut depth (mm)")
    b.set_ylabel("Mean horizontal force (N)", labelpad=8)
    b.set_title(f"(b) JSC-1A cross-check ($g$ = 9.81 m/s$^2$, $w$ = {lf['blade_width_m']*1000:.1f} mm)", loc="left")
    b.legend(frameon=False, loc="upper left", fontsize=8)
    b.set_ylim(0, ymax * 1.75)
    fig.tight_layout(pad=1.2, w_pad=3.0)
    fig.subplots_adjust(left=0.085)        # generous left margin: the y label is never tight against the edge
    save(fig, "fig2_empirical_calibration.pdf")


# ---------------------------------------------------------------------------
def fig3():
    fim = load("identifiability_fim.json")
    names = [r"$c$", r"$\phi$", r"$w_i$"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1))

    floor = 1e-3                      # axis floor; eigenvalues below it are drawn as an arrow, not a bar
    idx = np.arange(1, 4)
    for off, key, col, lab in ((-0.18, "single_depth", OI["orange"], "Single depth"),
                               (0.18, "multi_depth", OI["blue"], "Multi-depth + heating pulse")):
        ev = np.array(fim[key]["eigenvalues"])
        above = ev > floor
        a.bar((idx + off)[above], ev[above], width=0.34, color=col, log=True,
              label=f"{lab} (rank {fim[key]['rank']})")
        for i, v in enumerate(ev):
            if not above[i]:
                # downward arrow ending on the axis floor, label to the left (clear of the adjacent bar)
                xb = idx[i] + off
                a.annotate("", xy=(xb, floor), xytext=(xb, floor * 30.0),
                           arrowprops=dict(arrowstyle="-|>", color=col, lw=1.1, mutation_scale=9))
                a.annotate(f"{v:.1e}\n(num. 0)", (xb, floor * 30.0), textcoords="offset points",
                           xytext=(0, 2), ha="center", va="bottom", fontsize=7, color="0.15")
    a.set_xticks(idx)
    a.set_xticklabels([r"$\lambda_1$", r"$\lambda_2$", r"$\lambda_3$"])
    a.set_ylabel("Eigenvalue of effective FIM (dimensionless)")
    a.set_title("(a) FIM eigenvalue spectrum", loc="left")
    a.set_ylim(floor, 1e8)
    a.legend(frameon=False, loc="upper right")

    to_arr = lambda v: np.array([np.inf if x is None else x for x in v], dtype=float)
    sd = to_arr(fim["single_depth"]["crlb_relative_pct"])
    md = to_arr(fim["multi_depth"]["crlb_relative_pct"])
    x = np.arange(3)
    cap = 200.0
    sd_plot = np.where(np.isfinite(sd) & (sd < cap), sd, cap)
    b.bar(x - 0.18, sd_plot, width=0.34, color=OI["orange"], label="Single depth")
    b.bar(x + 0.18, md, width=0.34, color=OI["blue"], label="Multi-depth + heating pulse")
    for i in range(3):
        txt = f"{sd[i]:.0f}%" if np.isfinite(sd[i]) and sd[i] < cap else (
            "unbounded" if not np.isfinite(sd[i]) else f">{cap:.0f}%\n({sd[i]:.1e}%)")
        b.annotate(txt, (x[i] - 0.18, sd_plot[i]), textcoords="offset points", xytext=(0, 2),
                   ha="center", fontsize=7.5)
        b.annotate(f"{md[i]:.1f}%", (x[i] + 0.18, md[i]), textcoords="offset points", xytext=(0, 2),
                   ha="center", fontsize=7.5)
    b.set_xticks(x)
    b.set_xticklabels(names)
    b.set_ylabel(r"CRLB $\sigma_\theta/\theta_{\mathrm{nom}}$ (%)")
    b.set_title("(b) Cramér–Rao relative uncertainty", loc="left")
    b.set_ylim(0, cap * 1.6)
    b.legend(frameon=False, loc="upper right")
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig3_fim_crlb_observability.pdf")


# ---------------------------------------------------------------------------
def _pareto_mask(cost, gain):
    """Non-dominated set: minimise cost, maximise gain."""
    n = len(cost)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if j != i and cost[j] <= cost[i] and gain[j] >= gain[i] and (cost[j] < cost[i] or gain[j] > gain[i]):
                keep[i] = False
                break
    return keep


def _pareto_panel(ax, ctrls, xkey, title, xlabel, logx=False):
    xs = np.array([c[xkey] for c in ctrls], dtype=float)
    ys = np.array([c["throughput_mean_g_s"] for c in ctrls], dtype=float)
    ysd = np.array([c["throughput_sd_g_s"] for c in ctrls], dtype=float)
    if logx:
        pos = xs[xs > 0]
        floor = pos.min() / 10.0 if len(pos) else 1e-12
        xs_plot = np.where(xs > 0, xs, floor)
    else:
        xs_plot = xs
    mask = _pareto_mask(xs, ys)
    order = np.argsort(xs_plot[mask])
    ax.plot(xs_plot[mask][order], ys[mask][order], color="0.6", ls="--", lw=0.8, zorder=1,
            label="Pareto front")
    for i, c in enumerate(ctrls):
        col, mk = CTRL_STYLE[c["controller_key"]]
        ax.errorbar(xs_plot[i], ys[i], yerr=ysd[i], fmt=mk, color=col,
                    mfc=col if mask[i] else "white", ms=6 if mk == "*" else 5, capsize=2, lw=0.7, zorder=3,
                    label=display_name(c))
    if logx:
        ax.set_xscale("log")
        if np.any(xs <= 0):
            ax.annotate("zero plotted at axis floor", (0.02, 0.02), xycoords="axes fraction", fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Water throughput (g/s), mean ± SD")
    ax.set_title(title, loc="left")


def _with_3d(payload):
    """Main-comparison controllers plus the continuous MHE-P ablation 3d."""
    abl = {c["controller_key"]: c for c in payload["ablations"]["controllers"]}
    return payload["controllers"] + [abl["rppo_continuous_mhe_p"]]


def fig4():
    r1 = load("gate5_baseline_comparison.json")
    r2 = load("regime2_thermal_stress.json")
    c1, c2 = _with_3d(r1), _with_3d(r2)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.7))
    _pareto_panel(a, c1, "stall_steps_per_50_scenarios",
                  "(a) Regime 1 (77–115 K, 5 s): stall–throughput", "Stall steps per 50 scenarios")
    _pareto_panel(b, c2, "escaped_water_mean_mg",
                  "(b) Regime 2 (175–205 K, 30 s): vapor–throughput", "Mean escaped water vapor (mg)", logx=True)
    a.set_ylabel("Water throughput (g/s), mean ± SD", labelpad=6)
    # zoom on the sensor-only cluster (all controllers without true state or look-ahead)
    sens = [c for c in c1 if c["stall_steps_per_50_scenarios"] > 1.0]
    ins = a.inset_axes([0.17, 0.07, 0.56, 0.40])
    for c in sens:
        col, mk = CTRL_STYLE[c["controller_key"]]
        ins.errorbar(c["stall_steps_per_50_scenarios"], c["throughput_mean_g_s"], yerr=0.0, fmt=mk, color=col,
                     mfc="white", ms=6 if mk == "*" else 5, lw=0.7)
    xs_s = [c["stall_steps_per_50_scenarios"] for c in sens]
    ys_s = [c["throughput_mean_g_s"] for c in sens]
    ins.set_xlim(min(xs_s) - 0.35, max(xs_s) + 0.35)
    ins.set_ylim(min(ys_s) - 8, max(ys_s) + 8)
    ins.tick_params(labelsize=6.5)
    ins.set_title(f"sensor-only cluster {min(xs_s):.1f}–{max(xs_s):.1f} stalls (means)", fontsize=6.5)
    a.indicate_inset_zoom(ins, edgecolor="0.5", lw=0.6)
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01), fontsize=7.5)
    fig.tight_layout(rect=(0.01, 0.20, 1, 1), w_pad=2.0)
    save(fig, "fig4_regime1_regime2_pareto.pdf")


# ---------------------------------------------------------------------------
TRACE_STYLE = {"pid_feedback": (OI["orange"], "-", "2. PID"),
               "ppo_non_recurrent": (OI["purple"], "--", "4. Non-recurrent PPO"),
               "rppo_mhe_qpcbf": (OI["blue"], "-", "5. RPPO + MHE + QP-CBF"),
               "cbf_rppo_mhe_qpcbf": (OI["verm"], ":", "5c. CBF-RPPO + MHE + QP-CBF")}


def _shade(ax, t, flag, color, alpha=0.35):
    flag = np.asarray(flag) > 0
    if not flag.any():
        return
    edges = np.flatnonzero(np.diff(np.r_[0, flag.astype(int), 0]))
    for s, e in zip(edges[::2], edges[1::2]):
        ax.axvspan(t[s], t[min(e, len(t) - 1)], color=color, alpha=alpha, lw=0, zorder=0)


def fig5():
    """Closed-loop traces with the coupled rover dynamics (seed 42): Regime 1 cobble scenario (left) and the hottest
    Regime 2 scenario (right); rows show the cut, the hazard variable, the IMU pitch and the electrical power."""
    tr = load("fig5_trace.json")
    R1, R2 = tr["regime1"], tr["regime2"]
    fig, axs = plt.subplots(4, 2, figsize=(7.4, 8.4), sharex="col")
    t1 = np.array(R1["traces"]["pid_feedback"]["t_s"])
    t2 = np.array(R2["traces"]["pid_feedback"]["t_s"])
    for ax in axs[:, 0]:
        _shade(ax, t1, R1["traces"]["pid_feedback"]["cobble_hit"], OI["yellow"])
    for ax in axs[:, 1]:
        _shade(ax, t2, R2["traces"]["pid_feedback"]["cobble_hit"], OI["yellow"])
    for k, (col, ls, lab) in TRACE_STYLE.items():
        a, b = R1["traces"][k], R2["traces"][k]
        axs[0, 0].plot(t1, 1000 * np.array(a["depth_m"]), color=col, ls=ls, label=lab)
        axs[1, 0].plot(t1, a["torque_Nm"], color=col, ls=ls, label=lab)
        axs[2, 0].plot(t1, a["imu_pitch_meas_deg"], color=col, ls=ls, lw=0.8, label=lab)
        axs[3, 0].plot(t1, a["P_elec_W"], color=col, ls=ls, lw=0.9, label=lab)
        axs[0, 1].plot(t2, b["T_true_K"], color=col, ls=ls, label=lab)
        axs[1, 1].plot(t2, b["omega_actual"], color=col, ls=ls, lw=0.9, label=lab)
        axs[2, 1].plot(t2, b["M_escape_cum_mg"], color=col, ls=ls, label=lab)
        axs[3, 1].plot(t2, b["P_elec_W"], color=col, ls=ls, lw=0.9, label=lab)
    # Regime 1 annotations
    axs[1, 0].axhline(tr["stall_torque_Nm"], color=OI["verm"], lw=0.7, ls="--")
    axs[1, 0].axhline(tr["tau_safe_Nm"], color="0.4", lw=0.6, ls="-.")
    axs[1, 0].annotate(f"stall {tr['stall_torque_Nm']:.0f} N m", (t1[0], tr["stall_torque_Nm"]), xytext=(2, 2),
                       textcoords="offset points", fontsize=7.5, color=OI["verm"])
    axs[1, 0].annotate(rf"$\tau_{{\mathrm{{safe}}}}$ {tr['tau_safe_Nm']:.0f} N m", (t1[0], tr["tau_safe_Nm"]),
                       xytext=(2, -10), textcoords="offset points", fontsize=7.5, color="0.3")
    axs[1, 0].set_ylim(-5, 185)
    # Regime 2 annotations
    axs[0, 1].plot(t2, R2["traces"]["rppo_mhe_qpcbf"]["T_mhe_K"], color=OI["green"], ls="-.", lw=0.8,
                   label=r"5: MHE estimate $\hat T$")
    axs[0, 1].axhline(R2["T_safe_K"], color="0.4", lw=0.6, ls="-.")
    axs[0, 1].annotate(f"$T_{{\\mathrm{{safe}}}}$ = {R2['T_safe_K']:.0f} K", (t2[-1], R2["T_safe_K"]), xytext=(-2, 4),
                       textcoords="offset points", ha="right", fontsize=7.5, color="0.3")
    axs[2, 1].set_yscale("symlog", linthresh=1e-2)
    esc_max = max(max(R2["traces"][k]["M_escape_cum_mg"]) for k in TRACE_STYLE)
    axs[2, 1].set_ylim(0.0, 3.0 * esc_max)
    for ax in axs[3, :]:
        ax.axhline(633.0, color="k", lw=0.7, ls="--")
        ax.annotate("RASSOR 2.0 budget 633 W", (0.01, 633.0), xycoords=("axes fraction", "data"), xytext=(0, 3),
                    textcoords="offset points", fontsize=7, color="0.2")
        ax.set_yscale("log")
        ax.set_ylim(20, 8000)
    s1, s2 = R1["scenario"], R2["scenario"]
    axs[0, 0].set_title(f"(a) Regime 1, scen. {R1['scenario_index']}: cobble ×{s1['cobble_intensity']:.2f} (shaded), "
                        f"$T_0$ = {s1['ambient_temp']:.0f} K", loc="left", fontsize=8.5)
    axs[0, 1].set_title(f"(b) Regime 2, scen. {R2['scenario_index']}: $T_0$ = {s2['ambient_temp']:.1f} K, "
                        f"$w_i$ = {100 * s2['ice_content']:.1f}%", loc="left", fontsize=8.5)
    labels = [("Boom (face) depth (mm)", "Surface temperature (K)"),
              ("Drum-1 torque (N m)", "Drum speed (rad/s)"),
              ("IMU pitch (deg, nose down +)", "Cumulative vapor\nescape (mg)"),
              (r"Electrical power $P_{\mathrm{elec}}$ (W)", r"Electrical power $P_{\mathrm{elec}}$ (W)")]
    for r, (l0, l1) in enumerate(labels):
        axs[r, 0].set_ylabel(l0, labelpad=8)
        axs[r, 1].set_ylabel(l1, labelpad=8)
    axs[3, 0].set_xlabel("Time (s)")
    axs[3, 1].set_xlabel("Time (s)")
    h0, l0 = axs[0, 0].get_legend_handles_labels()
    h1, l1 = axs[0, 1].get_legend_handles_labels()
    fig.legend(h0 + h1[-1:], l0 + l1[-1:], loc="lower center", ncol=3, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, -0.005))
    fig.align_ylabels(axs[:, 0])
    fig.align_ylabels(axs[:, 1])
    fig.tight_layout(rect=(0, 0.045, 1, 1), h_pad=0.5, w_pad=2.0)
    fig.subplots_adjust(left=0.11)
    save(fig, "fig5_intervention_trace.pdf")


# ---------------------------------------------------------------------------
def fig6_multibody():
    """3D MuJoCo renders, batched-vs-MuJoCo pitch and slip, and the trench centerline."""
    from PIL import Image
    mb = load("multibody_crosscheck.json")
    tg = load("trench_geometry.json")
    A = mb["trajectories"]["A_regime1_cobble_emergency_retraction"]
    B = mb["trajectories"]["B_regime2_sustained_warm_rim_cut"]
    fig = plt.figure(figsize=(7.4, 7.0))
    gs = fig.add_gridspec(3, 6, height_ratios=[0.80, 1.0, 0.72], hspace=0.45, wspace=2.4,
                          left=0.085, right=0.985, top=0.965, bottom=0.07)
    for j, (fname, title) in enumerate((("fig_multibody_render_iso.png", "(a) MuJoCo 6-DOF model, cobble trench"),
                                        ("fig_multibody_render_side.png", "(b) Emergency boom retraction"))):
        ax = fig.add_subplot(gs[0, 3 * j:3 * j + 3])
        img = np.asarray(Image.open(os.path.join(OUT, fname)).convert("RGB"))
        ax.imshow(img, interpolation="lanczos")
        ax.set_axis_off()
        ax.set_title(title, loc="left")

    def pitch_panel(ax, T, title):
        tr = T["traces"]
        t = np.array(tr["t_s"])
        yl = T["multibody"]["yaw_locked"]
        fr = T["multibody"]["free_6dof"]
        ax.plot(t, tr["pitch_deg_batched"], color=OI["blue"], lw=1.1, label="batched")
        ax.plot(t, tr["pitch_deg_multibody_yaw_locked"], color=OI["verm"], ls="--", lw=1.0, label="MuJoCo yaw-locked")
        ax.plot(t, tr["pitch_deg_multibody_free_6dof"], color="0.45", ls=":", lw=1.0, label="MuJoCo free 6-DOF")
        ax.set_xlabel("Time (s)")
        ax.set_title(title, loc="left")
        ax.text(0.98, 0.03, f"yaw-locked: RMSE {yl['pitch_rmse_deg']:.3f}°, r = {yl['pitch_pearson_r']:.3f}\n"
                f"free 6-DOF: RMSE {fr['pitch_rmse_deg']:.3f}°, r = {fr['pitch_pearson_r']:.3f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=6.3,
                bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=0.85))

    c = fig.add_subplot(gs[1, 0:2])
    pitch_panel(c, B, "(c) Regime 2 warm cut (ctrl. 5)")
    c.set_ylabel("Pitch (deg, nose down +)", labelpad=6)
    c.legend(frameon=False, fontsize=6.5, loc="upper right")
    d = fig.add_subplot(gs[1, 2:4])
    pitch_panel(d, A, "(d) Regime 1 cobble (abl. 3b)")
    e = fig.add_subplot(gs[1, 4:6])
    tA = np.array(A["traces"]["t_s"])
    e.plot(tA, A["traces"]["slip_batched"], color=OI["blue"], lw=1.1, label="slip, batched")
    e.plot(tA, A["traces"]["slip_multibody_yaw_locked"], color=OI["verm"], ls="--", lw=1.0, label="slip, MuJoCo")
    e.plot(tA, A["traces"]["tip_margin_batched"], color=OI["green"], lw=1.0, label="tip margin, batched")
    e.plot(tA, A["traces"]["tip_margin_multibody_yaw_locked"], color="0.45", ls=":", lw=1.0, label="tip margin, MuJoCo")
    e.axhline(0.0, color="k", lw=0.5)
    e.set_xlabel("Time (s)")
    e.set_ylabel("Slip, tip margin (–)", labelpad=4)
    e.set_title("(e) Slip and rear-axle lift-off (A)", loc="left")
    e.legend(frameon=False, fontsize=6.5, loc="lower left")
    # (f) trench centerline left in the TerrainInventory (Regime 1 trace scenario, seed 42)
    f = fig.add_subplot(gs[2, :])
    sc = tg["scenario"]
    xc, hw = sc["cobble_x"], tg["cobble_halfwidth_m"]
    f.axvspan(xc - hw, xc + hw, color=OI["yellow"], alpha=0.35, lw=0, label="cobble zone")
    f.axhline(-1000.0 * sc["cut_depth_target"], color="0.35", ls="--", lw=0.8,
              label=f"target depth {1000 * sc['cut_depth_target']:.1f} mm")
    for k, lab, col in (("rppo_mhe_qpcbf", "5. RPPO + MHE + QP-CBF", OI["blue"]), ("pid_feedback", "2. PID", OI["orange"])):
        terr = tg["controllers"][k]["terrain"]
        x, y = np.array(terr["x_m"]), np.array(terr["y_m"])
        h = 1000.0 * np.array(terr["h_final_m"])
        f.step(x, h[:, int(np.argmin(np.abs(y)))], where="mid", color=col, lw=1.1, label=f"{lab} cut profile")
    f.set_xlabel("Travel distance $x$ (m)")
    f.set_ylabel("Centerline $h(x,0)$ (mm)", labelpad=6)
    f.set_title(f"(f) Trench centerline, Regime 1 scen. {tg['scenario_index']} (seed {tg['policy_seed']})", loc="left")
    f.legend(frameon=False, fontsize=6.5, loc="lower left", ncol=4)
    lo = f.get_ylim()[0]
    f.set_ylim(lo * 1.45, 4.0)
    save(fig, "fig6_multibody_crossval.pdf")



# ---------------------------------------------------------------------------
FAMILY_STYLE = {"recurrent_ppo": (OI["blue"], "Recurrent PPO (GRU, BPTT 16)"),
                "mlp_ppo": (OI["purple"], "Non-recurrent MLP PPO"),
                "cbf_rppo": (OI["verm"], "CBF-RPPO (QP-CBF in the loop)")}


def fig_training_curves():
    """1.51M-step PPO convergence of the three policy families, mean +/- SD over seeds 42-44
    (deterministic evaluation on the fixed held-out validation batch, training_curves.json)."""
    tc = load("training_curves.json")
    panels = [(lambda s: s["mean_return"], "(a) Validation return", "Return (training reward)", "symlog"),
              (lambda s: s["regime2"]["overtemp_steps"], "(b) Regime-2 over-temperature", "Steps above 220 K / episode", "linear"),
              (lambda s: s["regime2"]["T_s_max_K"], r"(c) Regime-2 peak $T_s$", "Peak surface temperature (K)", "linear"),
              (lambda s: s["mean_stall_steps"], "(d) Stall steps", "Stall steps / episode", "linear")]
    fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.55))
    for fam, (col, lab) in FAMILY_STYLE.items():
        runs = [r for r in tc["runs"] if r["policy_type"] == fam]
        n = min(len(r["snapshots"]) for r in runs)
        x = np.array([s["step"] for s in runs[0]["snapshots"][:n]], dtype=float) / 1e6
        for ax, (fn, title, ylab, scale) in zip(axs, panels):
            Y = np.array([[fn(s) for s in r["snapshots"][:n]] for r in runs], dtype=float)
            m, sd = Y.mean(0), Y.std(0, ddof=1)
            ax.plot(x, m, color=col, lw=1.2, label=f"{lab} (n = {len(runs)})")
            ax.fill_between(x, m - sd, m + sd, color=col, alpha=0.2, lw=0)
    for ax, (fn, title, ylab, scale) in zip(axs, panels):
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.set_xlabel("Env. steps ($10^6$)")
        ax.set_ylabel(ylab, labelpad=4, fontsize=8)
        if scale == "symlog":
            ax.set_yscale("symlog", linthresh=50.0)
            ax.set_yticks([-1000, -100, 0, 50])
            ax.set_yticklabels(["$-10^3$", "$-10^2$", "0", "50"])
        ax.grid(alpha=0.25, lw=0.5)
        ax.set_xlim(0, 1.55)
    axs[2].axhline(220.0, color="k", ls="--", lw=0.7)
    axs[2].annotate("$T_{\\mathrm{limit}}$ = 220 K", (1.52, 220.0), xytext=(0, 2), textcoords="offset points",
                    ha="right", fontsize=7)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0.0, 0.1, 1, 1), w_pad=0.8)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "fig_training_curves.png"), dpi=300, bbox_inches="tight")
    save(fig, "fig_training_curves.pdf")


# ---------------------------------------------------------------------------
def fig_trench():
    """Final TerrainInventory heightmap and centerline profile (Regime 1 trace scenario, seed 42)."""
    tg = load("trench_geometry.json")
    sc = tg["scenario"]
    order = [("rppo_mhe_qpcbf", "Ours (QP-CBF)"), ("pid_feedback", "PID")]
    terr0 = tg["controllers"][order[0][0]]["terrain"]
    x, y = np.array(terr0["x_m"]), np.array(terr0["y_m"])
    hmaps = {k: 1000.0 * np.array(tg["controllers"][k]["terrain"]["h_final_m"]) for k, _ in order}
    vmin = min(h.min() for h in hmaps.values())
    xc, hw = sc["cobble_x"], tg["cobble_halfwidth_m"]
    cut_end = tg["travel_per_step_m"] * (tg["n_steps"] - 1)

    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.0, 0.025], height_ratios=[1.0, 1.0, 1.35],
                          hspace=0.5, wspace=0.03)
    dx, dy = x[1] - x[0], y[1] - y[0]
    extent = (x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2)
    im = None
    for i, (k, lab) in enumerate(order):
        ax = fig.add_subplot(gs[i, 0])
        im = ax.imshow(hmaps[k].T, origin="lower", extent=extent, aspect="auto", cmap="cividis",
                       vmin=vmin, vmax=0.0, interpolation="nearest")
        ax.axvspan(xc - hw, xc + hw, ymin=0.0, ymax=1.0, fill=False, hatch="////", ec=OI["orange"], lw=0.8)
        ax.text(xc + hw + 0.015, y[0] + 0.02, "cobble zone", ha="left", va="bottom", fontsize=8,
                color="black", bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
        ax.set_ylabel("$y$ (m)")
        ax.set_xlim(extent[0], extent[1])
        ax.tick_params(labelbottom=(i == 1))
        title = (f"(a) Final elevation $h(x,y)$, Regime 1 scen. {tg['scenario_index']} (seed {tg['policy_seed']}): "
                 f"{lab}") if i == 0 else f"{lab}"
        ax.set_title(title, loc="left")
    cax = fig.add_subplot(gs[0:2, 1])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("$h$ (mm)")

    b = fig.add_subplot(gs[2, :])
    j0 = int(np.argmin(np.abs(y)))
    b.axvspan(xc - hw, xc + hw, color=OI["yellow"], alpha=0.35, lw=0)
    b.axhline(-1000.0 * sc["cut_depth_target"], color="0.35", ls="--", lw=0.8,
              label=f"commanded target depth ({1000*sc['cut_depth_target']:.1f} mm)")
    sty = {"rppo_mhe_qpcbf": (OI["blue"], "-"), "pid_feedback": (OI["orange"], "-")}
    for k, lab in order:
        col, ls = sty[k]
        b.step(x, hmaps[k][:, j0], where="mid", color=col, ls=ls, lw=1.2, label=f"{lab} cut profile")
    b.axvline(cut_end, color="0.6", lw=0.6, ls=":")
    b.text(cut_end - 0.015, 0.35 * vmin, "end of cut", fontsize=8, color="0.4", va="center", ha="right")
    b.set_xlim(extent[0], extent[1])
    b.set_ylim(vmin * 1.75, 4.0)
    b.set_xlabel("Travel distance $x$ (m)")
    b.set_ylabel("Centerline $h(x, 0)$ (mm)")
    b.set_title("(b) Centerline cut profile (cobble zone shaded)", loc="left")
    b.legend(frameon=False, loc="lower left", fontsize=8, ncol=3)
    save(fig, "fig_trench_geometry.pdf")


if __name__ == "__main__":
    import sys
    # Optional figure selection, e.g. `generate_paper_figures.py fig4`; default: all figures.
    todo = sys.argv[1:] or ["fig2", "fig3", "fig4", "fig5", "fig6_multibody", "fig_trench", "fig_training_curves"]
    for name in todo:
        globals()[name]()
