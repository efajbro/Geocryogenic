"""
Block-batched closed-loop evaluation for run_phase_map.py.

A block is one (scenario draw, sensor-noise seed, depth reference, cobble factor, cohesion multiplier) configuration of
50 scenarios. Many blocks are evaluated in one batch of run_optionb_benchmark.evaluate() / evaluate_rg(); neither
function is copied or modified. Two in-process substitutions make a block equal to its own separate run:
  * sensor noise: torch.randn / torch.randn_like calls with leading dimension B are drawn block by block, each block from
    generators seeded exactly as in a separate run with that noise seed (global stream, thermocouple stream, odometry
    stream). Blocks with equal noise seed therefore see the same noise realisation (paired design);
  * depth reference: evaluate(depth_ref="shallow") asks run_optionb_benchmark.shallow_reference() for the reference; it
    is replaced by the per-environment reference of the blocks (for controller 4 at its nominal reference that is
    d_target itself). Controller laws, gains, omega_nom, filters and estimators are unchanged.
tests/test_energy_and_phase_map.py compares a block with the separate run.
"""
import contextlib
import copy
import dataclasses
import math

import numpy as np
import torch

import run_optionb_benchmark as ob
import run_optionb_reference_governor as rg
from geocryo_robot.env import excavation_interface as xi
from geocryo_robot.physics import rover_dynamics as rd

N = ob.N_SCEN
CTRL1, CTRL4, SHALLOW, RG = "fixed_conservative", "mhe_qpcbf", "mhe_qpcbf_shallow", rg.KEY


def block(ctrl, regime, noise_seed, scen_seed=None, depth_mm=None, cobble=None, cohesion=1.0,
          gov=None):
    """Configuration of one block. depth_mm: constant depth reference (None = the controller's own reference);
    cobble: cohesion factor of the cobble in every scenario (None = the scenario's own 2.5-3.5; 1.0 = no cobble);
    gov: 4-RG only, overrides of the selected governor parameters m_low / m_high / d_min."""
    return {"ctrl": ctrl, "regime": regime, "noise_seed": noise_seed,
            "scen_seed": ob.SCENARIO_SEEDS[regime] if scen_seed is None else scen_seed,
            "depth_mm": depth_mm, "cobble": cobble, "cohesion": cohesion, "gov": gov}


def block_scenarios(b, n=N):
    sc = copy.deepcopy(ob.scenarios(b["regime"], N, cohesion_multiplier=b["cohesion"], seed=b["scen_seed"])[:n])
    if b["cobble"] is not None:
        for s in sc:
            s["cobble_intensity"] = float(b["cobble"])
    return sc


def block_reference(b, sc):
    d = torch.tensor([s["cut_depth_target"] for s in sc], dtype=torch.float32)
    if b["depth_mm"] is not None:
        return torch.full_like(d, b["depth_mm"] / 1000.0)
    return d if b["ctrl"] in (CTRL4, RG) else torch.clamp(d * 0.35, max=0.015)


@contextlib.contextmanager
def block_noise(seeds, n):
    """Draw every [B, ...] normal sample block-wise from per-seed generators (B = len(seeds) * n)."""
    B, base = len(seeds) * n, seeds[0]
    randn, randn_like = torch.randn, torch.randn_like
    gens, uniq = {}, list(dict.fromkeys(seeds))

    def draw(shape, generator, **kw):
        if shape[0] != B:
            raise RuntimeError(f"unexpected noise shape {shape} (B = {B})")
        # named generators are seeded base + offset by the plant / sensor model; None = the global stream
        off = None if generator is None else generator.initial_seed() - base
        x = {}
        for s in uniq:
            if (s, off) not in gens:
                gens[(s, off)] = torch.Generator().manual_seed(s if off is None else s + off)
            x[s] = randn((n,) + tuple(shape[1:]), generator=gens[(s, off)], **kw)
        return torch.cat([x[s] for s in seeds])

    def p_randn(*size, generator=None, **kw):
        size = tuple(size[0]) if len(size) == 1 and not isinstance(size[0], int) else size
        return draw(size, generator, **kw)

    torch.randn, torch.randn_like = p_randn, lambda t: draw(tuple(t.shape), None, dtype=t.dtype, device=t.device)
    try:
        yield
    finally:
        torch.randn, torch.randn_like = randn, randn_like


class _PerEnvGovernor(rg.ScalarReferenceGovernor):
    """The unmodified governor law with per-environment m_low, m_high, d_min (the parent only validates scalars)."""

    def __init__(self, num_envs, dt, params, device="cpu"):
        if not bool(((params.m_low >= 0) & (params.m_low < params.m_high) & (params.m_high <= 1)).all()):
            raise ValueError("need 0 <= m_low < m_high <= 1")
        super().__init__(num_envs, dt, dataclasses.replace(params, m_low=0.0, m_high=1.0), device)
        self.p = params


@contextlib.contextmanager
def soil_tool_friction(delta_deg):
    """Soil-tool friction angle delta of the plant's planar-wedge force and of its direction (default 20 deg). The
    controllers' torque coefficients k_c, k_g stay at their nominal 20 deg values; their axle-load model uses the
    plant's force direction."""
    if delta_deg is None:
        yield
        return
    xi.controller_model_constants(ob.DEVICE)                       # cached at the nominal angle before the change
    old = xi.compute_cutting_force_vectorized, rd.DELTA_DEG, rd.A_CUT
    xi.compute_cutting_force_vectorized = lambda **k: old[0](**dict(k, delta_deg=float(delta_deg)))
    rd.DELTA_DEG, rd.A_CUT = float(delta_deg), math.radians(rd.ALPHA_DEG + float(delta_deg))
    try:
        yield
    finally:
        xi.compute_cutting_force_vectorized, rd.DELTA_DEG, rd.A_CUT = old


def run_blocks(blocks, n=N, n_steps=None, n_axle_min=None, delta_deg=None):
    """Evaluate blocks sharing regime and controller family in one batch; returns [per-episode dict of block i].
    n_axle_min: contact bound of controller 4 (N; default: the benchmark value);
    delta_deg: soil-tool friction angle of the plant (default 20 deg)."""
    reg = blocks[0]["regime"]
    fam = {CTRL1: 1, CTRL4: 4, SHALLOW: 4, RG: 5}
    assert len({(b["regime"], fam[b["ctrl"]]) for b in blocks}) == 1, "blocks of one batch share regime and family"
    sm, ref = ob.strength()
    sc = [block_scenarios(b, n) for b in blocks]
    flat = [s for x in sc for s in x]
    seeds = [b["noise_seed"] for b in blocks]
    f = fam[blocks[0]["ctrl"]]
    d_ref = torch.cat([block_reference(b, x) for b, x in zip(blocks, sc)])
    old_ref, old_min, old_gov = ob.shallow_reference, ob.N_AXLE_MIN_N, rg.ScalarReferenceGovernor
    try:
        ob.shallow_reference = lambda d_target: d_ref.clone()
        if n_axle_min is not None:
            ob.N_AXLE_MIN_N = float(n_axle_min)
        with block_noise(seeds, n), soil_tool_friction(delta_deg):
            if f == 1:
                r = ob.evaluate(flat, CTRL1, reg, seeds[0], sm, ref, n_steps=n_steps)
            elif f == 4:
                r = ob.evaluate(flat, CTRL4, reg, seeds[0], sm, ref, n_steps=n_steps, depth_ref="shallow")
            else:
                assert all(b["depth_mm"] is None for b in blocks), "4-RG starts from the scenario target depth"
                ps = [dict(rg.selected_params(reg), **(b["gov"] or {})) for b in blocks]
                p = dict(ps[0], **{k: torch.tensor([q[k] for q in ps], dtype=torch.float32).repeat_interleave(n)
                                   for k in ("m_low", "m_high", "d_min")})
                rg.ScalarReferenceGovernor = _PerEnvGovernor
                r = rg.evaluate_rg(flat, reg, seeds[0], sm, ref, p, n_steps=n_steps)
    finally:
        ob.shallow_reference, ob.N_AXLE_MIN_N, rg.ScalarReferenceGovernor = old_ref, old_min, old_gov
    arr = {k: v for k, v in r.items() if isinstance(v, np.ndarray) and v.shape == (len(flat),)}
    return [{k: v[i * n:(i + 1) * n] for k, v in arr.items()} for i in range(len(blocks))]
