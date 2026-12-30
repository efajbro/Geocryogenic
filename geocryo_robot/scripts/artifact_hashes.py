#!/usr/bin/env python3
"""
Content-hash freshness for the result files gated by the tests.

A freshness gate asks whether a result (or figure) was produced from the current version of its sources. The gates
used to compare file modification times only, but `git clone` does not preserve them: it gives every file the checkout
time and writes benchmarks/results/ before the code, so every result looks older than its sources.

benchmarks/results/artifact_hashes.json records the SHA-256 digest of every gated output and of every source it is
gated on. `--record` writes it only if every gate below holds by modification time in the tree it runs in, i.e. in
the verified tree where the full test suite passes.

assert_fresh(result, sources) passes if and only if
  A. the result and every named source match their recorded digests, and the manifest records these sources for this
     result (a verified release checkout, e.g. a fresh clone or the Zenodo archive); or
  B. otherwise, the original modification-time rule holds: no source is newer than the result.
Editing a source without regenerating its results therefore fails exactly as before, and regenerated results (new
digests) are judged by modification time exactly as before.

Usage:
  python3 scripts/artifact_hashes.py            report every gate (digest and modification-time status)
  python3 scripts/artifact_hashes.py --record   rewrite the manifest (refuses unless every gate holds by mtime)
"""
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "benchmarks", "results", "artifact_hashes.json")

_RES = "benchmarks/results/"
_XML = "usd/geocryo_rover.xml"
_PLANT = ["physics/rover_dynamics.py", "physics/terramechanics.py", "env/excavation_interface.py",
          "thermo/cryo_thermodynamics.py", "brain/safety_shield.py", "scripts/run_optionb_benchmark.py"]
# gated output -> union of the sources it is gated on across tests/test_trace_physics.py,
# tests/test_controller_benchmark.py and tests/test_model_audit.py (paths relative to ROOT)
GATES = {
    _RES + "identifiability_fim.json": ["benchmarks/identifiability_analysis.py", "scripts/identifiability_fim.py",
                                        "physics/terramechanics.py", "thermo/cryo_thermodynamics.py"],
    _RES + "multibody_crosscheck.json": [_XML] + _PLANT + ["scripts/multibody_crosscheck.py"],
    _RES + "optionb_benchmark.json": _PLANT,
    _RES + "optionb_benchmark_draw2.json": _PLANT,
    _RES + "optionb_paired_stats.json": _PLANT,
    _RES + "optionb_fig5_trace.json": _PLANT,
    _RES + "optionb_scale_transfer_sensitivity.json": _PLANT + ["scripts/scale_transfer_sensitivity.py"],
    _RES + "optionb_cobble_bound_check.json": _PLANT + ["scripts/verify_cobble_survival_bound.py"],
    _RES + "optionb_resultant_angle_sensitivity.json": ["scripts/terramechanics_exports.py",
                                                        "physics/terramechanics.py", "physics/rover_dynamics.py"],
    _RES + "rover_terramechanics_params.json": ["scripts/terramechanics_exports.py", "physics/rover_dynamics.py"],
    _RES + "thermal_constants.json": ["scripts/thermal_conservation_audit.py", "env/excavation_interface.py"],
    _RES + "thermal_conservation_audit.json": ["scripts/thermal_conservation_audit.py",
                                               "thermo/cryo_thermodynamics.py", "env/excavation_interface.py"],
    # reference governor, its MuJoCo replay and the envelope anchor, gated as in
    # tests/test_reference_governor_and_anchor.py
    _RES + "optionb_reference_governor.json": _PLANT + ["brain/reference_governor.py", "scripts/run_optionb_reference_governor.py"],
    _RES + "multibody_crosscheck_rg.json": [_XML] + _PLANT + ["brain/reference_governor.py", "scripts/run_optionb_reference_governor.py",
                                                              "scripts/multibody_crosscheck.py", "scripts/multibody_crosscheck_rg.py"],
    _RES + "phase_map.json": _PLANT + ["brain/reference_governor.py", "scripts/phase_map_blocks.py", "scripts/run_phase_map.py"],
    # controller 4-RG2, third scenario draw and velocity-reversal audit
    _RES + "shallow_start_governor.json": _PLANT + ["brain/reference_governor_rg2.py", "scripts/run_shallow_start_governor.py"],
    _RES + "multibody_crosscheck_rg2.json": [_XML] + _PLANT + ["brain/reference_governor_rg2.py", "scripts/multibody_crosscheck.py",
                                                               "scripts/multibody_crosscheck_rg.py"],
    _RES + "velocity_reversals.json": _PLANT + ["scripts/velocity_reversal_audit.py"],
    _RES + "strong_soil_precobble_depth.json": _PLANT + ["scripts/strong_soil_precobble_depth.py"],
    _RES + "experimental_envelope_anchor.json": ["scripts/experimental_envelope_anchor.py", "physics/terramechanics.py",
                                                 "benchmarks/validate_empirical.py", "env/excavation_interface.py"],
}
# per-output modification-time tolerance in seconds (none of the gated results needs one)
TOLERANCE_S = {}


def _rel(path):
    return os.path.relpath(os.path.abspath(path), ROOT).replace(os.sep, "/")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_manifest():
    if not os.path.isfile(MANIFEST):
        return None
    with open(MANIFEST) as f:
        return json.load(f)


def digest_mismatches(result, sources, manifest=None):
    """[] if Case A holds for (result, sources), else the reasons it does not."""
    man = load_manifest() if manifest is None else manifest
    if man is None:
        return [f"{_rel(MANIFEST)} missing"]
    r = _rel(result)
    recorded = set(man.get("gates", {}).get(r, []))
    bad = [f"{_rel(s)} not recorded as a source of {r}" for s in sources if _rel(s) not in recorded]
    for p in [result, *sources]:
        want = man.get("files", {}).get(_rel(p))
        if want is None:
            bad.append(f"{_rel(p)} has no recorded digest")
        elif sha256(p) != want:
            bad.append(f"{_rel(p)} differs from its recorded digest")
    return bad


def stale_sources(result, sources, strict=False, tolerance_s=0.0):
    """Sources newer than the result by modification time (the original gate); strict: equal mtimes are stale too."""
    t = os.path.getmtime(result) + tolerance_s
    return [os.path.basename(s) for s in sources
            if (os.path.getmtime(s) >= t if strict else os.path.getmtime(s) > t)]


def assert_fresh(result, sources, strict=False, tolerance_s=0.0):
    """Freshness gate: Case A (verified digests) or else Case B (modification times). Returns 'digest' or 'mtime'."""
    mismatch = digest_mismatches(result, sources)
    if not mismatch:
        return "digest"
    stale = stale_sources(result, sources, strict, tolerance_s)
    assert not stale, (f"{os.path.basename(result)} is older than {stale}, and it does not match the verified "
                       f"release digests: {mismatch}")
    return "mtime"


def _abs(rel):
    return os.path.join(ROOT, *rel.split("/"))


def report():
    man = load_manifest()
    ok = True
    for out, srcs in GATES.items():
        mm = digest_mismatches(_abs(out), [_abs(s) for s in srcs], man)
        stale = stale_sources(_abs(out), [_abs(s) for s in srcs], tolerance_s=TOLERANCE_S.get(out, 0.0))
        ok &= not mm or not stale
        print(f"{'digest' if not mm else 'mtime ' if not stale else 'STALE '}  {out}"
              + (f"   ({len(mm)} digest mismatch(es); newer sources: {stale})" if mm else ""))
    print("all gates fresh" if ok else "some gates are STALE")
    return 0 if ok else 1


def record():
    missing = [p for out, srcs in GATES.items() for p in [out, *srcs] if not os.path.isfile(_abs(p))]
    if missing:
        sys.exit(f"refusing to record: missing files {sorted(set(missing))}")
    stale = {out: s for out, srcs in GATES.items()
             if (s := stale_sources(_abs(out), [_abs(x) for x in srcs], tolerance_s=TOLERANCE_S.get(out, 0.0)))}
    if stale:
        sys.exit(f"refusing to record: these outputs are older than their sources (regenerate them first): {stale}")
    files = sorted({p for out, srcs in GATES.items() for p in [out, *srcs]})
    man = {
        "description": "SHA-256 digests of the result files gated by the freshness tests and of the "
                       "sources they are gated on, recorded in a verified tree in which the full test suite passes. "
                       "See scripts/artifact_hashes.py.",
        "algorithm": "sha256",
        "paths_relative_to": "geocryo_robot/",
        "gates": {out: sorted(srcs) for out, srcs in sorted(GATES.items())},
        "files": {p: sha256(_abs(p)) for p in files},
    }
    with open(MANIFEST, "w") as f:
        json.dump(man, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"wrote {_rel(MANIFEST)}: {len(GATES)} gates, {len(files)} files")
    return 0


if __name__ == "__main__":
    sys.exit(record() if "--record" in sys.argv[1:] else report())
