# GeoCryo-Dig

A batched, conservation-checked simulation benchmark for the excavation of cryogenic icy regolith by a RASSOR-class
lunar rover. It is the companion code of

> E. Hossain, *Ground contact, cohesion-scale uncertainty, and operating-point selection in cryogenic lunar
> regolith excavation: a simulation benchmark of deterministic controllers*.

The plant couples a planar-wedge cutting model for down-cutting bucket drums, a 16-cell enthalpy column with
sublimation, drum payload, and the planar dynamics of a 108 kg rover whose cutting loads are re-evaluated at every
2 ms integration sub-step. Nine deterministic controllers, from a fixed shallow schedule to a receding-horizon MPC, are
compared in two thermal regimes on 50 scenarios and five sensor-noise seeds. The repository also contains

- two closed-loop reference governors around controller 4: 4-RG, which starts at the target depth, and 4-RG2, which
  starts shallow and keeps a torque reserve for a cobble;
- a phase map of safety against water production over constant cut depths on three scenario draws, with cohesion,
  cobble-strength, hopper-size and governor-threshold sensitivity runs;
- an audit of the step-to-step velocity reversals in the stored Regime 2 traces;
- a 60 Hz Fisher-information analysis of the installed sensors;
- a 6-DOF MuJoCo cross-check of the batched rover dynamics;
- a zero-fit comparison of the cutting model with published GRC-3B excavation forces, together with an
  ice-morphology validity boundary;
- thermal, vapor and mass conservation checks and a rover-level mechanical energy balance.

All results are computational; nothing has been tested on hardware.

## Layout

```
geocryo_robot/
  physics/      planar-wedge cutting, terrain and payload inventories, planar rover dynamics (rover_dynamics.py)
  thermo/       batched finite-volume enthalpy column: sublimation, Knudsen transport, pore-gas conduction
  env/          batched excavation plant shared by all controllers (excavation_interface.py)
  brain/        axle-load observer, QP-CBF, MHE-P laws and MPC (safety_shield.py); thermocouple estimator and
                sensor models (latent_identifier.py); reference governors (reference_governor.py,
                reference_governor_rg2.py)
  benchmarks/   strength calibration and Fisher-information analysis; results/ holds every result file the tests read
  scripts/      benchmark runners, plant verification, MuJoCo cross-check, conservation and envelope checks,
                SHA-256 freshness manifest (artifact_hashes.py)
  tests/        pytest suite
  usd/, urdf/   OpenUSD, MJCF and URDF rover descriptions
  config/       Isaac Lab articulation config (optional; not used by the benchmark)
  run_paper_benchmarks.py   scenario generator and batch-evaluation harness
```

## Setup

Python 3.10 with the pinned packages:

```bash
git clone https://github.com/efajbro/Geocryogenic.git
cd Geocryogenic
python3 -m pip install -r requirements.txt
```

The results were computed on the CPU, one thread per process, on an Intel Core i5-13420H with 16 GB RAM under
Ubuntu 22.04 (WSL2). No GPU is needed. On a 16 GB machine, run at most two benchmark processes in parallel.

## Tests

```bash
CUDA_VISIBLE_DEVICES="" python3 -m pytest -q
```

Expected summary on a fresh clone (about 15 minutes on the CPU above):

```
95 passed, 20 skipped
```

The command works from the repository root (the root `pytest.ini` points at `geocryo_robot/tests`) and from
`geocryo_robot/`. Keep `CUDA_VISIBLE_DEVICES=""`: one calibration test rewrites
`benchmarks/results/calibration_report.json`, and a GPU run changes its last digits.

Several tests are freshness gates: each checks that a result file was produced by the current version of the code
that writes it. A gate passes when the result and its sources match the SHA-256 digests in
`benchmarks/results/artifact_hashes.json`, as in a fresh clone; otherwise the result must be newer than every source.
`python3 geocryo_robot/scripts/artifact_hashes.py` reports the state of every gate. `.gitattributes` disables
end-of-line conversion, so the digests hold on every platform.

## Reproducing the results

Every command writes into `geocryo_robot/benchmarks/results/`. The sensor-noise seeds are 7, 17, 29, 43 and 71.
The full regeneration takes several hours with two worker processes.

```bash
cd geocryo_robot
C="fixed_conservative pid_baseline mhe_qpcbf_no_contact continuous_mhe_p mhe_p_cobble_guard mhe_qpcbf true_state_qpcbf full_state_rule mpc_n5"

# 1. Benchmark: 9 controllers x 2 regimes x 50 scenarios x 5 noise seeds, one chunk per process
for r in 1 2; do for c in $C; do for s in 7 17 29 43 71; do echo "--regime $r --controllers $c --seeds $s"; done; done; done \
  | xargs -P 2 -L 1 python3 scripts/run_optionb_benchmark.py
python3 scripts/run_optionb_benchmark.py --assemble
python3 scripts/run_optionb_benchmark.py --merge            # optionb_benchmark.json, optionb_paired_stats.json, optionb_fig5_trace.json

# 2. Second scenario draw: 50 new scenarios per regime, noise seed 7
for r in 1 2; do for c in $C; do echo "--regime $r --controllers $c --seeds 7 --draw 2"; done; done \
  | xargs -P 2 -L 1 python3 scripts/run_optionb_benchmark.py
python3 scripts/run_optionb_benchmark.py --assemble --draw 2
python3 scripts/run_optionb_benchmark.py --merge-draw2      # optionb_benchmark_draw2.json

# 3. Shallow-reference baseline: controllers 3c, 4 and 7 at the depth reference of controller 1
S="mhe_p_cobble_guard mhe_qpcbf mpc_n5"
{ for r in 1 2; do for c in $S; do for s in 7 17 29 43 71; do echo "--regime $r --controllers $c --seeds $s --depth-ref shallow"; done
                                  echo "--regime $r --controllers $c --seeds 7 --depth-ref shallow --draw 2"; done; done; } \
  | xargs -P 2 -L 1 python3 scripts/run_optionb_benchmark.py
python3 scripts/run_optionb_benchmark.py --assemble --depth-ref shallow
python3 scripts/run_optionb_benchmark.py --assemble --depth-ref shallow --draw 2
python3 scripts/run_optionb_shallow_ref.py --merge          # optionb_shallow_ref.json

# 4. Cohesion-scale sweep (x0.3, x1, x3), cobble-survival bound, plant verification, trace checks
for r in 1 2; do for m in 0.3 1.0 3.0; do echo "--regime $r --multiplier $m"; done; done \
  | xargs -P 2 -L 1 python3 scripts/scale_transfer_sensitivity.py
python3 scripts/scale_transfer_sensitivity.py --merge       # optionb_scale_transfer_sensitivity.json
python3 scripts/verify_cobble_survival_bound.py             # optionb_cobble_bound_check.json
for s in --substep --conservation --mpc --estimator; do python3 scripts/phase4_plant_verification.py $s; done
python3 scripts/trace_forensics.py                          # trace_forensics.json

# 5. Fisher information, terramechanics exports, conservation check, MuJoCo cross-check
python3 scripts/identifiability_fim.py                      # identifiability_fim.json
python3 scripts/terramechanics_exports.py                   # rover_terramechanics_params.json, optionb_resultant_angle_sensitivity.json
python3 scripts/thermal_conservation_audit.py               # thermal_conservation_audit.json, thermal_constants.json
MUJOCO_GL=egl python3 scripts/multibody_crosscheck.py       # multibody_crosscheck.json and usd/geocryo_rover.xml
MUJOCO_GL=egl python3 scripts/multibody_crosscheck.py --fixed-conservative

# 6. Reference governor 4-RG: development grid (scenario and noise seed 9001), threshold selection, evaluation
#    (5 noise seeds on the primary draw, seed 7 on draw 2), trace and conservation checks, merge
for r in 1 2; do for p in "0.4 0.5" "0.4 0.6" "0.5 0.6" "0.5 0.7" "0.6 0.7" "0.6 0.8" "0.7 0.8" "0.7 0.9"; do
  set -- $p; echo "--dev --regime $r --m-low $1 --m-high $2"; done; done \
  | xargs -P 2 -L 1 python3 scripts/run_optionb_reference_governor.py
python3 scripts/run_optionb_reference_governor.py --select
{ for r in 1 2; do for s in 7 17 29 43 71; do echo "--regime $r --seeds $s"; done; echo "--regime $r --seeds 7 --draw 2"; done; } \
  | xargs -P 2 -L 1 python3 scripts/run_optionb_reference_governor.py
python3 scripts/run_optionb_reference_governor.py --forensics
python3 scripts/run_optionb_reference_governor.py --conservation
python3 scripts/run_optionb_reference_governor.py --merge   # optionb_reference_governor.json

# 7. MuJoCo replay of 4-RG and the experimental force comparison
MUJOCO_GL=egl python3 scripts/multibody_crosscheck_rg.py --rg   # multibody_crosscheck_rg.json
python3 scripts/experimental_envelope_anchor.py             # experimental_envelope_anchor.json

# 8. Phase map: constant-depth frontier, cohesion and cobble stress, governor thresholds, contact reserve
#    (needs steps 1, 3, 4 and 6; the part files are resumable)
python3 scripts/run_phase_map.py --list | xargs -P 2 -n 1 python3 scripts/run_phase_map.py --batch
python3 scripts/run_phase_map.py --merge                    # phase_map.json

# 9. Reference governor 4-RG2: development grid and selection, then the evaluation on three scenario draws, the 35 mm
#    boundary with nominal and enlarged hoppers and the stress sweeps (resumable part files), and the MuJoCo replay.
#    OLD = benchmarks/results of a v1.0.1 checkout after its own steps 1-8; the report compares the energy balance with it
R=scripts/run_shallow_start_governor.py
python3 $R --list dev_ | xargs -P 2 -n 1 python3 $R --batch
python3 $R --select
python3 $R --list | xargs -P 2 -n 1 python3 $R --batch
python3 scripts/shallow_start_governor_report.py --before OLD   # shallow_start_governor.json
MUJOCO_GL=egl python3 scripts/multibody_crosscheck_rg.py --rg2  # multibody_crosscheck_rg2.json

# 10. Velocity-reversal audit with four times finer sub-steps, and drum depth before the cobble in strong soil
for c in fixed_conservative mhe_qpcbf_no_contact continuous_mhe_p mhe_p_cobble_guard mhe_qpcbf true_state_qpcbf mpc_n5; do
  echo "--controller $c"; done | xargs -P 2 -L 1 python3 scripts/velocity_reversal_audit.py
python3 scripts/velocity_reversal_audit.py --merge          # velocity_reversals.json
for n in 5 15 25 32 45; do echo "--scenario $n"; done | xargs -P 2 -L 1 python3 scripts/strong_soil_precobble_depth.py
python3 scripts/strong_soil_precobble_depth.py --merge      # strong_soil_precobble_depth.json

# 11. Digests for the freshness gates (refuses unless every gate holds by modification time)
python3 scripts/artifact_hashes.py --record
```

A regenerated result whose digest differs from the recorded one is judged by modification time, which a fresh
regeneration satisfies.

## Citation

Zenodo DOI: [10.5281/zenodo.25685534](https://doi.org/10.5281/zenodo.25685534)

```bibtex
@software{hossain2026geocryodig,
  author  = {Hossain, Efaj},
  title   = {{GeoCryo-Dig}: a conservation-verified benchmark of deterministic controllers for the excavation of
             cryogenic lunar regolith},
  version = {1.1.0},
  year    = {2026},
  doi     = {10.5281/zenodo.25685534},
  url     = {https://github.com/efajbro/Geocryogenic},
  license = {MIT}
}
```

The same metadata is in `CITATION.cff`.

## License

MIT; see `LICENSE`.
