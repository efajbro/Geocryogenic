"""
Gate 3 Stop-Gate Tests
======================
pytest tests/test_gate3_empirical.py

Verifies:
1. Heating 77K->130K without removing ice reduces cohesion by < 12%
2. Terrestrial benchmark calibration and held-out prediction
3. Alternative constitutive model toggle works
"""

import sys
import os
import math
import pytest
import torch
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geocryo_robot.benchmarks.validate_empirical import (
    CryogenicStrengthModel,
    TerrestrialBenchmark,
    run_gate3_validation,
)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


class TestCohesionModel:

    def test_temperature_sensitivity_under_12pct(self):
        """Heating 77K->130K without removing ice reduces cohesion < 12%."""
        model = CryogenicStrengthModel(device=DEVICE)
        result = model.verify_temperature_sensitivity()

        print(f"\n[Test Gate3-1] Temperature sensitivity:")
        print(f"  c(77K, 6% ice)  = {result['c_at_77K_Pa']:.0f} Pa")
        print(f"  c(130K, 6% ice) = {result['c_at_130K_Pa']:.0f} Pa")
        print(f"  Reduction: {result['pct_reduction']:.2f}%")
        print(f"  Threshold: < 12%")

        assert result["pct_reduction"] < 12.0, (
            f"Cohesion drop {result['pct_reduction']:.2f}% exceeds 12% (old law was ~95%)"
        )

    def test_ice_content_scaling(self):
        """Higher ice content => higher cohesion (monotonic)."""
        model = CryogenicStrengthModel(device=DEVICE)
        T = torch.tensor(77.2, device=DEVICE)

        cohesions = []
        for w_pct in [3.0, 6.0, 9.0]:
            w_i = torch.tensor(w_pct / 100.0, device=DEVICE)
            c, _ = model.compute_cohesion(T, w_i)
            cohesions.append(c.item())
            print(f"  w_i={w_pct}%: c = {c.item():.0f} Pa")

        for i in range(len(cohesions) - 1):
            assert cohesions[i] < cohesions[i+1], (
                f"Cohesion not monotonically increasing with ice content"
            )

    def test_bts_matches_published_data(self):
        """BTS predictions match Liu et al. (2024) data points."""
        model = CryogenicStrengthModel(device=DEVICE)

        from geocryo_robot.benchmarks.validate_empirical import BTS_DATA
        print(f"\n[Test Gate3-2] BTS calibration check:")
        for (w_pct, T_K), bts_actual in BTS_DATA.items():
            T = torch.tensor(T_K, device=DEVICE)
            w = torch.tensor(w_pct / 100.0, device=DEVICE)
            bts_pred = model.compute_bts(T, w).item()
            err = abs(bts_pred - bts_actual) / bts_actual
            print(f"  w={w_pct}%, T={T_K}K: pred={bts_pred:.4f}, actual={bts_actual}, err={err*100:.2f}%")
            assert err < 0.01, f"BTS prediction error {err*100:.2f}% > 1%"

    def test_power_law_alternative(self):
        """Alternative power-law model runs without error."""
        model = CryogenicStrengthModel(model_type="power_law", device=DEVICE)
        T = torch.tensor(100.0, device=DEVICE)
        w = torch.tensor(0.06, device=DEVICE)
        c, unc = model.compute_cohesion(T, w)
        print(f"\n[Test Gate3-3] Power-law model: c={c.item():.0f} +/- {unc.item():.0f} Pa")
        assert c.item() > 0, "Power-law cohesion must be positive"


class TestTerrestrialBenchmark:

    def test_calibration_and_holdout(self):
        """Calibrate on 30+70 mm, predict held-out 50 mm; metrics must be labelled honestly."""
        bench = TerrestrialBenchmark(device=DEVICE)
        cal = bench.calibrate()
        res = bench.predict_holdout()

        print(f"\n[Test Gate3-4] Terrestrial benchmark:")
        print(f"  Fitted: c={cal['cohesion_Pa']} Pa, phi={cal['phi_deg']} deg (boundary={cal['solution_on_search_boundary']})")
        print(f"  Fit set rel. err: {res['fit_set']['relative_error_pct']}")
        print(f"  Held-out 50 mm: pred={res['holdout']['predicted_N'][0]:.2f} N, "
              f"err={res['holdout']['relative_error_pct'][0]:+.1f}%")

        # The held-out set contains only the 50 mm case and is disjoint from the fit set
        assert res["holdout"]["depths_m"] == [0.05]
        assert set(res["fit_set"]["depths_m"]).isdisjoint(res["holdout"]["depths_m"])
        # The all-depth R^2 must never be labelled as a held-out score
        assert "NOT a held-out score" in res["all_depths_descriptive"]["label"]
        # Sum of squared relative errors at the two fit points is finite and < 2
        # (i.e. RMS relative error at the fit points below 100%)
        assert math.isfinite(res["holdout"]["relative_error_pct"][0])
        assert cal["objective_value"] < 2.0

    def test_longfox_crosscheck(self):
        """Forward run with Long-Fox Table 1 inputs reports per-depth errors without fitting."""
        from geocryo_robot.benchmarks.validate_empirical import run_longfox_crosscheck
        lf = run_longfox_crosscheck(device=DEVICE)
        assert lf["depths_m"] == [0.03, 0.05, 0.07]
        assert lf["rake_deg"] == 70.0
        assert all(math.isfinite(e) for e in lf["relative_error_pct"])
        # Force per unit width must increase monotonically with depth
        fw = lf["force_per_unit_width_N_m"]
        assert fw[0] < fw[1] < fw[2]

    def test_calibration_report_generation(self):
        """Full validation generates a report JSON."""
        results = run_gate3_validation(device=DEVICE)

        out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks/results")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, "calibration_report.json")
        with open(path, "w") as f:
            json.dump(results, f, indent=2)

        assert os.path.exists(path), "Report file not created"
        print(f"\n[Test Gate3-5] Report saved to {path}")
        print(f"  Cohesion drop: {results['cohesion_drop_pct']:.2f}%")
        print(f"  Passes 12% check: {results['passes_12pct_check']}")

        assert results["passes_12pct_check"], "Failed 12% cohesion drop check"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "-s"])
