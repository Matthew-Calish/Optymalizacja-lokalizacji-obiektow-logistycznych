"""Test Kroku 5 (Student B): weryfikacja analizy wrażliwości, tabel zbiorczych i wykresów."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import (
    generate_all_plots,
    load_scenario_config,
    run_sensitivity_analysis,
)

RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
EXPECTED_PLOTS = (
    "cost_breakdown.png",
    "open_facilities_count.png",
    "cost_change_pct.png",
    "facility_scenario_matrix.png",
)


def _assert_valid_png(path: Path) -> None:
    assert path.exists(), f"Brak pliku wykresu: {path}"
    data = path.read_bytes()
    assert len(data) > 10_000, f"Plik wykresu jest podejrzanie mały ({len(data)} B): {path}"
    assert data.startswith(b"\x89PNG\r\n\x1a\n"), f"Plik nie ma poprawnego nagłówka PNG: {path}"


def test_summary_and_facility_tables_contract() -> None:
    print("=== Test tabel summary.csv oraz facility_summary.csv ===")
    summary_path = RESULTS_DIR / "summary.csv"
    facility_summary_path = RESULTS_DIR / "facility_summary.csv"
    assert summary_path.exists(), f"Brak pliku {summary_path}"
    assert facility_summary_path.exists(), f"Brak pliku {facility_summary_path}"

    cfg = load_scenario_config()
    summary_df = pd.read_csv(summary_path)
    facility_df = pd.read_csv(facility_summary_path)

    expected_scenarios = cfg["scenario_id"].astype(str).tolist()
    assert len(summary_df) == 7
    assert summary_df["scenario_id"].astype(str).tolist() == expected_scenarios
    assert expected_scenarios[0] == "base"
    assert not summary_df.isna().any().any()
    assert (summary_df["status"] == "Optimal").all()

    # Weryfikacja warunków brzegowych dla scenariusza bazowego
    base_row = summary_df.iloc[0]
    assert np.isclose(base_row["cost_change_pct"], 0.0, atol=1e-6)
    assert np.isclose(base_row["fixed_cost_change_pct"], 0.0, atol=1e-6)
    assert np.isclose(base_row["transport_cost_change_pct"], 0.0, atol=1e-6)
    assert int(base_row["n_common_open_with_base"]) == int(base_row["n_open_facilities"])
    assert np.isclose(base_row["common_open_share_vs_scenario"], 1.0, atol=1e-6)
    assert np.isclose(base_row["common_open_share_vs_base"], 1.0, atol=1e-6)
    assert int(base_row["n_customers_changed_primary"]) == 0
    assert np.isclose(base_row["pct_customers_changed_primary"], 0.0, atol=1e-6)

    # Niezależne przeliczenie metryk z surowych plików results/<scenario_id>/
    base_fac = pd.read_csv(RESULTS_DIR / "base" / "facilities.csv")
    base_flows = pd.read_csv(RESULTS_DIR / "base" / "flows.csv")
    base_open = set(base_fac.loc[base_fac["is_open"] == 1, "facility_id"])
    base_primary = (
        base_flows.loc[base_flows["is_primary"] == 1]
        .set_index("customer_id")["facility_id"]
        .sort_index()
    )
    assert len(base_primary) == 440

    base_total_cost = float(base_row["total_cost"])
    for row in summary_df.itertuples(index=False):
        sc_id = str(row.scenario_id)
        fac = pd.read_csv(RESULTS_DIR / sc_id / "facilities.csv")
        flows = pd.read_csv(RESULTS_DIR / sc_id / "flows.csv")
        metrics = pd.read_csv(RESULTS_DIR / sc_id / "metrics.csv").iloc[0]

        assert np.isclose(row.total_cost, row.fixed_cost + row.transport_cost, atol=1e-3)
        assert np.isclose(row.fixed_cost_share_pct + row.transport_cost_share_pct, 100.0, atol=1e-4)
        assert np.isclose(row.total_cost, float(metrics["total_cost"]), atol=1e-3)

        expected_change = (float(metrics["total_cost"]) - base_total_cost) / base_total_cost * 100.0
        assert np.isclose(row.cost_change_pct, expected_change, atol=1e-4)

        sc_open = set(fac.loc[fac["is_open"] == 1, "facility_id"])
        common_cnt = len(sc_open & base_open)
        assert int(row.n_common_open_with_base) == common_cnt
        assert np.isclose(row.common_open_share_vs_scenario, common_cnt / len(sc_open), atol=1e-6)
        assert np.isclose(row.common_open_share_vs_base, common_cnt / len(base_open), atol=1e-6)

        sc_primary = (
            flows.loc[flows["is_primary"] == 1]
            .set_index("customer_id")["facility_id"]
            .sort_index()
        )
        assert len(sc_primary) == 440
        changed = int((sc_primary.reindex(base_primary.index) != base_primary).sum())
        assert int(row.n_customers_changed_primary) == changed
        assert np.isclose(row.pct_customers_changed_primary, changed / 440 * 100.0, atol=1e-4)

    # Weryfikacja tabeli 50 magazynów × 7 scenariuszy
    assert len(facility_df) == 50
    assert not facility_df.isna().any().any()
    assert facility_df["facility_id"].is_unique
    assert facility_df[expected_scenarios].isin([0, 1]).all().all()
    assert (facility_df[expected_scenarios].sum(axis=1) == facility_df["open_scenarios_count"]).all()
    assert np.allclose(
        facility_df["open_scenarios_share"].to_numpy(),
        facility_df["open_scenarios_count"].to_numpy() / len(expected_scenarios),
        atol=1e-6,
    )
    assert facility_df[expected_scenarios].sum(axis=0).tolist() == summary_df["n_open_facilities"].tolist()
    print("  [OK] summary.csv oraz facility_summary.csv spójne z plikami wynikowymi scenariuszy.")


def test_plots_contract_and_regeneration() -> None:
    print("\n=== Test wykresów PNG i odtwarzania w katalogu tymczasowym ===")
    for filename in EXPECTED_PLOTS:
        _assert_valid_png(PLOTS_DIR / filename)
    print(f"  [OK] Zweryfikowano {len(EXPECTED_PLOTS)} plików PNG w {PLOTS_DIR}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for sc_dir in RESULTS_DIR.iterdir():
            if sc_dir.is_dir() and sc_dir.name != "plots":
                shutil.copytree(sc_dir, tmp_dir / sc_dir.name)

        res = run_sensitivity_analysis(
            output_dir=tmp_dir,
            skip_solve=True,
            generate_plots=True,
            verbose=False,
        )
        assert (tmp_dir / "summary.csv").exists()
        assert (tmp_dir / "facility_summary.csv").exists()
        for filename in EXPECTED_PLOTS:
            _assert_valid_png(tmp_dir / "plots" / filename)

        alt_plots = tmp_dir / "plots_by_id"
        alt_paths = generate_all_plots(
            summary_df=res["summary_df"],  # type: ignore[arg-type]
            facility_summary_df=res["facility_summary_df"],  # type: ignore[arg-type]
            plots_dir=alt_plots,
            sort_facilities_by="facility_id",
        )
        for path in alt_paths.values():
            _assert_valid_png(path)

    print("  [OK] Odtwarzanie CSV i wszystkich 4 wykresów (--skip-solve + oba tryby sortowania) działa.")


if __name__ == "__main__":
    test_summary_and_facility_tables_contract()
    test_plots_contract_and_regeneration()
    print("\nWszystkie testy Kroku 5 (Student B) zakończone sukcesem!")
