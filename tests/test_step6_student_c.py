"""Testy Kroku 6 (Student C): eksploracja danych (EDA), walidator wyników oraz interaktywna mapa."""

from __future__ import annotations

import json
import re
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
    generate_interactive_map,
    load_scenario_config,
    run_eda,
    validate_all_scenarios,
    validate_scenario_results,
)

RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
EDA_PLOTS = (
    "eda_demand_vs_capacity.png",
    "eda_histograms.png",
    "eda_locations_scatter.png",
)


def _assert_valid_png(path: Path) -> None:
    assert path.exists(), f"Brak pliku wykresu: {path}"
    data = path.read_bytes()
    assert len(data) > 10_000, f"Plik wykresu jest podejrzanie mały ({len(data)} B): {path}"
    assert data.startswith(b"\x89PNG\r\n\x1a\n"), f"Plik nie ma poprawnego nagłówka PNG: {path}"


def test_eda_summary_and_plots() -> None:
    print("=== Test 1: Eksploracja danych (EDA) ===")
    eda_summary_path = RESULTS_DIR / "eda_summary.csv"
    assert eda_summary_path.exists(), f"Brak pliku {eda_summary_path}"

    eda_df = pd.read_csv(eda_summary_path)
    cfg = load_scenario_config()
    expected_scenarios = cfg["scenario_id"].astype(str).tolist()

    assert len(eda_df) == 7
    assert eda_df["scenario_id"].astype(str).tolist() == expected_scenarios
    assert (eda_df["n_customers"] == 440).all()
    assert (eda_df["n_facilities"] == 50).all()
    assert not eda_df.isna().any().any()

    tightest_row = eda_df.loc[eda_df["demand_to_capacity_pct"].idxmax()]
    assert str(tightest_row["scenario_id"]) == "capacity75"
    assert float(tightest_row["demand_to_capacity_pct"]) > 98.0
    assert float(tightest_row["capacity_slack_pct"]) < 2.0

    for filename in EDA_PLOTS:
        _assert_valid_png(PLOTS_DIR / filename)

    # Weryfikacja odtwarzania EDA w katalogu tymczasowym
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        res = run_eda(output_dir=tmp_dir, plots_dir=tmp_dir / "plots")
        assert (tmp_dir / "eda_summary.csv").exists()
        for path in res["plot_files"].values():  # type: ignore[union-attr]
            _assert_valid_png(Path(path))

    print("  [OK] eda_summary.csv oraz 3 wykresy EDA zweryfikowane (capacity75 najciaśniejszy).")


def test_validator_on_all_scenarios_and_mutations() -> None:
    print("\n=== Test 2: Walidator wyników (pozytywny + testy negatywne) ===")
    results, report_df = validate_all_scenarios(save_report=False)
    assert len(results) == 7
    assert len(report_df) == 7
    assert all(r.is_valid for r in results), (
        f"Niespójne scenariusze: {[r.scenario_id for r in results if not r.is_valid]}"
    )
    assert all(r.demand_ok and r.capacity_ok and r.open_only_ok and r.cost_ok for r in results)

    saved_report_path = RESULTS_DIR / "validation_report.csv"
    assert saved_report_path.exists(), f"Brak pliku {saved_report_path}"
    saved_df = pd.read_csv(saved_report_path)
    assert len(saved_df) == 7
    assert saved_df["is_valid"].all()
    print("  [OK] Wszystkie 7 scenariuszy przeszły walidację od zera.")

    # Testy negatywne na kopii scenariusza base w katalogu tymczasowym
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        def _make_copy(name: str) -> Path:
            dest = tmp_dir / name / "base"
            shutil.copytree(RESULTS_DIR / "base", dest)
            return tmp_dir / name

        # 1) Błąd popytu klienta
        d1 = _make_copy("bad_demand")
        flows1 = pd.read_csv(d1 / "base" / "flows.csv")
        flows1.loc[0, "flow"] = float(flows1.loc[0, "flow"]) + 10.0
        flows1.to_csv(d1 / "base" / "flows.csv", index=False)
        r1 = validate_scenario_results("base", output_dir=d1)
        assert not r1.demand_ok and not r1.is_valid

        # 2) Przekroczenie pojemności magazynu
        d2 = _make_copy("bad_capacity")
        flows2 = pd.read_csv(d2 / "base" / "flows.csv")
        fac2 = pd.read_csv(d2 / "base" / "facilities.csv")
        open_fac_id = str(fac2.loc[fac2["is_open"] == 1, "facility_id"].iloc[0])
        other_mask = flows2["facility_id"] != open_fac_id
        idx_other = flows2.loc[other_mask].index[0]
        flows2.loc[idx_other, "facility_id"] = open_fac_id
        # Zwiększenie przepływu z tego samego klienta przekracza pojemność otwartego magazynu (wyk. ~100%)
        flows2.loc[idx_other, "flow"] = float(flows2.loc[idx_other, "flow"]) + 5000.0
        flows2.to_csv(d2 / "base" / "flows.csv", index=False)
        r2 = validate_scenario_results("base", output_dir=d2)
        assert not r2.capacity_ok and not r2.is_valid

        # 3) Towar wyjeżdża z zamkniętego magazynu
        d3 = _make_copy("bad_closed")
        fac3 = pd.read_csv(d3 / "base" / "facilities.csv")
        flows3 = pd.read_csv(d3 / "base" / "flows.csv")
        used_fac = str(flows3["facility_id"].iloc[0])
        fac3.loc[fac3["facility_id"] == used_fac, "is_open"] = 0
        fac3.to_csv(d3 / "base" / "facilities.csv", index=False)
        r3 = validate_scenario_results("base", output_dir=d3)
        assert not r3.open_only_ok and not r3.is_valid

        # 4) Rozbieżność kosztu całkowitego względem przeliczenia od zera
        d4 = _make_copy("bad_cost")
        met4 = pd.read_csv(d4 / "base" / "metrics.csv")
        met4.loc[0, "total_cost"] = float(met4.loc[0, "total_cost"]) + 1000.0
        met4.to_csv(d4 / "base" / "metrics.csv", index=False)
        r4 = validate_scenario_results("base", output_dir=d4)
        assert not r4.cost_ok and not r4.is_valid

    print("  [OK] Wszystkie 4 testy negatywne walidatora wykryły zamierzone błędy.")


def test_interactive_map_contract() -> None:
    print("\n=== Test 3: Interaktywna mapa (results/map.html) ===")
    map_path = RESULTS_DIR / "map.html"
    assert map_path.exists(), f"Brak pliku mapy: {map_path}"

    content = map_path.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in content
    assert "toggle-lines" in content
    assert "toggle-diff" in content
    assert "scenario-buttons" in content
    assert "facility-details" in content

    match = re.search(
        r'<script id="map-data" type="application/json">(.*?)</script>',
        content,
        flags=re.DOTALL,
    )
    assert match is not None, "Brak osadzonego JSON map-data w results/map.html"
    payload = json.loads(match.group(1).replace("<\\/", "</"))

    assert payload["base_scenario"] == "base"
    assert len(payload["scenario_order"]) == 7

    for sc_id in payload["scenario_order"]:
        sc = payload["scenarios"][sc_id]
        assert len(sc["facilities"]) == 50
        assert len(sc["customers"]) == 440
        assert len(sc["flows"]) >= 440
        sample_fac = sc["facilities"][0]
        for key in ("fixed_cost", "capacity", "load", "is_open", "diff_vs_base", "color"):
            assert key in sample_fac
        sample_cust = sc["customers"][0]
        assert "primary_facility_id" in sample_cust
        assert "color" in sample_cust

    # Sprawdzenie poprawności wykrycia różnic względem base (capacity75 otwiera wszystkie 50 magazynów)
    cap75 = payload["scenarios"]["capacity75"]
    assert len(cap75["opened_vs_base"]) == 14
    assert len(cap75["closed_vs_base"]) == 0
    assert any(f["diff_vs_base"] == "opened" for f in cap75["facilities"])

    # Weryfikacja generowania do katalogu tymczasowego
    with tempfile.TemporaryDirectory() as tmp:
        tmp_map = generate_interactive_map(map_path=Path(tmp) / "custom_map.html")
        assert tmp_map.exists() and tmp_map.stat().st_size > 100_000

    print("  [OK] Mapa HTML zawiera wszystkie 7 scenariuszy, kontrolki warstw, diff vs base i szczegóły.")


if __name__ == "__main__":
    test_eda_summary_and_plots()
    test_validator_on_all_scenarios_and_mutations()
    test_interactive_map_contract()
    print("\nWszystkie testy Kroku 6 (Student C) zakończone sukcesem!")
