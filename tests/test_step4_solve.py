"""Test Kroku 4: wywołanie solve(scenario_id) i niezależna weryfikacja zapisanych plików CSV."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import load_instance, solve


def test_solve_and_saved_csv_contract() -> None:
    print("=== Test funkcji solve('base') i zapisu plików wynikowych ===")
    res = solve("base")

    fac_path = Path(str(res["facilities_file"]))
    flows_path = Path(str(res["flows_file"]))
    metrics_path = Path(str(res["metrics_file"]))

    for p in (fac_path, flows_path, metrics_path):
        assert p.exists(), f"Brak pliku wyjściowego: {p}"
        print(f"  [OK] Utworzono plik: {p}")

    fac_df = pd.read_csv(fac_path)
    flows_df = pd.read_csv(flows_path)
    metrics_df = pd.read_csv(metrics_path)
    inst = load_instance("base")

    # Sprawdzenie schematu kolumn dla Studenta B i Studenta C
    expected_fac_cols = {
        "scenario_id",
        "facility_id",
        "x",
        "y",
        "fixed_cost",
        "capacity",
        "is_open",
        "incurred_fixed_cost",
        "load",
        "utilization",
    }
    expected_flow_cols = {
        "scenario_id",
        "customer_id",
        "facility_id",
        "share",
        "demand",
        "flow",
        "cost_per_unit",
        "transport_cost",
        "is_primary",
    }
    assert expected_fac_cols.issubset(fac_df.columns)
    assert expected_flow_cols.issubset(flows_df.columns)
    assert len(fac_df) == 50
    assert len(metrics_df) == 1

    # Niezależne przeliczenie warunków walidatora Studenta C prosto z plików CSV
    # 1. Suma flow == popyt każdego klienta
    flow_per_cust = (
        flows_df.groupby("customer_id")["flow"]
        .sum()
        .reindex(inst.customers["customer_id"], fill_value=0.0)
    )
    assert np.allclose(flow_per_cust.to_numpy(), inst.customers["demand"].to_numpy(), atol=1e-3)

    # 2. Każdy klient ma dokładnie jeden główny magazyn (is_primary == 1)
    primary_counts = flows_df.groupby("customer_id")["is_primary"].sum()
    assert len(primary_counts) == 440 and (primary_counts == 1).all()

    # 3. Nieprzekroczona pojemność i wysyłka wyłącznie z otwartych magazynów
    load_from_flows = (
        flows_df.groupby("facility_id")["flow"]
        .sum()
        .reindex(fac_df["facility_id"], fill_value=0.0)
    )
    assert np.allclose(load_from_flows.to_numpy(), fac_df["load"].to_numpy(), atol=1e-3)
    assert (fac_df["load"] <= fac_df["capacity"] + 1e-3).all()
    assert (fac_df.loc[fac_df["is_open"] == 0, "load"] == 0.0).all()

    # 4. Przeliczenie kosztu całkowitego od zera z plików CSV
    fixed_from_csv = float(fac_df.loc[fac_df["is_open"] == 1, "fixed_cost"].sum())
    trans_from_csv = float((flows_df["flow"] * flows_df["cost_per_unit"]).sum())
    total_from_csv = fixed_from_csv + trans_from_csv

    assert abs(total_from_csv - float(metrics_df.loc[0, "total_cost"])) < 1e-2
    print(
        f"  [OK] Walidacja z plików CSV zgodna: koszt={total_from_csv:,.2f}, "
        f"otwarte magazyny={int(fac_df['is_open'].sum())}, wiersze flows={len(flows_df)}"
    )


if __name__ == "__main__":
    test_solve_and_saved_csv_contract()
    print("\nWszystkie testy Kroku 4 zakończone sukcesem!")

