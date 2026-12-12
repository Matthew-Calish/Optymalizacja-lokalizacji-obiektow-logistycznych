"""Test Kroku 3: pełny model MILP na danych scenariusza 'base' i 'capacity75'."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_instance
from src.model import solve_instance


def verify_solution_constraints(inst, sol) -> None:
    # 1. Każdy klient otrzymał dokładnie swój popyt (suma flow == demand)
    flow_by_cust = (
        sol.assignments_df.groupby("customer_id")["flow"]
        .sum()
        .reindex(inst.customers["customer_id"], fill_value=0.0)
    )
    max_demand_err = float(np.max(np.abs(flow_by_cust.to_numpy() - inst.customers["demand"].to_numpy())))
    assert max_demand_err < 1e-4, f"Błąd pokrycia popytu: {max_demand_err}"

    # 2. Żaden magazyn nie przekroczył pojemności
    fac = sol.facilities_df
    max_cap_excess = float(np.max(fac["load"] - fac["capacity"]))
    assert max_cap_excess <= 1e-4, f"Przekroczono pojemność magazynu o: {max_cap_excess}"

    # 3. Towar wyjeżdża tylko z otwartych magazynów
    open_ids = set(fac.loc[fac["is_open"] == 1, "facility_id"])
    used_ids = set(sol.assignments_df["facility_id"])
    assert used_ids.issubset(open_ids), f"Wysyłka z zamkniętych magazynów: {used_ids - open_ids}"
    assert float(fac.loc[fac["is_open"] == 0, "load"].max() if (fac["is_open"] == 0).any() else 0.0) == 0.0

    # 4. Zgodność kosztu całkowitego z sumą kosztów składowych
    recalc_fixed = float(fac.loc[fac["is_open"] == 1, "fixed_cost"].sum())
    recalc_trans = float(sol.assignments_df["transport_cost"].sum())
    assert abs(recalc_fixed - sol.fixed_cost) < 1e-4
    assert abs(recalc_trans - sol.transport_cost) < 1e-4
    assert abs((recalc_fixed + recalc_trans) - sol.total_cost) < 1e-4


def main() -> None:
    print("=== Test pełnego modelu MILP (440 klientów × 50 magazynów) ===")
    for sc in ("base", "capacity75"):
        inst = load_instance(sc)
        sol = solve_instance(inst)
        verify_solution_constraints(inst, sol)

        open_util = sol.facilities_df.loc[sol.facilities_df["is_open"] == 1, "utilization"].mean() * 100
        n_split = int((sol.assignments_df.groupby("customer_id")["facility_id"].count() > 1).sum())
        print(
            f"  [OK] {sc:10s} | status={sol.status} | otwarte={sol.n_open_facilities}/50 | "
            f"koszt całk.={sol.total_cost:12,.2f} "
            f"(stały={sol.fixed_cost:11,.2f}, transp.={sol.transport_cost:11,.2f}) | "
            f"śr. wyk.={open_util:5.1f}% | klienci dzieleni={n_split} | czas={sol.solve_time_sec:.2f}s"
        )


if __name__ == "__main__":
    main()

