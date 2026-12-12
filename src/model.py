"""Pełny model MILP lokalizacji magazynów z ograniczoną pojemnością (CFLP)"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

from .data_loader import Instance


@dataclass
class Solution:
    """Wynik optymalizacji modelu MILP dla pojedynczego scenariusza.

    Atrybuty:
        scenario_id: Identyfikator rozwiązanego scenariusza.
        status: Status solvera (np. 'Optimal').
        total_cost: Minimalny koszt całkowity (koszt stały + koszt transportu).
        fixed_cost: Suma kosztów stałych otwartych magazynów.
        transport_cost: Suma kosztów transportu (koszt jednostkowy × popyt × udział x_ij).
        n_open_facilities: Liczba otwartych magazynów.
        mip_gap: Względna luka optymalności zwrócona przez solver HiGHS.
        solve_time_sec: Czas obliczeń solvera w sekundach.
        facilities_df: Tabela wszystkich magazynów z decyzją y_j, obciążeniem i wykorzystaniem.
        assignments_df: Tabela niezerowych przypisań (przepływów) klient -> magazyn.
    """

    scenario_id: str
    status: str
    total_cost: float
    fixed_cost: float
    transport_cost: float
    n_open_facilities: int
    mip_gap: float
    solve_time_sec: float
    facilities_df: pd.DataFrame
    assignments_df: pd.DataFrame


def solve_instance(
    instance: Instance,
    mip_rel_gap: float = 1e-6,
    time_limit: float | None = None,
    disp: bool = False,
) -> Solution:
    """Buduje i rozwiązuje pełny model MILP (SciPy / HiGHS) dla podanej instancji.

    Model matematyczny:
      Zmienne decyzyjne:
        - y_j in {0, 1}   dla j = 1..N (czy magazyn j jest otwarty)
        - x_ij in [0, 1]  dla i = 1..M, j = 1..N (jaka część popytu klienta i idzie z magazynu j)

      Funkcja celu (minimalizacja):
        min  sum_j f_j * y_j  +  sum_i sum_j (c_ij * d_i) * x_ij

      Ograniczenia:
        1) Każdy klient w pełni obsłużony:
             dla każdego i:  sum_j x_ij = 1
        2) Obciążenie magazynu nie większe niż pojemność (i zero, gdy zamknięty):
             dla każdego j:  sum_i d_i * x_ij - Q_j * y_j <= 0
        3) Towar tylko z otwartych magazynów (silne ograniczenia wiążące):
             dla każdego (i, j):  x_ij - y_j <= 0
    """
    m = instance.n_customers
    n = instance.n_facilities

    demands = instance.customers["demand"].to_numpy(dtype=float)               # d_i, kształt (M,)
    fixed_costs = instance.facilities["fixed_cost_scenario"].to_numpy(dtype=float)  # f_j, kształt (N,)
    capacities = instance.facilities["capacity_scenario"].to_numpy(dtype=float)     # Q_j, kształt (N,)
    unit_costs = instance.cost_matrix.to_numpy(dtype=float)                    # c_ij, kształt (M, N)

    # Układ wektora zmiennych: z = [y_0, ..., y_{N-1}, x_{0,0}, ..., x_{M-1,N-1}]
    # Liczba zmiennych: N binarnych + M*N ciągłych
    num_vars = n + m * n

    # Współczynniki funkcji celu: f_j dla y_j oraz (c_ij * d_i) dla x_ij
    transport_coeff_matrix = unit_costs * demands[:, None]
    c_obj = np.concatenate([fixed_costs, transport_coeff_matrix.ravel()])

    # Typy zmiennych: 1 = całkowitoliczbowa (z granicami [0,1] -> binarna), 0 = ciągła
    integrality = np.concatenate([
        np.ones(n, dtype=int),
        np.zeros(m * n, dtype=int),
    ])
    bounds = Bounds(lb=np.zeros(num_vars), ub=np.ones(num_vars))

    # --- Budowa rzadkiej macierzy ograniczeń A ---
    # 1) Pełna obsługa klientów: sum_j x_ij = 1 (M wierszy)
    a1_y = sp.csc_matrix((m, n), dtype=float)
    a1_x = sp.kron(sp.eye(m, format="csc", dtype=float), np.ones((1, n), dtype=float), format="csc")
    a1 = sp.hstack([a1_y, a1_x], format="csc")

    # 2) Pojemność magazynów: -Q_j * y_j + sum_i d_i * x_ij <= 0 (N wierszy)
    a2_y = -sp.diags(capacities, format="csc", dtype=float)
    a2_x = sp.kron(demands.reshape(1, m), sp.eye(n, format="csc", dtype=float), format="csc")
    a2 = sp.hstack([a2_y, a2_x], format="csc")

    # 3) Silne wiązanie z otwarciem magazynu: -y_j + x_ij <= 0 (M*N wierszy)
    a3_y = -sp.kron(np.ones((m, 1), dtype=float), sp.eye(n, format="csc", dtype=float), format="csc")
    a3_x = sp.eye(m * n, format="csc", dtype=float)
    a3 = sp.hstack([a3_y, a3_x], format="csc")

    a_matrix = sp.vstack([a1, a2, a3], format="csc")
    lower_bounds = np.concatenate([
        np.ones(m, dtype=float),
        np.full(n + m * n, -np.inf, dtype=float),
    ])
    upper_bounds = np.concatenate([
        np.ones(m, dtype=float),
        np.zeros(n + m * n, dtype=float),
    ])
    constraints = LinearConstraint(a_matrix, lower_bounds, upper_bounds)

    options: dict[str, object] = {
        "disp": disp,
        "presolve": True,
        "mip_rel_gap": mip_rel_gap,
    }
    if time_limit is not None:
        options["time_limit"] = time_limit

    t0 = time.perf_counter()
    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options=options,
    )
    solve_time = time.perf_counter() - t0

    if not res.success or res.x is None:
        raise RuntimeError(
            f"Solver HiGHS nie znalazł rozwiązania optymalnego dla scenariusza "
            f"'{instance.scenario_id}' (status={res.status}: {res.message})."
        )

    # --- Rozpakowanie i oczyszczenie numeryczne rozwiązania ---
    y_raw = res.x[:n]
    x_raw = res.x[n:].reshape(m, n)

    y_open = np.rint(y_raw).astype(int)
    x_mat = x_raw.copy()
    x_mat[:, y_open == 0] = 0.0
    x_mat[np.abs(x_mat) < 1e-10] = 0.0

    # Weryfikacja wewnętrzna dopuszczalności rozwiązania
    row_sums = x_mat.sum(axis=1)
    if np.max(np.abs(row_sums - 1.0)) > 1e-5:
        raise AssertionError("Naruszenie ograniczenia pełnej obsługi popytu klienta.")

    flows_mat = demands[:, None] * x_mat  # ilość towaru (d_i * x_ij)
    loads = flows_mat.sum(axis=0)
    if np.any(loads - capacities * y_open > 1e-4):
        raise AssertionError("Naruszenie ograniczenia pojemności magazynu.")

    # Koszty przeliczone bezpośrednio ze zmiennych decyzyjnych
    fixed_cost_total = float(np.dot(fixed_costs, y_open))
    arc_costs_mat = flows_mat * unit_costs
    transport_cost_total = float(arc_costs_mat.sum())
    total_cost = fixed_cost_total + transport_cost_total

    # --- Budowa tabeli magazynów ---
    facilities_df = instance.facilities[
        ["facility_id", "x", "y", "fixed_cost_scenario", "capacity_scenario"]
    ].copy()
    facilities_df.insert(0, "scenario_id", instance.scenario_id)
    facilities_df = facilities_df.rename(
        columns={
            "fixed_cost_scenario": "fixed_cost",
            "capacity_scenario": "capacity",
        }
    )
    facilities_df["is_open"] = y_open
    facilities_df["incurred_fixed_cost"] = facilities_df["fixed_cost"] * facilities_df["is_open"]
    facilities_df["load"] = loads
    facilities_df["utilization"] = np.where(
        facilities_df["is_open"] == 1,
        facilities_df["load"] / facilities_df["capacity"],
        0.0,
    )

    # --- Budowa tabeli przypisań (niezerowych przepływów klient -> magazyn) ---
    cust_ids = instance.customers["customer_id"].to_numpy()
    fac_ids = instance.facilities["facility_id"].to_numpy()

    # Główny magazyn każdego klienta (największy udział x_ij; przy remisie mniejszy indeks facility_id)
    primary_fac_idx = np.argmax(x_mat, axis=1)

    nz_cust_idx, nz_fac_idx = np.nonzero(x_mat > 1e-7)
    shares = x_mat[nz_cust_idx, nz_fac_idx]
    cust_demands = demands[nz_cust_idx]
    flows = flows_mat[nz_cust_idx, nz_fac_idx]
    c_unit = unit_costs[nz_cust_idx, nz_fac_idx]
    c_trans = arc_costs_mat[nz_cust_idx, nz_fac_idx]
    is_primary = (nz_fac_idx == primary_fac_idx[nz_cust_idx]).astype(int)

    assignments_df = pd.DataFrame(
        {
            "scenario_id": instance.scenario_id,
            "customer_id": cust_ids[nz_cust_idx],
            "facility_id": fac_ids[nz_fac_idx],
            "share": shares,
            "demand": cust_demands,
            "flow": flows,
            "cost_per_unit": c_unit,
            "transport_cost": c_trans,
            "is_primary": is_primary,
        }
    )

    return Solution(
        scenario_id=instance.scenario_id,
        status="Optimal" if res.status == 0 else res.message,
        total_cost=total_cost,
        fixed_cost=fixed_cost_total,
        transport_cost=transport_cost_total,
        n_open_facilities=int(y_open.sum()),
        mip_gap=float(getattr(res, "mip_gap", 0.0) or 0.0),
        solve_time_sec=solve_time,
        facilities_df=facilities_df,
        assignments_df=assignments_df,
    )

