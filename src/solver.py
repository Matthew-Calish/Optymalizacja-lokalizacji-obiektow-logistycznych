"""Krok 4 (Student A): Publiczna funkcja solve(scenario_id) oraz zapis plików wynikowych."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .data_loader import DEFAULT_DATA_DIR, load_instance
from .model import Solution, solve_instance

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "results"


def save_solution_files(
    solution: Solution,
    total_demand: float,
    total_capacity: float,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Path]:
    """Zapisuje komplet plików CSV dla rozwiązanego scenariusza w results/<scenario_id>/."""
    scenario_dir = Path(output_dir) / solution.scenario_id
    scenario_dir.mkdir(parents=True, exist_ok=True)

    facilities_path = scenario_dir / "facilities.csv"
    flows_path = scenario_dir / "flows.csv"
    metrics_path = scenario_dir / "metrics.csv"

    open_mask = solution.facilities_df["is_open"] == 1
    mean_open_util = (
        float(solution.facilities_df.loc[open_mask, "utilization"].mean())
        if open_mask.any()
        else 0.0
    )
    open_capacity = float(solution.facilities_df.loc[open_mask, "capacity"].sum())

    solution.facilities_df.to_csv(facilities_path, index=False, float_format="%.6f")
    solution.assignments_df.to_csv(flows_path, index=False, float_format="%.6f")

    metrics_df = pd.DataFrame(
        [
            {
                "scenario_id": solution.scenario_id,
                "status": solution.status,
                "total_cost": solution.total_cost,
                "fixed_cost": solution.fixed_cost,
                "transport_cost": solution.transport_cost,
                "n_open_facilities": solution.n_open_facilities,
                "mean_open_utilization": mean_open_util,
                "total_demand": total_demand,
                "total_capacity": total_capacity,
                "open_capacity": open_capacity,
                "mip_gap": solution.mip_gap,
                "solve_time_sec": solution.solve_time_sec,
            }
        ]
    )
    metrics_df.to_csv(metrics_path, index=False, float_format="%.6f")

    return {
        "facilities_file": facilities_path,
        "flows_file": flows_path,
        "metrics_file": metrics_path,
    }


def solve(
    scenario_id: str,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    save_files: bool = True,
    mip_rel_gap: float = 1e-6,
    disp: bool = False,
) -> dict[str, object]:
    """Główny punkt wejścia projektu (używany przez Studenta A, B i C).

    1. Wczytuje i waliduje dane scenariusza `scenario_id` (load_instance).
    2. Rozwiązuje pełny model MILP lokalizacji magazynów (solve_instance).
    3. Zapisuje wyniki do katalogu `results/<scenario_id>/`:
       - facilities.csv (decyzje y_j, koszty stałe, pojemność, obciążenie, wykorzystanie)
       - flows.csv (niezerowe przepływy klient -> magazyn, udziały x_ij, flow, główny magazyn)
       - metrics.csv (podsumowanie liczbowe scenariusza)
    4. Zwraca słownik najważniejszych metryk i ścieżek do zapisanych plików.
    """
    instance = load_instance(scenario_id=scenario_id, data_dir=data_dir)
    solution = solve_instance(instance=instance, mip_rel_gap=mip_rel_gap, disp=disp)

    open_mask = solution.facilities_df["is_open"] == 1
    mean_open_util = (
        float(solution.facilities_df.loc[open_mask, "utilization"].mean())
        if open_mask.any()
        else 0.0
    )
    open_capacity = float(solution.facilities_df.loc[open_mask, "capacity"].sum())

    result: dict[str, object] = {
        "scenario_id": solution.scenario_id,
        "status": solution.status,
        "total_cost": solution.total_cost,
        "fixed_cost": solution.fixed_cost,
        "transport_cost": solution.transport_cost,
        "n_open_facilities": solution.n_open_facilities,
        "mean_open_utilization": mean_open_util,
        "total_demand": instance.total_demand,
        "total_capacity": instance.total_capacity,
        "open_capacity": open_capacity,
        "mip_gap": solution.mip_gap,
        "solve_time_sec": solution.solve_time_sec,
    }

    if save_files:
        paths = save_solution_files(
            solution=solution,
            total_demand=instance.total_demand,
            total_capacity=instance.total_capacity,
            output_dir=output_dir,
        )
        result.update({k: str(v) for k, v in paths.items()})

    return result


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Rozwiązuje scenariusz lokalizacji magazynów (CFLP) i zapisuje pliki wynikowe."
    )
    parser.add_argument(
        "scenario_id",
        nargs="?",
        default="base",
        help="Identyfikator scenariusza (np. base, capacity75, demand120). Domyślnie: base.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Katalog wyjściowy na wyniki CSV (domyślnie: results/).",
    )
    args = parser.parse_args()

    summary = solve(scenario_id=args.scenario_id, output_dir=args.output_dir)
    print(
        f"[{summary['scenario_id']}] status={summary['status']} | "
        f"otwarte={summary['n_open_facilities']} | "
        f"koszt={summary['total_cost']:,.2f} "
        f"(stały={summary['fixed_cost']:,.2f}, transport={summary['transport_cost']:,.2f}) | "
        f"czas={summary['solve_time_sec']:.2f}s"
    )
    print(f"Zapisano pliki w: {Path(args.output_dir) / str(summary['scenario_id'])}")


if __name__ == "__main__":
    _cli()

