"""Walidator wyników optymalizacji (Student C): niezależna weryfikacja ograniczeń i kosztów."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from .data_loader import DEFAULT_DATA_DIR, load_instance
from .sensitivity import load_scenario_config
from .solver import DEFAULT_OUTPUT_DIR


@dataclass
class ScenarioValidationResult:
    """Wynik niezależnej walidacji pojedynczego scenariusza na podstawie plików wynikowych."""

    scenario_id: str
    is_valid: bool
    demand_ok: bool
    max_demand_abs_error: float
    failed_customers: list[str]
    capacity_ok: bool
    max_capacity_violation: float
    failed_facilities_capacity: list[str]
    open_only_ok: bool
    closed_facility_flow_total: float
    failed_closed_facilities: list[str]
    cost_ok: bool
    recomputed_fixed_cost: float
    recomputed_transport_cost: float
    recomputed_total_cost: float
    reported_fixed_cost: float
    reported_transport_cost: float
    reported_total_cost: float
    total_cost_abs_error: float
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        """Konwertuje wynik walidacji do płaskiego słownika (np. pod zapis CSV)."""
        data = asdict(self)
        data["failed_customers"] = ";".join(self.failed_customers)
        data["failed_facilities_capacity"] = ";".join(self.failed_facilities_capacity)
        data["failed_closed_facilities"] = ";".join(self.failed_closed_facilities)
        data["errors"] = " | ".join(self.errors)
        return data


def _read_result_files(
    scenario_dir: Path,
    scenario_id: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Wczytuje facilities.csv, flows.csv i metrics.csv dla wybranego scenariusza."""
    facilities_path = scenario_dir / "facilities.csv"
    flows_path = scenario_dir / "flows.csv"
    metrics_path = scenario_dir / "metrics.csv"

    for fp in (facilities_path, flows_path, metrics_path):
        if not fp.exists():
            raise FileNotFoundError(
                f"Brak pliku wynikowego '{fp}' dla scenariusza '{scenario_id}'."
            )

    facilities_df = pd.read_csv(facilities_path)
    flows_df = pd.read_csv(flows_path)
    metrics_df = pd.read_csv(metrics_path)

    if len(metrics_df) != 1:
        raise ValueError(
            f"Oczekiwano dokładnie 1 wiersza w {metrics_path}, a wczytano {len(metrics_df)}."
        )

    req_fac = {"facility_id", "fixed_cost", "capacity", "is_open"}
    req_flows = {"customer_id", "facility_id", "flow"}
    req_metrics = {"total_cost", "fixed_cost", "transport_cost"}

    for name, df, req in (
        ("facilities.csv", facilities_df, req_fac),
        ("flows.csv", flows_df, req_flows),
        ("metrics.csv", metrics_df, req_metrics),
    ):
        missing = req - set(df.columns)
        if missing:
            raise ValueError(
                f"Brak wymaganych kolumn {sorted(missing)} w {name} dla scenariusza '{scenario_id}'."
            )

    return facilities_df, flows_df, metrics_df.iloc[0]


def validate_scenario_results(
    scenario_id: str,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    demand_tol: float = 1e-3,
    capacity_tol: float = 1e-3,
    flow_tol: float = 1e-6,
    cost_tol: float = 0.5,
) -> ScenarioValidationResult:
    """Sprawdza poprawność rozwiązania scenariusza na podstawie surowych danych i plików CSV.

    Weryfikuje 4 warunki:
    1. Każdy klient otrzymał dokładnie swój popyt (suma flow == demand).
    2. Żaden magazyn nie przekroczył swojej pojemności (suma flow <= capacity).
    3. Towar wyjeżdża wyłącznie z otwartych magazynów (is_open == 1).
    4. Koszt całkowity (koszt stały + transport) przeliczony od zera zgadza się z metrics.csv.
    """
    instance = load_instance(scenario_id=scenario_id, data_dir=data_dir)
    scenario_dir = Path(output_dir) / scenario_id
    facilities_df, flows_df, metrics_row = _read_result_files(scenario_dir, scenario_id)

    errors: list[str] = []

    # Walidacja spójności zbioru magazynów w facilities.csv względem danych wejściowych
    if facilities_df["facility_id"].duplicated().any():
        dups = facilities_df.loc[facilities_df["facility_id"].duplicated(), "facility_id"].tolist()
        errors.append(f"Powtórzone facility_id w facilities.csv: {dups[:5]}")

    expected_fac_ids = set(instance.facilities["facility_id"].astype(str))
    result_fac_ids = set(facilities_df["facility_id"].astype(str))
    if expected_fac_ids != result_fac_ids:
        missing_fac = sorted(expected_fac_ids - result_fac_ids)
        extra_fac = sorted(result_fac_ids - expected_fac_ids)
        errors.append(
            f"Niespójny zbiór magazynów w facilities.csv (brak={missing_fac[:3]}, nadmiar={extra_fac[:3]})."
        )

    if not facilities_df["is_open"].isin([0, 1]).all():
        errors.append("Kolumna is_open w facilities.csv zawiera wartości spoza {0, 1}.")

    # Sprawdzenie braków lub ujemnych przepływów
    if flows_df[["customer_id", "facility_id", "flow"]].isna().any().any():
        errors.append("Wykryto wartości NaN w kluczowych kolumnach flows.csv.")

    flows_clean = flows_df.copy()
    flows_clean["customer_id"] = flows_clean["customer_id"].astype(str)
    flows_clean["facility_id"] = flows_clean["facility_id"].astype(str)
    flows_clean["flow"] = flows_clean["flow"].astype(float)

    neg_flows = flows_clean.loc[flows_clean["flow"] < -flow_tol]
    if not neg_flows.empty:
        errors.append(f"Wykryto ujemne przepływy w flows.csv (liczba={len(neg_flows)}).")

    if flows_clean.duplicated(subset=["customer_id", "facility_id"]).any():
        errors.append("Wykryto zduplikowane pary (customer_id, facility_id) w flows.csv.")

    expected_cust_ids = set(instance.customers["customer_id"].astype(str))
    unknown_cust = sorted(set(flows_clean["customer_id"]) - expected_cust_ids)
    if unknown_cust:
        errors.append(f"Nieznani klienci w flows.csv: {unknown_cust[:5]}.")

    unknown_fac = sorted(set(flows_clean["facility_id"]) - expected_fac_ids)
    if unknown_fac:
        errors.append(f"Nieznane magazyny w flows.csv: {unknown_fac[:5]}.")

    # 1. Sprawdzenie popytu każdego klienta: suma flow == demand
    customer_demands = (
        instance.customers.assign(customer_id=instance.customers["customer_id"].astype(str))
        .set_index("customer_id")["demand"]
        .astype(float)
    )
    flow_by_customer = (
        flows_clean.groupby("customer_id")["flow"].sum().reindex(customer_demands.index, fill_value=0.0)
    )
    demand_abs_errors = (flow_by_customer - customer_demands).abs()
    failed_customers = demand_abs_errors[demand_abs_errors > demand_tol].index.tolist()
    max_demand_abs_error = float(demand_abs_errors.max()) if not demand_abs_errors.empty else 0.0
    demand_ok = (len(failed_customers) == 0) and (not unknown_cust) and neg_flows.empty

    # 2. Sprawdzenie pojemności każdego magazynu: suma flow <= capacity_scenario
    facility_caps = (
        instance.facilities.assign(facility_id=instance.facilities["facility_id"].astype(str))
        .set_index("facility_id")["capacity_scenario"]
        .astype(float)
    )
    flow_by_facility = (
        flows_clean.groupby("facility_id")["flow"].sum().reindex(facility_caps.index, fill_value=0.0)
    )
    capacity_excess = flow_by_facility - facility_caps
    failed_facilities_capacity = capacity_excess[capacity_excess > capacity_tol].index.tolist()
    max_capacity_violation = float(max(0.0, float(capacity_excess.max()))) if not capacity_excess.empty else 0.0
    capacity_ok = (len(failed_facilities_capacity) == 0) and (not unknown_fac) and neg_flows.empty

    # 3. Towar wyjeżdża tylko z otwartych magazynów
    fac_status = (
        facilities_df.assign(facility_id=facilities_df["facility_id"].astype(str))
        .drop_duplicates(subset=["facility_id"])
        .set_index("facility_id")["is_open"]
        .reindex(facility_caps.index)
    )
    closed_mask = fac_status != 1
    closed_flows = flow_by_facility.loc[closed_mask]
    failed_closed_facilities = closed_flows[closed_flows > flow_tol].index.tolist()
    closed_facility_flow_total = float(closed_flows.sum()) if not closed_flows.empty else 0.0
    open_only_ok = (len(failed_closed_facilities) == 0) and bool(facilities_df["is_open"].isin([0, 1]).all())

    # 4. Przeliczenie kosztu całkowitego od zera na podstawie plików wynikowych i danych wejściowych
    fac_input = (
        instance.facilities.assign(facility_id=instance.facilities["facility_id"].astype(str))
        .set_index("facility_id")
    )
    fac_merged = (
        facilities_df.assign(facility_id=facilities_df["facility_id"].astype(str))
        .drop_duplicates(subset=["facility_id"])
        .set_index("facility_id")
        .join(fac_input[["fixed_cost_scenario", "capacity_scenario"]], how="inner")
    )

    if len(fac_merged) == len(fac_input):
        if (fac_merged["fixed_cost"].astype(float) - fac_merged["fixed_cost_scenario"].astype(float)).abs().max() > 1e-2:
            errors.append("Kolumna fixed_cost w facilities.csv różni się od danych wejściowych.")
        if (fac_merged["capacity"].astype(float) - fac_merged["capacity_scenario"].astype(float)).abs().max() > 1e-2:
            errors.append("Kolumna capacity w facilities.csv różni się od danych wejściowych.")

    open_fac_mask = fac_merged["is_open"] == 1
    recomputed_fixed_cost = float(fac_merged.loc[open_fac_mask, "fixed_cost_scenario"].astype(float).sum())

    cost_lookup = instance.transport_cost.assign(
        customer_id=instance.transport_cost["customer_id"].astype(str),
        facility_id=instance.transport_cost["facility_id"].astype(str),
        _raw_cost_per_unit=instance.transport_cost["cost_per_unit"].astype(float),
    )[["customer_id", "facility_id", "_raw_cost_per_unit"]]

    flows_with_costs = flows_clean[["customer_id", "facility_id", "flow"]].merge(
        cost_lookup,
        on=["customer_id", "facility_id"],
        how="left",
        validate="many_to_one",
    )
    if flows_with_costs["_raw_cost_per_unit"].isna().any():
        errors.append("Brak kosztu jednostkowego w transport_cost.csv dla części par w flows.csv.")
        recomputed_transport_cost = float("nan")
        recomputed_total_cost = float("nan")
    else:
        recomputed_transport_cost = float(
            (flows_with_costs["flow"] * flows_with_costs["_raw_cost_per_unit"]).sum()
        )
        recomputed_total_cost = recomputed_fixed_cost + recomputed_transport_cost

    reported_fixed_cost = float(metrics_row["fixed_cost"])
    reported_transport_cost = float(metrics_row["transport_cost"])
    reported_total_cost = float(metrics_row["total_cost"])

    if np.isnan(recomputed_total_cost):
        total_cost_abs_error = float("inf")
        cost_ok = False
    else:
        fixed_err = abs(recomputed_fixed_cost - reported_fixed_cost)
        trans_err = abs(recomputed_transport_cost - reported_transport_cost)
        total_cost_abs_error = abs(recomputed_total_cost - reported_total_cost)
        cost_ok = (fixed_err <= cost_tol) and (trans_err <= cost_tol) and (total_cost_abs_error <= cost_tol)

    is_valid = demand_ok and capacity_ok and open_only_ok and cost_ok and (len(errors) == 0)

    return ScenarioValidationResult(
        scenario_id=scenario_id,
        is_valid=is_valid,
        demand_ok=demand_ok,
        max_demand_abs_error=max_demand_abs_error,
        failed_customers=failed_customers,
        capacity_ok=capacity_ok,
        max_capacity_violation=max_capacity_violation,
        failed_facilities_capacity=failed_facilities_capacity,
        open_only_ok=open_only_ok,
        closed_facility_flow_total=closed_facility_flow_total,
        failed_closed_facilities=failed_closed_facilities,
        cost_ok=cost_ok,
        recomputed_fixed_cost=recomputed_fixed_cost,
        recomputed_transport_cost=recomputed_transport_cost,
        recomputed_total_cost=recomputed_total_cost,
        reported_fixed_cost=reported_fixed_cost,
        reported_transport_cost=reported_transport_cost,
        reported_total_cost=reported_total_cost,
        total_cost_abs_error=total_cost_abs_error,
        errors=errors,
    )


def validate_all_scenarios(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    save_report: bool = True,
    demand_tol: float = 1e-3,
    capacity_tol: float = 1e-3,
    flow_tol: float = 1e-6,
    cost_tol: float = 0.5,
) -> tuple[list[ScenarioValidationResult], pd.DataFrame]:
    """Waliduje wyniki wszystkich scenariuszy z scenario_config.csv i opcjonalnie zapisuje raport CSV."""
    scenario_config = load_scenario_config(data_dir=data_dir)
    results: list[ScenarioValidationResult] = []
    for sc_id in scenario_config["scenario_id"]:
        res = validate_scenario_results(
            scenario_id=str(sc_id),
            data_dir=data_dir,
            output_dir=output_dir,
            demand_tol=demand_tol,
            capacity_tol=capacity_tol,
            flow_tol=flow_tol,
            cost_tol=cost_tol,
        )
        results.append(res)

    report_df = pd.DataFrame([r.to_dict() for r in results])
    if save_report:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        report_df.to_csv(out_path / "validation_report.csv", index=False, float_format="%.6f")

    return results, report_df


def _print_validation_report(
    results: list[ScenarioValidationResult],
    report_path: Path | None,
) -> None:
    """Wypisuje czytelną tabelę walidacji wszystkich sprawdzonych scenariuszy."""
    print("\n=== Walidacja wyników scenariuszy (niezależne przeliczenie z CSV) ===")
    header = (
        f"{'Scenariusz':12s} | {'Status':6s} | {'Popyt':5s} | {'Pojemn.':7s} | "
        f"{'Otwarte':7s} | {'Koszt':5s} | {'Max błąd popytu':>15s} | {'Błąd kosztu':>12s}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        status_str = "PASS" if r.is_valid else "FAIL"
        print(
            f"{r.scenario_id:12s} | "
            f"{status_str:6s} | "
            f"{('OK' if r.demand_ok else 'ERR'):5s} | "
            f"{('OK' if r.capacity_ok else 'ERR'):7s} | "
            f"{('OK' if r.open_only_ok else 'ERR'):7s} | "
            f"{('OK' if r.cost_ok else 'ERR'):5s} | "
            f"{r.max_demand_abs_error:15.6f} | "
            f"{r.total_cost_abs_error:12.6f}"
        )
        if not r.is_valid:
            if r.failed_customers:
                print(f"    -> Błąd popytu dla klientów: {r.failed_customers[:5]}")
            if r.failed_facilities_capacity:
                print(f"    -> Przekroczenie pojemności: {r.failed_facilities_capacity[:5]}")
            if r.failed_closed_facilities:
                print(f"    -> Przepływ z zamkniętych magazynów: {r.failed_closed_facilities[:5]}")
            for err in r.errors:
                print(f"    -> {err}")

    if report_path is not None:
        print(f"\nZapisano raport walidacji do: {report_path}")


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Waliduje wyniki optymalizacji CFLP (popyt, pojemność, otwarte magazyny, koszt całkowity)."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Katalog z danymi wejściowymi (domyślnie: data/large/).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Katalog z wynikami CSV scenariuszy (domyślnie: results/).",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default=None,
        help="Opcjonalny pojedynczy scenario_id do sprawdzenia (domyślnie: wszystkie).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Nie zapisuje pliku results/validation_report.csv.",
    )
    args = parser.parse_args()

    if args.scenario:
        results = [
            validate_scenario_results(
                scenario_id=args.scenario,
                data_dir=args.data_dir,
                output_dir=args.output_dir,
            )
        ]
        report_path = None
    else:
        save_report = not args.no_save
        results, _ = validate_all_scenarios(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            save_report=save_report,
        )
        report_path = (args.output_dir / "validation_report.csv") if save_report else None

    _print_validation_report(results, report_path)
    if not all(r.is_valid for r in results):
        sys.exit(1)


if __name__ == "__main__":
    _cli()
