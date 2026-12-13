"""Runner analizy wrażliwości dla 7 scenariuszy oraz tabele summary.csv i facility_summary.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .data_loader import DEFAULT_DATA_DIR
from .sensitivity_plots import generate_all_plots
from .solver import DEFAULT_OUTPUT_DIR, solve


def load_scenario_config(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    base_scenario: str = "base",
) -> pd.DataFrame:
    """Wczytuje konfigurację scenariuszy z `scenario_config.csv` z bazą na początku."""
    config_path = Path(data_dir) / "scenario_config.csv"
    if not config_path.exists():
        raise FileNotFoundError(f"Brak pliku konfiguracji scenariuszy: {config_path}")

    config_df = pd.read_csv(config_path)
    required_cols = {
        "scenario_id",
        "capacity_multiplier",
        "fixed_cost_multiplier",
        "demand_multiplier",
        "scenario_family",
    }
    missing = required_cols - set(config_df.columns)
    if missing:
        raise ValueError(f"Brak wymaganych kolumn w scenario_config.csv: {sorted(missing)}")

    if base_scenario not in set(config_df["scenario_id"]):
        raise ValueError(
            f"W scenario_config.csv brak wymaganego scenariusza bazowego '{base_scenario}'."
        )

    is_base = config_df["scenario_id"] == base_scenario
    ordered_df = pd.concat(
        [config_df.loc[is_base], config_df.loc[~is_base]],
        ignore_index=True,
    )
    return ordered_df


def _require_output_file(file_path: Path, scenario_id: str) -> None:
    """Sprawdza istnienie wymaganego pliku wynikowego solvera."""
    if not file_path.exists():
        raise FileNotFoundError(
            f"Brak pliku wynikowego '{file_path}' dla scenariusza '{scenario_id}'. "
            f"Uruchom najpierw solver (bez flagi --skip-solve)."
        )


def _load_facilities_csv(scenario_dir: Path, scenario_id: str) -> pd.DataFrame:
    """Wczytuje i waliduje plik facilities.csv dla pojedynczego scenariusza."""
    facilities_path = scenario_dir / "facilities.csv"
    _require_output_file(facilities_path, scenario_id)

    facilities_df = pd.read_csv(facilities_path)
    required_cols = {"facility_id", "is_open"}
    missing = required_cols - set(facilities_df.columns)
    if missing:
        raise ValueError(
            f"Brak kolumn {sorted(missing)} w {facilities_path} dla scenariusza '{scenario_id}'."
        )

    if facilities_df["facility_id"].duplicated().any():
        dups = facilities_df.loc[facilities_df["facility_id"].duplicated(), "facility_id"].tolist()
        raise ValueError(
            f"Powtórzone facility_id w {facilities_path} dla scenariusza '{scenario_id}': {dups[:5]}."
        )

    if not facilities_df["is_open"].isin([0, 1]).all():
        raise ValueError(
            f"Kolumna is_open w {facilities_path} zawiera wartości spoza {{0, 1}}."
        )

    return facilities_df


def _load_scenario_outputs(
    scenario_dir: Path,
    scenario_id: str,
) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    """Wczytuje pliki metrics.csv, facilities.csv oraz flows.csv dla pojedynczego scenariusza."""
    metrics_path = scenario_dir / "metrics.csv"
    flows_path = scenario_dir / "flows.csv"

    _require_output_file(metrics_path, scenario_id)
    _require_output_file(flows_path, scenario_id)

    metrics_df = pd.read_csv(metrics_path)
    if len(metrics_df) != 1:
        raise ValueError(
            f"Oczekiwano dokładnie 1 wiersza w {metrics_path}, a wczytano {len(metrics_df)}."
        )

    facilities_df = _load_facilities_csv(scenario_dir, scenario_id)
    flows_df = pd.read_csv(flows_path)
    return metrics_df.iloc[0], facilities_df, flows_df


def _extract_primary_facilities(flows_df: pd.DataFrame, scenario_id: str) -> pd.Series:
    """Wyznacza mapowanie customer_id -> główny facility_id (is_primary == 1)."""
    primary_df = flows_df.loc[flows_df["is_primary"] == 1, ["customer_id", "facility_id"]]
    if primary_df.empty:
        raise ValueError(f"Brak wierszy z is_primary == 1 w flows.csv dla scenariusza '{scenario_id}'.")

    if primary_df["customer_id"].duplicated().any():
        dups = primary_df.loc[primary_df["customer_id"].duplicated(), "customer_id"].tolist()
        raise ValueError(
            f"Wielokrotne is_primary == 1 dla klientów w scenariuszu '{scenario_id}': {dups[:5]}."
        )

    all_customers = set(flows_df["customer_id"])
    primary_customers = set(primary_df["customer_id"])
    if all_customers != primary_customers:
        missing = sorted(all_customers - primary_customers)
        raise ValueError(
            f"Nie każdy klient ma przypisany główny magazyn w scenariuszu '{scenario_id}': {missing[:5]}."
        )

    return primary_df.set_index("customer_id")["facility_id"].sort_index()


def build_summary_table(
    scenario_config: pd.DataFrame,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    base_scenario: str = "base",
) -> pd.DataFrame:
    """Agreguje wyniki wszystkich scenariuszy do jednej tabeli porównawczej względem bazy."""
    out_path = Path(output_dir)
    if base_scenario not in set(scenario_config["scenario_id"]):
        raise ValueError(f"Brak scenariusza bazowego '{base_scenario}' w konfiguracji.")

    scenario_data: dict[str, tuple[pd.Series, pd.DataFrame, pd.Series]] = {}
    for scenario_id in scenario_config["scenario_id"]:
        metrics_row, facilities_df, flows_df = _load_scenario_outputs(
            out_path / str(scenario_id),
            str(scenario_id),
        )
        primary_series = _extract_primary_facilities(flows_df, str(scenario_id))
        scenario_data[str(scenario_id)] = (metrics_row, facilities_df, primary_series)

    base_metrics, base_facilities, base_primary = scenario_data[base_scenario]
    base_total_cost = float(base_metrics["total_cost"])
    base_fixed_cost = float(base_metrics["fixed_cost"])
    base_transport_cost = float(base_metrics["transport_cost"])
    base_open_set = set(base_facilities.loc[base_facilities["is_open"] == 1, "facility_id"])

    rows: list[dict[str, object]] = []
    for cfg in scenario_config.itertuples(index=False):
        sc_id = str(cfg.scenario_id)
        metrics_row, facilities_df, scen_primary = scenario_data[sc_id]

        if set(scen_primary.index) != set(base_primary.index):
            raise ValueError(
                f"Zbiór klientów w scenariuszu '{sc_id}' różni się od zbioru w '{base_scenario}'."
            )

        total_cost = float(metrics_row["total_cost"])
        fixed_cost = float(metrics_row["fixed_cost"])
        transport_cost = float(metrics_row["transport_cost"])

        open_set = set(facilities_df.loc[facilities_df["is_open"] == 1, "facility_id"])
        n_common_open = len(open_set & base_open_set)
        common_vs_scenario = n_common_open / len(open_set) if open_set else 0.0
        common_vs_base = n_common_open / len(base_open_set) if base_open_set else 0.0

        n_changed_primary = int((scen_primary.reindex(base_primary.index) != base_primary).sum())
        pct_changed_primary = n_changed_primary / len(base_primary) * 100.0

        mean_open_util = float(metrics_row["mean_open_utilization"])

        rows.append(
            {
                "scenario_id": sc_id,
                "scenario_family": str(cfg.scenario_family),
                "capacity_multiplier": float(cfg.capacity_multiplier),
                "fixed_cost_multiplier": float(cfg.fixed_cost_multiplier),
                "demand_multiplier": float(cfg.demand_multiplier),
                "status": str(metrics_row["status"]),
                "total_cost": total_cost,
                "fixed_cost": fixed_cost,
                "transport_cost": transport_cost,
                "fixed_cost_share_pct": (fixed_cost / total_cost * 100.0) if total_cost else 0.0,
                "transport_cost_share_pct": (transport_cost / total_cost * 100.0) if total_cost else 0.0,
                "cost_change_pct": ((total_cost - base_total_cost) / base_total_cost * 100.0)
                if base_total_cost
                else 0.0,
                "fixed_cost_change_pct": ((fixed_cost - base_fixed_cost) / base_fixed_cost * 100.0)
                if base_fixed_cost
                else 0.0,
                "transport_cost_change_pct": (
                    (transport_cost - base_transport_cost) / base_transport_cost * 100.0
                )
                if base_transport_cost
                else 0.0,
                "n_open_facilities": int(metrics_row["n_open_facilities"]),
                "mean_open_utilization": mean_open_util,
                "mean_open_utilization_pct": mean_open_util * 100.0,
                "n_common_open_with_base": n_common_open,
                "common_open_share_vs_scenario": common_vs_scenario,
                "common_open_share_vs_base": common_vs_base,
                "n_customers_changed_primary": n_changed_primary,
                "pct_customers_changed_primary": pct_changed_primary,
                "total_demand": float(metrics_row["total_demand"]),
                "total_capacity": float(metrics_row["total_capacity"]),
                "open_capacity": float(metrics_row["open_capacity"]),
                "mip_gap": float(metrics_row["mip_gap"]),
                "solve_time_sec": float(metrics_row["solve_time_sec"]),
            }
        )

    return pd.DataFrame(rows)


def build_facility_summary_table(
    scenario_config: pd.DataFrame,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> pd.DataFrame:
    """Buduje macierz otwarcia magazynów (0/1) oraz zlicza, w ilu scenariuszach każdy jest otwarty."""
    out_path = Path(output_dir)
    scenario_ids = [str(s) for s in scenario_config["scenario_id"]]
    if not scenario_ids:
        raise ValueError("Konfiguracja scenariuszy jest pusta.")

    per_scenario: dict[str, pd.Series] = {}
    reference_ids: set[str] | None = None

    for sc_id in scenario_ids:
        facilities_df = _load_facilities_csv(out_path / sc_id, sc_id)
        current_ids = set(facilities_df["facility_id"].astype(str))
        if reference_ids is None:
            reference_ids = current_ids
        elif current_ids != reference_ids:
            raise ValueError(
                f"Zbiór facility_id w scenariuszu '{sc_id}' różni się od scenariusza '{scenario_ids[0]}'."
            )

        per_scenario[sc_id] = (
            facilities_df.assign(facility_id=facilities_df["facility_id"].astype(str))
            .set_index("facility_id")["is_open"]
            .astype(int)
        )

    facility_df = pd.DataFrame(per_scenario).sort_index()
    facility_df = facility_df[scenario_ids]
    facility_df["open_scenarios_count"] = facility_df[scenario_ids].sum(axis=1).astype(int)
    facility_df["open_scenarios_share"] = facility_df["open_scenarios_count"] / len(scenario_ids)
    facility_df = facility_df.reset_index().rename(columns={"index": "facility_id"})
    return facility_df


def run_sensitivity_analysis(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    skip_solve: bool = False,
    generate_plots: bool = True,
    plots_dir: str | Path | None = None,
    mip_rel_gap: float = 1e-6,
    disp: bool = False,
    verbose: bool = True,
) -> dict[str, object]:
    """Uruchamia solve() dla wszystkich scenariuszy, zapisuje CSV i generuje wykresy."""
    data_path = Path(data_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    scenario_config = load_scenario_config(data_dir=data_path)

    if not skip_solve:
        total = len(scenario_config)
        for idx, sc_id in enumerate(scenario_config["scenario_id"], start=1):
            sc_name = str(sc_id)
            if verbose:
                print(f"[{idx}/{total}] Rozwiązywanie scenariusza '{sc_name}'...")
            res = solve(
                scenario_id=sc_name,
                data_dir=data_path,
                output_dir=out_path,
                save_files=True,
                mip_rel_gap=mip_rel_gap,
                disp=disp,
            )
            if verbose:
                print(
                    f"      status={res['status']} | otwarte={res['n_open_facilities']} | "
                    f"koszt={float(res['total_cost']):,.2f} | czas={float(res['solve_time_sec']):.2f}s"
                )

    summary_df = build_summary_table(scenario_config=scenario_config, output_dir=out_path)
    summary_path = out_path / "summary.csv"
    summary_df.to_csv(summary_path, index=False, float_format="%.6f")

    facility_summary_df = build_facility_summary_table(
        scenario_config=scenario_config,
        output_dir=out_path,
    )
    facility_summary_path = out_path / "facility_summary.csv"
    facility_summary_df.to_csv(facility_summary_path, index=False, float_format="%.6f")

    plot_files: dict[str, Path] = {}
    if generate_plots:
        target_plots_dir = Path(plots_dir) if plots_dir is not None else out_path / "plots"
        plot_files = generate_all_plots(
            summary_df=summary_df,
            facility_summary_df=facility_summary_df,
            plots_dir=target_plots_dir,
        )

    return {
        "summary_df": summary_df,
        "summary_file": summary_path,
        "facility_summary_df": facility_summary_df,
        "facility_summary_file": facility_summary_path,
        "plot_files": plot_files,
    }


def _print_summary_report(
    summary_df: pd.DataFrame,
    summary_path: Path,
    facility_summary_df: pd.DataFrame,
    facility_summary_path: Path,
    plot_files: dict[str, Path],
) -> None:
    """Wypisuje czytelne podsumowanie wyników analizy wrażliwości w konsoli."""
    print("\n=== Podsumowanie analizy wrażliwości (wszystkie 7 scenariuszy) ===")
    header = (
        f"{'Scenariusz':12s} | {'Koszt całk.':>13s} | {'Δ Koszt':>8s} | "
        f"{'Otw.':>4s} | {'Wsp.baza':>8s} | {'Śr.wyk.':>7s} | {'Zm.kl.':>7s}"
    )
    print(header)
    print("-" * len(header))
    for row in summary_df.itertuples(index=False):
        print(
            f"{row.scenario_id:12s} | "
            f"{row.total_cost:13,.2f} | "
            f"{row.cost_change_pct:+7.2f}% | "
            f"{row.n_open_facilities:4d} | "
            f"{row.common_open_share_vs_base * 100:7.1f}% | "
            f"{row.mean_open_utilization_pct:6.1f}% | "
            f"{row.n_customers_changed_primary:7d}"
        )

    n_scenarios = len(summary_df)
    counts_dist = (
        facility_summary_df["open_scenarios_count"]
        .value_counts()
        .reindex(range(n_scenarios, -1, -1), fill_value=0)
    )
    print("\n=== Częstość otwierania magazynów (50 lokalizacji) ===")
    dist_parts = [f"{k}/{n_scenarios}: {int(v)}" for k, v in counts_dist.items() if v > 0]
    print("  Liczba magazynów otwartych w k scenariuszach -> " + " | ".join(dist_parts))

    print(f"\nZapisano podsumowanie scenariuszy do: {summary_path}")
    print(f"Zapisano podsumowanie magazynów do:   {facility_summary_path}")
    if plot_files:
        print("Zapisano wykresy:")
        for key, path in plot_files.items():
            print(f"  - {key}: {path}")


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Uruchamia pełną analizę wrażliwości (7 scenariuszy), zapisuje "
            "results/summary.csv, results/facility_summary.csv oraz wykresy PNG."
        )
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
        help="Katalog wyjściowy na wyniki CSV (domyślnie: results/).",
    )
    parser.add_argument(
        "--skip-solve",
        action="store_true",
        help="Pomija wywołanie solvera i przelicza raporty oraz wykresy z istniejących plików.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Pomija generowanie wykresów PNG w results/plots/.",
    )
    args = parser.parse_args()

    result = run_sensitivity_analysis(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        skip_solve=args.skip_solve,
        generate_plots=not args.no_plots,
    )
    _print_summary_report(
        summary_df=result["summary_df"],  # type: ignore[arg-type]
        summary_path=Path(str(result["summary_file"])),
        facility_summary_df=result["facility_summary_df"],  # type: ignore[arg-type]
        facility_summary_path=Path(str(result["facility_summary_file"])),
        plot_files=result["plot_files"],  # type: ignore[arg-type]
    )


if __name__ == "__main__":
    _cli()
