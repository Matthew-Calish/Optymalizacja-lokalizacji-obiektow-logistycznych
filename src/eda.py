"""Eksploracja danych wejściowych (Student C): podsumowanie scenariuszy, histogramy i rozrzut."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data_loader import DEFAULT_DATA_DIR
from .sensitivity import load_scenario_config
from .sensitivity_plots import DEFAULT_PLOTS_DIR, _save_figure, _style_axes
from .solver import DEFAULT_OUTPUT_DIR


def _require_data_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Brak wymaganego pliku danych wejściowych: {path}")


def _load_scenario_tables(
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Wczytuje konfigurację scenariuszy oraz tabele klientów, popytu i magazynów."""
    data_path = Path(data_dir)
    scenario_config = load_scenario_config(data_dir=data_path)

    customers_path = data_path / "customers.csv"
    demand_path = data_path / "demand_scenarios.csv"
    facility_path = data_path / "facility_scenarios.csv"
    for fp in (customers_path, demand_path, facility_path):
        _require_data_file(fp)

    customers_df = pd.read_csv(customers_path)
    demand_df = pd.read_csv(demand_path)
    facility_df = pd.read_csv(facility_path)
    return scenario_config, customers_df, demand_df, facility_df


def build_scenario_data_summary(
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> pd.DataFrame:
    """Buduje tabelę podsumowującą liczbę klientów/magazynów oraz popyt i pojemność w scenariuszach."""
    scenario_config, _, demand_df, facility_df = _load_scenario_tables(data_dir)

    rows: list[dict[str, object]] = []
    for cfg in scenario_config.itertuples(index=False):
        sc_id = str(cfg.scenario_id)
        sc_demand = demand_df.loc[demand_df["scenario_id"] == sc_id]
        sc_fac = facility_df.loc[facility_df["scenario_id"] == sc_id]

        if sc_demand.empty:
            raise ValueError(f"Brak wierszy popytu dla scenariusza '{sc_id}' w demand_scenarios.csv.")
        if sc_fac.empty:
            raise ValueError(
                f"Brak wierszy magazynów dla scenariusza '{sc_id}' w facility_scenarios.csv."
            )

        demands = sc_demand["demand"].astype(float)
        capacities = sc_fac["capacity_scenario"].astype(float)
        fixed_costs = sc_fac["fixed_cost_scenario"].astype(float)

        total_demand = float(demands.sum())
        total_capacity = float(capacities.sum())
        capacity_surplus = total_capacity - total_demand
        demand_to_capacity_ratio = total_demand / total_capacity if total_capacity > 0 else 0.0
        demand_to_capacity_pct = demand_to_capacity_ratio * 100.0
        capacity_slack_pct = (capacity_surplus / total_capacity * 100.0) if total_capacity > 0 else 0.0

        rows.append(
            {
                "scenario_id": sc_id,
                "scenario_family": str(cfg.scenario_family),
                "capacity_multiplier": float(cfg.capacity_multiplier),
                "fixed_cost_multiplier": float(cfg.fixed_cost_multiplier),
                "demand_multiplier": float(cfg.demand_multiplier),
                "n_customers": int(sc_demand["customer_id"].nunique()),
                "n_facilities": int(sc_fac["facility_id"].nunique()),
                "total_demand": total_demand,
                "total_capacity": total_capacity,
                "capacity_surplus": capacity_surplus,
                "demand_to_capacity_ratio": demand_to_capacity_ratio,
                "demand_to_capacity_pct": demand_to_capacity_pct,
                "capacity_slack_pct": capacity_slack_pct,
                "min_demand": float(demands.min()),
                "mean_demand": float(demands.mean()),
                "median_demand": float(demands.median()),
                "max_demand": float(demands.max()),
                "min_fixed_cost": float(fixed_costs.min()),
                "mean_fixed_cost": float(fixed_costs.mean()),
                "median_fixed_cost": float(fixed_costs.median()),
                "max_fixed_cost": float(fixed_costs.max()),
                "min_capacity": float(capacities.min()),
                "mean_capacity": float(capacities.mean()),
                "median_capacity": float(capacities.median()),
                "max_capacity": float(capacities.max()),
            }
        )

    return pd.DataFrame(rows)


def plot_scenario_demand_vs_capacity(
    eda_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Rysuje porównanie łącznego popytu i łącznej pojemności we wszystkich scenariuszach."""
    required = {
        "scenario_id",
        "total_demand",
        "total_capacity",
        "demand_to_capacity_pct",
        "capacity_slack_pct",
    }
    missing = required - set(eda_df.columns)
    if missing:
        raise ValueError(f"Brak wymaganych kolumn w tabeli EDA: {sorted(missing)}")

    scenarios = eda_df["scenario_id"].astype(str).tolist()
    x = np.arange(len(scenarios))
    demands_k = eda_df["total_demand"].to_numpy(dtype=float) / 1e3
    caps_k = eda_df["total_capacity"].to_numpy(dtype=float) / 1e3
    ratios_pct = eda_df["demand_to_capacity_pct"].to_numpy(dtype=float)
    slack_pct = eda_df["capacity_slack_pct"].to_numpy(dtype=float)

    tightest_idx = int(np.argmax(ratios_pct))
    cap_colors = ["#c94a38" if i == tightest_idx else "#2b5c8f" for i in range(len(scenarios))]
    dem_colors = ["#e0823d"] * len(scenarios)

    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    width = 0.36
    ax.bar(x - width / 2.0, demands_k, width=width, color=dem_colors, label="Łączny popyt [tys.]")
    ax.bar(
        x + width / 2.0,
        caps_k,
        width=width,
        color=cap_colors,
        label="Łączna pojemność [tys.] (czerwony = najciaśniejszy bilans)",
    )

    y_max = float(max(np.max(demands_k), np.max(caps_k)))
    for i in range(len(scenarios)):
        top_y = max(demands_k[i], caps_k[i])
        is_tight = i == tightest_idx
        ax.text(
            x[i],
            top_y + y_max * 0.02,
            f"{ratios_pct[i]:.1f}%\n(zapas {slack_pct[i]:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold" if is_tight else "normal",
            color="#a61e1e" if is_tight else "#1f2933",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=10)
    ax.set_ylabel("Wolumen [tys. jednostek]", fontsize=10.5)
    ax.set_ylim(0.0, y_max * 1.24)
    ax.set_title(
        "Popyt vs pojemność sieci w 7 scenariuszach (wskaźnik wypełnienia popyt / pojemność)",
        fontsize=12.5,
        fontweight="bold",
        pad=28,
    )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
        fontsize=9.5,
    )
    _style_axes(ax)
    fig.tight_layout()
    return _save_figure(fig, output_path)


def plot_demand_and_fixed_cost_histograms(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    output_path: str | Path = DEFAULT_PLOTS_DIR / "eda_histograms.png",
    scenario_id: str = "base",
) -> Path:
    """Generuje histogramy popytu klientów oraz kosztów stałych magazynów dla wybranego scenariusza."""
    _, _, demand_df, facility_df = _load_scenario_tables(data_dir)
    sc_demand = demand_df.loc[demand_df["scenario_id"] == scenario_id, "demand"].astype(float)
    sc_fixed = facility_df.loc[
        facility_df["scenario_id"] == scenario_id, "fixed_cost_scenario"
    ].astype(float)

    if sc_demand.empty or sc_fixed.empty:
        raise ValueError(f"Brak danych dla scenariusza '{scenario_id}' w plikach wejściowych.")

    fig, (ax_dem, ax_fix) = plt.subplots(1, 2, figsize=(12.5, 5.2))

    # Lewy panel: histogram popytu klientów
    dem_vals = sc_demand.to_numpy(dtype=float)
    ax_dem.hist(dem_vals, bins=22, color="#4a89bd", edgecolor="white", alpha=0.9)
    dem_mean = float(np.mean(dem_vals))
    dem_med = float(np.median(dem_vals))
    ax_dem.axvline(dem_mean, color="#c94a38", linestyle="--", linewidth=1.8, label=f"Średnia: {dem_mean:.1f}")
    ax_dem.axvline(dem_med, color="#1f2933", linestyle=":", linewidth=1.8, label=f"Mediana: {dem_med:.1f}")
    ax_dem.set_xlabel("Popyt klienta [jednostki]", fontsize=10)
    ax_dem.set_ylabel("Liczba klientów", fontsize=10)
    ax_dem.set_title(
        f"Rozkład popytu klientów (n={len(dem_vals)}, scenariusz: {scenario_id})",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax_dem.legend(frameon=False, fontsize=9)
    ax_dem.text(
        0.97,
        0.82,
        f"Min: {np.min(dem_vals):.1f}\nMax: {np.max(dem_vals):.1f}\nSuma: {np.sum(dem_vals):,.1f}",
        transform=ax_dem.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd2d9"},
    )
    _style_axes(ax_dem)

    # Prawy panel: histogram kosztów stałych magazynów
    fix_vals_k = sc_fixed.to_numpy(dtype=float) / 1e3
    ax_fix.hist(fix_vals_k, bins=14, color="#2e8b57", edgecolor="white", alpha=0.9)
    fix_mean = float(np.mean(fix_vals_k))
    fix_med = float(np.median(fix_vals_k))
    ax_fix.axvline(fix_mean, color="#c94a38", linestyle="--", linewidth=1.8, label=f"Średnia: {fix_mean:.1f} tys.")
    ax_fix.axvline(fix_med, color="#1f2933", linestyle=":", linewidth=1.8, label=f"Mediana: {fix_med:.1f} tys.")
    ax_fix.set_xlabel("Koszt stały otwarcia magazynu [tys. jednostek]", fontsize=10)
    ax_fix.set_ylabel("Liczba magazynów", fontsize=10)
    ax_fix.set_title(
        f"Rozkład kosztów stałych magazynów (n={len(fix_vals_k)}, scenariusz: {scenario_id})",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax_fix.legend(frameon=False, fontsize=9)
    ax_fix.text(
        0.97,
        0.82,
        f"Min: {np.min(fix_vals_k):.1f} tys.\nMax: {np.max(fix_vals_k):.1f} tys.\nSuma: {np.sum(fix_vals_k):,.1f} tys.",
        transform=ax_fix.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd2d9"},
    )
    _style_axes(ax_fix)

    fig.tight_layout()
    return _save_figure(fig, output_path)


def plot_spatial_distribution(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    output_path: str | Path = DEFAULT_PLOTS_DIR / "eda_locations_scatter.png",
    scenario_id: str = "base",
) -> Path:
    """Generuje wykres rozrzutu położeń klientów i magazynów kandydackich."""
    _, customers_df, demand_df, facility_df = _load_scenario_tables(data_dir)

    sc_demand = demand_df.loc[demand_df["scenario_id"] == scenario_id, ["customer_id", "demand"]]
    sc_fac = facility_df.loc[facility_df["scenario_id"] == scenario_id]
    if sc_demand.empty or sc_fac.empty:
        raise ValueError(f"Brak danych dla scenariusza '{scenario_id}'.")

    cust_merged = customers_df[["customer_id", "x", "y"]].merge(
        sc_demand, on="customer_id", how="inner"
    )
    if len(cust_merged) != len(customers_df):
        raise ValueError("Niespójne customer_id pomiędzy customers.csv i demand_scenarios.csv.")

    mean_lat = float(pd.concat([cust_merged["y"], sc_fac["y"]]).mean())
    cos_lat = max(math.cos(math.radians(mean_lat)), 0.2)

    cap = sc_fac["capacity_scenario"].to_numpy(dtype=float)
    cap_min, cap_max = float(np.min(cap)), float(np.max(cap))
    if cap_max > cap_min:
        fac_sizes = 90.0 + 210.0 * (cap - cap_min) / (cap_max - cap_min)
    else:
        fac_sizes = np.full(len(cap), 160.0)

    dem = cust_merged["demand"].to_numpy(dtype=float)
    dem_min, dem_max = float(np.min(dem)), float(np.max(dem))
    if dem_max > dem_min:
        cust_sizes = 18.0 + 48.0 * (dem - dem_min) / (dem_max - dem_min)
    else:
        cust_sizes = np.full(len(dem), 30.0)

    fig, ax = plt.subplots(figsize=(8.8, 8.2))
    ax.scatter(
        cust_merged["x"],
        cust_merged["y"],
        s=cust_sizes,
        c="#4a89bd",
        alpha=0.55,
        edgecolors="#1f4e78",
        linewidths=0.4,
        label=f"Klienci (n={len(cust_merged)}, rozmiar ~ popyt)",
        zorder=2,
    )
    ax.scatter(
        sc_fac["x"],
        sc_fac["y"],
        s=fac_sizes,
        c="#e0823d",
        alpha=0.92,
        edgecolors="#1f2933",
        linewidths=1.1,
        marker="^",
        label=f"Magazyny kandydackie (n={len(sc_fac)}, rozmiar ~ pojemność)",
        zorder=3,
    )

    ax.set_aspect(1.0 / cos_lat, adjustable="datalim")
    ax.set_xlabel("Długość geograficzna (X)", fontsize=10.5)
    ax.set_ylabel("Szerokość geograficzna (Y)", fontsize=10.5)
    ax.set_title(
        f"Rozmieszczenie przestrzenne klientów i magazynów (scenariusz: {scenario_id})",
        fontsize=12.5,
        fontweight="bold",
        pad=26,
    )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
        fontsize=9.5,
    )
    _style_axes(ax, grid_axis="both")
    fig.tight_layout()
    return _save_figure(fig, output_path)


def run_eda(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    plots_dir: str | Path | None = None,
    generate_plots: bool = True,
    scenario_id: str = "base",
) -> dict[str, object]:
    """Wykonuje pełną eksplorację danych: zapisuje results/eda_summary.csv i wykresy EDA."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    eda_df = build_scenario_data_summary(data_dir=data_dir)
    eda_summary_path = out_path / "eda_summary.csv"
    eda_df.to_csv(eda_summary_path, index=False, float_format="%.6f")

    plot_files: dict[str, Path] = {}
    if generate_plots:
        target_plots = Path(plots_dir) if plots_dir is not None else out_path / "plots"
        target_plots.mkdir(parents=True, exist_ok=True)
        plot_files["eda_demand_vs_capacity_plot"] = plot_scenario_demand_vs_capacity(
            eda_df=eda_df,
            output_path=target_plots / "eda_demand_vs_capacity.png",
        )
        plot_files["eda_histograms_plot"] = plot_demand_and_fixed_cost_histograms(
            data_dir=data_dir,
            output_path=target_plots / "eda_histograms.png",
            scenario_id=scenario_id,
        )
        plot_files["eda_locations_scatter_plot"] = plot_spatial_distribution(
            data_dir=data_dir,
            output_path=target_plots / "eda_locations_scatter.png",
            scenario_id=scenario_id,
        )

    return {
        "eda_df": eda_df,
        "eda_summary_file": eda_summary_path,
        "plot_files": plot_files,
    }


def _print_eda_report(
    eda_df: pd.DataFrame,
    eda_summary_path: Path,
    plot_files: dict[str, Path],
) -> None:
    """Wypisuje czytelne podsumowanie eksploracji danych w konsoli."""
    print("\n=== Eksploracja danych (EDA) we wszystkich scenariuszach ===")
    header = (
        f"{'Scenariusz':12s} | {'Klienci':>7s} | {'Mag.':>4s} | "
        f"{'Suma popytu':>12s} | {'Suma pojemn.':>12s} | {'Popyt/Poj.':>10s} | {'Zapas':>7s}"
    )
    print(header)
    print("-" * len(header))
    for row in eda_df.itertuples(index=False):
        print(
            f"{row.scenario_id:12s} | "
            f"{row.n_customers:7d} | "
            f"{row.n_facilities:4d} | "
            f"{row.total_demand:12,.2f} | "
            f"{row.total_capacity:12,.2f} | "
            f"{row.demand_to_capacity_pct:9.2f}% | "
            f"{row.capacity_slack_pct:6.2f}%"
        )

    tightest = eda_df.loc[eda_df["demand_to_capacity_pct"].idxmax()]
    print(
        f"\nNajciaśniejszy bilans pojemności: '{tightest['scenario_id']}' "
        f"(popyt stanowi {float(tightest['demand_to_capacity_pct']):.2f}% pojemności, "
        f"zapas = {float(tightest['capacity_surplus']):,.2f} jedn. / {float(tightest['capacity_slack_pct']):.2f}%)."
    )
    print(f"Zapisano podsumowanie EDA do: {eda_summary_path}")
    if plot_files:
        print("Zapisano wykresy EDA:")
        for key, path in plot_files.items():
            print(f"  - {key}: {path}")


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Eksploracja danych wejściowych CFLP (podsumowanie scenariuszy, histogramy, mapa rozrzutu)."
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
        help="Katalog wyjściowy na eda_summary.csv (domyślnie: results/).",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=None,
        help="Katalog wyjściowy na wykresy PNG (domyślnie: <output-dir>/plots/).",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default="base",
        help="Scenariusz prezentowany na histogramach i wykresie rozrzutu (domyślnie: base).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Zapisuje tylko eda_summary.csv bez generowania wykresów PNG.",
    )
    args = parser.parse_args()

    result = run_eda(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        plots_dir=args.plots_dir,
        generate_plots=not args.no_plots,
        scenario_id=args.scenario,
    )
    _print_eda_report(
        eda_df=result["eda_df"],  # type: ignore[arg-type]
        eda_summary_path=Path(str(result["eda_summary_file"])),
        plot_files=result["plot_files"],  # type: ignore[arg-type]
    )


if __name__ == "__main__":
    _cli()
