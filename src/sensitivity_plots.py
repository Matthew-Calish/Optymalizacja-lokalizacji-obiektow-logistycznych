"""Krok 4 i 5 (Student B): Wykresy analizy wrażliwości dla 7 scenariuszy."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .solver import DEFAULT_OUTPUT_DIR

DEFAULT_PLOTS_DIR = DEFAULT_OUTPUT_DIR / "plots"

_COLOR_FIXED = "#2b5c8f"
_COLOR_TRANSPORT = "#e0823d"
_COLOR_BASE = "#1f4e78"
_COLOR_SCENARIO = "#4a89bd"
_COLOR_DECREASE = "#2e8b57"
_COLOR_INCREASE = "#c94a38"
_COLOR_NEUTRAL = "#6c757d"


def _style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Nakłada spójny styl osi (bez górnej/prawej ramki, delikatna siatka)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#b0b8c4")
    ax.spines["bottom"].set_color("#b0b8c4")
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.4, color="#b0b8c4")


def _save_figure(fig: plt.Figure, output_path: str | Path) -> Path:
    """Zapisuje figurę do pliku PNG i zamyka ją w pamięci."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return target


def _validate_summary_columns(summary_df: pd.DataFrame, required: set[str]) -> None:
    """Sprawdza obecność wymaganych kolumn w tabeli summary.csv."""
    missing = required - set(summary_df.columns)
    if missing:
        raise ValueError(f"Brak wymaganych kolumn w summary.csv: {sorted(missing)}")


def plot_cost_breakdown(summary_df: pd.DataFrame, output_path: str | Path) -> Path:
    """Generuje skumulowany wykres słupkowy kosztu stałego i transportu dla scenariuszy."""
    _validate_summary_columns(
        summary_df,
        {
            "scenario_id",
            "total_cost",
            "fixed_cost",
            "transport_cost",
            "fixed_cost_share_pct",
            "transport_cost_share_pct",
        },
    )

    scenarios = summary_df["scenario_id"].astype(str).tolist()
    x = np.arange(len(scenarios))
    fixed_mln = summary_df["fixed_cost"].to_numpy(dtype=float) / 1e6
    trans_mln = summary_df["transport_cost"].to_numpy(dtype=float) / 1e6
    total_mln = summary_df["total_cost"].to_numpy(dtype=float) / 1e6
    fixed_share = summary_df["fixed_cost_share_pct"].to_numpy(dtype=float)
    trans_share = summary_df["transport_cost_share_pct"].to_numpy(dtype=float)

    base_rows = summary_df.loc[summary_df["scenario_id"] == "base", "total_cost"]
    base_total_mln = float(base_rows.iloc[0]) / 1e6 if not base_rows.empty else float(total_mln[0])

    fig, ax = plt.subplots(figsize=(11, 6.2))
    bar_width = 0.62

    ax.bar(
        x,
        fixed_mln,
        width=bar_width,
        color=_COLOR_FIXED,
        label="Koszt stały otwarcia",
    )
    ax.bar(
        x,
        trans_mln,
        width=bar_width,
        bottom=fixed_mln,
        color=_COLOR_TRANSPORT,
        label="Koszt transportu",
    )

    ax.axhline(
        base_total_mln,
        color="#333333",
        linestyle="--",
        linewidth=1.3,
        label=f"Koszt całkowity bazy ({base_total_mln:.2f} mln)",
    )

    max_total = float(np.max(total_mln))
    for i in range(len(scenarios)):
        ax.text(
            x[i],
            fixed_mln[i] / 2.0,
            f"{fixed_mln[i]:.2f}\n({fixed_share[i]:.1f}%)",
            ha="center",
            va="center",
            color="white",
            fontsize=8.5,
            fontweight="bold",
        )
        ax.text(
            x[i],
            fixed_mln[i] + trans_mln[i] / 2.0,
            f"{trans_mln[i]:.2f}\n({trans_share[i]:.1f}%)",
            ha="center",
            va="center",
            color="white",
            fontsize=8.5,
            fontweight="bold",
        )
        ax.text(
            x[i],
            total_mln[i] + max_total * 0.02,
            f"{total_mln[i]:.2f} mln",
            ha="center",
            va="bottom",
            color="#1f2933",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=10)
    ax.set_ylabel("Koszt [mln jednostek]", fontsize=10.5)
    ax.set_ylim(0.0, max_total * 1.20)
    ax.set_title(
        "Struktura kosztu całkowitego w 7 scenariuszach (koszt stały + transport)",
        fontsize=12.5,
        fontweight="bold",
        pad=30,
    )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=False,
        fontsize=9.5,
    )
    _style_axes(ax)
    fig.tight_layout()
    return _save_figure(fig, output_path)


def plot_open_facilities_count(
    summary_df: pd.DataFrame,
    output_path: str | Path,
    max_facilities: int = 50,
) -> Path:
    """Generuje wykres słupkowy liczby otwartych magazynów w każdym scenariuszu."""
    _validate_summary_columns(
        summary_df,
        {"scenario_id", "n_open_facilities", "mean_open_utilization_pct"},
    )

    scenarios = summary_df["scenario_id"].astype(str).tolist()
    x = np.arange(len(scenarios))
    counts = summary_df["n_open_facilities"].to_numpy(dtype=int)
    util_pct = summary_df["mean_open_utilization_pct"].to_numpy(dtype=float)

    base_rows = summary_df.loc[summary_df["scenario_id"] == "base", "n_open_facilities"]
    base_count = int(base_rows.iloc[0]) if not base_rows.empty else int(counts[0])

    colors = [_COLOR_BASE if sc == "base" else _COLOR_SCENARIO for sc in scenarios]

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    bars = ax.bar(x, counts, width=0.58, color=colors)

    ax.axhline(
        max_facilities,
        color="#c94a38",
        linestyle="--",
        linewidth=1.3,
        label=f"Maksymalna liczba lokalizacji ({max_facilities})",
    )
    ax.axhline(
        base_count,
        color="#333333",
        linestyle=":",
        linewidth=1.3,
        label=f"Poziom bazowy ({base_count})",
    )

    y_upper = max(max_facilities, int(np.max(counts))) * 1.18
    for bar, count, util in zip(bars, counts, util_pct):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            count + y_upper * 0.015,
            f"{count}\n({util:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#1f2933",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=10)
    ax.set_ylabel("Liczba otwartych magazynów", fontsize=10.5)
    ax.set_ylim(0, y_upper)
    ax.set_title(
        "Liczba otwartych magazynów oraz średnie wykorzystanie pojemności (%)",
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


def plot_cost_change_pct(summary_df: pd.DataFrame, output_path: str | Path) -> Path:
    """Generuje wykres słupkowy procentowej zmiany kosztu całkowitego względem bazy."""
    _validate_summary_columns(summary_df, {"scenario_id", "cost_change_pct"})

    scenarios = summary_df["scenario_id"].astype(str).tolist()
    x = np.arange(len(scenarios))
    changes = summary_df["cost_change_pct"].to_numpy(dtype=float)

    colors: list[str] = []
    for sc, val in zip(scenarios, changes):
        if sc == "base" or abs(val) < 1e-9:
            colors.append(_COLOR_NEUTRAL)
        elif val < 0:
            colors.append(_COLOR_DECREASE)
        else:
            colors.append(_COLOR_INCREASE)

    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    ax.bar(x, changes, width=0.58, color=colors)
    ax.axhline(0.0, color="#333333", linewidth=1.1)

    min_val = min(0.0, float(np.min(changes)))
    max_val = max(0.0, float(np.max(changes)))
    span = max(max_val - min_val, 10.0)
    offset = span * 0.025

    for i, val in enumerate(changes):
        if val < -1e-9:
            y_pos = val - offset
            va = "top"
            label = f"{val:+.2f}%"
        elif val > 1e-9:
            y_pos = val + offset
            va = "bottom"
            label = f"{val:+.2f}%"
        else:
            y_pos = offset
            va = "bottom"
            label = "0.00%"

        ax.text(
            x[i],
            y_pos,
            label,
            ha="center",
            va=va,
            fontsize=9.5,
            fontweight="bold",
            color="#1f2933",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=10)
    ax.set_ylabel("Zmiana kosztu całkowitego względem bazy [%]", fontsize=10.5)
    ax.set_ylim(min_val - span * 0.18, max_val + span * 0.18)
    ax.set_title(
        "Względna zmiana kosztu całkowitego w 6 scenariuszach względem bazy (%)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    _style_axes(ax)
    fig.tight_layout()
    return _save_figure(fig, output_path)


def plot_facility_scenario_matrix(
    facility_summary_df: pd.DataFrame,
    output_path: str | Path,
    scenario_order: list[str] | None = None,
    sort_by: str = "frequency",
) -> Path:
    """Generuje kolorową macierz decyzji otwarcia magazynów (magazyn × scenariusz)."""
    meta_cols = {"facility_id", "open_scenarios_count", "open_scenarios_share"}
    if "facility_id" not in facility_summary_df.columns:
        raise ValueError("Brak kolumny 'facility_id' w facility_summary.csv.")

    if scenario_order is not None:
        scenario_cols = [str(s) for s in scenario_order]
        missing = set(scenario_cols) - set(facility_summary_df.columns)
        if missing:
            raise ValueError(f"Brak kolumn scenariuszy w facility_summary.csv: {sorted(missing)}")
    else:
        scenario_cols = [c for c in facility_summary_df.columns if c not in meta_cols]

    if not scenario_cols:
        raise ValueError("Brak kolumn scenariuszy do wyrysowania macierzy.")

    df = facility_summary_df.copy()
    if "open_scenarios_count" not in df.columns:
        df["open_scenarios_count"] = df[scenario_cols].sum(axis=1).astype(int)

    if sort_by == "frequency":
        sort_cols = ["open_scenarios_count"]
        ascending = [False]
        if "base" in scenario_cols:
            sort_cols.append("base")
            ascending.append(False)
        sort_cols.append("facility_id")
        ascending.append(True)
        df = df.sort_values(sort_cols, ascending=ascending).reset_index(drop=True)
    elif sort_by == "facility_id":
        df = df.sort_values("facility_id", ascending=True).reset_index(drop=True)
    else:
        raise ValueError(
            f"Nieznana wartość sort_by='{sort_by}'. Dozwolone: 'frequency', 'facility_id'."
        )

    matrix = df[scenario_cols].to_numpy(dtype=int)
    n_rows, n_cols = matrix.shape
    facility_labels = df["facility_id"].astype(str).tolist()
    counts = df["open_scenarios_count"].to_numpy(dtype=int)
    col_totals = matrix.sum(axis=0)
    x_labels = [f"{sc}\n({int(tot)})" for sc, tot in zip(scenario_cols, col_totals)]

    cmap = ListedColormap(["#e6e9ef", "#2e8b57"])

    fig, ax = plt.subplots(figsize=(9.5, 13.8))
    ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=0, vmax=1, interpolation="nearest")

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(x_labels, fontsize=9.5, fontweight="bold")
    ax.tick_params(axis="x", top=True, labeltop=True, bottom=True, labelbottom=True, pad=4)

    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(facility_labels, fontsize=8.5)
    ax.set_ylabel("Magazyn kandydacki", fontsize=10.5)

    # Białe linie oddzielające poszczególne komórki macierzy
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.3)
    ax.tick_params(which="minor", bottom=False, left=False, top=False)

    for r in range(n_rows):
        for c in range(n_cols):
            val = int(matrix[r, c])
            ax.text(
                c,
                r,
                "1" if val == 1 else "0",
                ha="center",
                va="center",
                fontsize=7.5,
                fontweight="bold" if val == 1 else "normal",
                color="white" if val == 1 else "#7b8794",
            )

    ax_right = ax.twinx()
    ax_right.set_ylim(ax.get_ylim())
    ax_right.set_yticks(np.arange(n_rows))
    ax_right.set_yticklabels([f"{int(cnt)}/{n_cols}" for cnt in counts], fontsize=8.5)
    ax_right.set_ylabel("Liczba scenariuszy z otwartym magazynem", fontsize=10.5, labelpad=10)
    ax_right.tick_params(axis="y", length=0)

    for spine in ("top", "right", "bottom", "left"):
        ax.spines[spine].set_color("#b0b8c4")
        ax_right.spines[spine].set_visible(False)

    legend_handles = [
        Patch(facecolor="#2e8b57", edgecolor="white", label="Otwarty (1)"),
        Patch(facecolor="#e6e9ef", edgecolor="#cbd2d9", label="Zamknięty (0)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.045),
        ncol=2,
        frameon=False,
        fontsize=9.5,
    )

    sort_note = (
        "posortowano wg częstości otwarcia"
        if sort_by == "frequency"
        else "posortowano wg ID magazynu"
    )
    ax.set_title(
        f"Decyzje otwarcia magazynów (magazyn × scenariusz, {sort_note})",
        fontsize=12.5,
        fontweight="bold",
        pad=72,
    )
    fig.tight_layout()
    return _save_figure(fig, output_path)


def generate_bar_plots(
    summary_df: pd.DataFrame,
    plots_dir: str | Path = DEFAULT_PLOTS_DIR,
) -> dict[str, Path]:
    """Generuje komplet 3 wykresów słupkowych na podstawie tabeli summary_df."""
    target_dir = Path(plots_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    return {
        "cost_breakdown_plot": plot_cost_breakdown(
            summary_df=summary_df,
            output_path=target_dir / "cost_breakdown.png",
        ),
        "open_facilities_plot": plot_open_facilities_count(
            summary_df=summary_df,
            output_path=target_dir / "open_facilities_count.png",
        ),
        "cost_change_pct_plot": plot_cost_change_pct(
            summary_df=summary_df,
            output_path=target_dir / "cost_change_pct.png",
        ),
    }


def generate_all_plots(
    summary_df: pd.DataFrame,
    facility_summary_df: pd.DataFrame,
    plots_dir: str | Path = DEFAULT_PLOTS_DIR,
    sort_facilities_by: str = "frequency",
) -> dict[str, Path]:
    """Generuje komplet 4 wykresów analizy wrażliwości do katalogu plots_dir."""
    paths = generate_bar_plots(summary_df=summary_df, plots_dir=plots_dir)
    scenario_order = summary_df["scenario_id"].astype(str).tolist()
    paths["facility_matrix_plot"] = plot_facility_scenario_matrix(
        facility_summary_df=facility_summary_df,
        output_path=Path(plots_dir) / "facility_scenario_matrix.png",
        scenario_order=scenario_order,
        sort_by=sort_facilities_by,
    )
    return paths


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generuje komplet wykresów analizy wrażliwości na podstawie "
            "results/summary.csv i results/facility_summary.csv."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Katalog z plikami wynikowymi CSV (domyślnie: results/).",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=None,
        help="Katalog wyjściowy na wykresy PNG (domyślnie: <output-dir>/plots/).",
    )
    parser.add_argument(
        "--sort-facilities-by",
        choices=("frequency", "facility_id"),
        default="frequency",
        help="Sortowanie wierszy w macierzy magazyn × scenariusz (domyślnie: frequency).",
    )
    args = parser.parse_args()

    summary_path = args.output_dir / "summary.csv"
    facility_summary_path = args.output_dir / "facility_summary.csv"
    for fp in (summary_path, facility_summary_path):
        if not fp.exists():
            raise FileNotFoundError(
                f"Brak pliku {fp}. Uruchom najpierw: python -m src.sensitivity"
            )

    summary_df = pd.read_csv(summary_path)
    facility_summary_df = pd.read_csv(facility_summary_path)
    plots_dir = args.plots_dir if args.plots_dir is not None else args.output_dir / "plots"
    paths = generate_all_plots(
        summary_df=summary_df,
        facility_summary_df=facility_summary_df,
        plots_dir=plots_dir,
        sort_facilities_by=args.sort_facilities_by,
    )

    print("Wygenerowano wykresy analizy wrażliwości:")
    for key, path in paths.items():
        print(f"  - {key}: {path}")


if __name__ == "__main__":
    _cli()
