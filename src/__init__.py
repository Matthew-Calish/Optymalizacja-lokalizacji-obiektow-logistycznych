"""Pakiet optymalizacji lokalizacji obiektów logistycznych (CFLP)."""

from .data_loader import Instance, load_instance, validate_instance
from .model import Solution, solve_instance
from .sensitivity import (
    build_facility_summary_table,
    build_summary_table,
    load_scenario_config,
    run_sensitivity_analysis,
)
from .sensitivity_plots import (
    generate_all_plots,
    generate_bar_plots,
    plot_cost_breakdown,
    plot_cost_change_pct,
    plot_facility_scenario_matrix,
    plot_open_facilities_count,
)
from .solver import save_solution_files, solve

__all__ = [
    "Instance",
    "Solution",
    "build_facility_summary_table",
    "build_summary_table",
    "generate_all_plots",
    "generate_bar_plots",
    "load_instance",
    "load_scenario_config",
    "plot_cost_breakdown",
    "plot_cost_change_pct",
    "plot_facility_scenario_matrix",
    "plot_open_facilities_count",
    "run_sensitivity_analysis",
    "save_solution_files",
    "solve",
    "solve_instance",
    "validate_instance",
]
