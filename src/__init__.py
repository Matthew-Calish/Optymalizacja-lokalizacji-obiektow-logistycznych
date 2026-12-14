"""Pakiet optymalizacji lokalizacji obiektów logistycznych (CFLP)."""

from .data_loader import Instance, load_instance, validate_instance
from .eda import (
    build_scenario_data_summary,
    plot_demand_and_fixed_cost_histograms,
    plot_scenario_demand_vs_capacity,
    plot_spatial_distribution,
    run_eda,
)
from .map_viz import build_map_payload, generate_interactive_map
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
from .validator import (
    ScenarioValidationResult,
    validate_all_scenarios,
    validate_scenario_results,
)

__all__ = [
    "Instance",
    "ScenarioValidationResult",
    "Solution",
    "build_facility_summary_table",
    "build_map_payload",
    "build_scenario_data_summary",
    "build_summary_table",
    "generate_all_plots",
    "generate_bar_plots",
    "generate_interactive_map",
    "load_instance",
    "load_scenario_config",
    "plot_cost_breakdown",
    "plot_cost_change_pct",
    "plot_demand_and_fixed_cost_histograms",
    "plot_facility_scenario_matrix",
    "plot_open_facilities_count",
    "plot_scenario_demand_vs_capacity",
    "plot_spatial_distribution",
    "run_eda",
    "run_sensitivity_analysis",
    "save_solution_files",
    "solve",
    "solve_instance",
    "validate_all_scenarios",
    "validate_instance",
    "validate_scenario_results",
]
