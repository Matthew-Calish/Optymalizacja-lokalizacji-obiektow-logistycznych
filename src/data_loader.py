"""Wczytywanie danych scenariusza i kontrola jakości danych"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "large"


@dataclass
class Instance:
    """Kompletna, zwalidowana instancja problemu lokalizacji magazynów (CFLP).

    Atrybuty:
        scenario_id: Identyfikator scenariusza (np. 'base', 'capacity75').
        customers: Tabela popytu klientów posortowana po customer_id.
        facilities: Tabela magazynów posortowana po facility_id.
        transport_cost: Tabela kosztów jednostkowych transportu (customer_id, facility_id, cost_per_unit).
        cost_matrix: Macierz kosztów transportu (wiersze = customer_id, kolumny = facility_id).
    """

    scenario_id: str
    customers: pd.DataFrame
    facilities: pd.DataFrame
    transport_cost: pd.DataFrame
    cost_matrix: pd.DataFrame

    @property
    def n_customers(self) -> int:
        return len(self.customers)

    @property
    def n_facilities(self) -> int:
        return len(self.facilities)

    @property
    def total_demand(self) -> float:
        return float(self.customers["demand"].sum())

    @property
    def total_capacity(self) -> float:
        return float(self.facilities["capacity_scenario"].sum())


def validate_instance(
    customers: pd.DataFrame,
    facilities: pd.DataFrame,
    transport_cost: pd.DataFrame,
    expected_costs_per_customer: int | None = 50,
) -> None:
    """Przeprowadza kontrolę jakości danych wejściowych.

    Sprawdza:
    1. Brak pustych pól (NaN / pustych napisów) we wszystkich trzech tabelach.
    2. Brak powtórzeń (unikalni klienci, unikalne magazyny, unikalne pary klient-magazyn).
    3. Liczbę kosztów transportu dla każdego klienta (domyślnie dokładnie 50) oraz zgodność identyfikatorów.
    4. Dodatni popyt każdego klienta (demand > 0) oraz poprawne znaki pojemności i kosztów.

    Rzuca ValueError z czytelnym opisem w przypadku wykrycia błędu.
    """
    if customers.empty:
        raise ValueError("Tabela klientów (demand_scenarios) dla wybranego scenariusza jest pusta.")
    if facilities.empty:
        raise ValueError("Tabela magazynów (facility_scenarios) dla wybranego scenariusza jest pusta.")
    if transport_cost.empty:
        raise ValueError("Tabela kosztów transportu (transport_cost) jest pusta.")

    # 1. Brak pustych pól (NaN oraz białych znaków w kolumnach tekstowych)
    for name, df in [
        ("demand_scenarios", customers),
        ("facility_scenarios", facilities),
        ("transport_cost", transport_cost),
    ]:
        if df.isna().any().any():
            bad_cols = df.columns[df.isna().any()].tolist()
            raise ValueError(f"Wykryto puste pola (NaN) w tabeli '{name}' w kolumnach: {bad_cols}.")

        str_cols = df.select_dtypes(include=["object", "string"]).columns
        for col in str_cols:
            if (df[col].astype(str).str.strip() == "").any():
                raise ValueError(f"Wykryto puste napisy w tabeli '{name}', kolumna '{col}'.")

    # 2. Brak powtórzeń
    if customers["customer_id"].duplicated().any():
        dups = customers.loc[customers["customer_id"].duplicated(), "customer_id"].unique().tolist()
        raise ValueError(f"Powtórzone customer_id w danych popytu: {dups[:5]}.")

    if facilities["facility_id"].duplicated().any():
        dups = facilities.loc[facilities["facility_id"].duplicated(), "facility_id"].unique().tolist()
        raise ValueError(f"Powtórzone facility_id w danych magazynów: {dups[:5]}.")

    if transport_cost.duplicated(subset=["customer_id", "facility_id"]).any():
        raise ValueError("Powtórzone pary (customer_id, facility_id) w transport_cost.csv.")

    # 3. Każdy klient ma 50 kosztów transportu (i dokładnie dla znanych magazynów)
    customer_ids = set(customers["customer_id"])
    facility_ids = set(facilities["facility_id"])

    if expected_costs_per_customer is not None and len(facility_ids) != expected_costs_per_customer:
        raise ValueError(
            f"Oczekiwano {expected_costs_per_customer} magazynów, a wczytano {len(facility_ids)}."
        )

    unknown_customers = set(transport_cost["customer_id"]) - customer_ids
    if unknown_customers:
        raise ValueError(
            f"W transport_cost występują nieznani klienci: {sorted(unknown_customers)[:5]}."
        )

    unknown_facilities = set(transport_cost["facility_id"]) - facility_ids
    if unknown_facilities:
        raise ValueError(
            f"W transport_cost występują nieznane magazyny: {sorted(unknown_facilities)[:5]}."
        )

    target_count = (
        expected_costs_per_customer
        if expected_costs_per_customer is not None
        else len(facility_ids)
    )
    counts_per_customer = (
        transport_cost.groupby("customer_id")["facility_id"]
        .count()
        .reindex(customers["customer_id"], fill_value=0)
    )
    bad_counts = counts_per_customer[counts_per_customer != target_count]
    if not bad_counts.empty:
        sample = bad_counts.head(5).to_dict()
        raise ValueError(
            f"Nie każdy klient ma dokładnie {target_count} kosztów transportu. Przykłady: {sample}."
        )

    # 4. Popyt dodatni oraz sensowność pozostałych parametrów liczbowych
    if (customers["demand"] <= 0).any():
        bad = customers.loc[customers["demand"] <= 0, ["customer_id", "demand"]].head(5).to_dict("records")
        raise ValueError(f"Popyt musi być dodatni (demand > 0). Błędne wiersze: {bad}.")

    if (facilities["capacity_scenario"] <= 0).any():
        raise ValueError("Pojemność magazynów (capacity_scenario) musi być dodatnia.")

    if (facilities["fixed_cost_scenario"] < 0).any():
        raise ValueError("Koszt stały magazynu (fixed_cost_scenario) nie może być ujemny.")

    if (transport_cost["cost_per_unit"] < 0).any():
        raise ValueError("Jednostkowy koszt transportu (cost_per_unit) nie może być ujemny.")

    total_demand = float(customers["demand"].sum())
    total_capacity = float(facilities["capacity_scenario"].sum())
    if total_capacity < total_demand:
        raise ValueError(
            f"Instancja sprzeczna: łączna pojemność magazynów ({total_capacity:.2f}) "
            f"jest mniejsza niż łączny popyt ({total_demand:.2f})."
        )


def load_instance(
    scenario_id: str,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    expected_costs_per_customer: int | None = 50,
) -> Instance:
    """Wczytuje i waliduje dane wybranego scenariusza z plików CSV.

    Argumenty:
        scenario_id: Nazwa scenariusza, np. 'base', 'capacity75', 'demand120'.
        data_dir: Ścieżka do katalogu z plikami facility_scenarios.csv,
            demand_scenarios.csv i transport_cost.csv.
        expected_costs_per_customer: Oczekiwana liczba kosztów transportu na klienta
            (50 dla pełnej instancji; None przy niestandardowych podzbiorach).

    Zwraca:
        Obiekt Instance gotowy do przekazania do modelu optymalizacyjnego.
    """
    data_path = Path(data_dir)
    facilities_file = data_path / "facility_scenarios.csv"
    demands_file = data_path / "demand_scenarios.csv"
    transport_file = data_path / "transport_cost.csv"

    for fp in (facilities_file, demands_file, transport_file):
        if not fp.exists():
            raise FileNotFoundError(f"Brak wymaganego pliku danych: {fp}")

    all_facilities = pd.read_csv(facilities_file)
    all_demands = pd.read_csv(demands_file)
    transport_cost = pd.read_csv(transport_file)

    available_scenarios = sorted(
        set(all_facilities["scenario_id"].dropna().unique())
        & set(all_demands["scenario_id"].dropna().unique())
    )
    if scenario_id not in available_scenarios:
        raise ValueError(
            f"Nieznany scenario_id='{scenario_id}'. Dostępne scenariusze: {available_scenarios}."
        )

    facilities = (
        all_facilities.loc[all_facilities["scenario_id"] == scenario_id]
        .sort_values("facility_id")
        .reset_index(drop=True)
    )
    customers = (
        all_demands.loc[all_demands["scenario_id"] == scenario_id]
        .sort_values("customer_id")
        .reset_index(drop=True)
    )
    transport_cost = transport_cost.sort_values(["customer_id", "facility_id"]).reset_index(drop=True)

    validate_instance(
        customers=customers,
        facilities=facilities,
        transport_cost=transport_cost,
        expected_costs_per_customer=expected_costs_per_customer,
    )

    cost_matrix = transport_cost.pivot(
        index="customer_id",
        columns="facility_id",
        values="cost_per_unit",
    ).loc[customers["customer_id"], facilities["facility_id"]]

    return Instance(
        scenario_id=scenario_id,
        customers=customers,
        facilities=facilities,
        transport_cost=transport_cost,
        cost_matrix=cost_matrix,
    )

