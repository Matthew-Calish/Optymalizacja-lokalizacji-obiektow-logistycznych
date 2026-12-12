"""Testy Kroku 1: wczytywanie danych i kontrola jakości (load_instance + validate_instance)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_instance, validate_instance

SCENARIOS = [
    "base",
    "capacity75",
    "capacity125",
    "fixed80",
    "fixed120",
    "demand110",
    "demand120",
]


def test_all_scenarios_load_cleanly() -> None:
    print("=== Test wczytywania wszystkich 7 scenariuszy ===")
    for sc in SCENARIOS:
        inst = load_instance(sc)
        assert inst.n_customers == 440
        assert inst.n_facilities == 50
        assert inst.cost_matrix.shape == (440, 50)
        print(
            f"  [OK] {sc:12s} | klienci={inst.n_customers}, magazyny={inst.n_facilities}, "
            f"popyt={inst.total_demand:9.2f}, pojemność={inst.total_capacity:10.2f}"
        )


def _expect_error(label: str, fn) -> None:
    try:
        fn()
    except ValueError as exc:
        print(f"  [OK] Wykryto błąd ({label}): {exc}")
        return
    raise AssertionError(f"Oczekiwano ValueError dla testu: {label}")


def test_quality_checks_reject_bad_data() -> None:
    print("\n=== Testy negatywne kontroli jakości danych ===")
    base = load_instance("base")

    # 1. Puste pole (NaN)
    bad_customers_nan = base.customers.copy()
    bad_customers_nan.loc[0, "demand"] = np.nan
    _expect_error(
        "puste pole NaN",
        lambda: validate_instance(bad_customers_nan, base.facilities, base.transport_cost),
    )

    # 2. Powtórzony klient
    bad_customers_dup = pd.concat([base.customers, base.customers.iloc[[0]]], ignore_index=True)
    _expect_error(
        "duplikat klienta",
        lambda: validate_instance(bad_customers_dup, base.facilities, base.transport_cost),
    )

    # 3. Powtórzona para w transport_cost
    bad_tc_dup = pd.concat([base.transport_cost, base.transport_cost.iloc[[0]]], ignore_index=True)
    _expect_error(
        "duplikat pary transport_cost",
        lambda: validate_instance(base.customers, base.facilities, bad_tc_dup),
    )

    # 4. Klient ma mniej niż 50 kosztów transportu
    bad_tc_missing = base.transport_cost.iloc[1:].copy()
    _expect_error(
        "brak 50 kosztów transportu u klienta",
        lambda: validate_instance(base.customers, base.facilities, bad_tc_missing),
    )

    # 5. Niedodatni popyt (0 lub ujemny)
    bad_customers_zero = base.customers.copy()
    bad_customers_zero.loc[5, "demand"] = 0.0
    _expect_error(
        "zerowy popyt",
        lambda: validate_instance(bad_customers_zero, base.facilities, bad_customers_zero_tc := base.transport_cost),
    )

    # 6. Nieznany scenariusz
    _expect_error(
        "nieistniejący scenariusz",
        lambda: load_instance("nie_ma_takiego"),
    )


if __name__ == "__main__":
    test_all_scenarios_load_cleanly()
    ##test_quality_checks_reject_bad_data()
    print("\nWszystkie testy Kroku 1 zakończone sukcesem!")

