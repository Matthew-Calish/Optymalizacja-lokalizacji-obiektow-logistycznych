# Optymalizacja lokalizacji obiektów logistycznych (CFLP)

Projekt opracowujący optymalne rozmieszczenie magazynów w warunkach ograniczonej pojemności (Capacitated Facility Location Problem).

## Instalacja zależności

```bash
python -m pip install -r requirements.txt
```

## Moduł modelu i solvera (Student A)

Główny interfejs projektu znajduje się w pakiecie `src`:

```python
from src import load_instance, solve

# Wczytanie i kontrola jakości danych scenariusza
instance = load_instance("base")

# Rozwiązanie modelu MILP (SciPy / HiGHS) i zapis plików CSV do results/<scenario_id>/
summary = solve("base")
```

Możliwe jest również uruchomienie z linii poleceń:

```bash
python -m src base
```

### Pliki wyjściowe zapisywane przez `solve(scenario_id)`

Dla każdego rozwiązanego scenariusza w katalogu `results/<scenario_id>/` zapisywane są trzy pliki CSV (kontrakt dla Studenta B i Studenta C):

1. `facilities.csv` — wszystkie 50 magazynów kandydackich:
   - `scenario_id`, `facility_id`, `x`, `y`
   - `fixed_cost`, `capacity`
   - `is_open` (`1` = otwarty, `0` = zamknięty — zmienna $y_j$)
   - `incurred_fixed_cost` (`fixed_cost * is_open`)
   - `load` (suma przypisanego przepływu $\sum_i d_i x_{ij}$)
   - `utilization` (`load / capacity` dla otwartych magazynów, `0` dla zamkniętych)
2. `flows.csv` — wszystkie niezerowe przypisania klient → magazyn ($x_{ij} > 0$):
   - `scenario_id`, `customer_id`, `facility_id`
   - `share` (udział $x_{ij} \in (0, 1]$)
   - `demand` (popyt klienta $d_i$)
   - `flow` (ilość towaru $d_i \cdot x_{ij}$; dla każdego klienta $\sum_j \text{flow}_{ij} = d_i$)
   - `cost_per_unit` ($c_{ij}$), `transport_cost` ($c_{ij} \cdot \text{flow}_{ij}$)
   - `is_primary` (`1` dla głównego magazynu obsługującego największą część popytu klienta, `0` dla pozostałych)
3. `metrics.csv` — jednowierszowe podsumowanie scenariusza (`total_cost`, `fixed_cost`, `transport_cost`, `n_open_facilities`, `mean_open_utilization`, `total_demand`, `total_capacity`, `open_capacity`, `mip_gap`, `solve_time_sec`).
