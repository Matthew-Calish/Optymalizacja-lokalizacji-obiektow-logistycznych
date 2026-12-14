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

## Moduł analizy wrażliwości (Student B)

Pełne obliczenia dla wszystkich 7 scenariuszy (`base`, `capacity75`, `capacity125`, `fixed80`, `fixed120`, `demand110`, `demand120`), wyliczenie metryk względem bazy oraz generowanie wykresów można odtworzyć jednym poleceniem:

```bash
python -m src.sensitivity
```

Przydatne flagi pomocnicze:
- `--skip-solve` — pomija ponowne uruchamianie solvera i przelicza tabele oraz wykresy z istniejących plików w `results/<scenario_id>/`,
- `--no-plots` — zapisuje wyłącznie pliki CSV bez generowania wykresów PNG.

Wywołanie z poziomu kodu Pythona:

```python
from src import run_sensitivity_analysis

result = run_sensitivity_analysis()
```

### Pliki wyjściowe generowane przez analizę wrażliwości

1. `results/summary.csv` — zbiorcza tabela porównawcza 7 scenariuszy względem `base`:
   - koszt całkowity (`total_cost`), koszt stały (`fixed_cost`), koszt transportu (`transport_cost`) i ich udziały `%`,
   - zmiana kosztu względem bazy w `%` (`cost_change_pct`),
   - liczba otwartych magazynów (`n_open_facilities`) i średnie wykorzystanie pojemności (`mean_open_utilization`),
   - część wspólna otwartych magazynów z bazą (`n_common_open_with_base`, `common_open_share_vs_scenario`, `common_open_share_vs_base`),
   - liczba i odsetek klientów, którzy zmienili główny magazyn względem bazy (`n_customers_changed_primary`, `pct_customers_changed_primary`).
2. `results/facility_summary.csv` — macierz decyzji otwarcia (`0/1`) dla wszystkich 50 magazynów kandydackich we wszystkich 7 scenariuszach wraz z liczbą otwarć (`open_scenarios_count` w zakresie `0..7`) i udziałem (`open_scenarios_share`).
3. `results/plots/` — cztery wykresy PNG (`dpi=200`):
   - `cost_breakdown.png` — słupki skumulowane kosztu stałego i transportu dla scenariuszy,
   - `open_facilities_count.png` — liczba otwartych magazynów w każdym scenariuszu,
   - `cost_change_pct.png` — względna zmiana kosztu całkowitego w `%` względem `base`,
   - `facility_scenario_matrix.png` — kolorowa tabela `magazyn × scenariusz` z częstością otwarć.

## Moduł danych, walidacji i mapy (Student C)

### 1. Eksploracja danych (`src.eda`)

Podsumowuje liczbę klientów i magazynów, sumę popytu i pojemności we wszystkich 7 scenariuszach (pokazując m.in. ciasny bilans scenariusza `capacity75`), generuje histogramy popytu i kosztów stałych oraz wykres rozrzutu położeń:

```bash
python -m src.eda
```

Wyniki zapisywane są do:
- `results/eda_summary.csv` — tabela metryk danych wejściowych dla 7 scenariuszy,
- `results/plots/eda_demand_vs_capacity.png` — porównanie łącznego popytu i pojemności w scenariuszach,
- `results/plots/eda_histograms.png` — histogramy popytu klientów i kosztów stałych magazynów,
- `results/plots/eda_locations_scatter.png` — wykres rozrzutu klientów i magazynów kandydackich.

### 2. Walidator wyników (`src.validator`)

Niezależnie weryfikuje wyniki każdego scenariusza na podstawie surowych danych i plików w `results/<scenario_id>/`:
- czy każdy klient otrzymał dokładnie swój popyt (`sum(flow) == demand`),
- czy żaden magazyn nie przekroczył swojej pojemności,
- czy towar wyjeżdża wyłącznie z otwartych magazynów (`is_open == 1`),
- czy koszt całkowity (stały + transportowy) przeliczony od zera zgadza się z `metrics.csv`.

```bash
python -m src.validator
```

Zapisuje raport zbiorczy do `results/validation_report.csv` (zwraca kod wyjścia `1` w przypadku błędu).

### 3. Interaktywna mapa (`src.map_viz`)

Generuje samodzielny plik `results/map.html` (Leaflet z automatycznym trybem offline Canvas):

```bash
python -m src.map_viz
```

Funkcje mapy:
- magazyny jako kółka (otwarte w kolorze własnym, zamknięte na szaro, rozmiar proporcjonalny do pojemności),
- klienci w kolorze głównego magazynu, który ich obsługuje,
- przełączalne linie klient → magazyn oraz podświetlenie magazynów otwartych/zamkniętych względem `base`,
- przełącznik wszystkich 7 scenariuszy,
- panel szczegółów po kliknięciu magazynu (koszt stały, pojemność, obciążenie, wykorzystanie).


