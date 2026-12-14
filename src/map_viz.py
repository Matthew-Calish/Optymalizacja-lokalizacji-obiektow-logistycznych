"""Interaktywna mapa wyników lokalizacji magazynów (Student C): generowanie results/map.html."""

from __future__ import annotations

import argparse
import colorsys
import html
import json
from pathlib import Path

import pandas as pd

from .data_loader import DEFAULT_DATA_DIR
from .sensitivity import load_scenario_config
from .solver import DEFAULT_OUTPUT_DIR


def _build_facility_palette(facility_ids: list[str]) -> dict[str, str]:
    """Generuje deterministyczną, wyraźną paletę kolorów HEX dla każdego magazynu."""
    palette: dict[str, str] = {}
    golden_ratio_conjugate = 0.618033988749895
    for idx, fac_id in enumerate(sorted(facility_ids)):
        hue = (idx * golden_ratio_conjugate) % 1.0
        saturation = 0.72 if idx % 2 == 0 else 0.84
        lightness = 0.44 if idx % 3 == 0 else 0.50
        r, g, b = colorsys.hls_to_rgb(hue, lightness, saturation)
        palette[fac_id] = f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"
    return palette


def build_map_payload(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    base_scenario: str = "base",
) -> dict[str, object]:
    """Buduje kompletny słownik danych dla interaktywnej mapy ze wszystkich scenariuszy."""
    data_path = Path(data_dir)
    out_path = Path(output_dir)

    customers_path = data_path / "customers.csv"
    if not customers_path.exists():
        raise FileNotFoundError(f"Brak pliku współrzędnych klientów: {customers_path}")
    customers_df = pd.read_csv(customers_path)[["customer_id", "x", "y"]].copy()
    customers_df["customer_id"] = customers_df["customer_id"].astype(str)
    cust_coords = {
        str(row.customer_id): (float(row.x), float(row.y))
        for row in customers_df.itertuples(index=False)
    }

    scenario_config = load_scenario_config(data_dir=data_path, base_scenario=base_scenario)
    scenario_ids = [str(s) for s in scenario_config["scenario_id"]]

    raw_scenarios: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series]] = {}
    all_facility_ids: set[str] = set()
    all_caps: list[float] = []

    for sc_id in scenario_ids:
        sc_dir = out_path / sc_id
        fac_path = sc_dir / "facilities.csv"
        flows_path = sc_dir / "flows.csv"
        metrics_path = sc_dir / "metrics.csv"
        for fp in (fac_path, flows_path, metrics_path):
            if not fp.exists():
                raise FileNotFoundError(
                    f"Brak pliku wynikowego '{fp}' dla scenariusza '{sc_id}'."
                )

        fac_df = pd.read_csv(fac_path)
        flows_df = pd.read_csv(flows_path)
        metrics_df = pd.read_csv(metrics_path)
        if len(metrics_df) != 1:
            raise ValueError(f"Oczekiwano 1 wiersza w {metrics_path}, wczytano {len(metrics_df)}.")

        fac_df["facility_id"] = fac_df["facility_id"].astype(str)
        flows_df["customer_id"] = flows_df["customer_id"].astype(str)
        flows_df["facility_id"] = flows_df["facility_id"].astype(str)

        all_facility_ids.update(fac_df["facility_id"].tolist())
        all_caps.extend(fac_df["capacity"].astype(float).tolist())
        raw_scenarios[sc_id] = (fac_df, flows_df, metrics_df.iloc[0])

    palette = _build_facility_palette(sorted(all_facility_ids))
    base_fac_df, _, base_metrics = raw_scenarios[base_scenario]
    base_open_map = {
        str(r.facility_id): int(r.is_open) for r in base_fac_df.itertuples(index=False)
    }
    base_total_cost = float(base_metrics["total_cost"])

    scenarios_payload: dict[str, dict[str, object]] = {}
    for cfg in scenario_config.itertuples(index=False):
        sc_id = str(cfg.scenario_id)
        fac_df, flows_df, metrics_row = raw_scenarios[sc_id]

        # Agregacje przepływów po magazynie i kliencie
        primary_flows = flows_df.loc[flows_df["is_primary"] == 1]
        primary_map = {
            str(r.customer_id): str(r.facility_id) for r in primary_flows.itertuples(index=False)
        }
        primary_counts = primary_flows.groupby("facility_id")["customer_id"].nunique().to_dict()
        total_counts = flows_df.groupby("facility_id")["customer_id"].nunique().to_dict()

        facilities_list: list[dict[str, object]] = []
        opened_vs_base: list[str] = []
        closed_vs_base: list[str] = []

        for r in fac_df.sort_values("facility_id").itertuples(index=False):
            fac_id = str(r.facility_id)
            is_open = int(r.is_open)
            base_open = base_open_map.get(fac_id, 0)
            if sc_id == base_scenario:
                diff_vs_base = "same_open" if is_open == 1 else "same_closed"
            elif base_open == 0 and is_open == 1:
                diff_vs_base = "opened"
                opened_vs_base.append(fac_id)
            elif base_open == 1 and is_open == 0:
                diff_vs_base = "closed"
                closed_vs_base.append(fac_id)
            else:
                diff_vs_base = "same_open" if is_open == 1 else "same_closed"

            facilities_list.append(
                {
                    "facility_id": fac_id,
                    "x": round(float(r.x), 6),
                    "y": round(float(r.y), 6),
                    "fixed_cost": round(float(r.fixed_cost), 2),
                    "incurred_fixed_cost": round(float(r.incurred_fixed_cost), 2),
                    "capacity": round(float(r.capacity), 2),
                    "load": round(float(r.load), 2),
                    "utilization": round(float(r.utilization), 6),
                    "is_open": is_open,
                    "base_is_open": base_open,
                    "diff_vs_base": diff_vs_base,
                    "color": palette[fac_id],
                    "n_primary_customers": int(primary_counts.get(fac_id, 0)),
                    "n_total_customers": int(total_counts.get(fac_id, 0)),
                }
            )

        flows_by_customer: dict[str, list[dict[str, object]]] = {}
        flows_list: list[dict[str, object]] = []
        for r in flows_df.itertuples(index=False):
            cid = str(r.customer_id)
            fid = str(r.facility_id)
            item = {
                "customer_id": cid,
                "facility_id": fid,
                "flow": round(float(r.flow), 3),
                "share": round(float(r.share), 4),
                "is_primary": int(r.is_primary),
                "color": palette[fid],
            }
            flows_list.append(item)
            flows_by_customer.setdefault(cid, []).append(
                {
                    "facility_id": fid,
                    "flow": round(float(r.flow), 2),
                    "share_pct": round(float(r.share) * 100.0, 1),
                    "is_primary": int(r.is_primary),
                }
            )

        customers_list: list[dict[str, object]] = []
        cust_demand_map = (
            flows_df[["customer_id", "demand"]]
            .drop_duplicates(subset=["customer_id"])
            .set_index("customer_id")["demand"]
            .to_dict()
        )
        for cid in sorted(cust_coords.keys()):
            cx, cy = cust_coords[cid]
            primary_fid = primary_map.get(cid, "")
            allocs = sorted(
                flows_by_customer.get(cid, []),
                key=lambda a: (-int(a["is_primary"]), -float(a["flow"])),
            )
            customers_list.append(
                {
                    "customer_id": cid,
                    "x": round(cx, 6),
                    "y": round(cy, 6),
                    "demand": round(float(cust_demand_map.get(cid, 0.0)), 2),
                    "primary_facility_id": primary_fid,
                    "color": palette.get(primary_fid, "#64748b"),
                    "allocations": allocs,
                }
            )

        total_cost = float(metrics_row["total_cost"])
        cost_change_pct = (
            (total_cost - base_total_cost) / base_total_cost * 100.0 if base_total_cost else 0.0
        )

        scenarios_payload[sc_id] = {
            "scenario_id": sc_id,
            "scenario_family": str(cfg.scenario_family),
            "capacity_multiplier": float(cfg.capacity_multiplier),
            "fixed_cost_multiplier": float(cfg.fixed_cost_multiplier),
            "demand_multiplier": float(cfg.demand_multiplier),
            "metrics": {
                "total_cost": round(total_cost, 2),
                "fixed_cost": round(float(metrics_row["fixed_cost"]), 2),
                "transport_cost": round(float(metrics_row["transport_cost"]), 2),
                "cost_change_pct": round(cost_change_pct, 2),
                "n_open_facilities": int(metrics_row["n_open_facilities"]),
                "mean_open_utilization_pct": round(
                    float(metrics_row["mean_open_utilization"]) * 100.0, 2
                ),
                "total_demand": round(float(metrics_row["total_demand"]), 2),
                "total_capacity": round(float(metrics_row["total_capacity"]), 2),
                "open_capacity": round(float(metrics_row["open_capacity"]), 2),
            },
            "opened_vs_base": opened_vs_base,
            "closed_vs_base": closed_vs_base,
            "facilities": facilities_list,
            "customers": customers_list,
            "flows": flows_list,
        }

    all_x = [c[0] for c in cust_coords.values()] + [
        float(f["x"]) for f in scenarios_payload[base_scenario]["facilities"]  # type: ignore[index]
    ]
    all_y = [c[1] for c in cust_coords.values()] + [
        float(f["y"]) for f in scenarios_payload[base_scenario]["facilities"]  # type: ignore[index]
    ]

    return {
        "base_scenario": base_scenario,
        "scenario_order": scenario_ids,
        "capacity_range": {
            "min": round(min(all_caps), 2),
            "max": round(max(all_caps), 2),
        },
        "bounds": {
            "min_x": min(all_x),
            "max_x": max(all_x),
            "min_y": min(all_y),
            "max_y": max(all_y),
        },
        "scenarios": scenarios_payload,
    }


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="pl">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>__PAGE_TITLE__</title>
  <link
    rel="stylesheet"
    href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
    crossorigin=""
  />
  <style>
    :root {
      --bg: #f1f5f9;
      --panel: #ffffff;
      --border: #cbd5e1;
      --text: #0f172a;
      --muted: #475569;
      --accent: #1d4ed8;
      --green: #16a34a;
      --red: #dc2626;
      --closed: #94a3b8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", Roboto, Arial, sans-serif;
      color: var(--text);
      background: var(--bg);
      display: flex;
      height: 100vh;
      overflow: hidden;
    }
    #sidebar {
      width: 390px;
      min-width: 340px;
      max-width: 430px;
      background: var(--panel);
      border-right: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      overflow-y: auto;
      padding: 16px;
      gap: 14px;
      z-index: 1000;
    }
    #map-container {
      flex: 1;
      position: relative;
      background: #e2e8f0;
    }
    #map, #fallback-canvas {
      width: 100%;
      height: 100%;
      display: block;
    }
    #fallback-canvas {
      display: none;
      background: #f8fafc;
      cursor: pointer;
    }
    h1 {
      font-size: 1.08rem;
      margin: 0;
      color: #0f172a;
    }
    .subtitle {
      font-size: 0.82rem;
      color: var(--muted);
      margin-top: 3px;
    }
    .card {
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 10px;
      padding: 12px;
    }
    .card-title {
      font-size: 0.8rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
      margin-bottom: 8px;
    }
    .scenario-grid {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 6px;
    }
    .scenario-btn {
      padding: 7px 9px;
      border: 1px solid var(--border);
      border-radius: 7px;
      background: #ffffff;
      color: var(--text);
      font-size: 0.83rem;
      font-weight: 600;
      cursor: pointer;
      text-align: left;
      transition: all 0.12s ease;
    }
    .scenario-btn:hover {
      border-color: var(--accent);
      background: #eff6ff;
    }
    .scenario-btn.active {
      background: #1e3a8a;
      color: #ffffff;
      border-color: #1e3a8a;
    }
    .scenario-btn small {
      display: block;
      font-weight: 400;
      font-size: 0.72rem;
      opacity: 0.85;
    }
    .toggle-row {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 0.86rem;
      margin: 6px 0;
      cursor: pointer;
      user-select: none;
    }
    .toggle-row input {
      width: 16px;
      height: 16px;
      accent-color: var(--accent);
      cursor: pointer;
    }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 8px;
    }
    .kpi-box {
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 7px;
      padding: 8px;
    }
    .kpi-label {
      font-size: 0.72rem;
      color: var(--muted);
    }
    .kpi-value {
      font-size: 0.96rem;
      font-weight: 700;
      margin-top: 2px;
    }
    .badge {
      display: inline-block;
      padding: 2px 7px;
      border-radius: 999px;
      font-size: 0.73rem;
      font-weight: 700;
    }
    .badge-open { background: #dcfce7; color: #166534; }
    .badge-closed { background: #e2e8f0; color: #334155; }
    .badge-opened-base { background: #bbf7d0; color: #14532d; border: 1px solid #16a34a; }
    .badge-closed-base { background: #fecaca; color: #7f1d1d; border: 1px solid #dc2626; }
    .chip-list {
      display: flex;
      flex-wrap: wrap;
      gap: 5px;
      margin-top: 5px;
    }
    .fac-chip {
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 2px 7px;
      font-size: 0.76rem;
      font-weight: 600;
      cursor: pointer;
      background: #ffffff;
    }
    .fac-chip.opened { border-color: var(--green); color: #166534; background: #f0fdf4; }
    .fac-chip.closed { border-color: var(--red); color: #991b1b; background: #fef2f2; }
    .detail-table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.84rem;
      margin-top: 6px;
    }
    .detail-table td {
      padding: 4px 0;
      border-bottom: 1px solid #e2e8f0;
    }
    .detail-table td:last-child {
      text-align: right;
      font-weight: 600;
    }
    .util-bar-bg {
      width: 100%;
      height: 8px;
      background: #e2e8f0;
      border-radius: 999px;
      overflow: hidden;
      margin-top: 6px;
    }
    .util-bar-fill {
      height: 100%;
      background: #2563eb;
      transition: width 0.2s ease;
    }
    .legend-item {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 0.81rem;
      margin: 5px 0;
    }
    .dot {
      width: 14px;
      height: 14px;
      border-radius: 50%;
      display: inline-block;
      flex-shrink: 0;
    }
    .offline-banner {
      display: none;
      position: absolute;
      top: 10px;
      right: 10px;
      background: rgba(255, 255, 255, 0.94);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 6px 10px;
      font-size: 0.78rem;
      color: var(--muted);
      z-index: 900;
    }
    @media (max-width: 900px) {
      body { flex-direction: column; height: auto; overflow: auto; }
      #sidebar { width: 100%; max-width: none; border-right: none; border-bottom: 1px solid var(--border); }
      #map-container { height: 70vh; }
    }
  </style>
</head>
<body>
  <aside id="sidebar">
    <div>
      <h1>Mapa lokalizacji magazynów (CFLP)</h1>
      <div class="subtitle">Rozmiar kółka = pojemność • Klienci w kolorze magazynu</div>
    </div>

    <div class="card">
      <div class="card-title">Przełącznik scenariuszy</div>
      <div id="scenario-buttons" class="scenario-grid"></div>
    </div>

    <div class="card">
      <div class="card-title">Warstwy mapy</div>
      <label class="toggle-row">
        <input type="checkbox" id="toggle-lines" checked />
        <span>Pokaż linie klient → magazyn</span>
      </label>
      <label class="toggle-row">
        <input type="checkbox" id="toggle-diff" checked />
        <span>Oznacz zmiany względem bazy (otwarte/zamknięte)</span>
      </label>
    </div>

    <div class="card">
      <div class="card-title">Metryki scenariusza: <span id="kpi-scenario-name"></span></div>
      <div class="kpi-grid">
        <div class="kpi-box">
          <div class="kpi-label">Koszt całkowity</div>
          <div class="kpi-value" id="kpi-total-cost">-</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Zmiana vs base</div>
          <div class="kpi-value" id="kpi-cost-delta">-</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Otwarte magazyny</div>
          <div class="kpi-value" id="kpi-open-count">-</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Śr. wykorzystanie</div>
          <div class="kpi-value" id="kpi-mean-util">-</div>
        </div>
      </div>
      <div id="diff-summary" style="margin-top: 10px; font-size: 0.81rem;"></div>
    </div>

    <div class="card">
      <div class="card-title">Szczegóły magazynu (kliknij na mapie)</div>
      <div id="facility-details" style="font-size: 0.84rem; color: var(--muted);">
        Kliknij dowolny magazyn na mapie, aby zobaczyć jego koszt stały, pojemność i obciążenie.
      </div>
    </div>

    <div class="card">
      <div class="card-title">Legenda</div>
      <div class="legend-item">
        <span class="dot" style="background: #2563eb; border: 2px solid #0f172a;"></span>
        <span>Otwarty magazyn (kolor własny, rozmiar = pojemność)</span>
      </div>
      <div class="legend-item">
        <span class="dot" style="background: #94a3b8; border: 1.5px dashed #475569;"></span>
        <span>Zamknięty magazyn (szary, rozmiar = pojemność)</span>
      </div>
      <div class="legend-item">
        <span class="dot" style="background: transparent; border: 3px solid #16a34a;"></span>
        <span>Otwarty względem scenariusza <code>base</code> (+)</span>
      </div>
      <div class="legend-item">
        <span class="dot" style="background: transparent; border: 3px dashed #dc2626;"></span>
        <span>Zamknięty względem scenariusza <code>base</code> (−)</span>
      </div>
      <div class="legend-item">
        <span class="dot" style="width: 9px; height: 9px; background: #2563eb;"></span>
        <span>Klient w kolorze głównego magazynu obsługującego</span>
      </div>
    </div>
  </aside>

  <main id="map-container">
    <div id="map"></div>
    <canvas id="fallback-canvas"></canvas>
    <div id="offline-banner" class="offline-banner">
      Tryb offline (Canvas) — brak połączenia z kafelkami Leaflet.
    </div>
  </main>

  <script id="map-data" type="application/json">__MAP_DATA_JSON__</script>
  <script
    src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"
    crossorigin=""
  ></script>
  <script>
    (function () {
      const payload = JSON.parse(document.getElementById("map-data").textContent);
      const scenarios = payload.scenarios;
      const scenarioOrder = payload.scenario_order;
      const baseScenario = payload.base_scenario;
      const capMin = payload.capacity_range.min;
      const capMax = payload.capacity_range.max;

      let currentScenarioId = scenarioOrder[0];
      let selectedFacilityId = null;

      const btnContainer = document.getElementById("scenario-buttons");
      const toggleLines = document.getElementById("toggle-lines");
      const toggleDiff = document.getElementById("toggle-diff");

      function fmtNum(val, decimals = 0) {
        return Number(val).toLocaleString("pl-PL", {
          minimumFractionDigits: decimals,
          maximumFractionDigits: decimals,
        });
      }

      function facilityRadius(capacity) {
        if (capMax <= capMin) return 11;
        return 6.5 + 14.5 * ((capacity - capMin) / (capMax - capMin));
      }

      function buildScenarioButtons() {
        btnContainer.innerHTML = "";
        scenarioOrder.forEach((scId) => {
          const sc = scenarios[scId];
          const btn = document.createElement("button");
          btn.className = "scenario-btn" + (scId === currentScenarioId ? " active" : "");
          btn.dataset.scenarioId = scId;
          const delta = sc.metrics.cost_change_pct;
          const deltaLabel = scId === baseScenario ? "baza" : (delta >= 0 ? "+" : "") + delta.toFixed(1) + "%";
          btn.innerHTML = `${scId}<small>otw: ${sc.metrics.n_open_facilities} | ${deltaLabel}</small>`;
          btn.addEventListener("click", () => {
            currentScenarioId = scId;
            renderAll();
          });
          btnContainer.appendChild(btn);
        });
      }

      function renderSidebarSummary(sc) {
        document.getElementById("kpi-scenario-name").textContent = sc.scenario_id;
        document.getElementById("kpi-total-cost").textContent = fmtNum(sc.metrics.total_cost, 0);
        const delta = sc.metrics.cost_change_pct;
        const deltaEl = document.getElementById("kpi-cost-delta");
        deltaEl.textContent = sc.scenario_id === baseScenario ? "0.00% (baza)" : `${delta >= 0 ? "+" : ""}${delta.toFixed(2)}%`;
        deltaEl.style.color = sc.scenario_id === baseScenario ? "#334155" : (delta > 0 ? "#b91c1c" : "#15803d");
        document.getElementById("kpi-open-count").textContent = `${sc.metrics.n_open_facilities} / ${sc.facilities.length}`;
        document.getElementById("kpi-mean-util").textContent = `${sc.metrics.mean_open_utilization_pct.toFixed(1)}%`;

        const diffBox = document.getElementById("diff-summary");
        if (sc.scenario_id === baseScenario) {
          diffBox.innerHTML = `<span style="color: var(--muted);">Scenariusz referencyjny (<code>base</code>).</span>`;
        } else {
          const opened = sc.opened_vs_base;
          const closed = sc.closed_vs_base;
          let html = `<div><strong>Zmiany względem <code>base</code>:</strong> +${opened.length} otwartych, −${closed.length} zamkniętych</div>`;
          if (opened.length > 0 || closed.length > 0) {
            html += `<div class="chip-list">`;
            opened.forEach((fid) => {
              html += `<button class="fac-chip opened" data-fid="${fid}">+ ${fid}</button>`;
            });
            closed.forEach((fid) => {
              html += `<button class="fac-chip closed" data-fid="${fid}">− ${fid}</button>`;
            });
            html += `</div>`;
          }
          diffBox.innerHTML = html;
          diffBox.querySelectorAll(".fac-chip").forEach((chip) => {
            chip.addEventListener("click", () => {
              selectFacility(chip.dataset.fid);
            });
          });
        }
      }

      function renderFacilityDetails(fac) {
        const container = document.getElementById("facility-details");
        if (!fac) {
          container.innerHTML =
            "Kliknij dowolny magazyn na mapie, aby zobaczyć jego koszt stały, pojemność i obciążenie.";
          return;
        }
        const statusBadge = fac.is_open
          ? `<span class="badge badge-open">Otwarty</span>`
          : `<span class="badge badge-closed">Zamknięty</span>`;

        let diffBadge = "";
        if (fac.diff_vs_base === "opened") {
          diffBadge = ` <span class="badge badge-opened-base">+ Otwarty vs base</span>`;
        } else if (fac.diff_vs_base === "closed") {
          diffBadge = ` <span class="badge badge-closed-base">− Zamknięty vs base</span>`;
        }

        const utilPct = (fac.utilization * 100).toFixed(1);
        const barColor = fac.is_open ? (fac.utilization > 0.98 ? "#dc2626" : "#2563eb") : "#94a3b8";

        container.innerHTML = `
          <div style="display:flex; align-items:center; justify-content:space-between; gap:6px; flex-wrap:wrap;">
            <strong style="font-size:1.02rem; color:#0f172a;">
              <span class="dot" style="background:${fac.is_open ? fac.color : "#94a3b8"}; vertical-align:middle; margin-right:4px;"></span>
              ${fac.facility_id}
            </strong>
            <div>${statusBadge}${diffBadge}</div>
          </div>
          <table class="detail-table">
            <tr><td>Koszt stały</td><td>${fmtNum(fac.fixed_cost, 2)}</td></tr>
            <tr><td>Poniesiony koszt stały</td><td>${fmtNum(fac.incurred_fixed_cost, 2)}</td></tr>
            <tr><td>Pojemność</td><td>${fmtNum(fac.capacity, 2)}</td></tr>
            <tr><td>Obciążenie (load)</td><td>${fmtNum(fac.load, 2)}</td></tr>
            <tr><td>Wykorzystanie</td><td>${utilPct}%</td></tr>
            <tr><td>Obsługiwani klienci</td><td>${fac.n_primary_customers} głównych (${fac.n_total_customers} łącznie)</td></tr>
          </table>
          <div class="util-bar-bg">
            <div class="util-bar-fill" style="width:${Math.min(100, fac.utilization * 100)}%; background:${barColor};"></div>
          </div>
        `;
      }

      function facilityPopupHtml(fac) {
        const statusTxt = fac.is_open ? "Otwarty" : "Zamknięty";
        const diffTxt =
          fac.diff_vs_base === "opened"
            ? "<br><strong style='color:#16a34a;'>+ Otwarty względem base</strong>"
            : fac.diff_vs_base === "closed"
            ? "<br><strong style='color:#dc2626;'>− Zamknięty względem base</strong>"
            : "";
        return `
          <div style="font-size:12.5px; line-height:1.45;">
            <strong>Magazyn ${fac.facility_id}</strong> (${statusTxt})${diffTxt}<br>
            Koszt stały: <strong>${fmtNum(fac.fixed_cost, 2)}</strong><br>
            Pojemność: <strong>${fmtNum(fac.capacity, 2)}</strong><br>
            Obciążenie: <strong>${fmtNum(fac.load, 2)}</strong> (${(fac.utilization * 100).toFixed(1)}%)
          </div>
        `;
      }

      function customerPopupHtml(cust) {
        const lines = cust.allocations
          .map((a) => `${a.facility_id}: ${fmtNum(a.flow, 1)} (${a.share_pct}%${a.is_primary ? ", główny" : ""})`)
          .join("<br>");
        return `
          <div style="font-size:12px; line-height:1.45;">
            <strong>Klient ${cust.customer_id}</strong><br>
            Popyt: <strong>${fmtNum(cust.demand, 1)}</strong><br>
            Główny magazyn: <strong>${cust.primary_facility_id}</strong><br>
            ${lines}
          </div>
        `;
      }

      const useLeaflet = typeof L !== "undefined";
      let map = null;
      let linesLayer = null;
      let customersLayer = null;
      let diffLayer = null;
      let facilitiesLayer = null;
      const facilityMarkerById = {};

      if (useLeaflet) {
        map = L.map("map", { preferCanvas: true });
        L.tileLayer("https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png", {
          attribution: "&copy; OpenStreetMap &copy; CARTO",
          maxZoom: 18,
        }).addTo(map);

        linesLayer = L.layerGroup().addTo(map);
        customersLayer = L.layerGroup().addTo(map);
        diffLayer = L.layerGroup().addTo(map);
        facilitiesLayer = L.layerGroup().addTo(map);

        map.fitBounds(
          [
            [payload.bounds.min_y - 0.15, payload.bounds.min_x - 0.25],
            [payload.bounds.max_y + 0.15, payload.bounds.max_x + 0.25],
          ],
          { padding: [20, 20] }
        );
      } else {
        document.getElementById("map").style.display = "none";
        document.getElementById("fallback-canvas").style.display = "block";
        document.getElementById("offline-banner").style.display = "block";
      }

      function selectFacility(facId) {
        selectedFacilityId = facId;
        const sc = scenarios[currentScenarioId];
        const fac = sc.facilities.find((f) => f.facility_id === facId) || null;
        renderFacilityDetails(fac);
        if (useLeaflet && fac && facilityMarkerById[facId]) {
          facilityMarkerById[facId].openPopup();
        } else if (!useLeaflet) {
          drawCanvas(sc);
        }
      }

      function drawCanvas(sc) {
        const canvas = document.getElementById("fallback-canvas");
        const rect = canvas.parentElement.getBoundingClientRect();
        canvas.width = Math.max(300, Math.floor(rect.width));
        canvas.height = Math.max(300, Math.floor(rect.height));
        const ctx = canvas.getContext("2d");
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        const pad = 42;
        const b = payload.bounds;
        const spanX = Math.max(1e-6, b.max_x - b.min_x);
        const spanY = Math.max(1e-6, b.max_y - b.min_y);
        const scale = Math.min((canvas.width - 2 * pad) / spanX, (canvas.height - 2 * pad) / spanY);
        const offsetX = (canvas.width - spanX * scale) / 2;
        const offsetY = (canvas.height - spanY * scale) / 2;

        const toPx = (x, y) => [
          offsetX + (x - b.min_x) * scale,
          canvas.height - offsetY - (y - b.min_y) * scale,
        ];

        const custMap = Object.fromEntries(sc.customers.map((c) => [c.customer_id, c]));
        const facMap = Object.fromEntries(sc.facilities.map((f) => [f.facility_id, f]));

        if (toggleLines.checked) {
          sc.flows.forEach((fl) => {
            const c = custMap[fl.customer_id];
            const f = facMap[fl.facility_id];
            if (!c || !f) return;
            const [cx, cy] = toPx(c.x, c.y);
            const [fx, fy] = toPx(f.x, f.y);
            ctx.save();
            ctx.beginPath();
            ctx.strokeStyle = fl.color;
            ctx.globalAlpha = fl.is_primary ? 0.38 : 0.28;
            ctx.lineWidth = fl.is_primary ? 1.3 : 1.0;
            if (!fl.is_primary) ctx.setLineDash([4, 4]);
            ctx.moveTo(cx, cy);
            ctx.lineTo(fx, fy);
            ctx.stroke();
            ctx.restore();
          });
        }

        sc.customers.forEach((c) => {
          const [px, py] = toPx(c.x, c.y);
          ctx.beginPath();
          ctx.arc(px, py, 3.6, 0, Math.PI * 2);
          ctx.fillStyle = c.color;
          ctx.globalAlpha = 0.85;
          ctx.fill();
          ctx.lineWidth = 0.7;
          ctx.strokeStyle = "#ffffff";
          ctx.stroke();
          ctx.globalAlpha = 1;
        });

        canvas._facHitboxes = [];
        sc.facilities.forEach((f) => {
          const [px, py] = toPx(f.x, f.y);
          const r = facilityRadius(f.capacity);

          if (toggleDiff.checked && (f.diff_vs_base === "opened" || f.diff_vs_base === "closed")) {
            ctx.save();
            ctx.beginPath();
            ctx.arc(px, py, r + 5, 0, Math.PI * 2);
            ctx.strokeStyle = f.diff_vs_base === "opened" ? "#16a34a" : "#dc2626";
            ctx.lineWidth = 3;
            if (f.diff_vs_base === "closed") ctx.setLineDash([4, 3]);
            ctx.stroke();
            ctx.restore();
          }

          ctx.save();
          ctx.beginPath();
          ctx.arc(px, py, r, 0, Math.PI * 2);
          ctx.fillStyle = f.is_open ? f.color : "#94a3b8";
          ctx.globalAlpha = f.is_open ? 0.9 : 0.55;
          ctx.fill();
          ctx.globalAlpha = 1;
          ctx.lineWidth = f.facility_id === selectedFacilityId ? 3 : (f.is_open ? 2 : 1.3);
          ctx.strokeStyle = f.is_open ? "#0f172a" : "#475569";
          if (!f.is_open) ctx.setLineDash([3, 3]);
          ctx.stroke();
          ctx.restore();

          canvas._facHitboxes.push({ fac: f, px, py, r: r + 4 });
        });

        canvas.onclick = (ev) => {
          const bRect = canvas.getBoundingClientRect();
          const mx = ev.clientX - bRect.left;
          const my = ev.clientY - bRect.top;
          let hit = null;
          let bestDist = Infinity;
          (canvas._facHitboxes || []).forEach((item) => {
            const d = Math.hypot(mx - item.px, my - item.py);
            if (d <= item.r && d < bestDist) {
              bestDist = d;
              hit = item.fac;
            }
          });
          if (hit) selectFacility(hit.facility_id);
        };
      }

      function renderMapLayers(sc) {
        if (!useLeaflet) {
          drawCanvas(sc);
          return;
        }

        linesLayer.clearLayers();
        customersLayer.clearLayers();
        diffLayer.clearLayers();
        facilitiesLayer.clearLayers();
        Object.keys(facilityMarkerById).forEach((k) => delete facilityMarkerById[k]);

        const custMap = Object.fromEntries(sc.customers.map((c) => [c.customer_id, c]));
        const facMap = Object.fromEntries(sc.facilities.map((f) => [f.facility_id, f]));

        if (toggleLines.checked) {
          sc.flows.forEach((fl) => {
            const c = custMap[fl.customer_id];
            const f = facMap[fl.facility_id];
            if (!c || !f) return;
            L.polyline(
              [
                [c.y, c.x],
                [f.y, f.x],
              ],
              {
                color: fl.color,
                weight: fl.is_primary ? 1.5 : 1.2,
                opacity: fl.is_primary ? 0.42 : 0.35,
                dashArray: fl.is_primary ? null : "4 4",
                interactive: false,
              }
            ).addTo(linesLayer);
          });
        }

        sc.customers.forEach((c) => {
          const marker = L.circleMarker([c.y, c.x], {
            radius: 4.2,
            fillColor: c.color,
            fillOpacity: 0.88,
            color: "#ffffff",
            weight: 0.9,
          });
          marker.bindPopup(customerPopupHtml(c));
          marker.bindTooltip(`${c.customer_id} → ${c.primary_facility_id} (popyt: ${fmtNum(c.demand, 1)})`, {
            direction: "top",
          });
          marker.addTo(customersLayer);
        });

        sc.facilities.forEach((f) => {
          const r = facilityRadius(f.capacity);

          if (toggleDiff.checked && (f.diff_vs_base === "opened" || f.diff_vs_base === "closed")) {
            const isOpened = f.diff_vs_base === "opened";
            L.circleMarker([f.y, f.x], {
              radius: r + 5.5,
              fill: false,
              color: isOpened ? "#16a34a" : "#dc2626",
              weight: 3.2,
              opacity: 0.95,
              dashArray: isOpened ? null : "5 4",
              interactive: false,
            }).addTo(diffLayer);
          }

          const marker = L.circleMarker([f.y, f.x], {
            radius: r,
            fillColor: f.is_open ? f.color : "#94a3b8",
            fillOpacity: f.is_open ? 0.90 : 0.55,
            color: f.is_open ? "#0f172a" : "#475569",
            weight: f.is_open ? 2.0 : 1.4,
            dashArray: f.is_open ? null : "3 3",
          });
          marker.bindPopup(facilityPopupHtml(f));
          marker.bindTooltip(
            `${f.facility_id} (${f.is_open ? "otwarty" : "zamknięty"}, poj: ${fmtNum(f.capacity, 0)})`,
            { direction: "top" }
          );
          marker.on("click", () => selectFacility(f.facility_id));
          marker.addTo(facilitiesLayer);
          facilityMarkerById[f.facility_id] = marker;
        });
      }

      function renderAll() {
        const sc = scenarios[currentScenarioId];
        buildScenarioButtons();
        renderSidebarSummary(sc);
        renderMapLayers(sc);

        if (selectedFacilityId) {
          const fac = sc.facilities.find((f) => f.facility_id === selectedFacilityId) || null;
          renderFacilityDetails(fac);
        } else {
          renderFacilityDetails(null);
        }
      }

      toggleLines.addEventListener("change", () => renderMapLayers(scenarios[currentScenarioId]));
      toggleDiff.addEventListener("change", () => renderMapLayers(scenarios[currentScenarioId]));
      window.addEventListener("resize", () => {
        if (!useLeaflet) drawCanvas(scenarios[currentScenarioId]);
      });

      renderAll();
    })();
  </script>
</body>
</html>
"""


def generate_interactive_map(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    map_path: str | Path | None = None,
    base_scenario: str = "base",
    title: str = "Optymalizacja lokalizacji magazynów (CFLP) — Mapa",
) -> Path:
    """Generuje samodzielny plik HTML z interaktywną mapą wyników wszystkich scenariuszy."""
    payload = build_map_payload(
        data_dir=data_dir,
        output_dir=output_dir,
        base_scenario=base_scenario,
    )
    payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace(
        "</", "<\\/"
    )

    rendered = _HTML_TEMPLATE.replace("__PAGE_TITLE__", html.escape(title)).replace(
        "__MAP_DATA_JSON__", payload_json
    )

    target = Path(map_path) if map_path is not None else Path(output_dir) / "map.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(rendered, encoding="utf-8")
    return target


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Generuje interaktywną mapę HTML dla wyników CFLP we wszystkich scenariuszach."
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
        help="Katalog z wynikami scenariuszy (domyślnie: results/).",
    )
    parser.add_argument(
        "--map-path",
        type=Path,
        default=None,
        help="Ścieżka docelowa pliku HTML (domyślnie: <output-dir>/map.html).",
    )
    args = parser.parse_args()

    out_file = generate_interactive_map(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        map_path=args.map_path,
    )
    print(f"Wygenerowano interaktywną mapę: {out_file}")


if __name__ == "__main__":
    _cli()
