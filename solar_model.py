"""
8,760-Hour Residential Solar Feasibility & Utility Cost-Shift Simulation Model
Author: Rohan Repale (Commerce Township, Michigan, USA; rohanrepale@gmail.com)
Paper:  Feasibility of Residential Solar Panel Ownership in Michigan:
        Homeowner Economics, Utility Peak Impact, and Tariff Design

Standardized Scenario Names (used identically across code, CSVs, tables, figures, and text):
  - Current
  - Current (excl. PSCR)
  - Current + Hybrid EV
  - Current + Full EV
  - Current + Battery
  - Cost-based
  - Cost-based (West)
  - Cost-based + Battery VPP
  - Cost-based + Battery VPP (CONE)
  - Subsidized
  - Subsidized + Battery VPP
  - Current + levers ($2.87/W)
  - Current + levers ($2.00/W target)
  - Cost-based + levers ($2.00/W target)
  - California base
  - California high self-use
  - California 2025 EIA avg (base)
  - California 2025 EIA avg (high)
  - California + Battery
  - Hypothetical $1.50/W (Current)
  - Hypothetical $1.50/W (California high)
"""

import os
import json
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "output")
PV_DIR = os.path.join(BASE_DIR, "data", "pvwatts_data")
os.makedirs(OUT_DIR, exist_ok=True)


def fmt1(val):
    return str(Decimal(str(round(float(val), 2))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


# ---------------------------------------------------------------------------
# 1. CALENDAR & TIME INDEX (Non-leap reference year: 2026, 8,760 hours)
# ---------------------------------------------------------------------------
dates = pd.date_range("2026-01-01 00:00", periods=8760, freq="h")
df_cal = pd.DataFrame({
    "timestamp": dates,
    "month": dates.month,
    "day_of_year": dates.day_of_year,
    "hour": dates.hour,
    "weekday": dates.day_of_week,  # 0=Mon .. 6=Sun
})
df_cal["is_weekday"] = df_cal["weekday"] < 5
df_cal["is_summer"] = df_cal["month"].isin([6, 7, 8, 9])  # DTE summer: Jun-Sep
df_cal["is_dte_onpeak"] = df_cal["is_weekday"] & df_cal["hour"].isin([15, 16, 17, 18])  # 15:00-19:00
df_cal["is_sum_peak_16_20"] = df_cal["is_summer"] & df_cal["is_weekday"] & df_cal["hour"].isin([16, 17, 18, 19])


# ---------------------------------------------------------------------------
# 2. LOAD REAL 8,760-HOUR NREL PVWATTS v8.5.0 HOURLY AC PRODUCTION (kWh/hr)
# ---------------------------------------------------------------------------
def load_pvwatts_hourly(filename):
    path = os.path.join(PV_DIR, filename)
    with open(path, "r") as f:
        d = json.load(f)
    ac_wh = np.array(d["outputs"]["ac"], dtype=float)
    assert len(ac_wh) == 8760, f"Expected 8760 hours in {filename}, got {len(ac_wh)}"
    return np.maximum(0.0, ac_wh / 1000.0)


pv_mi_south = load_pvwatts_hourly("detroit_south.json")
pv_mi_sw    = load_pvwatts_hourly("detroit_sw.json")
pv_mi_west  = load_pvwatts_hourly("detroit_west.json")
pv_ca_south = load_pvwatts_hourly("sacramento_south.json")


# ---------------------------------------------------------------------------
# 3. SYNTHETIC RESIDENTIAL HOURLY LOAD GENERATOR (ResStock-informed shape, synthetic)
#    Base load: 9,600 kWh/yr (MI, gas-heated) or 10,500 kWh/yr (CA).
#    Noise: seeded daily normal (mean 1.0, sd 0.10, clipped [0.72, 1.35]) and
#           hourly normal (mean 1.0, sd 0.08, clipped [0.75, 1.30]), rescaled to exact annual_kwh.
#    Smart shift: moves 22% of hours [6,7,8,17,18,19,20] evenly to [11,12,13,14].
#    EV overlay: adds 3,600 kWh/yr ON TOP of base load (9.863 kWh/day), charging
#                10:00-14:00 on home days and 00:00-04:00 on commute days.
# ---------------------------------------------------------------------------
def generate_load_hourly(annual_kwh=9600.0, climate="MI", ev_kwh=0.0,
                         daytime_days=None, smart_shift=False, seed=303):
    rng = np.random.default_rng(seed)
    diurnal_wk = np.array([
        0.55, 0.50, 0.48, 0.47, 0.50, 0.62,
        0.85, 1.05, 0.98, 0.85, 0.80, 0.82,
        0.85, 0.88, 0.95, 1.12, 1.32, 1.55,
        1.65, 1.58, 1.42, 1.20, 0.92, 0.70
    ])
    diurnal_we = np.array([
        0.58, 0.52, 0.49, 0.48, 0.50, 0.55,
        0.68, 0.85, 1.02, 1.15, 1.20, 1.22,
        1.20, 1.18, 1.18, 1.25, 1.38, 1.50,
        1.55, 1.48, 1.35, 1.18, 0.92, 0.72
    ])
    ac_shape = np.array([
        0.00, 0.00, 0.00, 0.00, 0.00, 0.00,
        0.00, 0.00, 0.05, 0.10, 0.18, 0.30,
        0.48, 0.65, 0.82, 0.95, 1.05, 1.10,
        1.00, 0.80, 0.55, 0.30, 0.12, 0.04
    ])
    if climate == "MI":
        month_mult = [0.95, 0.90, 0.85, 0.80, 0.85, 1.15, 1.42, 1.35, 1.05, 0.82, 0.88, 0.98]
        ac_weight  = [0.00, 0.00, 0.00, 0.00, 0.12, 0.55, 0.95, 0.85, 0.35, 0.00, 0.00, 0.00]
    else:
        month_mult = [0.82, 0.78, 0.78, 0.82, 0.98, 1.28, 1.52, 1.48, 1.22, 0.90, 0.80, 0.82]
        ac_weight  = [0.00, 0.00, 0.00, 0.10, 0.35, 0.80, 1.15, 1.10, 0.65, 0.15, 0.00, 0.00]

    load = np.zeros(8760)
    for i in range(8760):
        m = df_cal["month"].iloc[i] - 1
        h = df_cal["hour"].iloc[i]
        base = diurnal_wk[h] if df_cal["is_weekday"].iloc[i] else diurnal_we[h]
        load[i] = base * month_mult[m] + ac_weight[m] * ac_shape[h]

    daily_var = np.repeat(np.clip(rng.normal(1.0, 0.10, size=365), 0.72, 1.35), 24)
    hourly_var = np.clip(rng.normal(1.0, 0.08, size=8760), 0.75, 1.30)
    load = load * daily_var * hourly_var
    load = load * (annual_kwh / load.sum())

    if smart_shift:
        for d in range(365):
            sl = slice(d * 24, (d + 1) * 24)
            day_load = load[sl].copy()
            off_idx = [6, 7, 8, 17, 18, 19, 20]
            solar_idx = [11, 12, 13, 14]
            shifted = 0.22 * day_load[off_idx].sum()
            day_load[off_idx] *= 0.78
            day_load[solar_idx] += shifted / len(solar_idx)
            load[sl] = day_load

    if ev_kwh > 0.0:
        wd = df_cal["weekday"].values
        hrs = df_cal["hour"].values
        daily_ev = ev_kwh / 365.0
        if daytime_days is None:
            daytime_days = []
        day_mask = np.isin(wd, daytime_days) & np.isin(hrs, [10, 11, 12, 13])
        night_mask = (~np.isin(wd, daytime_days)) & np.isin(hrs, [0, 1, 2, 3])
        load[day_mask] += daily_ev / 4.0
        load[night_mask] += daily_ev / 4.0

    return load


load_mi_base      = generate_load_hourly(9600.0, "MI", ev_kwh=0.0,    daytime_days=[],                   smart_shift=False, seed=303)
load_mi_ev_night  = generate_load_hourly(9600.0, "MI", ev_kwh=3600.0, daytime_days=[],                   smart_shift=False, seed=303)
# Daytime EV cases below are EV charging ONLY (no appliance smart shift), so the EV effect is isolated.
load_mi_ev_wknd   = generate_load_hourly(9600.0, "MI", ev_kwh=3600.0, daytime_days=[5, 6],               smart_shift=False, seed=303)
load_mi_ev_hybrid = generate_load_hourly(9600.0, "MI", ev_kwh=3600.0, daytime_days=[0, 4, 5, 6],         smart_shift=False, seed=303)
load_mi_ev_full   = generate_load_hourly(9600.0, "MI", ev_kwh=3600.0, daytime_days=[0, 1, 2, 3, 4, 5, 6], smart_shift=False, seed=303)
# Same EV cases WITH the 22% appliance smart shift, reported separately.
load_mi_shift_only       = generate_load_hourly(9600.0, "MI", ev_kwh=0.0,    daytime_days=[],                   smart_shift=True,  seed=303)
load_mi_ev_wknd_shift    = generate_load_hourly(9600.0, "MI", ev_kwh=3600.0, daytime_days=[5, 6],               smart_shift=True,  seed=303)
load_mi_ev_hybrid_shift  = generate_load_hourly(9600.0, "MI", ev_kwh=3600.0, daytime_days=[0, 4, 5, 6],         smart_shift=True,  seed=303)
load_mi_ev_full_shift    = generate_load_hourly(9600.0, "MI", ev_kwh=3600.0, daytime_days=[0, 1, 2, 3, 4, 5, 6], smart_shift=True,  seed=303)
load_ca_base      = generate_load_hourly(10500.0, "CA", ev_kwh=0.0,   daytime_days=[],                   smart_shift=False, seed=404)
# California high self-use = full daytime EV charging PLUS the 22% appliance smart shift, matching Michigan Current + Full EV + shift.
load_ca_high_su   = generate_load_hourly(10500.0, "CA", ev_kwh=3600.0, daytime_days=[0, 1, 2, 3, 4, 5, 6], smart_shift=True, seed=404)


# ---------------------------------------------------------------------------
# 4. TARIFF SCHEDULES (8,760-HOUR IMPORT & EXPORT PRICE VECTORS, $/kWh)
# ---------------------------------------------------------------------------
def build_dte_current_tariff(include_pscr_on_export=True):
    imp = np.full(8760, 0.21539)
    exp = np.full(8760, 0.08709 + (0.01877 if include_pscr_on_export else 0.0))

    win_pk = (~df_cal["is_summer"].values) & df_cal["is_dte_onpeak"].values
    sum_pk = df_cal["is_summer"].values & df_cal["is_dte_onpeak"].values

    imp[win_pk] = 0.23149
    imp[sum_pk] = 0.27237

    exp[win_pk] = 0.10319 + (0.01877 if include_pscr_on_export else 0.0)
    exp[sum_pk] = 0.14407 + (0.01877 if include_pscr_on_export else 0.0)
    return imp, exp, 0.0


def build_dte_cost_based_tariff(grid_fee_monthly=15.0, sum_peak_exp=0.260):
    imp, exp_base, _ = build_dte_current_tariff(include_pscr_on_export=True)
    exp = exp_base.copy()
    exp[df_cal["is_sum_peak_16_20"].values] = sum_peak_exp
    return imp, exp, grid_fee_monthly * 12.0


def build_dte_subsidized_tariff(grid_fee_monthly=15.0):
    imp, _, _ = build_dte_current_tariff(include_pscr_on_export=True)
    exp = np.full(8760, 0.140)
    win_pk = (~df_cal["is_summer"].values) & df_cal["is_dte_onpeak"].values
    sum_15_19 = df_cal["is_summer"].values & df_cal["is_dte_onpeak"].values
    sum_19_20 = df_cal["is_summer"].values & df_cal["is_weekday"].values & (df_cal["hour"].values == 19)
    exp[win_pk] = 0.180
    exp[sum_15_19] = 0.320
    exp[sum_19_20] = 0.450
    return imp, exp, grid_fee_monthly * 12.0


def build_ca_iou_tariff(retail_scale=1.0):
    imp = np.full(8760, 0.2850)
    exp = np.full(8760, 0.0550)

    h = df_cal["hour"].values
    is_sum = df_cal["is_summer"].values

    imp[is_sum] = 0.3400
    imp[is_sum & np.isin(h, [15, 21, 22, 23])] = 0.3903
    imp[is_sum & np.isin(h, [16, 17, 18, 19, 20])] = 0.5521

    imp[(~is_sum) & np.isin(h, [15, 21, 22, 23])] = 0.2985
    imp[(~is_sum) & np.isin(h, [16, 17, 18, 19, 20])] = 0.3206

    exp[is_sum & np.isin(h, [17, 18, 19, 20])] = 0.1600
    exp[(~is_sum) & np.isin(h, [17, 18, 19, 20])] = 0.0850
    return imp * retail_scale, exp, 0.0


# ---------------------------------------------------------------------------
# 5. HOURLY DISPATCH, COMPLETE COST-SHIFT & 25-YEAR NOMINAL NPV ENGINE
# ---------------------------------------------------------------------------
imp_dte_cur_ref, exp_dte_cur_ref, _ = build_dte_current_tariff(include_pscr_on_export=True)
BASE_CAP_PRICE_KW_YR = 46.06
DTE_CAT1_HOMES = 70363.0
# PA 235 caps the DG program at 10% of average in-state peak load over the preceding 5 calendar years;
# not less than 50% of that limit is reserved for Category-1 systems (<= 20 kW). The Category-1 reserve
# (5% of peak, ~70,363 homes) is therefore a minimum allocation, not a cap. The full 10% limit equals
# ~140,726 8 kW DC homes. DTE 2025 summer peak (11,258 MW) is used as a proxy for the 5-year average.
PA235_FULL_CAP_HOMES = 2.0 * DTE_CAT1_HOMES


def run_hourly_dispatch(pv_hourly, load_hourly, battery_kwh=0.0, battery_kw=5.0,
                        battery_mode="self_use", cap_scale=1.0):
    eff_kwh = battery_kwh * cap_scale
    net_import = np.zeros(8760)
    net_export = np.zeros(8760)
    self_used = np.zeros(8760)

    soc = 0.10 * eff_kwh if eff_kwh > 0 else 0.0
    eta = np.sqrt(0.90)
    min_soc = 0.10 * eff_kwh
    max_soc = 0.95 * eff_kwh

    is_sum_wk = (df_cal["is_summer"].values & df_cal["is_weekday"].values)
    hrs = df_cal["hour"].values

    for i in range(8760):
        pv = pv_hourly[i]
        ld = load_hourly[i]
        dsu = min(pv, ld)
        surplus = pv - dsu
        deficit = ld - dsu

        if eff_kwh > 0:
            # Strict solar-only charging (no grid-to-battery arbitrage)
            if surplus > 0 and soc < max_soc:
                ch = min(surplus, battery_kw, (max_soc - soc) / eta)
                soc += ch * eta
                surplus -= ch

            if battery_mode == "self_use":
                if deficit > 0 and soc > min_soc:
                    dis = min(deficit, battery_kw, (soc - min_soc) * eta)
                    soc -= dis / eta
                    deficit -= dis
                    dsu += dis
            elif battery_mode == "peak_export":
                if is_sum_wk[i] and hrs[i] in (16, 17, 18, 19) and soc > min_soc:
                    rate_cap = min(battery_kw, 3.0)
                    avail = min(rate_cap, (soc - min_soc) * eta)
                    to_load = min(deficit, avail)
                    to_grid = max(0.0, avail - to_load)
                    soc -= (to_load + to_grid) / eta
                    deficit -= to_load
                    dsu += to_load
                    surplus += to_grid
                elif (not is_sum_wk[i]) and deficit > 0 and soc > min_soc:
                    dis = min(deficit, battery_kw, (soc - min_soc) * eta)
                    soc -= dis / eta
                    deficit -= dis
                    dsu += dis

        self_used[i] = dsu
        net_import[i] = deficit
        net_export[i] = surplus

    return self_used, net_import, net_export


def simulate_scenario(name, pv_hourly, load_hourly, imp_rate, exp_rate,
                      installed_cost_per_w, dc_kw=8.0,
                      basis_label="Verified input",
                      avoided_exp_rate=None,
                      extra_fixed_annual_fee=0.0,
                      battery_kwh=0.0, battery_kw=5.0, battery_cost=0.0,
                      battery_mode="self_use",
                      vpp_per_kw_yr=0.0, vpp_flat_yr=None, vpp_incremental_only=True,
                      battery_repl_yr=13, battery_repl_cost=7000.0, battery_fade=0.02,
                      rebate_dollars=0.0,
                      avoided_cap_per_kw_yr=BASE_CAP_PRICE_KW_YR,
                      rate_escalation=0.025, discount_rate=0.05,
                      degradation=0.005, inverter_repl_yr=13, inverter_repl_cost=2000.0,
                      lifetime_yr=25):
    if avoided_exp_rate is None:
        avoided_exp_rate = exp_dte_cur_ref

    total_capex = installed_cost_per_w * dc_kw * 1000.0 + battery_cost - rebate_dollars
    base_bill_yr1 = float(np.sum(load_hourly * imp_rate))

    self_used, net_import, net_export = run_hourly_dispatch(
        pv_hourly, load_hourly, battery_kwh, battery_kw, battery_mode, cap_scale=1.0
    )

    pk_16_20 = df_cal["is_sum_peak_16_20"].values
    avg_peak_red_16_20_kw = float(np.mean(self_used[pk_16_20] + net_export[pk_16_20]))

    su_pv0, ni_pv0, ne_pv0 = run_hourly_dispatch(pv_hourly, load_hourly, 0.0)
    pv_only_peak_16_20_kw = float(np.mean(su_pv0[pk_16_20] + ne_pv0[pk_16_20]))
    bat_inc_peak_kw = max(0.0, avg_peak_red_16_20_kw - pv_only_peak_16_20_kw)

    if vpp_flat_yr is not None:
        vpp_yr1 = vpp_flat_yr
    else:
        vpp_kw_basis = bat_inc_peak_kw if (battery_kwh > 0 and vpp_incremental_only) else avg_peak_red_16_20_kw
        vpp_yr1 = vpp_kw_basis * vpp_per_kw_yr

    solar_bill_yr1 = float(np.sum(net_import * imp_rate) - np.sum(net_export * exp_rate)
                           + extra_fixed_annual_fee - vpp_yr1)
    annual_saving_yr1 = base_bill_yr1 - solar_bill_yr1

    if battery_kwh > 0:
        pv_only_en_sav1 = base_bill_yr1 - float(np.sum(ni_pv0 * imp_rate) - np.sum(ne_pv0 * exp_rate))
        bat_inc_en_sav1 = (annual_saving_yr1 + extra_fixed_annual_fee - vpp_yr1) - pv_only_en_sav1
    else:
        pv_only_en_sav1 = annual_saving_yr1 + extra_fixed_annual_fee - vpp_yr1
        bat_inc_en_sav1 = 0.0

    annual_pv_kwh = float(np.sum(pv_hourly))
    annual_load_kwh = float(np.sum(load_hourly))
    annual_self_use_kwh = float(np.sum(self_used))
    annual_export_kwh = float(np.sum(net_export))
    self_use_share = annual_self_use_kwh / annual_pv_kwh if annual_pv_kwh > 0 else 0.0
    blended_value_c = (annual_saving_yr1 / annual_pv_kwh) * 100.0
    simple_payback_yr = total_capex / annual_saving_yr1 if annual_saving_yr1 > 0 else np.inf

    # 25-year nominal cashflows:
    # Retail imports, export credits, fixed grid fee, and VPP payment escalate at g = 2.5%/yr.
    # PV degrades 0.5%/yr; battery incremental energy & VPP fade 2.0%/yr (resetting in Year 13).
    # Year-13 inverter ($2,000) and battery ($7,000) replacements are nominal Year-13 point costs; O&M = $0/yr.
    cashflows = [-total_capex]
    cum_nom = -total_capex
    esc_payback_yr = np.inf
    for yr in range(1, lifetime_yr + 1):
        deg_pv = (1.0 - degradation) ** (yr - 1)
        esc = (1.0 + rate_escalation) ** (yr - 1)
        if battery_kwh > 0:
            age_bat = (yr - 1) if yr < battery_repl_yr else (yr - battery_repl_yr)
            bat_health = (1.0 - battery_fade) ** age_bat
            yr_en_sav = (pv_only_en_sav1 * deg_pv + bat_inc_en_sav1 * bat_health) * esc
            yr_vpp = vpp_yr1 * bat_health * esc
        else:
            yr_en_sav = pv_only_en_sav1 * deg_pv * esc
            yr_vpp = vpp_yr1 * esc

        yr_net = yr_en_sav - extra_fixed_annual_fee * esc + yr_vpp
        if yr == inverter_repl_yr:
            yr_net -= inverter_repl_cost
        if battery_kwh > 0 and yr == battery_repl_yr:
            yr_net -= battery_repl_cost

        prev_cum = cum_nom
        cum_nom += yr_net
        if esc_payback_yr == np.inf and cum_nom >= 0:
            esc_payback_yr = (yr - 1) + (-prev_cum / yr_net)
        cashflows.append(yr_net)

    cf_arr = np.array(cashflows)
    npv = float(np.sum(cf_arr / ((1.0 + discount_rate) ** np.arange(len(cf_arr)))))

    def calc_irr(cfs):
        if np.sum(cfs) <= 0:
            return np.nan
        lo, hi = -0.20, 1.00
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            val = np.sum(cfs / ((1.0 + mid) ** np.arange(len(cfs))))
            if val > 0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    irr = calc_irr(cf_arr)

    delivery_rev_lost = annual_self_use_kwh * 0.107017
    export_overpayment = float(np.sum(net_export * (exp_rate - avoided_exp_rate)))
    avoided_cap_val = avg_peak_red_16_20_kw * avoided_cap_per_kw_yr
    net_cost_shift_per_solar = (
        delivery_rev_lost + export_overpayment + vpp_yr1
        - extra_fixed_annual_fee - avoided_cap_val
    )

    cost_shift_curr_dte = net_cost_shift_per_solar * (11672.0 / (2000000.0 - 11672.0))
    cost_shift_pa235_cat1 = net_cost_shift_per_solar * (DTE_CAT1_HOMES / (2000000.0 - DTE_CAT1_HOMES))
    cost_shift_pa235_full = net_cost_shift_per_solar * (PA235_FULL_CAP_HOMES / (2000000.0 - PA235_FULL_CAP_HOMES))
    cost_shift_10pct_cust = net_cost_shift_per_solar * (0.10 / 0.90)

    return {
        "scenario": name,
        "basis": basis_label,
        "total_capex": round(total_capex, 2),
        "annual_pv_kwh": round(annual_pv_kwh, 1),
        "annual_load_kwh": round(annual_load_kwh, 1),
        "self_use_pct": round(self_use_share * 100.0, 1),
        "blended_value_c_kwh": round(blended_value_c, 2),
        "annual_saving_yr1": round(annual_saving_yr1, 2),
        "simple_payback_yr": round(simple_payback_yr, 2),
        "simple_payback_1d": fmt1(simple_payback_yr),
        "escalated_payback_yr": round(esc_payback_yr, 2) if np.isfinite(esc_payback_yr) else np.nan,
        "escalated_payback_1d": fmt1(esc_payback_yr) if np.isfinite(esc_payback_yr) else "NA",
        "npv_25yr": round(npv, 2),
        "irr_pct": round(irr * 100.0, 2) if not np.isnan(irr) else np.nan,
        "peak_red_16_20_kw": round(avg_peak_red_16_20_kw, 2),
        "bat_inc_peak_kw": round(bat_inc_peak_kw, 2),
        "delivery_rev_lost": round(delivery_rev_lost, 2),
        "export_overpayment": round(export_overpayment, 2),
        "vpp_payment_yr1": round(vpp_yr1, 2),
        "fixed_fee_yr1": round(extra_fixed_annual_fee, 2),
        "avoided_cap_val": round(avoided_cap_val, 2),
        "net_cost_shift_per_solar": round(net_cost_shift_per_solar, 2),
        "cost_shift_curr_dte_yr": round(cost_shift_curr_dte, 2),
        "cost_shift_pa235_cat1_yr": round(cost_shift_pa235_cat1, 2),
        "cost_shift_pa235_full_yr": round(cost_shift_pa235_full, 2),
        "cost_shift_10pct_yr": round(cost_shift_10pct_cust, 2),
    }


def run_all_models():
    imp_cur, exp_cur, _ = build_dte_current_tariff(include_pscr_on_export=True)
    imp_nops, exp_nops, _ = build_dte_current_tariff(include_pscr_on_export=False)
    imp_cb, exp_cb, fee_cb = build_dte_cost_based_tariff(grid_fee_monthly=15.0, sum_peak_exp=0.260)
    imp_sub, exp_sub, fee_sub = build_dte_subsidized_tariff(grid_fee_monthly=15.0)
    imp_ca, exp_ca, _ = build_ca_iou_tariff(retail_scale=1.0)
    # Scale the modeled California TOU imports so the base-load-weighted average equals the
    # 2025 EIA statewide average residential rate (31.35 c/kWh). The denominator is derived
    # from the modeled schedule and the California base load, not assumed.
    imp_ca_ref, _, _ = build_ca_iou_tariff(retail_scale=1.0)
    ca_base_avg_c_kwh = float(np.sum(load_ca_base * imp_ca_ref) / np.sum(load_ca_base)) * 100.0
    imp_ca_eia, exp_ca_eia, _ = build_ca_iou_tariff(retail_scale=31.35 / ca_base_avg_c_kwh)

    core = [
        simulate_scenario("Current", pv_mi_south, load_mi_base, imp_cur, exp_cur, 2.87, basis_label="Verified input"),
        simulate_scenario("Current (excl. PSCR)", pv_mi_south, load_mi_base, imp_nops, exp_nops, 2.87, basis_label="Verified input", avoided_exp_rate=exp_nops),
        simulate_scenario("Current + Hybrid EV", pv_mi_south, load_mi_ev_hybrid, imp_cur, exp_cur, 2.87, basis_label="Assumption"),
        simulate_scenario("Current + Full EV", pv_mi_south, load_mi_ev_full, imp_cur, exp_cur, 2.87, basis_label="Assumption"),
        simulate_scenario("Current + Hybrid EV + shift", pv_mi_south, load_mi_ev_hybrid_shift, imp_cur, exp_cur, 2.87, basis_label="Assumption"),
        simulate_scenario("Current + Full EV + shift", pv_mi_south, load_mi_ev_full_shift, imp_cur, exp_cur, 2.87, basis_label="Assumption"),
        # Lever cases WITH appliance shifting, kept in scenario_summary.csv for traceability (not shown in Table II).
        simulate_scenario("Current + Hybrid EV + shift + levers ($2.87/W)", pv_mi_south, load_mi_ev_hybrid_shift, imp_cur, exp_cur, 2.87, basis_label="Illustrative target", rebate_dollars=4000.0),
        simulate_scenario("Current + Hybrid EV + shift + levers ($2.00/W target)", pv_mi_south, load_mi_ev_hybrid_shift, imp_cur, exp_cur, 2.00, basis_label="Illustrative target", rebate_dollars=4000.0),
        simulate_scenario("Current + Battery", pv_mi_south, load_mi_base, imp_cur, exp_cur, 2.87, basis_label="Assumption",
                          battery_kwh=13.5, battery_kw=5.0, battery_cost=12000.0, battery_mode="self_use"),
        simulate_scenario("Cost-based", pv_mi_south, load_mi_base, imp_cb, exp_cb, 2.87, basis_label="Assumption", extra_fixed_annual_fee=fee_cb),
        simulate_scenario("Cost-based (West)", pv_mi_west, load_mi_base, imp_cb, exp_cb, 2.87, basis_label="Assumption", extra_fixed_annual_fee=fee_cb),
        simulate_scenario("Cost-based + Battery VPP", pv_mi_south, load_mi_base, imp_cb, exp_cb, 2.87, basis_label="Assumption",
                          extra_fixed_annual_fee=fee_cb, battery_kwh=13.5, battery_kw=5.0, battery_cost=12000.0,
                          battery_mode="peak_export", vpp_per_kw_yr=BASE_CAP_PRICE_KW_YR, vpp_incremental_only=True),
        simulate_scenario("Cost-based + Battery VPP (CONE)", pv_mi_south, load_mi_base, imp_cb, exp_cb, 2.87, basis_label="Verified input",
                          extra_fixed_annual_fee=fee_cb, battery_kwh=13.5, battery_kw=5.0, battery_cost=12000.0,
                          battery_mode="peak_export", vpp_per_kw_yr=137.51, vpp_incremental_only=True, avoided_cap_per_kw_yr=137.51),
        simulate_scenario("Subsidized", pv_mi_south, load_mi_base, imp_sub, exp_sub, 2.87, basis_label="Illustrative target", extra_fixed_annual_fee=fee_sub),
        simulate_scenario("Subsidized + Battery VPP", pv_mi_south, load_mi_base, imp_sub, exp_sub, 2.87, basis_label="Illustrative target",
                          extra_fixed_annual_fee=fee_sub, battery_kwh=13.5, battery_kw=5.0, battery_cost=12000.0,
                          battery_mode="peak_export", vpp_flat_yr=600.0),
        simulate_scenario("Current + levers ($2.87/W)", pv_mi_south, load_mi_ev_hybrid, imp_cur, exp_cur, 2.87, basis_label="Illustrative target", rebate_dollars=4000.0),
        simulate_scenario("Current + levers ($2.00/W target)", pv_mi_south, load_mi_ev_hybrid, imp_cur, exp_cur, 2.00, basis_label="Illustrative target", rebate_dollars=4000.0),
        simulate_scenario("Cost-based + levers ($2.00/W target)", pv_mi_south, load_mi_ev_hybrid, imp_cb, exp_cb, 2.00, basis_label="Illustrative target",
                          extra_fixed_annual_fee=fee_cb, rebate_dollars=4000.0),
        simulate_scenario("California base", pv_ca_south, load_ca_base, imp_ca, exp_ca, 2.54, basis_label="Verified input", avoided_exp_rate=exp_ca),
        simulate_scenario("California high self-use", pv_ca_south, load_ca_high_su, imp_ca, exp_ca, 2.54, basis_label="Assumption", avoided_exp_rate=exp_ca),
        simulate_scenario("California 2025 EIA avg (base)", pv_ca_south, load_ca_base, imp_ca_eia, exp_ca_eia, 2.54, basis_label="Verified input", avoided_exp_rate=exp_ca_eia),
        simulate_scenario("California 2025 EIA avg (high)", pv_ca_south, load_ca_high_su, imp_ca_eia, exp_ca_eia, 2.54, basis_label="Assumption", avoided_exp_rate=exp_ca_eia),
        simulate_scenario("California + Battery", pv_ca_south, load_ca_base, imp_ca, exp_ca, 2.54, basis_label="Assumption",
                          avoided_exp_rate=exp_ca, battery_kwh=13.5, battery_kw=5.0, battery_cost=12000.0, battery_mode="self_use"),
        simulate_scenario("Hypothetical $1.50/W (Current)", pv_mi_south, load_mi_base, imp_cur, exp_cur, 1.50, basis_label="Illustrative target"),
        simulate_scenario("Hypothetical $1.50/W (California high)", pv_ca_south, load_ca_high_su, imp_ca, exp_ca, 1.50, basis_label="Illustrative target", avoided_exp_rate=exp_ca),
    ]
    df_core = pd.DataFrame(core)
    df_core.to_csv(os.path.join(OUT_DIR, "scenario_summary.csv"), index=False)

    # Exact Table I (Assumptions table)
    assumptions_rows = [
        ("PV hourly output (Detroit / Sacramento)", "10,481 / 12,930", "kWh/yr (8 kW DC)", "NREL PVWatts v8.5.0 [10]", "2026-12-30", "Verified input"),
        ("DTE D1.11 retail import (off / win / sum)", "21.54 / 23.15 / 27.24", "c/kWh", "DTE Rate Book U-21860 [7]", "2026-12-30", "Verified input"),
        ("DTE Rider 18 export incl. PSCR", "10.59 / 12.20 / 16.28", "c/kWh", "DTE Rider 18 [8]", "2026-12-30", "Verified input"),
        ("DTE volumetric delivery charge", "10.7017", "c/kWh", "DTE Schedule D1.11 [7]", "2026-12-30", "Verified input"),
        ("Installed PV cash price (MI / CA)", "$2.87 / $2.54", "$/W DC", "EnergySage Dec. 2026 [26]", "2026-12-30", "Verified input"),
        ("MISO PY 2026/27 PRA / Zone 7 CONE", "$46.06 / $137.51", "$/kW-yr", "MISO [11] / MPSC U-21907 [12]", "2026-12-30", "Verified input"),
        ("DTE 2025 summer peak (proxy)", "11,258", "MW", "EIA-861 [2]", "2026-12-30", "Verified input"),
        ("PA 235 full 10% DG cap (proxy)", "1,126", "MW (~140,726 homes)", "PA 235 [6] / EIA-861 [2]", "2026-12-30", "Derived"),
        ("MI / CA 2025 avg. residential rate", "20.03 / 31.35", "c/kWh", "EIA Table 2.10 [24]", "2026-12-30", "Verified input"),
        ("MI 15-yr / 10-yr / 5-yr nominal CAGR", "3.22 / 3.34 / 4.26", "%/yr", "EIA-861 Hist. 2010-2025 [25]", "2026-12-30", "Verified input"),
        ("Synthetic base load (MI / CA)", "9,600 / 10,500", "kWh/yr", "ACS heating [20]; ResStock-informed [21]", "2026-12-30", "Assumption"),
        ("EV overlay & hybrid midday home share", "+3,600 / 57%", "kWh/yr / days", "Model design (0-100% sweep)", "2026-12-30", "Assumption"),
        ("Nominal discount / rate escalation", "5.0% / 2.5%", "%/yr (nominal)", "EIA CAGR bounds [25]", "2026-12-30", "Assumption"),
        ("PV degradation / Yr-13 inverter repl.", "0.5% / $2,000", "%/yr / $ nom.", "Standard PV lifecycle", "2026-12-30", "Assumption"),
        ("Battery (13.5 kWh): CapEx / fade / Yr-13", "$12k / 2.0% / $7k", "$ / %/yr / $", "NREL 2025 ATB (-26%) [13]", "2026-12-30", "Assumption"),
        ("Cost-based fee / summer 16-20 export", "$15/mo / 26.0", "$/mo / c/kWh", "Model design (<27.24c imp.)", "2026-12-30", "Assumption"),
        ("Soft-cost target / state rebate / direct", "$2.00 / $4k / $1.50", "$/W / $ / $/W", "Policy / hypothetical targets", "2026-12-30", "Illustrative target"),
    ]
    pd.DataFrame(assumptions_rows, columns=["parameter", "value", "unit", "source", "access_date", "basis"]).to_csv(
        os.path.join(OUT_DIR, "assumptions.csv"), index=False
    )

    # Exact Table II (Main Economics)
    t2_order = [
        "Current", "Current (excl. PSCR)", "Current + Hybrid EV", "Current + Full EV", "Current + Hybrid EV + shift",
        "Current + Battery", "Cost-based", "Cost-based + Battery VPP",
        "Cost-based + Battery VPP (CONE)", "Current + levers ($2.87/W)",
        "Current + levers ($2.00/W target)", "Cost-based + levers ($2.00/W target)",
        "California base", "California high self-use", "California 2025 EIA avg (base)",
        "California 2025 EIA avg (high)", "California + Battery",
        "Hypothetical $1.50/W (Current)", "Hypothetical $1.50/W (California high)",
    ]
    df_t2 = df_core.set_index("scenario").loc[t2_order].reset_index()[
        ["scenario", "basis", "total_capex", "self_use_pct", "blended_value_c_kwh",
         "annual_saving_yr1", "simple_payback_1d", "escalated_payback_1d", "npv_25yr", "irr_pct"]
    ]
    df_t2.to_csv(os.path.join(OUT_DIR, "table2_economics.csv"), index=False)

    # Exact Table III (5-Term Cost-Shift Accounting)
    t3_order = [
        "Current", "Cost-based", "Cost-based (West)", "Subsidized",
        "Current + Battery", "Cost-based + Battery VPP",
        "Cost-based + Battery VPP (CONE)", "Subsidized + Battery VPP",
    ]
    df_t3 = df_core.set_index("scenario").loc[t3_order].reset_index()[
        ["scenario", "peak_red_16_20_kw", "delivery_rev_lost", "export_overpayment",
         "vpp_payment_yr1", "fixed_fee_yr1", "avoided_cap_val", "net_cost_shift_per_solar",
         "cost_shift_pa235_full_yr", "cost_shift_10pct_yr", "npv_25yr"]
    ]
    df_t3.to_csv(os.path.join(OUT_DIR, "table3_cost_shift.csv"), index=False)

    # Exact Table IV (Orientation & EV Availability Sensitivity)
    orient_ev = [
        simulate_scenario("Current (South, 180 deg)", pv_mi_south, load_mi_base, imp_cur, exp_cur, 2.87),
        simulate_scenario("Current (Southwest, 225 deg)", pv_mi_sw, load_mi_base, imp_cur, exp_cur, 2.87),
        simulate_scenario("Current (West, 270 deg)", pv_mi_west, load_mi_base, imp_cur, exp_cur, 2.87),
        simulate_scenario("Cost-based (South, 180 deg)", pv_mi_south, load_mi_base, imp_cb, exp_cb, 2.87, extra_fixed_annual_fee=fee_cb),
        simulate_scenario("Cost-based (West, 270 deg)", pv_mi_west, load_mi_base, imp_cb, exp_cb, 2.87, extra_fixed_annual_fee=fee_cb),
        simulate_scenario("Current + EV Overnight (0% day)", pv_mi_south, load_mi_ev_night, imp_cur, exp_cur, 2.87),
        simulate_scenario("Current + EV Weekends (29% day)", pv_mi_south, load_mi_ev_wknd, imp_cur, exp_cur, 2.87),
        simulate_scenario("Current + Hybrid EV (57% day)", pv_mi_south, load_mi_ev_hybrid, imp_cur, exp_cur, 2.87),
        simulate_scenario("Current + Full EV (100% day)", pv_mi_south, load_mi_ev_full, imp_cur, exp_cur, 2.87),
        simulate_scenario("Current + appliance shift only", pv_mi_south, load_mi_shift_only, imp_cur, exp_cur, 2.87),
        simulate_scenario("Current + EV Weekends + shift", pv_mi_south, load_mi_ev_wknd_shift, imp_cur, exp_cur, 2.87),
        simulate_scenario("Current + Hybrid EV + shift", pv_mi_south, load_mi_ev_hybrid_shift, imp_cur, exp_cur, 2.87),
        simulate_scenario("Current + Full EV + shift", pv_mi_south, load_mi_ev_full_shift, imp_cur, exp_cur, 2.87),
    ]
    pd.DataFrame(orient_ev)[
        ["scenario", "annual_load_kwh", "self_use_pct", "annual_saving_yr1",
         "simple_payback_1d", "npv_25yr", "peak_red_16_20_kw", "cost_shift_10pct_yr"]
    ].to_csv(os.path.join(OUT_DIR, "table4_orientation_ev.csv"), index=False)

    # Exact Table V (Hour-by-Hour Tariff Schedule)
    t5_rows = [
        ("Current", "10.59 c/kWh", "12.20 c/kWh", "16.28 c/kWh", "16.28 c/kWh", "10.59 c/kWh", "$0/mo", "Self-use dispatch"),
        ("Cost-based", "10.59 c/kWh", "12.20 c/kWh", "16.28 c/kWh", "26.00 c/kWh", "26.00 c/kWh", "$15/mo", "Solar-only (UL 1741)"),
        ("Subsidized", "14.00 c/kWh", "18.00 c/kWh", "32.00 c/kWh", "32.00 c/kWh", "45.00 c/kWh", "$15/mo", "Solar-only (UL 1741)"),
    ]
    pd.DataFrame(t5_rows, columns=[
        "tariff", "off_peak_exp", "win_peak_15_19", "sum_15_16", "sum_16_19", "sum_19_20", "grid_fee", "battery_rule"
    ]).to_csv(os.path.join(OUT_DIR, "table5_tariffs.csv"), index=False)

    # Capacity sensitivity CSV
    cap_sens = []
    for cap_v, lbl in [
        (46.06, "PY26/27 PRA ($46.06/kW-yr)"),
        (79.07, "PY25/26 PRA ($79.07/kW-yr)"),
        (100.00, "Midpoint ($100/kW-yr)"),
        (137.51, "PY26/27 CONE ($137.51/kW-yr)"),
    ]:
        cap_sens.append(simulate_scenario(f"Current | {lbl}", pv_mi_south, load_mi_base, imp_cur, exp_cur, 2.87, avoided_cap_per_kw_yr=cap_v))
        cap_sens.append(simulate_scenario(f"Cost-based | {lbl}", pv_mi_south, load_mi_base, imp_cb, exp_cb, 2.87, extra_fixed_annual_fee=fee_cb, avoided_cap_per_kw_yr=cap_v))
        cap_sens.append(simulate_scenario(f"Cost-based + Battery VPP | {lbl}", pv_mi_south, load_mi_base, imp_cb, exp_cb, 2.87,
                                          extra_fixed_annual_fee=fee_cb, battery_kwh=13.5, battery_cost=12000.0,
                                          battery_mode="peak_export", vpp_per_kw_yr=cap_v, vpp_incremental_only=True, avoided_cap_per_kw_yr=cap_v))
    pd.DataFrame(cap_sens)[
        ["scenario", "vpp_payment_yr1", "avoided_cap_val", "npv_25yr", "net_cost_shift_per_solar", "cost_shift_pa235_full_yr", "cost_shift_10pct_yr"]
    ].to_csv(os.path.join(OUT_DIR, "sensitivity_capacity.csv"), index=False)

    # Hourly sample profiles for Figure 2
    sum_wk_mask = (df_cal["month"] == 7) & (df_cal["is_weekday"])
    win_wk_mask = (df_cal["month"] == 1) & (df_cal["is_weekday"])
    hourly_profiles = pd.DataFrame({
        "hour": np.arange(24),
        "sum_pv_south": [pv_mi_south[sum_wk_mask & (df_cal["hour"] == h)].mean() for h in range(24)],
        "sum_pv_west":  [pv_mi_west[sum_wk_mask & (df_cal["hour"] == h)].mean() for h in range(24)],
        "sum_load":     [load_mi_base[sum_wk_mask & (df_cal["hour"] == h)].mean() for h in range(24)],
        "win_pv_south": [pv_mi_south[win_wk_mask & (df_cal["hour"] == h)].mean() for h in range(24)],
        "win_pv_west":  [pv_mi_west[win_wk_mask & (df_cal["hour"] == h)].mean() for h in range(24)],
        "win_load":     [load_mi_base[win_wk_mask & (df_cal["hour"] == h)].mean() for h in range(24)],
    })
    hourly_profiles.to_csv(os.path.join(OUT_DIR, "hourly_sample_profiles.csv"), index=False)

    print("Generated all tables and CSVs cleanly in:", OUT_DIR)


if __name__ == "__main__":
    run_all_models()
