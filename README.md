# Replication Package: Feasibility of Residential Solar Panel Ownership in Michigan

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25821990.svg)](https://doi.org/10.5281/zenodo.25821990)

**How to cite:** Repale, R. (2026). Feasibility of Residential Solar Panel Ownership in Michigan: Homeowner Economics, Utility Peak Impact, and Tariff Design (Replication Package). Zenodo. https://doi.org/10.5281/zenodo.25821990

**Repository:** https://github.com/rohanrepale/michigan-residential-solar-feasibility  
**Author:** Rohan Repale (Commerce Township, Michigan, USA; rohanrepale@gmail.com)  
**Environment:** Python 3.13.5 (pinned dependencies in `requirements.txt`)  
**License:** MIT (`LICENSE`)

This repository reproduces every table (`assumptions.csv`, `table2_economics.csv`, `table3_cost_shift.csv`, `table4_orientation_ev.csv`, `table5_tariffs.csv`, `sensitivity_capacity.csv`) and every figure (`Fig. 1` through `Fig. 5`) in:

> *Feasibility of Residential Solar Panel Ownership in Michigan: Homeowner Economics, Utility Peak Impact, and Tariff Design*

## One-Command Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_all.py          # or: make all
python verify_outputs.py   # or: make verify
```

## Model Specification (Matches Paper Section III & Appendix A)

### 1. Solar Production Inputs (`data/pvwatts_data/`)
Real 8,760-hour AC arrays retrieved from NREL PVWatts v8.5.0 (`NSRDB PSM V3 GOES tmy-2020 3.2.0`, 8 kW DC, 14.08% losses):
- Detroit, MI (42.33 N, 83.05 W, station `998132.csv`, 25 deg tilt): South (`detroit_south.json`, 10,480.6 kWh/yr), SW (`detroit_sw.json`, 9,941.2 kWh/yr), West (`detroit_west.json`, 8,653.4 kWh/yr).
- Sacramento, CA (38.58 N, 121.49 W, station `131636.csv`, 20 deg tilt): South (`sacramento_south.json`, 12,929.6 kWh/yr).

### 2. Residential Load-Profile Generator (`generate_load_hourly`)
- Synthetic base diurnal weekday/weekend curves: hand-specified hourly shapes with a ResStock-informed pattern [21]. The generator reads no ResStock data and is not calibrated to ResStock. Monthly seasonal multipliers and a summer central-AC curve are applied on top.
- Seeded daily (`N(1.0, 0.10)`, clipped `[0.72, 1.35]`) and hourly (`N(1.0, 0.08)`, clipped `[0.75, 1.30]`) variation (`seed=303` MI, `seed=404` CA), rescaled exactly to `9,600 kWh/yr` (MI) or `10,500 kWh/yr` (CA).
- Smart load shift moves `22%` of morning/evening load (hours 6 to 8 and 17 to 20) evenly into midday solar hours (11 to 14).
- Daytime EV scenarios apply EV charging only. Appliance shifting is a separate option (`smart_shift=True`) and is reported in scenarios labeled `+ shift`. California high self-use is full daytime EV charging plus appliance shifting, matching Michigan `Current + Full EV + shift`.
- EV overlay adds `3,600 kWh/yr` ON TOP of base load (`9.863 kWh/day`, total `13,200 kWh/yr` MI / `14,100 kWh/yr` CA), charging 10:00 to 14:00 on home days and 00:00 to 04:00 on commute days across 4 availability tiers: 0% overnight, 29% weekends, 57% hybrid (2 WFH weekdays + weekends), and 100% full daytime.

### 3. Battery Dispatch Rules (`run_hourly_dispatch`)
- 13.5 kWh / 5.0 kW LFP battery, 90% round-trip efficiency (`sqrt(0.90)` charge and discharge), SoC bounds `10%` to `95%`.
- **Charge source (all scenarios):** strictly solar surplus only (no grid-to-battery charging; models UL 1741 / IEEE 1547 non-export-from-grid rule).
- **`self_use` mode (`Current + Battery`, `California + Battery`):** discharges up to 5.0 kW in any hour with net household deficit.
- **`peak_export` mode (`Cost-based + Battery VPP`, `Subsidized + Battery VPP`):** on summer weekdays (Jun. to Sep.) during 16:00 to 20:00, discharges up to 3.0 kW/hr (serving load first, exporting remainder to grid); outside summer weekdays, operates in `self_use` mode.
- **Fade & Replacement:** 2.0%/yr capacity fade on battery incremental energy savings and VPP payment, restored to 100% upon Year-13 pack replacement (`$7,000` nominal, NREL 2025 ATB Moderate 26% decline), then fading 2.0%/yr through Year 25.

### 4. 25-Year Nominal NPV Formula & Escalation Rules
$$\text{NPV} = -C_0 + \sum_{t=1}^{25} \frac{CF_t}{(1 + r)^t}, \quad r = 0.05 \text{ (nominal)}$$
where for each year $t \in \{1,\dots,25\}$ with nominal escalation $g = 2.5\%$/yr, PV degradation $d_{pv} = 0.5\%$/yr, and battery health $h_t = (1 - 0.02)^{\text{age}(t)}$:
$$CF_t = \big(S_{pv,1}(1 - d_{pv})^{t-1} + S_{bat,1} h_t\big)(1+g)^{t-1} - F_1(1+g)^{t-1} + V_1 h_t (1+g)^{t-1} - R_t$$
- **Escalates at $g = 2.5\%$/yr nominal:** retail import rates, export credit rates, fixed grid fee ($F_1$), and VPP capacity payment ($V_1$).
- **Does NOT escalate:** Year-13 inverter replacement ($2,000) and Year-13 battery replacement ($7,000) are nominal Year-13 point estimates ($R_{13}$); separate annual O&M is $0/yr.
