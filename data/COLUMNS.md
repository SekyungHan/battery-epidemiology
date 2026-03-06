# Column Descriptions — battery_epidemiology_anonymized.csv

| Column | Description | Unit |
|--------|-------------|------|
| `vehicle_id` | De-identified vehicle ID (V0001–V1114) | — |
| `manufacturer_group` | Manufacturer group | — |
| `analysis_subgroup` | Platform subgroup for analysis | — |
| `cell_count` | Number of cells in battery pack | count |
| `nominal_kwh` | Nominal battery capacity | kWh |
| `nominal_ah` | Nominal cell capacity | Ah |
| `max_mileage` | Max odometer reading (rounded to 1,000 km) | km |
| `n_records` | Number of telematics records | count |
| `avg_pack_v` | Average pack voltage | V |
| `obs_km` | Observed driving distance | km |
| `data_months` | Data collection duration | months |
| `avg_soc` | Average state of charge | % |
| `soc_std` | SOC standard deviation | % |
| `avg_speed` | Average driving speed | km/h |
| `avg_temp` | Average ambient temperature | °C |
| `sac_range` | Cumulative Ah counter range | Ah |
| `n_charging` | Charging session count | count |
| `n_discharging` | Discharging session count | count |
| `soc_bin_0`–`soc_bin_9` | SOC distribution (10 bins, 0–100%) | fraction |
| `temp_bin_0`–`temp_bin_4` | Temperature distribution (5 bins) | fraction |
| `crate_bin_0`–`crate_bin_4` | C-rate distribution (5 bins) | fraction |
| `dcir_standard_median` | Median DC internal resistance | mΩ |
| `dcir_standard_std` | DCIR standard deviation | mΩ |
| `n_dcir_standard` | DCIR measurement count (standardized) | count |
| `n_dcir_all` | DCIR measurement count (all) | count |
| `cell_v_std` | Cell voltage std deviation | mV |
| `cell_v_max_dev` | Max cell voltage deviation | mV |
| `kwh_per_soc_median` | Median energy per SOC unit | kWh/% |
| `kwh_per_soc_std` | Energy per SOC std deviation | kWh/% |
| `n_efficiency_trips` | Efficiency measurement trip count | count |
| `thermal_imp_median` | Median thermal impedance | °C/kW |
| `thermal_imp_std` | Thermal impedance std deviation | °C/kW |
| `n_thermal_sessions` | Thermal measurement session count | count |
| `dq_median` | Median slow-charge dQ (capacity proxy) | Ah |
| `dq_cv` | dQ coefficient of variation | — |
| `n_dq_profiles` | dQ charge profile count | count |
| `bms_soh` | BMS-reported state of health (NaN if not exposed) | % |
