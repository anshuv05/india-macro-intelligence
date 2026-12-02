# Monthly snapshot dictionary

Date: calendar month start, labels the observation month (not the release date). No base-year splicing or missing-value imputation.

| Columns | Unit / definition |
|---|---|
| repo_rate, bank_rate, reverse_repo_rate, sdf_rate, msf_rate | Percent, end-month effective rates carried forward |
| crr, slr | Percent, effective reserve requirements |
| m0, m1, m3, m3_excluding_merger | INR crore; RBI reported stocks; merger-adjusted values only when supplied |
| money_multiplier_m3_m0 | M3 / M0 |
| cpi_index | CPI General, All India Combined, 2024=100 |
| cpi_yoy | 100 × (CPI / lag12 CPI − 1), percentage |
| iip_old, iip_new | General IIP, 2011–12 and 2022–23 base respectively |
| iip_old_yoy | Old-base IIP annual growth, percent |
| m3_yoy | M3 annual growth, percent |
| repo_change | One-month change in repo rate, percentage points |
| real_repo_expost | Nominal repo minus trailing CPI inflation, percentage points |

Missing data are blank; SDF is not defined before introduction; old IIP ends March 2026 in the reference data; new IIP has gaps in Nov/Dec 2023–2025. Reference sources: RBI DBIE and MoSPI eSankhyiki. Source downloads must be complete nonoverlapping reports. Annual WDI series are not merged into the monthly snapshot.
