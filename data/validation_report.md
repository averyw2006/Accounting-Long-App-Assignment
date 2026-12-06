# ValueLab data validation report

- Companies in universe: **6,010**
- Companies downloaded: **6,010**; with any annual XBRL facts: **4,212** (70%)
- Of those, Financials/Real Estate (SIC 6000-6799, excluded by default): **1,091**
- Old short-app dataset for comparison: 100 of 903 rows (11%) had statements.

## Share of companies with each field, by fiscal year

| FY | firms | revenue | gross_profit | cogs | ebit | pretax_income | net_income | cfo | capex | assets | cash | debt_lt | debt_cur | shares_cover | shares_bs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2010 | 2,097 | 74% | 39% | 52% | 68% | 78% | 92% | 91% | 79% | 83% | 98% | 33% | 36% | 17% | 58% |
| 2011 | 2,213 | 77% | 41% | 54% | 72% | 80% | 95% | 94% | 81% | 92% | 98% | 37% | 41% | 38% | 66% |
| 2012 | 2,328 | 78% | 42% | 54% | 73% | 81% | 95% | 95% | 82% | 92% | 98% | 37% | 41% | 77% | 66% |
| 2013 | 2,415 | 79% | 41% | 54% | 74% | 83% | 96% | 96% | 84% | 93% | 98% | 38% | 41% | 77% | 69% |
| 2014 | 2,485 | 78% | 41% | 54% | 74% | 83% | 96% | 95% | 84% | 94% | 97% | 38% | 41% | 78% | 69% |
| 2015 | 2,601 | 78% | 41% | 54% | 75% | 83% | 96% | 96% | 84% | 94% | 98% | 38% | 41% | 80% | 70% |
| 2016 | 2,740 | 82% | 41% | 56% | 75% | 83% | 95% | 95% | 84% | 93% | 98% | 38% | 40% | 79% | 70% |
| 2017 | 2,867 | 84% | 41% | 59% | 76% | 84% | 96% | 95% | 83% | 94% | 98% | 38% | 41% | 78% | 71% |
| 2018 | 3,102 | 81% | 40% | 55% | 73% | 81% | 93% | 92% | 81% | 91% | 98% | 37% | 39% | 75% | 69% |
| 2019 | 3,344 | 81% | 39% | 54% | 73% | 81% | 93% | 92% | 81% | 89% | 98% | 37% | 38% | 72% | 68% |
| 2020 | 3,474 | 82% | 39% | 54% | 75% | 81% | 95% | 95% | 81% | 95% | 98% | 39% | 40% | 72% | 71% |
| 2021 | 3,675 | 81% | 39% | 53% | 76% | 81% | 96% | 96% | 81% | 96% | 98% | 38% | 39% | 73% | 73% |
| 2022 | 3,825 | 82% | 40% | 54% | 77% | 82% | 96% | 96% | 81% | 95% | 98% | 38% | 38% | 77% | 73% |
| 2023 | 3,938 | 83% | 41% | 55% | 78% | 84% | 98% | 97% | 81% | 96% | 98% | 38% | 39% | 79% | 74% |
| 2024 | 4,054 | 82% | 40% | 55% | 78% | 85% | 97% | 97% | 79% | 99% | 98% | 38% | 39% | 79% | 75% |
| 2025 | 4,146 | 80% | 38% | 52% | 77% | 82% | 97% | 96% | 75% | 99% | 98% | 35% | 36% | 80% | 72% |
| 2026 | 694 | 90% | 63% | 77% | 86% | 90% | 98% | 98% | 86% | 99% | 99% | 43% | 41% | 97% | 14% |

## Fiscal 2025: firms that have EVERY input for the four yields
- All firms: **1,709** of 4,185 (41%)
- Excluding Financials/Real Estate (the default screen): **1,627** of 3,101 (52%)

### Which input is missing most often (non-financial firms)

| input | % of firms missing it |
|---|---|
| gross_profit | 33% |
| capex | 18% |
| shares | 12% |
| ebit | 6% |
| cfo | 2% |
| net_income | 2% |
| cash | 2% |
| balance_sheet(assets) | 1% |

(Data-quality filter removed 133 facts with impossible dates.)

The input at the top of that table is what limits the 'need a horse' rule.