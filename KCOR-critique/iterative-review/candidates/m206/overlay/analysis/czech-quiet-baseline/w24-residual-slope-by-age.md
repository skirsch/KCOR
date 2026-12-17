# Corrected and residual slopes for Czech enrollment 2021-W24

Dose 0 at enrollment, using the 41 configured quiet weeks through 2024-W14 and the m201 four-week fixed-rate estimator.
The corrected slope is the annual slope of log normalized weekly hazard. The residual slope is the corrected slope minus 8.5 percentage points per year.
The analysis uses 999 person-bootstrap draws stratified by five-year birth band. For rows with fewer valid refits, the percentile interval is conditional on the valid refits. The pooled fit combines people with known birth years and estimates its own frailty variance. It is a separate fit from the birth-band analyses.

An asterisk marks groups that used a count-weighted log-linear fit. This method includes weeks with zero deaths, which occur in at least one of the original or bootstrap series for these groups.

## Birth decades

| Birth years | Corrected slope, %/yr [95% CI] | Residual slope, pp/yr [95% CI] | Quiet deaths | Point residual flag | Valid refits | Flagged bootstrap draws |
|---|---:|---:|---:|---|---:|---:|
| All known ages | 10.6 [9.0, 12.1] | +2.1 [+0.5, +3.6] | 23,154 | Yes | 999/999 | 902/999 |
| 1920–1929 | 7.3 [1.5, 11.9] | -1.2 [-7.0, +3.4] | 1,510 | No | 999/999 | 479/999 |
| 1930–1939 | 11.3 [8.3, 14.2] | +2.8 [-0.2, +5.7] | 4,875 | No | 999/999 | 722/999 |
| 1940–1949 | 11.1 [8.1, 13.9] | +2.6 [-0.4, +5.4] | 6,217 | No | 999/999 | 573/999 |
| 1950–1959 | 11.5 [8.4, 14.7] | +3.0 [-0.1, +6.2] | 5,066 | No | 999/999 | 531/999 |
| 1960–1969 | 9.9 [5.2, 14.3] | +1.4 [-3.3, +5.8] | 2,741 | No | 999/999 | 387/999 |
| 1970–1979 | 12.4 [6.0, 17.9] | +3.9 [-2.5, +9.4] | 1,563 | No | 999/999 | 479/999 |
| 1980–1989 | 13.9 [5.4, 21.5] | +5.4 [-3.1, +13.0] | 706 | No | 999/999 | 307/999 |
| 1990–1999* | 9.7 [-2.0, 21.4] | +1.2 [-10.5, +12.9] | 302 | No | 999/999 | 364/999 |
| 2000–2009* | 8.3 [-2.5, 24.6] | -0.2 [-11.0, +16.1] | 174 | No | 999/999 | 744/999 |

## Five-year registry bands

| Birth years | Corrected slope, %/yr [95% CI] | Residual slope, pp/yr [95% CI] | Quiet deaths | Point residual flag | Valid refits | Flagged bootstrap draws |
|---|---:|---:|---:|---|---:|---:|
| 1920–1924* | 16.4 [6.9, 24.5] | +7.9 [-1.6, +16.0] | 285 | No | 894/999 | 254/999 |
| 1925–1929 | 4.5 [-1.6, 9.5] | -4.0 [-10.1, +1.0] | 1,225 | No | 999/999 | 629/999 |
| 1930–1934 | 9.3 [4.4, 13.5] | +0.8 [-4.1, +5.0] | 2,369 | No | 999/999 | 486/999 |
| 1935–1939 | 13.4 [9.1, 17.6] | +4.9 [+0.6, +9.1] | 2,506 | No | 999/999 | 764/999 |
| 1940–1944 | 12.1 [7.6, 16.1] | +3.6 [-0.9, +7.6] | 2,992 | No | 999/999 | 784/999 |
| 1945–1949 | 10.1 [5.9, 13.9] | +1.6 [-2.6, +5.4] | 3,225 | No | 999/999 | 496/999 |
| 1950–1954 | 12.4 [8.3, 16.4] | +3.9 [-0.2, +7.9] | 2,852 | No | 999/999 | 610/999 |
| 1955–1959 | 10.1 [5.1, 14.6] | +1.6 [-3.4, +6.1] | 2,214 | No | 999/999 | 454/999 |
| 1960–1964 | 11.7 [5.7, 17.2] | +3.2 [-2.8, +8.7] | 1,573 | No | 999/999 | 552/999 |
| 1965–1969 | 7.3 [0.4, 14.5] | -1.2 [-8.1, +6.0] | 1,168 | No | 999/999 | 656/999 |
| 1970–1974 | 13.9 [5.5, 21.5] | +5.4 [-3.0, +13.0] | 869 | No | 999/999 | 560/999 |
| 1975–1979* | 8.0 [-0.5, 16.1] | -0.5 [-9.0, +7.6] | 694 | No | 999/999 | 519/999 |
| 1980–1984* | 12.5 [0.9, 21.9] | +4.0 [-7.6, +13.4] | 401 | No | 998/999 | 269/999 |
| 1985–1989* | 15.7 [3.3, 25.2] | +7.2 [-5.2, +16.7] | 305 | No | 999/999 | 243/999 |
| 1990–1994* | -2.7 [-10.9, 15.1] | -11.2 [-19.4, +6.6] | 198 | No | 999/999 | 473/999 |
| 1995–1999* | 28.1 [5.6, 38.9] | +19.6 [-2.9, +30.4] | 104 | No | 999/999 | 213/999 |
| 2000–2004* | 5.7 [-5.6, 28.5] | -2.8 [-14.1, +20.0] | 116 | No | 997/999 | 558/999 |
| 2005–2009* | 13.6 [-8.3, 41.0] | +5.1 [-16.8, +32.5] | 58 | No | 952/999 | 705/999 |

[Full-precision results](w24-corrected-and-residual-slopes-by-age.csv) | [Bootstrap draws](w24-slope-bootstrap-by-age.csv) | [Bootstrap replay](w24_slopes_batched.py) | [Point fit and resampling](w24_slopes_by_age.py) | [Source counts](extract_w24_age_histories.py)
