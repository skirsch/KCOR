# Archived Czech wave-exponent fit and parameter sensitivity

These notes preserve the parameter analysis from manuscript edition m195. The paper reports KCOR sensitivity across supplied exponents.

## First-order screening rule

To screen the sensitivity of the fitted parameters near $\alpha=1$, use the proportional fit. Write $\Delta\alpha=\alpha-1$ and $B$ for accumulated proportional exposure. Include any eligible early baseline fitting weeks in the same calculation. For each fitted quiet week, let $W$ be accumulated wave exposure and let $C=B+W$ be cumulative exposure halfway through the week's proportional exposure increment. Compute means and standard deviations $s(\cdot)$ across these weeks, weighting by squared fitted weekly hazard. With $r=s(W)/s(C)$, the first-order screens for the magnitudes of the fractional changes from the reference fit are

$$
S_\theta=|\Delta\alpha|\,r,\qquad
S_k=\hat\theta_0|\Delta\alpha|\,(\bar W+\bar C\,r).
$$

Compare each screen with the chosen tolerance, e.g., 0.02 for 2%. Multiplying each screen by 100 expresses the first-order change as a percentage of the reference fit. At zero reference variance, report the absolute change in $\theta_0$ from a direct refit. The bounds apply to the linear approximation for weak depletion and a well-resolved interior fit. Check the actual changes by refitting, especially when $\hat\theta_0 C$ is appreciable. Longer quiet follow-up can reduce $r$ as baseline exposure accumulates. The derivation below explains the screens and the conditions for this reduction.

### 3.4 Worked example of assessing the wave exponent $\alpha$

To show how to assess candidate exponents, we used a single Czech cohort enrolled in 2021-W24 with zero doses at enrollment and birth years 1950–1959. After the two-week stabilization skip, 280,822 people were at risk. The marked wave was 2021-W41 through 2022-W12. At each supplied $\alpha$, we used observed mortality to reconstruct exposure, jointly refit $k$ and $\theta_0$ across all 41 designated quiet weeks, and converted fitted weekly hazards to expected deaths using the opening risk sets. The annual Gompertz log-hazard slope was fixed at 0.085.

**Observed and fitted deaths in the quiet windows of the Czech $\alpha$ example**

| Quiet window | Observed | Fitted, $\alpha=1.00$ | Fitted, $\alpha=1.18$ |
|---|---:|---:|---:|
| 2021-W26–W36 | 1,717 | 1,701.1 | 1,702.4 |
| 2022-W22–W25 | 486 | 514.5 | 512.3 |
| 2023-W19–W40 | 2,436 | 2,441.0 | 2,440.8 |
| 2024-W11–W14 | 427 | 408.9 | 409.7 |
| All four windows | 5,066 | 5,065.4 | 5,065.2 |

Across the quiet windows, fitted deaths changed by $-0.19$ (paired 95% bootstrap interval $[-0.46,\ 0.06]$) at $\alpha=1.18$ compared with $\alpha=1.00$. The largest difference in any one window was 2.14 deaths. The estimated weekly baseline hazard $k$ per 100,000 was 56.06 [53.24, 58.90] and 56.09 [53.27, 58.93], respectively. The fitted frailty variance $\theta_0$ was 7.76 [6.68, 8.79] and 7.67 [6.60, 8.70], respectively. These are 95% percentile intervals from 999 matched person-bootstrap draws.

In a point-estimate sweep of 14 values from $\alpha=1.00$ to $4.00$, total fitted deaths across the quiet windows ranged from 5,064.94 to 5,065.41. The largest change relative to $\alpha=1.00$ in any one window was 20.52 deaths, in the window with 486 observed deaths. This comparison alone gives little basis for choosing a single exponent. It uses the same windows that estimated $k$ and $\theta_0$. For a KCOR contrast, assess sensitivity on the ratio and its interval as specified in §2.7.2. The [replay and weekly results](../candidates/m200/overlay/analysis/alpha/czech-w24-example/README.md) accompany this example.

For the change from $\alpha=1.00$ to $1.18$, the 41 quiet weeks gave $s(W)=0.003512$, $s(C)=0.03703$, $\bar W=0.004448$, and $\bar C=0.04615$. Thus $r=0.09484$. The screens were $0.18r=1.71\%$ for $\theta_0$ and $7.762(0.18)(\bar W+\bar C r)=1.23\%$ for $k$. The largest $\hat\theta_0 C$ was 0.81, so the weak-depletion approximation warranted a direct check. In the full refits, $\theta_0$ changed by $-1.13\%$ (paired 95% bootstrap interval $-1.28\%$ to $-0.99\%$) and $k$ by $+0.054\%$ ($+0.039\%$ to $+0.072\%$). Both point changes fell within a 2% tolerance. Only the baseline rate fell within 1%.

### S2.2 First-order sensitivity of the all-window parameter fit

Let $\theta>0$ denote the fitted enrollment frailty variance for a cohort at $\alpha=1$. Consider a small change $\delta\alpha$ at fixed study design, with an interior joint fit, small residuals, and enough exposure variation to resolve both parameters. Write $B$ for cumulative proportional exposure, $W$ for cumulative wave exposure in the reference fit, and $C=B+W$. Quantities indexed by $t$ below refer to fitted quiet weeks, evaluated at the midpoint of the weekly exposure increment. Include any additional early weeks used in the baseline fitting objective, with the same midpoint convention.

**Effect on surviving frailty.** For mean-one gamma frailty $Z$ with variance $\theta$, write $m_a=E[Z^a]$. The gamma moment recurrence gives $E[Z^{a+1}]=(1+a\theta)m_a$. Let $W_a$ be the wave exposure reconstructed at exponent $a$ and $U_a=m_a W_a$. To first order in cumulative exposures, the observed cumulative hazard is $B+U_a$. At fixed baseline, matching the same wave mortality therefore gives $U_a\simeq W$ near $a=1$. Expanding the conditional mean of surviving frailty gives

$$
\frac{E[Z\exp(-BZ-W_aZ^a)]}{E[\exp(-BZ-W_aZ^a)]}
\simeq 1-B\,\mathrm{Var}(Z)-W_a\,\mathrm{Cov}(Z,Z^a)
=1-\theta(B+aU_a).
$$

**Effect on the fit.** Write $u=\delta k/k$, $v=\delta\theta$, and $h_t$ for the fitted weekly hazard at $\alpha=1$. The preceding expansion gives the first-order relative change

$$
\delta h_t/h_t \simeq u-C_t v-\theta W_t\,\delta\alpha .
$$

Here the effects of changing the level of $k$ on depletion are of higher order in this expansion. It retains the leading terms for a well-resolved fit with $\theta C_t\ll1$, small $\delta\alpha$, and stable exposure reconstruction. The weekly exposure midpoint follows by averaging the linear depletion term over the proportional exposure increment. Least squares on the original weekly hazards minimizes the squared relative changes with weights proportional to $h_t^2$, to this order and neglecting residual curvature. Its intercept and slope satisfy

$$
\frac{v}{\theta}\simeq-\delta\alpha
 \frac{\mathrm{Cov}_w(C,W)}{\mathrm{Var}_w(C)},\qquad
u\simeq\theta\,\delta\alpha
 \left[\bar W-\bar C\frac{\mathrm{Cov}_w(C,W)}{\mathrm{Var}_w(C)}\right].
$$

Means, variances and covariances use the same normalized weights $w_t=h_t^2/\sum_s h_s^2$. Cauchy–Schwarz gives $|\mathrm{Cov}_w(C,W)|/\mathrm{Var}_w(C)\le s(W)/s(C)$ when $s(C)>0$. Applying the triangle inequality to the intercept yields the second screen in §2.7.2. The conservative direction holds for these first-order terms. Higher-order terms can have either sign. At a zero reference variance use absolute changes from direct refits.

**Follow-up duration.** After the last wave, later quiet weeks have constant $W$ and increasing $C$. When those observations drive $s(W)/s(C)$ toward zero and the approximation remains valid, the first-order fractional shift in $\theta$ tends to zero for a fixed small change in $\alpha$. The intercept can still shift: even at constant $W$ over the fitting weeks, the linearized baseline-rate change is $\theta W\,\delta\alpha$. Consequently duration alone gives no convergence guarantee for the full nonlinear refit or for KCOR. The paired changes in §3.4 quantify sensitivity to the supplied exponent in one cohort.
