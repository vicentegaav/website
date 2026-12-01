# Does frequency structure improve high-dimensional SDF estimation?

## Verdict: **NO-GO**

The frequency SDF (M2) does not reliably beat the flat KNS SDF (M1) in out-of-sample cross-sectional R². Point gains are small and inconsistent across designs, J and k. No M2 − M1 R² difference is significant under the block bootstrap (smallest one-sided p ≈ 0.10). In simulations, M2 "beats" M1 as often under a flat null (17–22% of draws) as under a DGP where low frequencies are priced twice as heavily (17–21%). So this design has no power to detect frequency-specific risk prices at realistic, or even exaggerated, persistence.

The one robust-looking positive result is a higher OOS Sharpe ratio for M2's static portfolio in the expanding-window design. It does not count as evidence for the idea, for two reasons:
- It comes entirely from freeing the highest band (d1, 2–4 months). Freeing the low bands (≥16 months) lowers the Sharpe ratio.
- M2's timing component (the conditional strategy) adds nothing over the static weights.

What the frequency structure does in practice is reshape the ridge penalty using first-order autocovariances. It does not uncover frequency-dependent pricing.

Two NO-GO conditions in §7 of the brief are met:
1. Gains vanish under the bootstrap.
2. The simulation shows M2 wins about as often under the flat null.

A third condition is met for the only gain that survives, the Sharpe edge: it is entirely high-frequency. GO fails on every criterion except "not dominated by factor momentum", which is trivially satisfied because momentum earns only 0.3 Sharpe after 1995 in this universe.

**Why it fails (the conceptual point).** The test assets are the K factors themselves, so the target is their unconditional mean vector. The flat SDF with b = Σ⁻¹μ already prices every mean vector exactly. Frequency loadings b_j are identified separately only through the factors' lagged autocovariances, because Cov(F_t, d_t^(j)) = Σ_i w_{j,i} Γ_i. For JKP factors these are tiny: the largest VAR(1) eigenvalue of the top 10 PCs is 0.23, and the average AR(1) is 0.085. M2 is therefore M1 with a slightly different, data-dependent ridge penalty, and the separate band loadings are unidentified. Under the iid null, M2 is exactly M1 with a rescaled γ.

Answering the original question would need test assets whose prices depend on lagged returns, such as managed or conditional portfolios. That is a different study, not an extension of this one.

---

## 1. Data

- **Source:** Jensen, Kelly & Pedersen global factor data, US, monthly, capped value-weighted (`[usa]_[all_factors]_[monthly]_[vw_cap].csv`, 153 factors, 1926-01 to 2024-12). I downloaded it from the public JKP S3 bucket behind jkpfactors.com, because jkpfactors.com itself is blocked from this environment. The theme map is the official `Cluster Labels.csv` (153 factors → 13 themes) from `bkelly-lab/ReplicationCrisis`, and all 153 names match. Nothing is simulated or imputed in the empirical part. `scripts/download_data.py` re-downloads both files.
- **Sample:** 1963-07 to 2024-12 (738 months), 138 factors with no missing months. I dropped 15 factors that start after 1963-07 rather than truncate the sample: eqnetis_at, eqnpo_me, eqpo_me, iskew_hxz4_21d, ivol_hxz4_21d, netis_at, ni_inc8q, niq_at, niq_at_chg1, niq_be, niq_be_chg1, niq_su, ocfq_saleq_std, saleq_su, sti_gr1a. For comparison, all 153 factors are available only from 1972. JKP factors are long-short, so they are used as excess returns.
- **Burn-in:** with J = 6, the first 63 months are burn-in, so the first usable observation is 1968-10. For J = 7 it is 1974-02.
- **Volatility regime shift (important for reading the R² tables):** average monthly factor volatility is 2.1% in 1968-10 to 1996-10 and 3.2% in 1996-11 to 2024-12. Top-10 PC variances are 2–5× larger in the second half.

## 2. Implementation (as specified, deviations in §9)

- **Haar decomposition:** the one-sided decomposition is in `src/haar.py`, X_t = [d¹ … d^J, π^J], with B = J + 1 blocks. Tests (`tests/test_core.py`, 14 tests, all pass) check:
  - reconstruction F_t = Σ d^(j) + π^(J) to < 1e-14 for J = 4…7;
  - strict one-sidedness: perturbing F from t₀ onward leaves every component before t₀ bit-identical;
  - that the lag-weight representation matches the running means;
  - that the solver equals the direct closed form θ = (D′Σ⁻¹D + P)⁻¹D′Σ⁻¹μ;
  - M2 → M1 as λ₁ → ∞ (monotone convergence, gap < 1e-8 at λ₁ = 1e8, exact at λ₁ = ∞);
  - M1 = (Σ + γI)⁻¹μ;
  - that M2 is a restriction of M3.
- **Models:** all models are cast as SDFs linear in current and lagged returns. Moments come from the lagged cross-covariances Γ_i = Cov(F_t, F_{t−i}), which is exact by bilinearity. Solves use the push-through identity, so every system is n × n. Models: M1 (KNS); M2 (b_j = b̄ + δ_j, penalties λ₂ on b̄ and λ₁ on δ); M3 with L = 2^J − 1 and with L = 12 (ridge on all lag coefficients); and M4 momentum (Ehsani–Linnainmaa TSFM and a Gupta–Kelly-style version).
- **Model spaces:** the top-k training-sample PCs (k ∈ {5, 10, 20, 50}, W = Σ_PC⁻¹), the full 138-factor space with a Ledoit–Wolf weighting matrix, and "k = CV", which picks k by training CV separately for each model and each re-estimation.
- **Hyperparameters:** chosen by 5-fold contiguous time-blocked CV within the training sample. Grids are λ₂/s ∈ 10^[−8, 4] (49 points) and λ₁/s ∈ 10^[−8, 6] ∪ {∞} (30 points), where s is the average eigenvalue of the model-space Σ.
- **Designs:**
  - A: first-half / second-half split and its reverse (337/338 months each; split at 1996-10/11).
  - B: expanding window, re-estimated every January, with monthly OOS evaluation over 1995-01 to 2024-12 (360 months). The first training window is 26 years.
- **Metrics:**
  - OOS R² (KNS) on all 138 factors: R² = 1 − ‖μ₂ − Cov₂(F, f)‖² / ‖μ₂‖², where f_t = Σ_i ĉ_i′(F_{t−i} − μ̂_train) is the SDF factor. With fixed b̂ this equals 1 − ‖μ₂ − Ĉ₂b̂‖² / ‖μ₂‖².
  - A GLS version, weighted by the inverse Ledoit–Wolf covariance of the test sample.
  - Sharpe ratios of the static portfolio ĉ₀′F_t and the conditional portfolio ĉ₀′F_t / max(â_{t−1}, floor), with floors 0.1, 0.25 and 0.5. All strategies, momentum included, are scaled to 10% ex-ante (training-sample) volatility.
- **Inference:** stationary block bootstrap (mean block 12 and 24, 1,000 draws) on OOS months, conditional on the estimated weights, plus the Ledoit–Wolf (2008) HAC delta-method Sharpe test.

## 3. Main OOS R² (J = 6)

KNS OOS R², 138 factors as test assets:

| design | k | M1 | M2 | M3 (L=63) | M3 (L=12) |
|---|---|---:|---:|---:|---:|
| A fwd | 5 | −5.88 | −5.88 | −0.84 | −1.86 |
| A fwd | 10 | −11.83 | −10.98 | −7.21 | −6.41 |
| A fwd | 20 | −8.87 | −6.60 | −1.04 | −5.41 |
| A fwd | 50 | −15.52 | −15.38 | 0.13 | −1.13 |
| A fwd | full | −19.72 | −19.72 | 0.37 | −2.05 |
| A fwd | CV | −8.87 | −6.60 | −7.21 | −5.41 |
| A rev | 5 | 0.020 | 0.014 | 0.038 | −0.113 |
| A rev | 10 | 0.011 | 0.032 | 0.039 | 0.025 |
| A rev | 20 | 0.032 | 0.032 | 0.007 | 0.006 |
| A rev | 50 | 0.083 | 0.083 | 0.040 | 0.023 |
| A rev | full | 0.073 | 0.073 | 0.022 | 0.025 |
| A rev | CV | 0.083 | 0.014 | 0.040 | −0.113 |
| B | 5 | 0.275 | 0.296 | 0.200 | 0.246 |
| B | 10 | 0.355 | 0.415 | 0.227 | 0.319 |
| B | 20 | 0.395 | 0.401 | 0.227 | −0.117 |
| B | 50 | 0.402 | 0.481 | 0.221 | 0.160 |
| B | full | 0.415 | 0.454 | 0.125 | 0.248 |
| B | CV | 0.410 | 0.496 | 0.215 | 0.197 |

**How to read this table:**
- **Design A forward:** training-sample loadings meet a test sample with 2–5× higher PC variances, so Ĉ₂b̂ overshoots μ₂ by roughly 4× for every model. Heavily shrunk models, which predict nearly zero premia, "win". This R² mostly measures how much each model shrinks, not how well it prices.
- **Design A reverse:** low-variance test sample and small trained loadings put every R² near 0.
- **Design B:** this is the informative design. M2 ≥ M1 at every k (+0.007 to +0.09), but see §5 for whether that is meaningful.
- **GLS R²:** small for every model (A fwd 0.02–0.14, A rev 0.01–0.04, B 0.01–0.14). M2 − M1 ranges from −0.04 to +0.02. Full tables are in `results/report_tables.md`.
- **Scale-free diagnostic:** cos² between μ₂ and the fitted means is the R² after an infeasible OOS rescaling. In Design A forward it is 0.35–0.40 for both M1 and M2, which confirms that the A-forward failure is about scale, not direction. It does not change the M1 vs M2 ranking.

![OOS R2 by k](figures/oos_r2_by_k.png)

**Robustness across J.** OOS R² of M2 − M1 by design, k and J:

| design, k | J=4 | J=5 | J=6 | J=7 |
|---|---:|---:|---:|---:|
| B, 5 | −0.010 | −0.003 | 0.021 | 0.016 |
| B, 10 | 0.038 | 0.065 | 0.060 | 0.027 |
| B, 20 | −0.113 | 0.001 | 0.007 | 0.017 |
| B, 50 | −0.043 | 0.060 | 0.079 | 0.024 |
| B, full | −0.092 | −0.065 | 0.039 | 0.026 |
| B, CV | −0.023 | 0.061 | 0.087 | 0.048 |
| A rev, 10 / 50 / full | 0 / 0.018 / 0.041 | 0.001 / 0.019 / 0.022 | 0.021 / 0 / 0 | 0 / 0 / 0 |
| A fwd, 10 / 20 / full | −0.10 / −0.31 / 0 | 1.40 / −0.82 / 6.15 | 0.84 / 2.27 / 0 | 0 / −0.33 / −0.26 |

Signs flip across J and k. There is no stable pattern.

**M2 vs M3.** M2 > M3 (L = 2^J − 1) in Design B for every k and J. In Design A forward, M3 is far "better" because it shrinks more. In Design A reverse the two are roughly equal. The Design B advantage is not evidence for the frequency prior: in the simulation, M2 beats M3 in 65–70% of draws under the flat null, because ridge-on-all-lags is a poor prior and not because frequency structure is a good one.

## 4. Cross-validation evidence

![CV surface B](figures/cv_surface_B.png)

Also available: `figures/cv_surface_A_fwd.png` and `figures/cv_surface_A_rev.png`. In each panel the star marks the CV optimum and the circle marks the best M1 (λ₁ = ∞ column).

- **How often CV picks a finite λ₁ (J = 6):**
  - Design B: 57% (k = 5), 77% (10), 80% (20), 83% (50), 80% (full), 93% (CV-k) of the 30 annual fits.
  - Design A: 0 or 1 by split, with no pattern.
- **Size of the training-CV gain of M2 over M1:** 0.006–0.024 in R² in Design B and 0–0.05 in Design A.
- **The same statistics under the flat null:** CV picks a finite λ₁ in 35–50% of simulated samples, with a mean CV gain of 0.012–0.013.

So the size of the CV gain is the same as under the null. The real data choose finite λ₁ somewhat more often, but the improvement in fit when they do is null-sized. The surfaces are flat along λ₁ near the optimum, and any λ₁ ≲ λ₂ is clearly penalised.

## 5. Inference: block bootstrap (J = 6, mean block 12; block 24 gives the same conclusions)

| design, k | R² M2 − M1 [95% CI], p | R² M2 − M3(63) [95% CI], p | R² M2 − M3(12), p |
|---|---|---|---|
| B, 10 | 0.060 [−0.39, 0.23], p = 0.36 | 0.188 [−0.22, 0.86], p = 0.15 | p = 0.30 |
| B, 50 | 0.079 [−0.11, 0.33], p = 0.14 | 0.259 [−0.25, 0.44], p = 0.02 | p = 0.22 |
| B, CV | 0.087 [−0.19, 0.28], p = 0.15 | 0.281 [−0.07, 1.18], p = 0.14 | p = 0.19 |
| A rev, 10 | 0.021 [−0.04, 0.05], p = 0.13 | −0.007, p = 0.54 | p = 0.41 |
| A fwd, CV | 2.27 [−0.49, 6.54], p = 0.11 | 0.61, p = 0.40 | p = 0.78 |

No M2 − M1 R² difference is significant in any design or k (k = 5, 20 and full are in `results/bootstrap_J6.csv`). Against M3 (L = 63), only one cell (B, k = 50) has p < 0.05, and that is one of 18. Against M3 (L = 12), the only significant cells are in Design A reverse, at R² levels close to 0.

## 6. Sharpe ratios (J = 6, annualised, 10% ex-ante vol)

| design, k | M1 static | M2 static | M2 cond (floor 0.25) | M3(63) static | M3(12) static | TSFM | GK-FM |
|---|---:|---:|---:|---:|---:|---:|---:|
| A fwd, 10 | 1.08 | 1.11 | 0.78 | 0.74 | 0.86 | 0.37 | 0.34 |
| A fwd, 20 | 1.43 | 1.46 | 1.03 | 0.71 | 0.91 | 0.37 | 0.34 |
| A fwd, 50 | 1.34 | 1.39 | 1.24 | 0.71 | 0.86 | 0.37 | 0.34 |
| A rev, 10 | 1.58 | 1.60 | 1.59 | 1.68 | 1.58 | 0.88 | 0.79 |
| A rev, 50 | 2.09 | 2.09 | 2.09 | 1.96 | 1.91 | 0.88 | 0.79 |
| B, 5 | 0.52 | 0.52 | 0.50 | 0.44 | 0.49 | 0.33 | 0.31 |
| B, 10 | 0.86 | 1.00 | 0.99 | 0.70 | 0.87 | 0.33 | 0.31 |
| B, 20 | 1.07 | 1.13 | 1.09 | 0.79 | 0.92 | 0.33 | 0.31 |
| B, 50 | 1.10 | 1.27 | 1.23 | 0.80 | 0.94 | 0.33 | 0.31 |
| B, full | 1.10 | 1.37 | 1.32 | 0.77 | 1.06 | 0.33 | 0.31 |
| B, CV-k | 0.97 | 1.30 | 1.26 | 0.63 | 0.95 | 0.33 | 0.31 |

**Static M2 vs static M1:**
- Design B: +0.14 (k = 10, bootstrap p = 0.02, LW p = 0.002), +0.17 (k = 50, p = 0.03), +0.27 (full, p = 0.004), +0.33 (CV-k, p = 0.01).
- Design A forward: +0.03 to +0.05.
- Design A reverse: 0 to −0.07. With CV-k it is −1.04, because CV picked k = 5 for M2 but k = 50 for M1.

**Caveats on the Design B Sharpe gain:**
1. Across J it ranges from −0.04 to +0.36 (`SR J robust` in `results/report_tables.md`).
2. The simulated null distribution of the static Sharpe difference is wide: the 95th percentile is 0.23 (iid) and 0.36 (VAR) for a single split.
3. The band decomposition (§8) puts all of it in d1.

**Conditional (heuristic) strategy:** it never improves on M2's own static portfolio. At floor 0.1 / 0.25 / 0.5, Design B k = 10 gives 0.97 / 0.99 / 0.99 vs 1.00 static; Design A forward k = 10 gives 0.49 / 0.78 / 0.99 vs 1.11. Lower floors are worse. The predetermined part â_{t−1} of the SDF has no timing value.

**Momentum:** all SDF strategies beat factor momentum (TSFM 0.33, GK 0.31 in 1995–2024) with p < 0.01 in most cells. Factor momentum is weak in this broad 138-factor universe after 1995, so "not dominated by momentum" is a low bar.

## 7. Simulation check (Design A forward, J = 6, k = 10, full CV pipeline, 200 draws per DGP)

**Calibration:** the full-sample Σ of the 138 factors. Means are μ = Σb with b the unshrunk 10-PC MVE loading, so μ is the projection of the sample means on the top-10 PCs, with an annual SDF Sharpe of 1.95. The four DGPs:

| DGP | factor dynamics | pricing |
|---|---|---|
| flat_iid | iid | flat SDF |
| flat_var | VAR(1) estimated on the top-10 PCs (max eigenvalue 0.23) | flat SDF |
| freq_var | as flat_var | bands with periods ≥ 16 months priced 2× |
| freq_pers | PCs 1–3 AR(1) with ρ = 0.9 (pipeline check) | as freq_var |

Results:

| | flat_iid | flat_var | freq_var | freq_pers |
|---|---:|---:|---:|---:|
| mean OOS R², M1 | 0.172 | 0.159 | 0.183 | −0.298 |
| mean OOS R², M2 | 0.166 | 0.162 | 0.154 | −0.394 |
| P(M2 > M1) strictly | **0.22** | **0.165** | **0.205** | 0.17 |
| P(tie: CV picks λ₁ = ∞) | 0.50 | 0.65 | 0.59 | 0.64 |
| P(M2 < M1) | 0.28 | 0.185 | 0.205 | 0.19 |
| P(M2 > M3) | 0.695 | 0.645 | 0.645 | 0.44 |
| mean CV-R² gain M2 − M1 | 0.013 | 0.012 | 0.015 | 0.014 |
| P(static SR M2 > M1) | 0.295 | 0.215 | 0.24 | 0.345 |
| 95th percentile of SR diff | 0.23 | 0.36 | 0.59 | 1.04 |

- **False-positive rate:** about 17–22% strict wins under the flat null, with ties in half or more of the draws.
- **Power:** equal to the false-positive rate, even with strongly persistent factors. Doubling the price of the low bands mostly rescales the flat MVE weights, which M1 absorbs. This is the identification problem described under the verdict.

## 8. Where M2's gains come from (band decomposition, J = 6)

M2 is re-estimated with only some deltas freed:
- **hi:** d1 only (2–4 months);
- **mid:** d2–d3 (4–16 months), added to complete the partition;
- **lo:** d4–d6 and π6 (≥ 16 months).

Each entry is the difference vs M1:

| design, k | ΔR² M2 (all) | ΔR² hi | ΔR² mid | ΔR² lo | ΔSR M2 (all) | ΔSR hi | ΔSR mid | ΔSR lo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B, 10 | 0.060 | 0.025 | 0.011 | −0.147 | 0.143 | 0.053 | −0.005 | −0.100 |
| B, 20 | 0.007 | 0.015 | −0.057 | −0.132 | 0.058 | 0.075 | 0.038 | −0.191 |
| B, 50 | 0.079 | 0.022 | −0.394 | 0.013 | 0.170 | 0.132 | −0.041 | −0.034 |
| B, full | 0.039 | 0.089 | −0.363 | −0.008 | 0.274 | 0.451 | −0.035 | −0.091 |
| A fwd, 20 | 2.27 | 6.15 | −0.85 | 0 | 0.035 | 0.126 | −0.030 | 0 |
| A rev, all k | ≈0 | 0 | ≈0 | −0.004 to −0.094 | ≈0 | 0 | mixed | −0.03 to −0.18 |

Whatever M2 gains, freeing d1 alone reproduces it or more. Freeing the low bands, which is the economically interesting part of the hypothesis, is neutral to harmful in every design. As the brief puts it, the gain is "factor momentum relabelled", or more precisely short-horizon autocovariance information entering the ridge geometry. The conditional strategy shows the lagged terms do not time the factors either.

**Interpretation outputs** (M2, Design B, k = 10, averaged over the 30 annual fits; produced because there was a small edge):

Share of SDF variance by band, Cov(b_j′X_j, f) / Var(f):

| | d1 | d2 | d3 | d4 | d5 | d6 | π6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| M2 | 0.32 | 0.50 | 0.05 | 0.05 | 0.06 | 0.01 | 0.01 |
| M1 (flat, same data) | 0.42 | 0.31 | 0.09 | 0.09 | 0.06 | 0.02 | 0.03 |

M2 shifts weight from d1 to d2 and slightly away from the lowest bands.

`figures/heatmap_band_theme.png` and `results/band_theme_loadings.csv` aggregate the loadings by theme. Quality, Investment and Value dominate every band. Low Risk changes sign across bands (−0.99, +0.14, −0.76, +0.85, …), Momentum is erratic (1.03, 2.07, −0.07, 0.67, …), and the other themes decline smoothly toward low frequencies. There is no economically coherent low-frequency pattern to interpret.

**Independent cycles per band:**

| window | months | d4 (16–32m) | d5 (32–64m) | d6 (64–128m) | π6 (>128m) |
|---|---:|---|---|---|---|
| Design A, each half | 337 | 10.5–21 | 5.3–10.5 | 2.6–5.3 | < 2.6 |
| Design B, first training (to 1994) | 315 | 9.8–19.7 | 4.9–9.8 | 2.5–4.9 | < 2.5 |
| Design B, last training (to 2023) | 663 | 21–41 | 10–21 | 5.2–10.4 | < 5.2 |
| Design B, OOS 1995–2024 | 360 | 11–22 | 5.6–11 | 2.8–5.6 | < 2.8 |

d6 and π6 are estimated from 3–10 cycles and evaluated on fewer than 6, so low-band loadings are essentially unidentified (`results/independent_cycles.csv`).

## 9. Deviations from the brief and practical choices

1. **Test assets for R²:** all 138 factors in factor space, for every model space (b_factor = V b_pc). CV uses the same metric, so selection and evaluation are consistent and R² is comparable across k.
2. **PCs inside CV folds:** fixed at the full-training-sample PCs (KNS practice). This is not look-ahead with respect to the test sample.
3. **Design A reverse:** the Haar and lag regressors in the first 63 training months use lagged returns from the end of the test half. Only lagged returns are involved, but it is a mild overlap inherent to the reverse split.
4. **Grid widened after the first run.** In the first run the upper λ₂ bound (10¹·s) bound in 54–73% of Design B fits for all models. I widened both grids for all models and re-ran everything; all reported numbers use the wide grid. Remaining upper-bound hits (5–23% in Design B) are at λ₂ = 10⁴·s, which is effectively the λ₂ → ∞ limit (b̄ ≈ 0), and no λ₁ bound binds. This was a correctness fix, not tuning: the conclusions under both grids are the same.
5. **Simulation means:** the first attempt used the KNS-shrunk b, which gave an unrealistic annual SDF Sharpe of 0.21. I switched to the 10-PC projection of the sample means (SR 1.95).
6. **Simulation scope:** Design A forward and k = 10 only, to keep it small. I also report the static-Sharpe difference so the one empirical edge can be compared to a null.
7. **Added diagnostics:** the scale-free cos² diagnostic (clearly infeasible), and the "mid" band variant in the decomposition. Neither is used in the decision.
8. **GLS R²:** weighted by the inverse Ledoit–Wolf covariance of the test sample, because 138 × 138 sample inverses on 338 months are unstable.
9. **Momentum specifics:** TSFM weights are sign(r_{t−12:t−1}) / K. GK weights are clip(r₁₂ / σ₃₆, ±2) / K, with σ₃₆ the trailing 36-month volatility.
10. **Ledoit–Wolf (2008) test:** the HAC delta-method version (Bartlett kernel), not the studentized bootstrap.
11. **Bootstrap scope:** the bootstrap conditions on the estimated weights, so training-sample estimation noise is not included. If anything this favours finding significance.
12. **Design B R²:** uses Cov(F, f) with annually updated b̂. This equals Ĉ₂b̂ when b̂ is fixed.

## 10. Reproduce

```bash
cd _sdf_frequency && ./run_all.sh
```

This downloads the data, runs the tests, all designs, the simulation and the decomposition, then builds the tables and figures. It takes about 10 minutes on 4 cores, with fixed seeds. Code lives in `src/` (data, haar, models, estimation, evaluation, pipeline, simulate), `scripts/` and `tests/`. Output tables are in `results/*.csv` and `results/report_tables.md`; figures are in `figures/`.
