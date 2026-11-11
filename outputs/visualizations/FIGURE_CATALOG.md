# IndPenSim Figure Catalog

Generated: 2026-11-11 11:36 UTC
Source: `/Users/adi/Documents/Project For RP/100_Batches_IndPenSim_V3.csv`
Batch column: PAT_ref (see `visualization/data.py` `resolve_batch_column`)

## Summary

- Figures: **20**
- Output root: `/Users/adi/Documents/Project For RP/outputs/visualizations`

---

## 1. Dataset composition infographic

- **PNG:** `dataset_overview/dataset_overview.png`
- **SVG:** `dataset_overview/dataset_overview.svg`
- **Research purpose:** Summarize scale and data modalities for the digital-twin benchmark.
- **Variables:** Batch count, row count, process/Raman/offline/control column counts
- **Subset / batches:** Full file metadata + aggregated batch stats
- **Preprocessing:** Chunked batch aggregation; column discovery from header
- **Interpretation:** Confirms multi-modal structure: process trajectories, wide Raman, delayed assays.
- **Limitations:** Row count from scanned table only.

## 2. Operating regime batch counts

- **PNG:** `dataset_overview/batch_regime_distribution.png`
- **SVG:** `dataset_overview/batch_regime_distribution.svg`
- **Research purpose:** Shows balance across recipe, operator, APC, and fault regimes.
- **Variables:** PAT_ref batch index → published regime labels
- **Subset / batches:** All batches
- **Preprocessing:** Groupby regime
- **Interpretation:** Shows balance across recipe, operator, APC, and fault regimes.
- **Limitations:** Exploratory only; not performance metrics.

## 3. Per-batch observation counts

- **PNG:** `dataset_overview/observations_per_batch.png`
- **SVG:** `dataset_overview/observations_per_batch.svg`
- **Research purpose:** Reveals approximately uniform sampling density per batch.
- **Variables:** n_observations from chunked scan
- **Subset / batches:** All 100 batches
- **Preprocessing:** Incremental batch counting
- **Interpretation:** Reveals approximately uniform sampling density per batch.
- **Limitations:** Exploratory only; not performance metrics.

## 4. Fermentation time span by regime

- **PNG:** `dataset_overview/batch_duration_distribution.png`
- **SVG:** `dataset_overview/batch_duration_distribution.svg`
- **Research purpose:** Compares operational length across control strategies.
- **Variables:** Time (h)
- **Subset / batches:** All batches
- **Preprocessing:** Per-batch min/max time
- **Interpretation:** Compares operational length across control strategies.
- **Limitations:** Exploratory only; not performance metrics.

## 5. Missing data by classification

- **PNG:** `dataset_overview/missing_values_overview.png`
- **SVG:** `dataset_overview/missing_values_overview.svg`
- **Research purpose:** Offline assays typically sparse by design.
- **Variables:** column_missing cache
- **Subset / batches:** All rows; Raman subsample every ~55 channels
- **Preprocessing:** Chunked NA counts
- **Interpretation:** Offline assays typically sparse by design.
- **Limitations:** Exploratory only; not performance metrics.

## 6. Missingness heatmap

- **PNG:** `dataset_overview/missing_values_heatmap.png`
- **SVG:** `dataset_overview/missing_values_heatmap.svg`
- **Research purpose:** Use column_profile.csv for exhaustive Raman missing audit.
- **Variables:** missing_percent
- **Subset / batches:** Top 40 columns by missing %
- **Preprocessing:** Single-column heat strip
- **Interpretation:** Use column_profile.csv for exhaustive Raman missing audit.
- **Limitations:** Exploratory only; not performance metrics.

## 7. Measurement frequency proxy

- **PNG:** `dataset_overview/feature_availability.png`
- **SVG:** `dataset_overview/feature_availability.svg`
- **Research purpose:** Offline assays expected to appear less often than online sensors.
- **Variables:** 1 − missing%
- **Subset / batches:** Representative column groups
- **Preprocessing:** Chunked missing audit
- **Interpretation:** Offline assays expected to appear less often than online sensors.
- **Limitations:** Exploratory only; not performance metrics.

## 8. Univariate process distributions

- **PNG:** `process_variables/process_variable_distributions.png`
- **SVG:** `process_variables/process_variable_distributions.svg`
- **Research purpose:** Shows typical operating ranges; use for scaling and outlier screening.
- **Variables:** Temperature (K), pH (pH), Dissolved oxygen concentration (mg/L), Substrate concentration (g/L), Penicillin concentration (g/L), Oxygen Uptake Rate ((g min^{-1}), Air head pressure (bar), Carbon evolution rate (g/h), Vessel Volume (L), Vessel Weight (Kg), Generated heat (kJ), carbon dioxide percent in off-gas (%)
- **Subset / batches:** Sample ≤8,000 rows
- **Preprocessing:** Gaussian KDE overlay on histogram
- **Interpretation:** Shows typical operating ranges; use for scaling and outlier screening.
- **Limitations:** Reservoir sample of 8,000 rows when dataset larger than cap.

## 9. Regime comparison

- **PNG:** `process_variables/process_regime_violin_box.png`
- **SVG:** `process_variables/process_regime_violin_box.svg`
- **Research purpose:** Highlights systematic shifts between recipe, operator, APC, and fault regimes.
- **Variables:** Selected process columns × regime
- **Subset / batches:** All rows loaded for process columns only
- **Preprocessing:** Melted long format
- **Interpretation:** Highlights systematic shifts between recipe, operator, APC, and fault regimes.
- **Limitations:** Does not imply causation; confounded by batch-wise operating policy.

## 10. Pairwise linear associations

- **PNG:** `process_variables/process_variable_correlation.png`
- **SVG:** `process_variables/process_variable_correlation.svg`
- **Research purpose:** Identifies coupled dynamics (e.g., DO, OUR, off-gas); correlation ≠ causation.
- **Variables:** Pearson r among selected process variables
- **Subset / batches:** All 113,935 rows
- **Preprocessing:** Pairwise complete observations
- **Interpretation:** Identifies coupled dynamics (e.g., DO, OUR, off-gas); correlation ≠ causation.
- **Limitations:** Exploratory visualization.

## 11. Pairplot of process variables

- **PNG:** `process_variables/process_pairplot.png`
- **SVG:** `process_variables/process_pairplot.svg`
- **Research purpose:** Visualize multivariate structure and regime separation.
- **Variables:** Temperature (K), pH (pH), Dissolved oxygen concentration (mg/L), Substrate concentration (g/L), Penicillin concentration (g/L)
- **Subset / batches:** Reservoir sample n=8,000
- **Preprocessing:** Regime colour from PAT_ref batch ranges
- **Interpretation:** Cloud overlap shows shared dynamics; separated clouds suggest regime-specific operation.
- **Limitations:** Sampled scatter; density estimates on sample only.

## 12. Single-batch dynamics

- **PNG:** `process_variables/fermentation_trajectories.png`
- **SVG:** `process_variables/fermentation_trajectories.svg`
- **Research purpose:** Shows coupled evolution of key signals during a recipe-driven reference batch.
- **Variables:** Batch 10, Temperature (K), pH (pH), Dissolved oxygen concentration (mg/L), Substrate concentration (g/L), Penicillin concentration (g/L), Oxygen Uptake Rate ((g min^{-1})
- **Subset / batches:** All rows for batch 10
- **Preprocessing:** Sorted by Time (h)
- **Interpretation:** Shows coupled evolution of key signals during a recipe-driven reference batch.
- **Limitations:** Exploratory visualization.

## 13. Sensor vs assay timing

- **PNG:** `measurement_availability/online_vs_offline_measurements.png`
- **SVG:** `measurement_availability/online_vs_offline_measurements.svg`
- **Research purpose:** Offline assays must not be treated as instantaneously available at sample time.
- **Variables:** One online + one offline column
- **Subset / batches:** Batch 10
- **Preprocessing:** Recorded timestamps as in CSV
- **Interpretation:** Offline assays must not be treated as instantaneously available at sample time.
- **Limitations:** 

## 14. Assay delay schematic

- **PNG:** `measurement_availability/assay_delay_visualization.png`
- **SVG:** `measurement_availability/assay_delay_visualization.svg`
- **Research purpose:** Clarifies decision-time availability for digital-twin feature engineering.
- **Variables:** Documentation constant
- **Subset / batches:** Conceptual
- **Preprocessing:** Delay = 4.0 h per project report
- **Interpretation:** Clarifies decision-time availability for digital-twin feature engineering.
- **Limitations:** 

## 15. Availability fractions

- **PNG:** `measurement_availability/measurement_availability.png`
- **SVG:** `measurement_availability/measurement_availability.svg`
- **Research purpose:** Offline sparsity reflects assay sampling schedule.
- **Variables:** Selected online/offline columns
- **Subset / batches:** Single representative batch
- **Preprocessing:** Non-missing rate
- **Interpretation:** Offline sparsity reflects assay sampling schedule.
- **Limitations:** 

## 16. Timestamp emulation

- **PNG:** `measurement_availability/assay_timestamp_comparison.png`
- **SVG:** `measurement_availability/assay_timestamp_comparison.svg`
- **Research purpose:** Side-by-side view of assay draw and modeling availability times.
- **Variables:** PAA concentration offline (PAA (g L^{-1})
- **Subset / batches:** Batch 10
- **Preprocessing:** Emulated availability = t + 4.0 h
- **Interpretation:** Side-by-side view of assay draw and modeling availability times.
- **Limitations:** 

## 17. Process PCA biplot

- **PNG:** `statistical_analysis/process_pca_biplot.png`
- **SVG:** `statistical_analysis/process_pca_biplot.svg`
- **Research purpose:** Shows multivariate process structure and variable contributions.
- **Variables:** Temperature (K), pH (pH), Dissolved oxygen concentration (mg/L), Substrate concentration (g/L), Penicillin concentration (g/L), Oxygen Uptake Rate ((g min^{-1}), Air head pressure (bar), Carbon evolution rate (g/h)
- **Subset / batches:** Sample n=8,000
- **Preprocessing:** Standardize + PCA(2)
- **Interpretation:** Shows multivariate process structure and variable contributions.
- **Limitations:** Sample-based PCA; biplot arrows are scaled for readability.

## 18. K-means exploration

- **PNG:** `statistical_analysis/process_clustering.png`
- **SVG:** `statistical_analysis/process_clustering.svg`
- **Research purpose:** Hypothesis-generating clusters; not validated fault taxonomy.
- **Variables:** Process PCA coordinates
- **Subset / batches:** Reservoir sample
- **Preprocessing:** KMeans k=4
- **Interpretation:** Hypothesis-generating clusters; not validated fault taxonomy.
- **Limitations:** Cluster count is not optimized; not ground-truth fault labels.

## 19. Univariate outlier screen

- **PNG:** `statistical_analysis/outlier_distribution.png`
- **SVG:** `statistical_analysis/outlier_distribution.svg`
- **Research purpose:** Highlights extreme observations for manual review; not anomaly detection performance.
- **Variables:** Temperature (K)
- **Subset / batches:** Sample n=8,000
- **Preprocessing:** Z-score on sample
- **Interpretation:** Highlights extreme observations for manual review; not anomaly detection performance.
- **Limitations:** 

## 20. Regime comparison tests

- **PNG:** `statistical_analysis/regime_statistical_comparison.png`
- **SVG:** `statistical_analysis/regime_statistical_comparison.svg`
- **Research purpose:** Indicates whether distributions differ by regime; not causal inference.
- **Variables:** Kruskal–Wallis across regimes
- **Subset / batches:** Reservoir sample
- **Preprocessing:** scipy.stats.kruskal
- **Interpretation:** Indicates whether distributions differ by regime; not causal inference.
- **Limitations:** Multiple tests without correction; treat as exploratory.
