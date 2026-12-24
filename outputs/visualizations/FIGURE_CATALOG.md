# IndPenSim Figure Catalog

Generated: 2026-12-24 00:02 UTC
Source: `100_Batches_IndPenSim_V3.csv`
Batch column: `Batch ID`

## Summary

- Figures: **36**
- Output root: `outputs/visualizations`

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
- **Variables:** Batch ID → published regime labels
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
- **Variables:** Temperature (K), pH, Dissolved oxygen concentration (mg/L), Substrate concentration (g/L), Penicillin concentration (g/L), Oxygen Uptake Rate (g/min), Air head pressure (bar), Carbon evolution rate (g/h), Vessel Volume (L), Vessel Weight (Kg), Generated heat (kJ), carbon dioxide percent in off-gas (%)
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
- **Preprocessing:** One panel per variable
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
- **Variables:** Temperature (K), pH, Dissolved oxygen concentration (mg/L), Substrate concentration (g/L), Penicillin concentration (g/L)
- **Subset / batches:** Reservoir sample n=8,000
- **Preprocessing:** Regime colour from published batch ranges
- **Interpretation:** Cloud overlap shows shared dynamics; separated clouds suggest regime-specific operation.
- **Limitations:** Sampled scatter; density estimates on sample only.

## 12. Single-batch dynamics

- **PNG:** `process_variables/fermentation_trajectories.png`
- **SVG:** `process_variables/fermentation_trajectories.svg`
- **Research purpose:** Shows coupled evolution of key signals during a recipe-driven reference batch.
- **Variables:** Batch 10, Temperature (K), pH, Dissolved oxygen concentration (mg/L), Substrate concentration (g/L), Penicillin concentration (g/L), Oxygen Uptake Rate (g/min)
- **Subset / batches:** All rows for batch 10
- **Preprocessing:** Sorted by Time (h)
- **Interpretation:** Shows coupled evolution of key signals during a recipe-driven reference batch.
- **Limitations:** Exploratory visualization.

## 13. Representative batch panel

- **PNG:** `process_variables/multi_panel_process_trajectories.png`
- **SVG:** `process_variables/multi_panel_process_trajectories.svg`
- **Research purpose:** Compares recipe (10), operator (45), and fault (95) fermentation signatures.
- **Variables:** Batches (10, 45, 95)
- **Subset / batches:** All observations per batch
- **Preprocessing:** Chronological time order
- **Interpretation:** Compares recipe (10), operator (45), and fault (95) fermentation signatures.
- **Limitations:** Exploratory visualization.

## 14. Cross-batch trajectory overlay

- **PNG:** `process_variables/batch_process_comparison.png`
- **SVG:** `process_variables/batch_process_comparison.svg`
- **Research purpose:** Visualizes run-to-run spread for a single critical quality-related signal.
- **Variables:** Temperature (K)
- **Subset / batches:** Batches (10, 45, 95)
- **Preprocessing:** Full batch extraction
- **Interpretation:** Visualizes run-to-run spread for a single critical quality-related signal.
- **Limitations:** Exploratory visualization.

## 15. Example Raman spectrum

- **PNG:** `raman_spectroscopy/raman_example_spectrum.png`
- **SVG:** `raman_spectroscopy/raman_example_spectrum.svg`
- **Research purpose:** Illustrates spectral shape at a fixed process time.
- **Variables:** All 2,200 channels
- **Subset / batches:** Batch 10, one row index 100
- **Preprocessing:** Sorted channel numbers
- **Interpretation:** Illustrates spectral shape at a fixed process time.
- **Limitations:** 

## 16. Population mean spectrum

- **PNG:** `raman_spectroscopy/raman_mean_spectrum.png`
- **SVG:** `raman_spectroscopy/raman_mean_spectrum.svg`
- **Research purpose:** Captures typical spectral envelope; SD band shows channel-wise spread across all batches.
- **Variables:** 2,200 channels
- **Subset / batches:** All rows
- **Preprocessing:** Two-pass incremental mean/std
- **Interpretation:** Captures typical spectral envelope; SD band shows channel-wise spread across all batches.
- **Limitations:** Not a confidence interval; uses population SD across rows.

## 17. Inter-batch spectral means

- **PNG:** `raman_spectroscopy/raman_batch_comparison.png`
- **SVG:** `raman_spectroscopy/raman_batch_comparison.svg`
- **Research purpose:** Reveals batch/regime-specific spectral offsets.
- **Variables:** Representative batches
- **Subset / batches:** All observations within each batch
- **Preprocessing:** Per-batch channel means
- **Interpretation:** Reveals batch/regime-specific spectral offsets.
- **Limitations:** 

## 18. Time–channel intensity map

- **PNG:** `raman_spectroscopy/raman_spectral_heatmap.png`
- **SVG:** `raman_spectroscopy/raman_spectral_heatmap.svg`
- **Research purpose:** Shows when spectral features evolve during fermentation.
- **Variables:** Batch 45
- **Subset / batches:** Single batch
- **Preprocessing:** Time-bin mean spectra, 120 bins
- **Interpretation:** Shows when spectral features evolve during fermentation.
- **Limitations:** Time-aggregated bins; not single-scan resolution.

## 19. Regime-level spectral intensity

- **PNG:** `raman_spectroscopy/raman_regime_variation.png`
- **SVG:** `raman_spectroscopy/raman_regime_variation.svg`
- **Research purpose:** Summarizes overall spectral brightness shifts; not a full spectral comparison.
- **Variables:** Scalar batch summary
- **Subset / batches:** Batches 1–100
- **Preprocessing:** Per-batch full spectral mean
- **Interpretation:** Summarizes overall spectral brightness shifts; not a full spectral comparison.
- **Limitations:** 

## 20. Raman PCA

- **PNG:** `raman_spectroscopy/raman_pca_analysis.png`
- **SVG:** `raman_spectroscopy/raman_pca_analysis.svg`
- **Research purpose:** Explores low-dimensional structure of spectral variability across regimes.
- **Variables:** 2,200 channels
- **Subset / batches:** Reservoir n=4000
- **Preprocessing:** Standardize + PCA
- **Interpretation:** Explores low-dimensional structure of spectral variability across regimes.
- **Limitations:** PCA fit on reservoir sample; explained variance is sample-specific.

## 21. Channel-wise variability

- **PNG:** `raman_spectroscopy/raman_variability_distribution.png`
- **SVG:** `raman_spectroscopy/raman_variability_distribution.svg`
- **Research purpose:** Identifies channels with high run-to-run spectral dispersion.
- **Variables:** Per-channel SD
- **Subset / batches:** All observations
- **Preprocessing:** Two-pass incremental std
- **Interpretation:** Identifies channels with high run-to-run spectral dispersion.
- **Limitations:** 

## 22. Batch 95 monitoring

- **PNG:** `batch_monitoring/batch_trajectory_95.png`
- **SVG:** `batch_monitoring/batch_trajectory_95.svg`
- **Research purpose:** Fault-regime trajectory for digital-twin monitoring context.
- **Variables:** Temperature (K)
- **Subset / batches:** Batch 95
- **Preprocessing:** Chronological sort
- **Interpretation:** Fault-regime trajectory for digital-twin monitoring context.
- **Limitations:** 

## 23. Healthy vs fault trajectory

- **PNG:** `batch_monitoring/healthy_vs_fault_comparison.png`
- **SVG:** `batch_monitoring/healthy_vs_fault_comparison.svg`
- **Research purpose:** Contrasts nominal and fault-regime dynamic using published batch ranges only.
- **Variables:** Temperature (K)
- **Subset / batches:** Batches 10, 95
- **Preprocessing:** Full batch series
- **Interpretation:** Contrasts nominal and fault-regime dynamic using published batch ranges only.
- **Limitations:** 

## 24. Golden batch

- **PNG:** `batch_monitoring/golden_batch_reference.png`
- **SVG:** `batch_monitoring/golden_batch_reference.svg`
- **Research purpose:** Reference envelope for monitoring deviations.
- **Variables:** Temperature (K)
- **Subset / batches:** 30 batches from the range 1–30
- **Preprocessing:** Aligned by time, median and quartiles
- **Interpretation:** Reference envelope for monitoring deviations.
- **Limitations:** Stops where the shortest reference batch ends.

## 25. Deviation trace

- **PNG:** `batch_monitoring/process_deviation_batch95.png`
- **SVG:** `batch_monitoring/process_deviation_batch95.svg`
- **Research purpose:** Highlights periods of departure from early recipe-driven reference behavior.
- **Variables:** Temperature (K)
- **Subset / batches:** Batch 95
- **Preprocessing:** Subtract reference mean trajectory
- **Interpretation:** Highlights periods of departure from early recipe-driven reference behavior.
- **Limitations:** 

## 26. Fault/regime counts

- **PNG:** `batch_monitoring/fault_regime_distribution.png`
- **SVG:** `batch_monitoring/fault_regime_distribution.svg`
- **Research purpose:** Documents presence of fault labels in batches 91–100 per published description.
- **Variables:** Fault_ref, regime
- **Subset / batches:** All batches
- **Preprocessing:** Max Fault_ref per batch from chunked scan
- **Interpretation:** Documents presence of fault labels in batches 91–100 per published description.
- **Limitations:** 

## 27. Regime boxplots

- **PNG:** `batch_monitoring/regime_process_comparison.png`
- **SVG:** `batch_monitoring/regime_process_comparison.svg`
- **Research purpose:** Shows distributional shifts in a core process variable between control policies.
- **Variables:** Temperature (K)
- **Subset / batches:** All rows (process columns)
- **Preprocessing:** Regime from published batch ranges
- **Interpretation:** Shows distributional shifts in a core process variable between control policies.
- **Limitations:** 

## 28. Phase label availability

- **PNG:** `batch_monitoring/process_phase_unavailable.png`
- **SVG:** `batch_monitoring/process_phase_unavailable.svg`
- **Research purpose:** Honest documentation of unavailable labeled phases.
- **Variables:** N/A
- **Subset / batches:** Schema inspection
- **Preprocessing:** No fabricated phase boundaries
- **Interpretation:** Honest documentation of unavailable labeled phases.
- **Limitations:** 

## 29. Sensor vs assay timing

- **PNG:** `measurement_availability/online_vs_offline_measurements.png`
- **SVG:** `measurement_availability/online_vs_offline_measurements.svg`
- **Research purpose:** Offline assays must not be treated as instantaneously available at sample time.
- **Variables:** One online + one offline column
- **Subset / batches:** Batch 10
- **Preprocessing:** Recorded timestamps as in CSV
- **Interpretation:** Offline assays must not be treated as instantaneously available at sample time.
- **Limitations:** 

## 30. Assay delay schematic

- **PNG:** `measurement_availability/assay_delay_visualization.png`
- **SVG:** `measurement_availability/assay_delay_visualization.svg`
- **Research purpose:** Clarifies decision-time availability for digital-twin feature engineering.
- **Variables:** Documentation constant
- **Subset / batches:** Conceptual
- **Preprocessing:** Delay = 4.0 h per project report
- **Interpretation:** Clarifies decision-time availability for digital-twin feature engineering.
- **Limitations:** 

## 31. Availability fractions

- **PNG:** `measurement_availability/measurement_availability.png`
- **SVG:** `measurement_availability/measurement_availability.svg`
- **Research purpose:** Offline sparsity reflects assay sampling schedule.
- **Variables:** Selected online/offline columns
- **Subset / batches:** Single representative batch
- **Preprocessing:** Non-missing rate
- **Interpretation:** Offline sparsity reflects assay sampling schedule.
- **Limitations:** 

## 32. Timestamp emulation

- **PNG:** `measurement_availability/assay_timestamp_comparison.png`
- **SVG:** `measurement_availability/assay_timestamp_comparison.svg`
- **Research purpose:** Side-by-side view of assay draw and modeling availability times.
- **Variables:** PAA concentration offline (g/L)
- **Subset / batches:** Batch 10
- **Preprocessing:** Emulated availability = t + 4.0 h
- **Interpretation:** Side-by-side view of assay draw and modeling availability times.
- **Limitations:** 

## 33. Process PCA biplot

- **PNG:** `statistical_analysis/process_pca_biplot.png`
- **SVG:** `statistical_analysis/process_pca_biplot.svg`
- **Research purpose:** Shows multivariate process structure and variable contributions.
- **Variables:** Temperature (K), pH, Dissolved oxygen concentration (mg/L), Substrate concentration (g/L), Penicillin concentration (g/L), Oxygen Uptake Rate (g/min), Air head pressure (bar), Carbon evolution rate (g/h)
- **Subset / batches:** Sample n=8,000
- **Preprocessing:** Standardize + PCA(2)
- **Interpretation:** Shows multivariate process structure and variable contributions.
- **Limitations:** Sample-based PCA; biplot arrows are scaled for readability.

## 34. K-means exploration

- **PNG:** `statistical_analysis/process_clustering.png`
- **SVG:** `statistical_analysis/process_clustering.svg`
- **Research purpose:** Hypothesis-generating clusters; not validated fault taxonomy.
- **Variables:** Process PCA coordinates
- **Subset / batches:** Reservoir sample
- **Preprocessing:** KMeans k=4
- **Interpretation:** Hypothesis-generating clusters; not validated fault taxonomy.
- **Limitations:** Cluster count is not optimized; not ground-truth fault labels.

## 35. Univariate outlier screen

- **PNG:** `statistical_analysis/outlier_distribution.png`
- **SVG:** `statistical_analysis/outlier_distribution.svg`
- **Research purpose:** Highlights extreme observations for manual review; not anomaly detection performance.
- **Variables:** Temperature (K)
- **Subset / batches:** Sample n=8,000
- **Preprocessing:** Z-score on sample
- **Interpretation:** Highlights extreme observations for manual review; not anomaly detection performance.
- **Limitations:** 

## 36. Regime comparison tests

- **PNG:** `statistical_analysis/regime_statistical_comparison.png`
- **SVG:** `statistical_analysis/regime_statistical_comparison.svg`
- **Research purpose:** Indicates whether distributions differ by regime; not causal inference.
- **Variables:** Kruskal–Wallis across regimes
- **Subset / batches:** Reservoir sample
- **Preprocessing:** scipy.stats.kruskal
- **Interpretation:** Indicates whether distributions differ by regime; not causal inference.
- **Limitations:** Multiple tests without correction; treat as exploratory.
