# Cross-site wind power forecasting

The operator experiment and public dense sensitivity are included under source_experiment/ (its original README describes the private workbook and local reconstruction). They use separate turbine fits. The annual public panel refits the source architecture with site-pooled, balanced sampling. Counts from the three experiments must not be summed.

## Reproduce published site-level scores without raw data
From the ZIP root, use Python 3.12 with numpy, pandas and scipy. Run:
    python access_revision/multisite/summarize.py
The 26 files under access_revision/multisite/daily store daily count and daily sums of absolute and squared errors, all six leads. scores.csv, choices.csv, seasons.csv and annual.csv reproduce the paper's multi-site comparisons. For the restricted test years reported in Section III-C, subset annual.csv to the indicated years, select model Fixed and reference GRU, and average dMAE weighted by n. Fixed = source decision; Local = binary decision recalibrated per band. 'n' counts turbine–time pairs and every origin supplies all six targets. MAE/RMSE are in kW. p-values use daily HAC inference. In multisite/scores.csv, adjusted_p is the six-comparison Holm family of the original GRU-only analysis. The paper's primary family of 18 one-hour contrasts is in access_revision/families/scores.csv (column p_holm).

## Full public-data refit
Install numpy, pandas, scipy, scikit-learn and threadpoolctl. From the ZIP root:
    python access_revision/benchmark/prepare_cubico.py access_revision/run
    python access_revision/benchmark/prepare_hill.py access_revision/run
    python access_revision/multisite/study.py
    python access_revision/multisite/summarize.py
The training script skips completed daily files. For a full fresh refit extract the code in a separate directory and leave its access_revision/multisite/daily folder empty. The source archives are large. Downloads require Internet access. For numerical reproducibility we used one BLAS thread per worker, three fixed seeds (17,41,73) and float32 recurrent training.

## Data attribution
C. Plumley and R. Takeuchi, Penmanshiel wind farm data v3, DOI 10.5281/zenodo.16807304; Kelmarsh wind farm data v4, DOI 10.5281/zenodo.16807551. A. Clerc and E. Lingkan, Hill of Towie wind farm open dataset v2.0.0, DOI 10.5281/zenodo.20204946. Original public releases CC BY 4.0. Records are aligned, windowed, and reduced to forecast-error summaries here. Operator records are private. In the paper, Figures 2–5 use only operator measurements and Figures 6–10 use only public SCADA. Figure 1 is the study design.
