# Which Neighbours Matter? Geographic vs. Usage-Pattern Relationships in Short-Term EV Charging Occupancy Forecasting

**CP610 Data Analysis — Course Project (Group 4), Wilfrid Laurier University, Fall 2026**
Shwan Majeed · Md Rahad Islam Bhuiyan

Graph-based forecasters usually assume that *nearby* zones carry useful information. We test that assumption for hourly EV charging occupancy in 275 Shenzhen zones. One LightGBM forecaster is held fixed, and only the neighbour information it receives changes: none, geographic, usage-pattern (similar routine), or random zones as a control.

![Main result](figures/fig14_main_result_which_neighbours_matter.png)

## Key findings

- **The forecaster:** a global LightGBM model predicts each zone’s occupancy rate 1, 3 and 6 hours ahead and beats the best simple baseline by **12% / 30% / 26%** (test MAE 2.19 / 3.43 / 4.36 percentage points).
- **H1 rejected:** no neighbour set improves overall accuracy, and **geographic neighbours are no better than random zones** (Holm p ≥ 0.37).
- **H2 supported at peaks:** zones with a similar routine beat random and geographic neighbours in high-utilization hours at 3 h and 6 h (−0.51% at 6 h, 95% CI [−0.82, −0.16], 66% of zones better). The result holds for k = 3/5/10 and three data-cleaning thresholds.
- **H3 supported** for usage-pattern neighbours: the gain is larger in peak hours than in normal hours.
- **Failure case — the reliance trade-off:** during the Spring Festival, usage-pattern neighbours hurt (+1.4% to +3.0%), and the zones with the most similar neighbours are hurt most.
- **Data quality:** 50 zones had frozen sensor feeds (some stuck at 100% capacity for weeks) and two citywide outages occurred; these were masked, never imputed. Missingness is MAR (small zones lose far more data), so results are also reported per subgroup.

| Model (test MAE, pp) | h = 1 all / peak | h = 3 all / peak | h = 6 all / peak |
|---|---|---|---|
| Persistence | 2.49 / 2.96 | 4.95 / 5.72 | 7.61 / 9.22 |
| **N0 – no neighbours** | **2.19** / 3.10 | **3.43 / 4.83** | **4.36** / 6.50 |
| N1 – geographic | 2.20 / 3.12 | 3.45 / 4.88 | 4.37 / 6.52 |
| N2 – usage-pattern | 2.20 / 3.12 | 3.45 / 4.86 | 4.38 / **6.49** |
| N3 – random (control) | 2.20 / 3.12 | 3.45 / 4.88 | 4.37 / 6.53 |

## Repository structure

```
cp610-ev-neighbours/
├── notebooks/cp610_ev_neighbours.ipynb   # full analysis with saved outputs (run top to bottom)
├── src/cp610_ev_neighbours.py            # the same code as a plain script ("# %%" cells)
├── figures/                              # figures produced by the notebook
├── report/                               # IEEE-format report (LaTeX source + PDF)
├── presentation/                         # project presentation slides
├── data/README.md                        # how the data is obtained (raw data not stored here)
├── requirements.txt
└── .gitignore
```

## Data

[UrbanEV](https://doi.org/10.5061/dryad.np5hqc04z) (Li et al., *Scientific Data* 12:523, 2025), licence CC0. Hourly charger occupancy for 275 traffic zones in Shenzhen, Sep 2022 – Feb 2023, with charger capacity, zone adjacency and distances, zone polygons and 712k POIs. The raw data is **not** included in this repository; the notebook downloads it automatically (see [`data/README.md`](data/README.md)).

## How to run

**On Kaggle (recommended — this is how the results were produced)**
1. Create a new notebook and choose *File → Import notebook*, then upload `notebooks/cp610_ev_neighbours.ipynb`.
2. In *Settings*, turn **Internet ON** (Cell 1 clones the official UrbanEV repository). CPU is enough.
3. *Run all*. Expected time: about 2.5 hours in total — Cell 10 (tuning) ~35 min and Cell 11 (66 model fits) ~110 min. Cell 11 saves a checkpoint after every fit and resumes if interrupted.

**Locally**
```bash
git clone https://github.com/<your-username>/cp610-ev-neighbours.git
cd cp610-ev-neighbours
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt jupyter
jupyter notebook notebooks/cp610_ev_neighbours.ipynb
```
Local runs write all outputs to `./outputs/` (figures, result CSVs, LaTeX tables, `FINDINGS.md`).

## Method in brief

| Step | What we did | Course link |
|---|---|---|
| Data quality | Audit of uniqueness, consistency, completeness, validity; frozen runs ≥ 48 h masked; MCAR vs MAR test | Ch. 2 |
| Exploration | Hour-of-week routines, Moran’s I on raw rates vs anomalies, similarity vs distance | — |
| Zone types | TF-IDF on POIs (degenerate: 3 categories in every zone), replaced by location quotients + densities, k-means | Ch. 4 |
| Neighbour sets | Geographic (5 nearest), adjacency, usage-pattern (item-based k-NN on 168-h profiles), co-movement, random × 5 | Ch. 3 |
| Forecaster | Global LightGBM per horizon, 21 base features + 6 identical neighbour features, L1 loss | — |
| Protocol | Chronological split with gaps, automated leakage test, 50-trial tuning on validation (no-neighbour model only), frozen settings, 5 seeds, test set scored once | Ch. 1 |
| Statistics | Paired Wilcoxon across zones, rank-biserial effect size, Holm correction, day-block bootstrap CIs | Ch. 1 |
| Robustness | Subgroups (zone type, density, capacity, time of day, holidays), per-zone failure analysis, sensitivity to k and cleaning threshold | — |

## Reproducibility

- Fixed random seed (42) for all randomness; model seeds 0–4; random neighbour sets seeded 1000–1004.
- Tested with Python 3.13, numpy 2.1.3, pandas 2.3.3, scipy 1.16.3, scikit-learn 1.6.1, LightGBM 4.6.0 (Kaggle CPU image). Versions are pinned in `requirements.txt`.
- The notebook writes `environment.json`, every hyper-parameter trial (`hparam_search_log.csv`) and all result tables to its output folder.
- Note: the saved output of Cell 16 shows the missingness correlation as `rho=0.24` because a later variable overwrote it; the code is fixed in this version and the correct value is **ρ = −0.62** (printed in Cell 4).

## Limitations

One city and six months of zone-level data; one festival week; outages remove 11.5% of test zone-hours (mostly small zones); neighbour information enters a fixed model as summary features, so a graph neural network might use it differently; the peak-hour effect is real but small (≈ 0.5%).

## References

1. H. Li *et al.*, “UrbanEV: An open benchmark dataset for urban electric vehicle charging demand prediction,” *Scientific Data*, 12:523, 2025.
2. H. Kuang, H. Qu, K. Deng, J. Li, “A physics-informed graph learning approach for citywide EV charging demand prediction and pricing,” *Applied Energy*, 363, 2024.
3. X. Geng *et al.*, “Spatiotemporal multi-graph convolution network for ride-hailing demand forecasting,” *AAAI*, 2019.
4. B. Sarwar, G. Karypis, J. Konstan, J. Riedl, “Item-based collaborative filtering recommendation algorithms,” *WWW*, 2001.
5. G. Ke *et al.*, “LightGBM: A highly efficient gradient boosting decision tree,” *NeurIPS*, 2017.
