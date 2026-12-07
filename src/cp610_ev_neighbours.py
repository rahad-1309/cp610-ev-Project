# Auto-exported from notebooks/cp610_ev_neighbours.ipynb (cell order preserved).
# Run cell by cell ("# %%" markers in VS Code / Spyder) or open the notebook for saved outputs.

# %% [markdown]
# # Which Neighbours Matter? Geographic vs. Usage-Pattern Relationships in Short-Term EV Charging Occupancy Forecasting
# **CP610 Data Analysis — Course Project (Group 4)** · Shwan Majeed, Md Rahad Islam Bhuiyan
#
# ## Research question (written before any results — CP610 Ch. 1)
# Do geographically nearby zones or zones with similar historical charging patterns provide more useful information for short-term (1 / 3 / 6 h) occupancy forecasting, and does this differ during high-utilization periods?
#
# - **SQ1:** Where (zone type, time of day, holidays) does neighbour information help or fail?
# - **SQ2:** How much do geographic and usage-pattern neighbours overlap?
#
# ## Hypotheses
# - **H1:** Neighbour information beats no neighbours *and* beats random neighbours.
# - **H2:** Usage-pattern neighbours beat geographic neighbours.
# - **H3:** The benefit is larger in high-utilization hours.
#
# All neighbour relationships are built from **training data only**; the forecasting model and its hyper-parameters are **held fixed** across neighbour variants.
#
# **Run order:** top to bottom. Cell 10 (tuning) takes ~35 min and Cell 11 (main experiment) ~110 min on a Kaggle CPU; Cell 11 checkpoints every fit and resumes if interrupted.


# %% [markdown]
# ## 1 · Setup and data download

# %%
# =====================================================================
# CELL 1 — Environment setup, reproducibility, and locating UrbanEV
# =====================================================================
import os, sys, glob, json, random, subprocess, warnings, platform
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

# ---------- Reproducibility (CP610 Ch.1: fix and document seeds) ----------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 220)

# ---------- Libraries ----------
import scipy, sklearn
try:
    import lightgbm as lgb
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm"], check=True)
    import lightgbm as lgb

# ---------- Output folders ----------
WORK = "/kaggle/working" if os.path.isdir("/kaggle") else os.path.abspath("outputs")  # local runs write to ./outputs
FIG_DIR = f"{WORK}/figures"
RES_DIR = f"{WORK}/results"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

# ---------- Locate the UrbanEV data ----------
def _find_dir(root):
    hits = glob.glob(f"{root}/**/occupancy*.csv", recursive=True)
    return os.path.dirname(hits[0]) if hits else None

DATA_DIR = _find_dir("/kaggle/input")
SOURCE = "Kaggle input"

if DATA_DIR is None:
    print("UrbanEV not found in /kaggle/input -> cloning official GitHub repo (Internet must be ON)...")
    repo_dir = f"{WORK}/UrbanEV"
    if not os.path.exists(repo_dir):
        r = subprocess.run(
            ["git", "clone", "--depth", "1",
             "https://github.com/IntelligentSystemsLab/UrbanEV.git", repo_dir],
            capture_output=True, text=True)
        print(r.stdout[-800:]); print(r.stderr[-800:])
    DATA_DIR = _find_dir(repo_dir)
    SOURCE = "GitHub clone (IntelligentSystemsLab/UrbanEV)"
    if DATA_DIR is None:
        # Some versions ship the data zipped — unzip anything found and search again
        for z in glob.glob(f"{repo_dir}/**/*.zip", recursive=True):
            subprocess.run(["unzip", "-o", "-q", z, "-d", os.path.dirname(z)])
        DATA_DIR = _find_dir(repo_dir)

assert DATA_DIR is not None, (
    "Could not find occupancy.csv. Either turn Internet ON, or download UrbanEV from Dryad "
    "(https://doi.org/10.5061/dryad.np5hqc04z) and attach it via 'Add Input'.")

print(f"\nData source : {SOURCE}")
print(f"DATA_DIR    : {DATA_DIR}\n")

# ---------- Inventory of every file (we need exact names/columns for the next cells) ----------
print("=" * 100)
for root, dirs, files in os.walk(DATA_DIR):
    for f in sorted(files):
        p = os.path.join(root, f)
        size_mb = os.path.getsize(p) / 1e6
        rel = os.path.relpath(p, DATA_DIR)
        if f.lower().endswith(".csv"):
            try:
                df_ = pd.read_csv(p)
                cols = list(df_.columns)
                print(f"{rel:<35} {size_mb:7.2f} MB  shape={df_.shape}")
                print(f"    first cols : {cols[:8]}{' ...' if len(cols) > 8 else ''}")
                print(f"    last cols  : {cols[-3:]}")
                print(f"    dtypes     : {df_.dtypes.value_counts().to_dict()}")
                print(f"    row 0      : {df_.iloc[0, :6].to_dict()}")
            except Exception as e:
                print(f"{rel:<35} {size_mb:7.2f} MB  (could not read: {e})")
        else:
            print(f"{rel:<35} {size_mb:7.2f} MB  (non-CSV)")
        print("-" * 100)

# ---------- Save environment info (reproducibility, CP610 Ch.1 / project req. 11) ----------
env = {
    "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
    "scipy": scipy.__version__, "sklearn": sklearn.__version__, "lightgbm": lgb.__version__,
    "seed": SEED, "data_source": SOURCE, "data_dir": DATA_DIR,
}
with open(f"{RES_DIR}/environment.json", "w") as fh:
    json.dump(env, fh, indent=2)
print("\nEnvironment:", env)

# %% [markdown]
# ## 2 · Load, align and audit data quality (CP610 Ch. 2)

# %%
# =====================================================================
# CELL 2 — Load all tables, align on one hourly timeline,
#          fix the chronological split, and run the CP610 Ch.2
#          data-quality audit (uniqueness, consistency, completeness,
#          validity, stuck sensors, representativeness)
# =====================================================================

# ---------- 1. Load zone-by-hour tables ----------
def load_ts(name):
    df = pd.read_csv(f"{DATA_DIR}/{name}.csv")
    df["time"] = pd.to_datetime(df["time"])
    df = df.set_index("time").sort_index()
    df.columns = df.columns.astype(int)
    return df

occ     = load_ts("occupancy")   # busy chargers per zone-hour (TARGET source)
dur     = load_ts("duration")    # charging duration (h)
vol     = load_ts("volume")      # charged energy (kWh)
e_price = load_ts("e_price")     # electricity price
s_price = load_ts("s_price")     # service fee
ZONES = list(occ.columns)
N_Z = len(ZONES)

# ---------- 2. Spatial tables ----------
adj = pd.read_csv(f"{DATA_DIR}/adj.csv");      adj.columns = adj.columns.astype(int);  adj.index = adj.columns
dist = pd.read_csv(f"{DATA_DIR}/distance.csv"); dist.columns = dist.columns.astype(int); dist.index = dist.columns

# ---------- 3. Station table -> zone capacity & location ----------
inf = pd.read_csv(f"{DATA_DIR}/inf.csv")
inf["TAZID"] = inf["TAZID"].astype(int)
zone_info = inf.groupby("TAZID").agg(
    capacity=("charge_count", "sum"),
    n_stations=("station_id", "count"),
    lon=("longitude", "mean"),
    lat=("latitude", "mean"),
    area=("area", "first"),
).reindex(ZONES)
zone_info["charger_density_km2"] = zone_info["capacity"] / (zone_info["area"] / 1e6)

# ---------- 4. Weather (context only; not used in main experiments) ----------
def load_weather(name):
    w = pd.read_csv(f"{DATA_DIR}/{name}.csv")
    w["time"] = pd.to_datetime(w["time"], format="%Y/%m/%d %H:%M")
    return w.set_index("time").sort_index()
weather = load_weather("weather_central")

# ---------- 5. FIXED chronological split (CP610 Ch.1: fix splits BEFORE results) ----------
# 1-day gaps between parts to reduce leakage through autocorrelation at the boundary.
SPLITS = {
    "train": ("2022-09-01 00:00", "2022-11-30 23:00"),
    "val":   ("2022-12-02 00:00", "2022-12-31 23:00"),   # Dec 1 = gap
    "test":  ("2023-01-02 00:00", "2023-02-28 23:00"),   # Jan 1 = gap
}
def split_of(ts_index):
    lab = pd.Series("gap", index=ts_index)
    for k, (a, b) in SPLITS.items():
        lab[(ts_index >= a) & (ts_index <= b)] = k
    return lab
split_lab = split_of(occ.index)
print("Hours per split:", split_lab.value_counts().to_dict(), "\n")

# =====================================================================
#                      DATA-QUALITY AUDIT (Ch.2)
# =====================================================================
audit = {}

# ---- (a) UNIQUENESS & timeline completeness ----
full_idx = pd.date_range(occ.index.min(), occ.index.max(), freq="h")
audit["duplicate_timestamps"] = int(occ.index.duplicated().sum())
audit["missing_timestamps"]   = int(len(full_idx.difference(occ.index)))
audit["timeline"] = f"{occ.index.min()} -> {occ.index.max()} ({len(occ)} rows, expected {len(full_idx)})"
for nm, t in [("duration", dur), ("volume", vol), ("e_price", e_price), ("s_price", s_price), ("weather", weather)]:
    audit[f"timeline_matches_{nm}"] = bool(t.index.equals(occ.index))

# ---- (b) CONSISTENCY: same zone set & ordering across tables ----
audit["zones_occ_eq_adj"]  = ZONES == list(adj.columns)
audit["zones_occ_eq_dist"] = ZONES == list(dist.columns)
audit["zones_missing_in_inf"] = sorted(set(ZONES) - set(inf["TAZID"]))
audit["adj_symmetric"]   = bool((adj.values == adj.values.T).all())
audit["adj_diagonal"]    = f"diag values: {np.unique(np.diag(adj.values)).tolist()}"
audit["dist_symmetric"]  = bool(np.allclose(dist.values, dist.values.T))
audit["dist_diag_zero"]  = bool(np.allclose(np.diag(dist.values), 0))
deg = adj.values.sum(1) - np.diag(adj.values)
audit["adj_degree (min/median/max)"] = (int(deg.min()), float(np.median(deg)), int(deg.max()))
audit["isolated_zones (degree 0)"] = [ZONES[i] for i in np.where(deg == 0)[0]]

# ---- (c) COMPLETENESS: missing values ----
for nm, t in [("occupancy", occ), ("duration", dur), ("volume", vol),
              ("e_price", e_price), ("s_price", s_price), ("weather", weather)]:
    audit[f"NaN_{nm}"] = int(t.isna().sum().sum())

# ---- (d) VALIDITY: allowed ranges ----
cap = zone_info["capacity"]
over_cap = occ.gt(cap, axis=1)
audit["occ_negative_cells"]       = int((occ < 0).sum().sum())
audit["occ_over_capacity_cells"]  = int(over_cap.sum().sum())
audit["occ_over_capacity_zones"]  = int(over_cap.any().sum())
audit["occ_non_integer_cells"]    = int((~np.isclose(occ.values, np.round(occ.values))).sum())
audit["duration_negative_cells"]  = int((dur < 0).sum().sum())
audit["volume_negative_cells"]    = int((vol < 0).sum().sum())
audit["price_nonpositive_cells"]  = int((e_price <= 0).sum().sum() + (s_price < 0).sum().sum())
audit["zones_capacity_zero_or_nan"] = int((cap.isna() | (cap <= 0)).sum())

# Validity error rate (Ch.2 definition): fraction of zone-hours with >=1 invalid value
invalid_mask = (occ < 0) | over_cap | (dur < 0) | (vol < 0)
audit["validity_error_rate"] = float(invalid_mask.values.mean())

# ---- (e) STUCK SENSORS: long runs of identical consecutive values ----
def longest_run(s):
    g = (s != s.shift()).cumsum()
    return s.groupby(g).transform("size").max()
run_len = occ.apply(longest_run)
audit["zones_with_constant_run_>=24h"]  = int((run_len >= 24).sum())
audit["zones_with_constant_run_>=168h"] = int((run_len >= 168).sum())
audit["zones_always_zero"] = int((occ.sum() == 0).sum())

# ---- (f) REPRESENTATIVENESS: how unequal are zones? ----
rate = occ.div(cap, axis=1)
audit["capacity (min/median/max)"] = (float(cap.min()), float(cap.median()), float(cap.max()))
audit["zones_capacity_<10"] = int((cap < 10).sum())
audit["mean_occ_rate (train)"] = float(rate[split_lab == "train"].values.mean())
audit["share_zone_hours_rate>=0.9 (train)"] = float((rate[split_lab == "train"] >= 0.9).values.mean())

# ---------- Print audit ----------
print("=" * 90); print("CP610 Ch.2 DATA-QUALITY AUDIT"); print("=" * 90)
for k, v in audit.items():
    print(f"{k:<42}: {v}")

# ---------- Per-zone audit table (used later for failure analysis) ----------
zone_audit = zone_info.copy()
zone_audit["degree"] = deg
zone_audit["max_constant_run_h"] = run_len.values
zone_audit["over_cap_hours"] = over_cap.sum().values
zone_audit["max_rate"] = rate.max().values
zone_audit["mean_rate_train"] = rate[split_lab == "train"].mean().values
zone_audit.to_csv(f"{RES_DIR}/zone_audit.csv")
with open(f"{RES_DIR}/audit_summary.json", "w") as fh:
    json.dump({k: str(v) for k, v in audit.items()}, fh, indent=2)

print("\nWorst zones by over-capacity hours:")
print(zone_audit.sort_values("over_cap_hours", ascending=False)
      [["capacity", "n_stations", "over_cap_hours", "max_rate", "max_constant_run_h"]].head(8))
print("\nWorst zones by longest constant run:")
print(zone_audit.sort_values("max_constant_run_h", ascending=False)
      [["capacity", "mean_rate_train", "max_constant_run_h"]].head(8)) 

# %% [markdown]
# ## 3 · Diagnose anomalies before repairing them

# %%
# =====================================================================
# CELL 3 — Diagnose anomalies found in the audit BEFORE choosing repairs
#   (a) adjacency asymmetry   (b) non-integer occupancy (prior imputation?)
#   (c) constant runs: genuine low use or frozen sensor?
# =====================================================================
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
plt.rcParams.update({"figure.dpi": 110, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

# ---------------- (a) Adjacency asymmetry ----------------
A = adj.values.copy(); np.fill_diagonal(A, 0)
asym = (A != A.T)
n_asym_pairs = int(np.triu(asym).sum())
n_edges_union = int(np.triu((A + A.T) > 0).sum())
d = dist.values
print("(a) ADJACENCY")
print(f"  undirected edges (union)      : {n_edges_union}")
print(f"  asymmetric pairs              : {n_asym_pairs}  ({n_asym_pairs/n_edges_union:.1%} of union edges)")
print(f"  median distance, symmetric edges : {np.median(d[np.triu((A==1)&(A.T==1))])/1000:.2f} km")
if n_asym_pairs:
    print(f"  median distance, asymmetric pairs: {np.median(d[np.triu(asym)])/1000:.2f} km")
print(f"  median distance, all zone pairs  : {np.median(d[np.triu_indices(N_Z,1)])/1000:.2f} km")
nn1 = np.sort(d + np.eye(N_Z)*1e12, axis=1)[:, 0]
print(f"  nearest-zone distance (min/median/max): {nn1.min()/1000:.2f} / {np.median(nn1)/1000:.2f} / {nn1.max()/1000:.2f} km")
for z in [568, 777, 937, 943]:
    i = ZONES.index(z)
    print(f"  isolated zone {z}: nearest other zone at {nn1[i]/1000:.2f} km, capacity={cap[z]}")

# ---------------- (b) Non-integer occupancy ----------------
nonint = pd.DataFrame(~np.isclose(occ.values, np.round(occ.values)), index=occ.index, columns=ZONES)
print("\n(b) NON-INTEGER OCCUPANCY")
print(f"  cells: {int(nonint.values.sum())} | zones affected: {int(nonint.any().sum())} | "
      f"hours affected: {int(nonint.any(axis=1).sum())}")
print("  by split:", nonint.sum(axis=1).groupby(split_lab).sum().to_dict())
by_day = nonint.sum(axis=1).resample("D").sum()
print("  top days by count:\n", by_day[by_day > 0].sort_values(ascending=False).head(8).to_string())
print("  top zones by count:\n", nonint.sum().sort_values(ascending=False).head(5).to_string())

# ---------------- (c) Constant runs ----------------
runs = []
for z in ZONES:
    s = occ[z]
    g = (s != s.shift()).cumsum()
    tmp = pd.DataFrame({"t": s.index, "v": s.values, "g": g.values})
    r = tmp.groupby("g").agg(start=("t", "min"), end=("t", "max"),
                             length=("v", "size"), value=("v", "first"))
    r = r[r["length"] >= 24]
    r["zone"] = z
    runs.append(r)
runs = pd.concat(runs, ignore_index=True)
runs["capacity"] = runs["zone"].map(cap)
runs["rate"] = runs["value"] / runs["capacity"]
runs["is_zero"] = runs["value"] == 0
runs["split_at_start"] = split_lab.reindex(runs["start"]).values

print("\n(c) CONSTANT RUNS (>= 24 h)")
print(f"  number of runs: {len(runs)} in {runs['zone'].nunique()} zones")
bins = [24, 48, 72, 168, 336, 10_000]
runs["len_bin"] = pd.cut(runs["length"], bins=bins, right=False,
                         labels=["24-47h", "48-71h", "72-167h", "1-2wk", ">2wk"])
print(runs.groupby("len_bin", observed=False).agg(
    n_runs=("zone", "size"), n_zones=("zone", "nunique"),
    share_zero=("is_zero", "mean"), median_rate=("rate", "median"),
    median_cap=("capacity", "median")).round(3).to_string())
print("\n  runs by month of start:")
print(runs.groupby(runs["start"].dt.to_period("M")).size().to_string())
print("\n  10 longest runs:")
print(runs.sort_values("length", ascending=False)
      [["zone", "start", "end", "length", "value", "capacity", "rate", "split_at_start"]].head(10).to_string(index=False))

# Evidence base: how often does a zone have a whole DAY with zero variation, outside long runs?
# If genuine zones almost never have a flat 24h day, long flat runs are implausible as real behaviour.
daily_range = (occ.resample("D").max() - occ.resample("D").min())
flat_day_share = (daily_range == 0).mean()
print("\n  share of flat days per zone (daily max == min):")
print(f"    median zone: {flat_day_share.median():.3f} | 90th pct: {flat_day_share.quantile(.9):.3f} | max: {flat_day_share.max():.3f}")
print("    correlation(flat-day share, capacity):",
      round(np.corrcoef(flat_day_share.values, cap.values)[0, 1], 3))

# Cells covered by runs of at least L hours, by split (how much data a threshold would remove)
def run_mask(min_len):
    m = pd.DataFrame(False, index=occ.index, columns=ZONES)
    for _, r in runs[runs["length"] >= min_len].iterrows():
        m.loc[r["start"]:r["end"], r["zone"]] = True
    return m
print("\n  share of zone-hours inside runs >= L hours, by split:")
for L in [24, 48, 72, 168]:
    m = run_mask(L)
    print(f"    L={L:>3}h: " + ", ".join(f"{k}={m[split_lab == k].values.mean():.4f}" for k in ["train", "val", "test"]))

# ---------------- Figure: example zones with long runs highlighted ----------------
ex = runs.sort_values("length", ascending=False)["zone"].drop_duplicates().head(4).tolist()
fig, axes = plt.subplots(len(ex), 1, figsize=(11, 2.0 * len(ex)), sharex=True)
for ax, z in zip(axes, ex):
    ax.plot(occ.index, occ[z], lw=0.6, color="tab:blue")
    for _, r in runs[(runs["zone"] == z) & (runs["length"] >= 48)].iterrows():
        ax.axvspan(r["start"], r["end"], color="tab:red", alpha=0.2)
    for k, (a, b) in SPLITS.items():
        ax.axvline(pd.Timestamp(a), color="k", lw=0.6, ls="--")
    ax.set_ylabel(f"zone {z}\n(cap {cap[z]})")
axes[0].set_title("Occupancy of zones with the longest constant runs (red = flat >= 48 h; dashed = split boundaries)")
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig_audit_constant_runs.png", bbox_inches="tight"); plt.show()

runs.to_csv(f"{RES_DIR}/constant_runs.csv", index=False)

# %% [markdown]
# ## 4 · Evidence-based cleaning and missingness analysis (MCAR vs MAR)

# %%
# =====================================================================
# CELL 4 — Evidence-based cleaning (CP610 Ch.2)
#   1) symmetrize adjacency
#   2) mask frozen-feed runs (>= STUCK_MIN_H constant hours) as missing
#   3) Ch.2 missingness-by-group analysis (MCAR vs MAR)
#   4) zone eligibility rule (decided on TRAIN only)
#   5) save clean objects for later cells
# =====================================================================
import pickle

STUCK_MIN_H = 48          # main setting; 24 h and 72 h are re-tested later (sensitivity)
MIN_VALID_TRAIN = 0.70    # a zone needs >= 70% valid TRAIN hours to be modelled / used as neighbour

# ---------- 1) Symmetric adjacency (union) ----------
A_sym = ((adj.values + adj.values.T) > 0).astype(int)
np.fill_diagonal(A_sym, 0)
adj_sym = pd.DataFrame(A_sym, index=ZONES, columns=ZONES)
print(f"Adjacency symmetrized: {int(A_sym.sum()//2)} undirected edges; "
      f"isolated zones: {[z for z in ZONES if adj_sym.loc[z].sum()==0]}")

# ---------- 2) Frozen-feed mask ----------
def build_stuck_mask(series_df, min_len):
    m = pd.DataFrame(False, index=series_df.index, columns=series_df.columns)
    for z in series_df.columns:
        s = series_df[z]
        g = (s != s.shift()).cumsum()
        size = s.groupby(g).transform("size")
        m[z] = size >= min_len
    return m

stuck = build_stuck_mask(occ, STUCK_MIN_H)
occ_clean = occ.mask(stuck)                       # frozen cells -> NaN (no imputation of targets)
rate_clean = occ_clean.div(cap, axis=1)           # occupancy rate in [0, 1]
nonint_flag = pd.DataFrame(~np.isclose(occ.values, np.round(occ.values)),
                           index=occ.index, columns=ZONES)

print(f"\nMasked cells (runs >= {STUCK_MIN_H} h): {int(stuck.values.sum())} "
      f"({stuck.values.mean():.2%} of all zone-hours)")
print("Masked share by split:",
      {k: round(float(stuck[split_lab == k].values.mean()), 4) for k in ["train", "val", "test"]})

# System-wide outage check: share of zones whose value did not change from the previous hour
unchanged_share = (occ.diff() == 0).mean(axis=1)
print("\nShare of zones unchanged vs previous hour — median: "
      f"{unchanged_share.median():.3f}, 99th pct: {unchanged_share.quantile(.99):.3f}")
print("Hours with >= 80% of zones unchanged:",
      unchanged_share[unchanged_share >= 0.8].index.strftime('%Y-%m-%d %H:%M').tolist()[:15])

# ---------- 3) Missingness by group (Ch.2: is it MCAR or MAR?) ----------
cap_group = pd.qcut(cap, 3, labels=["small", "medium", "large"])
miss_by_cap = stuck.mean().groupby(cap_group, observed=False).mean()
miss_by_month = stuck.mean(axis=1).groupby(stuck.index.to_period("M")).mean()
print("\nMasked share by zone-capacity tercile:\n", miss_by_cap.round(4).to_string())
print("\nMasked share by month:\n", miss_by_month.round(4).to_string())

from scipy.stats import chi2_contingency, spearmanr
zone_miss = stuck.mean()
rho, p_rho = spearmanr(zone_miss.values, cap.values)
RHO_MISSING = rho  # kept for the final summary (Cell 16)
ct = pd.crosstab(cap_group, zone_miss > 0)
chi2, p_chi, _, _ = chi2_contingency(ct)
print(f"\nSpearman(zone masked share, capacity) = {rho:.3f} (p={p_rho:.2e})")
print(f"Chi-square: capacity tercile vs 'zone has any masked hour' -> chi2={chi2:.2f}, p={p_chi:.3e}")
print("=> If p < 0.05, missingness depends on an observed variable (MAR, not MCAR): "
      "evaluating only valid cells over-represents some zone types, so we report results per subgroup.")

# ---------- 4) Zone eligibility (decided on TRAIN only -> no test information used) ----------
valid = ~stuck
valid_share = pd.DataFrame({k: valid[split_lab == k].mean() for k in ["train", "val", "test"]})
eligible = valid_share["train"] >= MIN_VALID_TRAIN
ZONES_OK = [z for z in ZONES if eligible[z]]
print(f"\nEligible zones (>= {MIN_VALID_TRAIN:.0%} valid TRAIN hours): {len(ZONES_OK)} / {N_Z}")
print("Excluded zones:", [z for z in ZONES if not eligible[z]])
print("\nValid-hour share per split across eligible zones (describe):")
print(valid_share.loc[ZONES_OK].describe().round(3).to_string())
low_test = valid_share.loc[ZONES_OK, "test"]
print(f"Eligible zones with < 50% valid TEST hours: {int((low_test < 0.5).sum())} -> {low_test[low_test < 0.5].index.tolist()}")

# Spring Festival 2023 (Jan 21-27): how much valid data remains? (matters for robustness analysis)
sf = (occ.index >= "2023-01-21") & (occ.index <= "2023-01-27 23:00")
print(f"\nSpring Festival week: valid share over eligible zones = {valid.loc[sf, ZONES_OK].values.mean():.3f}")

# ---------- Figure: data availability over time ----------
fig, ax = plt.subplots(2, 1, figsize=(11, 4.5), sharex=True)
daily_masked = stuck[ZONES_OK].mean(axis=1).resample("D").mean()
ax[0].fill_between(daily_masked.index, daily_masked.values, step="mid", color="tab:red", alpha=0.6)
ax[0].set_ylabel("share of zone-hours\nmasked (frozen)")
ax[0].set_title(f"Frozen-feed periods (constant >= {STUCK_MIN_H} h) — eligible zones")
ax[1].plot(unchanged_share.resample("D").mean(), color="tab:purple", lw=1)
ax[1].set_ylabel("share of zones\nunchanged hour-to-hour")
for a in ax:
    for k, (s0, s1) in SPLITS.items():
        a.axvline(pd.Timestamp(s0), color="k", lw=0.6, ls="--")
    a.axvspan(pd.Timestamp("2023-01-21"), pd.Timestamp("2023-01-28"), color="gold", alpha=0.25)
ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
ax[1].text(pd.Timestamp("2023-01-21"), ax[1].get_ylim()[1]*0.9, " Spring\n Festival", fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig_data_availability.png", bbox_inches="tight"); plt.show()

# ---------- 5) Save everything later cells need ----------
clean = dict(
    occ=occ, occ_clean=occ_clean, rate_clean=rate_clean, stuck=stuck, nonint_flag=nonint_flag,
    cap=cap, zone_info=zone_info, adj_sym=adj_sym, dist=dist,
    e_price=e_price, s_price=s_price, weather=weather, dur=dur, vol=vol,
    split_lab=split_lab, SPLITS=SPLITS, ZONES=ZONES, ZONES_OK=ZONES_OK,
    STUCK_MIN_H=STUCK_MIN_H, valid_share=valid_share,
)
with open(f"{WORK}/clean_data.pkl", "wb") as fh:
    pickle.dump(clean, fh)
valid_share.to_csv(f"{RES_DIR}/valid_share_by_zone.csv")
print(f"\nSaved clean data -> {WORK}/clean_data.pkl")

# %% [markdown]
# ## 5 · Urban exploration: temporal and spatial structure

# %%
# =====================================================================
# CELL 5 — Urban EDA targeted at the RQ (CP610 project req. 2 & 3)
#   (1) temporal structure: hour-of-week profile, holidays
#   (2) spatial structure: Moran's I on raw rate AND on anomalies
#       (anomaly = rate minus the zone's own TRAIN hour-of-week mean)
#   (3) is usage-pattern similarity just distance in disguise?
#   All statistics use TRAIN hours only (no peeking at val/test).
# =====================================================================
R = rate_clean.copy()
tr = (split_lab == "train").values
how = (R.index.dayofweek * 24 + R.index.hour).values           # hour-of-week 0..167

# ---------- Calendar (official 2022-23 Chinese public holidays in the period) ----------
HOLIDAYS = [("Mid-Autumn", "2022-09-10", "2022-09-12"),
            ("National Day", "2022-10-01", "2022-10-07"),
            ("New Year", "2022-12-31", "2023-01-02"),
            ("Spring Festival", "2023-01-21", "2023-01-27")]
is_holiday = pd.Series(False, index=R.index)
for _, a, b in HOLIDAYS:
    is_holiday[(R.index >= a) & (R.index <= pd.Timestamp(b) + pd.Timedelta(hours=23))] = True

# ---------- Zone hour-of-week profile from TRAIN only ----------
profile = R[tr].groupby(how[tr]).mean()                         # 168 x Z
profile = profile.reindex(range(168)).interpolate(limit_direction="both")
anom = R - profile.reindex(how).values                          # deviation from own routine

# ===================== (1) Temporal structure =====================
fig, ax = plt.subplots(1, 2, figsize=(12, 3.4), gridspec_kw={"width_ratios": [1, 1.6]})
city_how = R[tr].mean(axis=1).groupby(how[tr]).mean()
ax[0].plot(range(168), city_how.values, color="tab:blue")
for dline in range(24, 168, 24): ax[0].axvline(dline, color="grey", lw=0.5)
ax[0].set_xticks(range(12, 168, 24)); ax[0].set_xticklabels(["Mon","Tue","Wed","Thu","Fri","Sat","Sun"])
ax[0].set_title("City mean occupancy rate by hour-of-week (train)"); ax[0].set_ylabel("rate")
daily = R.mean(axis=1).resample("D").mean()
ax[1].plot(daily.index, daily.values, color="tab:blue", lw=1)
for name, a, b in HOLIDAYS:
    ax[1].axvspan(pd.Timestamp(a), pd.Timestamp(b) + pd.Timedelta(days=1), color="gold", alpha=0.35)
    ax[1].text(pd.Timestamp(a), daily.max(), name, fontsize=7, rotation=90, va="top")
for k, (s0, s1) in SPLITS.items():
    ax[1].axvline(pd.Timestamp(s0), color="k", lw=0.6, ls="--")
ax[1].set_title("Daily city mean occupancy rate (gold = public holidays; dashed = splits)")
ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig_eda_temporal.png", bbox_inches="tight"); plt.show()

hod = R.index.hour.values
wk = R.index.dayofweek.values < 5
print("(1) TEMPORAL (train)")
print(f"  city mean rate: workday {np.nanmean(R.values[tr & wk & ~is_holiday.values]):.3f} | "
      f"weekend {np.nanmean(R.values[tr & ~wk & ~is_holiday.values]):.3f} | "
      f"holiday {np.nanmean(R.values[tr & is_holiday.values]):.3f}")
peak_h = int(city_how.groupby(np.arange(168) % 24).mean().idxmax())
low_h = int(city_how.groupby(np.arange(168) % 24).mean().idxmin())
print(f"  busiest hour of day: {peak_h}:00 | quietest: {low_h}:00")
print("  monthly mean rate:", R.mean(axis=1).groupby(R.index.to_period('M')).mean().round(3).to_dict())

# How much of the variance does the zone's own routine explain? (sets expectations for neighbours)
var_raw = np.nanvar(R.values[tr]); var_anom = np.nanvar(anom.values[tr])
print(f"  share of train variance explained by zone hour-of-week profile: {1 - var_anom/var_raw:.3f}")

# ===================== (2) Spatial structure: Moran's I =====================
D = dist.values.copy()
K_EDA = 5
W_knn = np.zeros((N_Z, N_Z))
nn_idx = np.argsort(D + np.eye(N_Z) * 1e12, axis=1)[:, :K_EDA]
for i in range(N_Z): W_knn[i, nn_idx[i]] = 1
W_adj = adj_sym.values.astype(float)

def morans_I(x, W):
    m = ~np.isnan(x)
    xv, Wm = x[m], W[np.ix_(m, m)]
    rs = Wm.sum(1, keepdims=True); rs[rs == 0] = 1
    Wm = Wm / rs
    z = xv - xv.mean(); den = z @ z
    if den == 0 or Wm.sum() == 0: return np.nan
    return len(z) / Wm.sum() * (z @ Wm @ z) / den

def moran_perm_test(x, W, n_perm=999, seed=SEED):
    rng = np.random.default_rng(seed)
    I_obs = morans_I(x, W)
    null = np.array([morans_I(rng.permutation(x), W) for _ in range(n_perm)])
    p = (np.sum(null >= I_obs) + 1) / (n_perm + 1)
    return I_obs, p, null.mean()

zone_mean = np.nanmean(R.values[tr], axis=0)
print("\n(2) SPATIAL AUTOCORRELATION (train)")
for wname, W in [("kNN-5 distance", W_knn), ("adjacency", W_adj)]:
    I, p, e0 = moran_perm_test(zone_mean, W)
    print(f"  Moran's I of zone MEAN rate [{wname:<15}]: I={I:.3f}, permutation p={p:.3f} (null mean {e0:.3f})")

# Hourly Moran's I: raw rate vs anomaly (does the UNEXPECTED part cluster in space?)
tr_idx = np.where(tr)[0]
I_raw = np.array([morans_I(R.values[t], W_knn) for t in tr_idx])
I_anom = np.array([morans_I(anom.values[t], W_knn) for t in tr_idx])
I_anom_adj = np.array([morans_I(anom.values[t], W_adj) for t in tr_idx])
print(f"  hourly Moran's I (kNN-5), median over train hours: raw={np.nanmedian(I_raw):.3f}, "
      f"anomaly={np.nanmedian(I_anom):.3f} (adjacency anomaly={np.nanmedian(I_anom_adj):.3f})")
print(f"  expected under no autocorrelation: {-1/(N_Z-1):.4f}")

# ===================== (3) Similarity vs distance =====================
prof_corr = np.corrcoef(profile.values.T)                                  # routine similarity
anom_corr = anom[tr].corr(min_periods=500).values                          # co-movement of surprises
iu = np.triu_indices(N_Z, 1)
dkm = D[iu] / 1000
rho_p, _ = spearmanr(dkm, prof_corr[iu]); rho_a, _ = spearmanr(dkm, np.nan_to_num(anom_corr[iu]))
print("\n(3) SIMILARITY vs DISTANCE (train)")
print(f"  Spearman(distance, routine-profile correlation) = {rho_p:.3f}")
print(f"  Spearman(distance, anomaly correlation)         = {rho_a:.3f}")
pc = prof_corr.copy(); np.fill_diagonal(pc, -np.inf)
top_sim = np.argsort(-pc, axis=1)[:, :K_EDA]
d_sim = np.array([D[i, top_sim[i]].mean() for i in range(N_Z)]) / 1000
d_nn = np.array([D[i, nn_idx[i]].mean() for i in range(N_Z)]) / 1000
print(f"  mean distance to 5 nearest zones          : median {np.median(d_nn):.2f} km")
print(f"  mean distance to 5 most routine-similar   : median {np.median(d_sim):.2f} km")
jac = np.array([len(set(top_sim[i]) & set(nn_idx[i])) / len(set(top_sim[i]) | set(nn_idx[i])) for i in range(N_Z)])
print(f"  Jaccard overlap (5 nearest vs 5 most similar): mean {jac.mean():.3f}, "
      f"zones with zero overlap: {(jac == 0).mean():.1%}")

# ---------- Figure: map + Moran by hour + similarity-distance decay ----------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
zi = zone_info
for i in range(N_Z):
    for j in range(i + 1, N_Z):
        if W_adj[i, j]: ax[0].plot([zi.lon.iloc[i], zi.lon.iloc[j]], [zi.lat.iloc[i], zi.lat.iloc[j]],
                                   color="grey", lw=0.3, alpha=0.5, zorder=1)
sc = ax[0].scatter(zi.lon, zi.lat, c=zone_mean, s=np.sqrt(cap) * 3, cmap="viridis", zorder=2, edgecolor="k", lw=0.2)
plt.colorbar(sc, ax=ax[0], label="mean occupancy rate (train)")
ax[0].set_title("Zones (size = chargers, lines = adjacency)"); ax[0].set_xlabel("lon"); ax[0].set_ylabel("lat")

hrs = R.index.hour.values[tr_idx]
ax[1].plot(range(24), pd.Series(I_raw).groupby(hrs).median(), marker="o", ms=3, label="raw rate")
ax[1].plot(range(24), pd.Series(I_anom).groupby(hrs).median(), marker="o", ms=3, label="anomaly (kNN-5)")
ax[1].plot(range(24), pd.Series(I_anom_adj).groupby(hrs).median(), marker="o", ms=3, label="anomaly (adjacency)")
ax[1].axhline(0, color="k", lw=0.6); ax[1].set_xlabel("hour of day"); ax[1].set_ylabel("median Moran's I")
ax[1].set_title("Spatial clustering by hour (train)"); ax[1].legend(fontsize=8)

bins_km = [0, 2, 4, 6, 10, 15, 20, 30, 50, 100]
cut = pd.cut(dkm, bins_km)
ax[2].plot([b.mid for b in cut.categories], pd.Series(prof_corr[iu]).groupby(cut, observed=False).mean(),
           marker="o", label="routine-profile corr")
ax[2].plot([b.mid for b in cut.categories], pd.Series(anom_corr[iu]).groupby(cut, observed=False).mean(),
           marker="o", label="anomaly corr")
ax[2].set_xscale("log"); ax[2].set_xlabel("distance between zones (km)"); ax[2].set_ylabel("mean correlation")
ax[2].set_title("Does similarity decay with distance?"); ax[2].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig_eda_spatial.png", bbox_inches="tight"); plt.show()

# ---------- Save EDA objects ----------
eda = dict(profile=profile, how=how, is_holiday=is_holiday, HOLIDAYS=HOLIDAYS,
           prof_corr=prof_corr, anom_corr=anom_corr, I_raw=I_raw, I_anom=I_anom)
with open(f"{WORK}/eda.pkl", "wb") as fh:
    pickle.dump(eda, fh)
print("\nSaved EDA objects ->", f"{WORK}/eda.pkl")

# %% [markdown]
# ## 6 · Feed-restart check and first zone-typing attempt (TF-IDF, CP610 Ch. 4)

# %%
# =====================================================================
# CELL 6 — (A) feed-restart artifact check (transparent rule)
#          (B) POI zone types: zone = document, POI category = word,
#              TF-IDF + k-means (CP610 Ch.4), k chosen by silhouette
#          (C) administrative district of each zone (for interpretation)
# =====================================================================
from sklearn.neighbors import BallTree
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ---------------- (A) Feed-restart artifact check ----------------
# Signature of a restart/backfill: almost ALL zones change value in the same hour.
# Normal median share unchanged = 0.46. Rule: unchanged share < 0.25 AND the city-wide anomaly
# is unusually negative (< 1st percentile of TRAIN hours). Spring Festival (high unchanged share) cannot match.
city_anom = anom.mean(axis=1)
thr_anom = city_anom[split_lab == "train"].quantile(0.01)
print("(A) FEED-RESTART CHECK")
print(f"  unchanged-share percentiles (1/5/50%): {unchanged_share.quantile([.01,.05,.5]).round(3).tolist()}")
low_share = (unchanged_share < 0.25)
low_share.iloc[0] = False                                  # first hour has no previous hour
restart = low_share & (city_anom < thr_anom)
print(f"  hours with unchanged share < 0.25: {int(low_share.sum())}")
print(f"  ...of which city anomaly < 1st pct ({thr_anom:.3f}): {int(restart.sum())}")
if restart.any():
    print("  flagged days:", sorted(set(restart[restart].index.strftime("%Y-%m-%d"))))
    print("  split of flagged hours:", split_lab[restart].value_counts().to_dict())
    print(f"  city mean rate on flagged hours {R[restart].mean(axis=1).mean():.3f} vs typical {R.mean(axis=1).median():.3f}")
    rate_clean.loc[restart, :] = np.nan
    occ_clean.loc[restart, :] = np.nan
    stuck.loc[restart, :] = True                            # treat as invalid everywhere downstream
    print(f"  -> masked {int(restart.sum())} hours for all zones (now total masked share {stuck.values.mean():.2%})")

# ---------------- (B) POI catchment documents ----------------
poi = pd.read_csv(f"{DATA_DIR}/poi.csv").dropna()
print("\n(B) POI categories:", poi["primary_types"].nunique())
print(poi["primary_types"].value_counts().to_string())

RADIUS_KM = 1.0
EARTH_R = 6371.0
tree = BallTree(np.radians(poi[["latitude", "longitude"]].values), metric="haversine")
st = inf[["station_id", "TAZID", "latitude", "longitude"]].copy()
idx_lists = tree.query_radius(np.radians(st[["latitude", "longitude"]].values), r=RADIUS_KM / EARTH_R)

cats = sorted(poi["primary_types"].unique())
cat_codes = pd.Categorical(poi["primary_types"], categories=cats).codes
counts = pd.DataFrame(0, index=ZONES, columns=cats, dtype=float)
zone_poi_sets = {z: set() for z in ZONES}
for (_, row), ids in zip(st.iterrows(), idx_lists):
    zone_poi_sets[int(row["TAZID"])].update(ids.tolist())   # union -> a POI is counted once per zone
for z, ids in zone_poi_sets.items():
    if ids:
        counts.loc[z] = np.bincount(cat_codes[list(ids)], minlength=len(cats))
print(f"\nPOIs per zone catchment: median {counts.sum(1).median():.0f}, min {counts.sum(1).min():.0f}, "
      f"zones with 0 POIs: {(counts.sum(1) == 0).sum()}")

# TF-IDF: highlights what is DISTINCTIVE about a zone, not what is common everywhere
tfidf = TfidfTransformer(sublinear_tf=True, norm="l2")
X_tfidf = tfidf.fit_transform(counts.values).toarray()

# ---------------- k-means with k chosen by silhouette ----------------
sil = {}
for k in range(3, 9):
    km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(X_tfidf)
    sil[k] = silhouette_score(X_tfidf, km.labels_)
print("\nSilhouette by k:", {k: round(v, 3) for k, v in sil.items()})
K_TYPES = max(sil, key=sil.get)
km = KMeans(n_clusters=K_TYPES, n_init=20, random_state=SEED).fit(X_tfidf)
zone_type_id = pd.Series(km.labels_, index=ZONES)

# Name each cluster by its most distinctive POI categories (centroid TF-IDF weights)
centroids = pd.DataFrame(km.cluster_centers_, columns=cats)
type_names = {}
for c in range(K_TYPES):
    top = centroids.loc[c].sort_values(ascending=False).index[:3].tolist()
    type_names[c] = f"T{c}: " + " / ".join(top)
zone_type = zone_type_id.map(type_names)

summary = pd.DataFrame({
    "n_zones": zone_type.value_counts(),
    "median_capacity": cap.groupby(zone_type).median(),
    "mean_rate_train": pd.Series(zone_mean, index=ZONES).groupby(zone_type).mean().round(3),
    "median_POIs": counts.sum(1).groupby(zone_type).median(),
    "masked_share": stuck.mean().groupby(zone_type).mean().round(3),
})
print(f"\nChosen k = {K_TYPES}")
print(summary.to_string())

# Peak hour per type (do different zone functions charge at different times?)
type_profile = profile.T.groupby(zone_type.values).mean().T
print("\nPeak / trough hour-of-day by zone type:")
for t in type_profile.columns:
    hd = type_profile[t].groupby(np.arange(168) % 24).mean()
    print(f"  {t:<60} peak {hd.idxmax():>2}:00 (rate {hd.max():.3f}) | trough {hd.idxmin():>2}:00 (rate {hd.min():.3f})")

# ---------------- (C) Administrative district (optional, needs geopandas) ----------------
zone_district = pd.Series("unknown", index=ZONES)
try:
    import geopandas as gpd
    from shapely.geometry import Point
    shp = gpd.read_file(f"{DATA_DIR}/SZ_districts/SZ_districts.shp")
    print("\nDistrict shapefile columns:", list(shp.columns), "| CRS:", shp.crs)
    if shp.crs is not None and shp.crs.to_epsg() != 4326:
        shp = shp.to_crs(epsg=4326)
    name_col = [c for c in shp.columns if c != "geometry"][0]
    pts = gpd.GeoDataFrame(index=ZONES, geometry=[Point(xy) for xy in zip(zone_info.lon, zone_info.lat)], crs="EPSG:4326")
    joined = gpd.sjoin(pts, shp[[name_col, "geometry"]], how="left", predicate="within")
    zone_district = joined[name_col].groupby(level=0).first().reindex(ZONES).fillna("unknown").astype(str)
    print("Zones per district:\n", zone_district.value_counts().to_string())
except Exception as e:
    print("\nDistrict join skipped:", e)

# ---------------- Figure: zone-type map + type profiles ----------------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
cmap = plt.get_cmap("tab10")
for c in range(K_TYPES):
    m = (zone_type_id == c).values
    ax[0].scatter(zone_info.lon[m], zone_info.lat[m], s=np.sqrt(cap[m]) * 3, color=cmap(c),
                  label=type_names[c][:45], edgecolor="k", lw=0.2)
ax[0].legend(fontsize=6.5, loc="lower right"); ax[0].set_title(f"POI-based zone types (TF-IDF + k-means, k={K_TYPES})")
ax[0].set_xlabel("lon"); ax[0].set_ylabel("lat")
for i, t in enumerate(type_profile.columns):
    ax[1].plot(range(168), type_profile[t].values, lw=1, color=cmap(int(t.split(":")[0][1:])), label=t[:45])
for dline in range(24, 168, 24): ax[1].axvline(dline, color="grey", lw=0.5)
ax[1].set_xticks(range(12, 168, 24)); ax[1].set_xticklabels(["Mon","Tue","Wed","Thu","Fri","Sat","Sun"])
ax[1].set_title("Mean hour-of-week occupancy rate by zone type (train)"); ax[1].legend(fontsize=6.5)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig_zone_types.png", bbox_inches="tight"); plt.show()

# ---------------- Save ----------------
zone_meta = pd.DataFrame({"zone_type": zone_type, "zone_type_id": zone_type_id,
                          "district": zone_district, "capacity": cap,
                          "n_poi_1km": counts.sum(1), "mean_rate_train": zone_mean})
zone_meta.to_csv(f"{RES_DIR}/zone_meta.csv")
clean.update(dict(occ_clean=occ_clean, rate_clean=rate_clean, stuck=stuck, restart_hours=restart))
with open(f"{WORK}/clean_data.pkl", "wb") as fh: pickle.dump(clean, fh)
with open(f"{WORK}/zone_meta.pkl", "wb") as fh: pickle.dump(dict(zone_meta=zone_meta, poi_counts=counts,
                                                                X_tfidf=X_tfidf, type_names=type_names), fh)
print("\nSaved zone_meta + updated clean_data.pkl")

# %% [markdown]
# ## 6B · Zone types from real zone polygons (location quotients + k-means)

# %%
# =====================================================================
# CELL 6B — Zone typing from REAL zone polygons
#   Why: with only 3 POI categories present in every zone, IDF is constant,
#   so TF-IDF collapses to plain proportions (a Ch.4 limitation we report).
#   We use the urban-analytics analogue of TF-IDF — the LOCATION QUOTIENT
#   (zone share / city share: "what is distinctive here") — plus POI density,
#   road density and distance to the CBD. All features are static (no leakage).
# =====================================================================
import geopandas as gpd
from sklearn.preprocessing import StandardScaler

# ---------- Inspect the shapefile properly ----------
shp = gpd.read_file(f"{DATA_DIR}/SZ_districts/SZ_districts.shp")
print(shp.drop(columns="geometry").head(3).to_string())
print("\nunique values -> TAZID:", shp["TAZID"].nunique(), "| ZONE:", shp["ZONE"].nunique())
print("ZONE value counts (top 12):\n", shp["ZONE"].value_counts().head(12).to_string())
shp["TAZID"] = shp["TAZID"].astype(int)
missing_poly = sorted(set(ZONES) - set(shp["TAZID"]))
print(f"\nOur 275 zones found in shapefile: {275 - len(missing_poly)} | missing: {missing_poly}")

# ---------- One polygon per TAZ, metric CRS (UTM 50N) for true areas ----------
shp_utm = shp.to_crs(epsg=32650)
taz = shp_utm.dissolve(by="TAZID", aggfunc={"LENG_ROAD": "sum", "ZONE": "first"})
taz["area_km2"] = taz.geometry.area / 1e6
taz = taz.reindex(ZONES)

# ---------- POIs inside each zone polygon ----------
poi_g = gpd.GeoDataFrame(poi[["primary_types"]],
                         geometry=gpd.points_from_xy(poi["longitude"], poi["latitude"]),
                         crs="EPSG:4326").to_crs(epsg=32650)
joined = gpd.sjoin(poi_g, taz[["geometry"]].dropna().reset_index(), predicate="within", how="inner")
cnt_poly = joined.groupby(["TAZID", "primary_types"]).size().unstack(fill_value=0).reindex(index=ZONES, columns=cats).fillna(0)
n_zero = int((cnt_poly.sum(1) == 0).sum())
print(f"POIs assigned to our zones: {int(cnt_poly.values.sum()):,} | zones with 0 POIs in polygon: {n_zero}")
# Fallback for zones without a polygon or POIs: use the 1-km station catchment counts from Cell 6
use_fallback = (cnt_poly.sum(1) == 0) | taz["area_km2"].isna()
cnt_final = cnt_poly.copy(); cnt_final.loc[use_fallback] = counts.loc[use_fallback]
area_final = taz["area_km2"].copy()
area_final[use_fallback] = np.pi * RADIUS_KM ** 2          # catchment area for fallback zones
print(f"Fallback (catchment) used for {int(use_fallback.sum())} zones")

# ---------- Urban features ----------
share = cnt_final.div(cnt_final.sum(1), axis=0)
city_share = cnt_final.sum(0) / cnt_final.values.sum()
LQ = share.div(city_share, axis=1)                          # location quotient (>1 = over-represented)
LQ.columns = ["LQ_" + c.split()[0] for c in LQ.columns]     # LQ_business / LQ_food / LQ_lifestyle

CBD = (22.5431, 114.0579)                                   # Futian CBD (lat, lon)
def hav_km(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = (np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 2 * 6371 * np.arcsin(np.sqrt(a))

feat = pd.DataFrame(index=ZONES)
feat["log_poi_density"]  = np.log1p(cnt_final.sum(1) / area_final)
feat["log_road_density"] = np.log1p((taz["LENG_ROAD"] / 1000) / taz["area_km2"])   # km per km2
feat["log_road_density"] = feat["log_road_density"].fillna(feat["log_road_density"].median())
feat["dist_cbd_km"]      = hav_km(zone_info.lat.values, zone_info.lon.values, *CBD)
feat = feat.join(LQ)
print("\nZone feature summary:\n", feat.describe().round(3).to_string())
print("\nFeature correlations:\n", feat.corr(method="spearman").round(2).to_string())

# ---------- k-means on standardized features; k by silhouette with min cluster size ----------
Xz = StandardScaler().fit_transform(feat.values)
MIN_CLUSTER = 15
res = {}
for k in range(3, 8):
    km_k = KMeans(n_clusters=k, n_init=50, random_state=SEED).fit(Xz)
    sizes = np.bincount(km_k.labels_)
    res[k] = (silhouette_score(Xz, km_k.labels_), sizes.min(), km_k)
    print(f"  k={k}: silhouette={res[k][0]:.3f}, smallest cluster={sizes.min()}")
valid_k = {k: v for k, v in res.items() if v[1] >= MIN_CLUSTER}
K_TYPES = max(valid_k, key=lambda k: valid_k[k][0])
km = valid_k[K_TYPES][2]
print(f"Chosen k = {K_TYPES} (best silhouette among solutions with every cluster >= {MIN_CLUSTER} zones)")

# ---------- Name clusters from centroid z-scores ----------
labels_hi_lo = {"log_poi_density": ("dense", "sparse"), "log_road_density": ("road-dense", "road-sparse"),
                "dist_cbd_km": ("peripheral", "central"), "LQ_business": ("business/residential", "low-bus/res"),
                "LQ_food": ("food-heavy", "food-light"), "LQ_lifestyle": ("services-heavy", "services-light")}
cent = pd.DataFrame(km.cluster_centers_, columns=feat.columns)
type_names = {}
for c in range(K_TYPES):
    top = cent.loc[c].abs().sort_values(ascending=False).index[:2]
    words = [labels_hi_lo[f][0] if cent.loc[c, f] > 0 else labels_hi_lo[f][1] for f in top]
    type_names[c] = f"T{c}: " + ", ".join(words)
zone_type_id = pd.Series(km.labels_, index=ZONES)
zone_type = zone_type_id.map(type_names)
print("\nCluster centroids (z-scores):\n", cent.rename(index=type_names).round(2).to_string())

# Simple, robust second grouping: urban intensity terciles by POI density
intensity = pd.qcut(feat["log_poi_density"], 3, labels=["low-density", "mid-density", "high-density"]).astype(str)

summary = pd.DataFrame({
    "n_zones": zone_type.value_counts(),
    "median_capacity": cap.groupby(zone_type).median(),
    "median_dist_cbd_km": feat["dist_cbd_km"].groupby(zone_type).median().round(1),
    "mean_rate_train": pd.Series(zone_mean, index=ZONES).groupby(zone_type).mean().round(3),
    "masked_share": stuck.mean().groupby(zone_type).mean().round(3),
})
print("\n", summary.to_string())
print("\nRate by urban intensity:", pd.Series(zone_mean, index=ZONES).groupby(intensity).mean().round(3).to_dict())

type_profile = profile.T.groupby(zone_type.values).mean().T
print("\nPeak / trough hour-of-day and daily amplitude by zone type:")
for t in type_profile.columns:
    hd = type_profile[t].groupby(np.arange(168) % 24).mean()
    print(f"  {t:<45} peak {hd.idxmax():>2}:00 | trough {hd.idxmin():>2}:00 | amplitude {hd.max()-hd.min():.3f}")

# ---------- District ----------
if 2 <= shp["ZONE"].nunique() <= 20:
    zone_district = taz["ZONE"].astype(str).fillna("unknown")
    print("\nZones per district (ZONE field):\n", zone_district.value_counts().to_string())
else:
    zone_district = pd.Series("n/a", index=ZONES)
    print("\nZONE field is not a district label (too many/few values) -> using CBD distance + types instead")

# ---------- Figure ----------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
taz_ll = taz.to_crs(epsg=4326)
cmap = plt.get_cmap("tab10")
for c in range(K_TYPES):
    sub = taz_ll[zone_type_id.reindex(taz_ll.index).values == c]
    sub.plot(ax=ax[0], color=cmap(c), edgecolor="k", linewidth=0.15, label=type_names[c])
ax[0].scatter(CBD[1], CBD[0], marker="*", s=150, color="red", zorder=5)
handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(c)) for c in range(K_TYPES)]
ax[0].legend(handles, [type_names[c] for c in range(K_TYPES)], fontsize=7, loc="lower right")
ax[0].set_title(f"Zone types (k-means on urban features, k={K_TYPES}); ★ = Futian CBD")
for t in type_profile.columns:
    ax[1].plot(range(168), type_profile[t].values, lw=1, color=cmap(int(t.split(":")[0][1:])), label=t)
for dline in range(24, 168, 24): ax[1].axvline(dline, color="grey", lw=0.5)
ax[1].set_xticks(range(12, 168, 24)); ax[1].set_xticklabels(["Mon","Tue","Wed","Thu","Fri","Sat","Sun"])
ax[1].set_title("Mean hour-of-week occupancy rate by zone type (train)"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig_zone_types.png", bbox_inches="tight"); plt.show()

# ---------- Save (overwrites Cell 6 zone_meta) ----------
zone_meta = pd.DataFrame({"zone_type": zone_type, "zone_type_id": zone_type_id, "intensity": intensity,
                          "district": zone_district, "capacity": cap, "mean_rate_train": zone_mean}).join(feat)
zone_meta.to_csv(f"{RES_DIR}/zone_meta.csv")
with open(f"{WORK}/zone_meta.pkl", "wb") as fh:
    pickle.dump(dict(zone_meta=zone_meta, poi_counts=cnt_final, type_names=type_names), fh)
print("\nSaved zone_meta.pkl") 

# %% [markdown]
# ## 7 · Neighbour sets (training data only) and out-of-sample information test

# %%
# =====================================================================
# CELL 7 — Neighbour sets (TRAIN data only) + out-of-sample information test
#   N1_geo     : k nearest zones by distance
#   N1_adj     : polygon-adjacent zones (variable size)
#   N2_pattern : top-k Pearson similarity of TRAIN hour-of-week profiles
#                (item-based kNN similarity, CP610 Ch.3)
#   N2_comove  : top-k correlation of TRAIN anomalies (co-movement of surprises)
#   N3_random  : k random zones, 5 seeds (control for "just more features")
# =====================================================================
from scipy.stats import wilcoxon

K = 5
RAND_SEEDS = [0, 1, 2, 3, 4]
idx_of = {z: i for i, z in enumerate(ZONES)}

def topk_from_score(S, k, larger_is_better=True):
    S = S.astype(float).copy()
    np.fill_diagonal(S, -np.inf if larger_is_better else np.inf)
    S = np.nan_to_num(S, nan=-np.inf if larger_is_better else np.inf)
    order = np.argsort(-S if larger_is_better else S, axis=1)
    return {i: order[i, :k].tolist() for i in range(N_Z)}

def build_neighbour_sets(k):
    sets = {}
    sets["N1_geo"] = topk_from_score(dist.values, k, larger_is_better=False)
    sets["N1_adj"] = {i: np.where(adj_sym.values[i] == 1)[0].tolist() for i in range(N_Z)}
    sets["N2_pattern"] = topk_from_score(prof_corr, k, larger_is_better=True)     # TRAIN profile
    sets["N2_comove"] = topk_from_score(anom_corr, k, larger_is_better=True)      # TRAIN anomalies
    for s in RAND_SEEDS:
        rng = np.random.default_rng(1000 + s)
        sets[f"N3_random_s{s}"] = {i: rng.choice([j for j in range(N_Z) if j != i], k, replace=False).tolist()
                                   for i in range(N_Z)}
    return sets

NB_SETS = build_neighbour_sets(K)

# ---------------- Descriptives & overlap (SQ2) ----------------
def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else np.nan

main_sets = ["N1_geo", "N1_adj", "N2_pattern", "N2_comove", "N3_random_s0"]
print("NEIGHBOUR-SET DESCRIPTIVES (k = %d)" % K)
desc = []
for s in main_sets:
    sizes = [len(NB_SETS[s][i]) for i in range(N_Z)]
    dmean = [dist.values[i, NB_SETS[s][i]].mean() / 1000 if NB_SETS[s][i] else np.nan for i in range(N_Z)]
    same_type = [np.mean(zone_type_id.values[NB_SETS[s][i]] == zone_type_id.values[i]) if NB_SETS[s][i] else np.nan
                 for i in range(N_Z)]
    prof_sim = [np.mean(prof_corr[i, NB_SETS[s][i]]) if NB_SETS[s][i] else np.nan for i in range(N_Z)]
    desc.append(dict(set=s, mean_size=np.mean(sizes), zones_empty=int(np.sum(np.array(sizes) == 0)),
                     median_dist_km=np.nanmedian(dmean), share_same_type=np.nanmean(same_type),
                     mean_profile_corr=np.nanmean(prof_sim)))
print(pd.DataFrame(desc).round(3).to_string(index=False))

print("\nPairwise Jaccard overlap (mean over zones):")
ov = pd.DataFrame(index=main_sets[:4], columns=main_sets[:4], dtype=float)
for a in main_sets[:4]:
    for b in main_sets[:4]:
        ov.loc[a, b] = np.nanmean([jaccard(NB_SETS[a][i], NB_SETS[b][i]) for i in range(N_Z)])
print(ov.round(3).to_string())

# ---------------- Neighbour-mean anomaly matrices ----------------
Aval = anom.values                                       # T x Z (NaN where masked)
def neighbour_mean(M, nb):
    out = np.full_like(M, np.nan)
    for i in range(N_Z):
        if nb[i]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                out[:, i] = np.nanmean(M[:, nb[i]], axis=1)
    return out
NB_ANOM = {s: neighbour_mean(Aval, NB_SETS[s]) for s in NB_SETS}

# ---------------- Out-of-sample incremental R^2 (fit TRAIN, score VAL) ----------------
sl = split_lab.values
def oos_delta_r2(h, nbm):
    """Per zone: R2_val[y ~ own + nbr] - R2_val[y ~ own], where y = anomaly(t+h)."""
    T = len(sl); deltas = np.full(N_Z, np.nan)
    t = np.arange(T - h)
    tr_rows = (sl[t] == "train") & (sl[t + h] == "train")
    va_rows = (sl[t] == "val") & (sl[t + h] == "val")
    for i in range(N_Z):
        y = Aval[t + h, i]; own = Aval[t, i]; nb = nbm[t, i]
        ok = ~np.isnan(y) & ~np.isnan(own) & ~np.isnan(nb)
        trm, vam = ok & tr_rows, ok & va_rows
        if trm.sum() < 200 or vam.sum() < 100: continue
        X1 = np.c_[np.ones(trm.sum()), own[trm]];             b1 = np.linalg.lstsq(X1, y[trm], rcond=None)[0]
        X2 = np.c_[np.ones(trm.sum()), own[trm], nb[trm]];    b2 = np.linalg.lstsq(X2, y[trm], rcond=None)[0]
        yv = y[vam]; sst = np.sum((yv - yv.mean()) ** 2)
        r2_1 = 1 - np.sum((yv - np.c_[np.ones(vam.sum()), own[vam]] @ b1) ** 2) / sst
        r2_2 = 1 - np.sum((yv - np.c_[np.ones(vam.sum()), own[vam], nb[vam]] @ b2) ** 2) / sst
        deltas[i] = r2_2 - r2_1
    return deltas

HORIZONS = [1, 3, 6]
rows, dR2 = [], {}
for h in HORIZONS:
    for s in ["N1_geo", "N1_adj", "N2_pattern", "N2_comove"]:
        dR2[(s, h)] = oos_delta_r2(h, NB_ANOM[s])
    dR2[("N3_random", h)] = np.nanmean([oos_delta_r2(h, NB_ANOM[f"N3_random_s{s}"]) for s in RAND_SEEDS], axis=0)
    for s in ["N1_geo", "N1_adj", "N2_pattern", "N2_comove", "N3_random"]:
        d = dR2[(s, h)]
        rows.append(dict(h=h, set=s, median_dR2=np.nanmedian(d), mean_dR2=np.nanmean(d),
                         share_zones_improved=np.nanmean(d > 0), n_zones=int(np.sum(~np.isnan(d)))))
info = pd.DataFrame(rows)
print("\nOUT-OF-SAMPLE INCREMENTAL R² OF NEIGHBOUR MEAN ANOMALY (fit train, score val)")
print(info.pivot(index="set", columns="h", values="median_dR2").round(4).rename(columns=lambda c: f"median ΔR² h={c}").to_string())
print(info.pivot(index="set", columns="h", values="share_zones_improved").round(3).rename(columns=lambda c: f"share improved h={c}").to_string())

# Paired Wilcoxon across zones (preliminary evidence, not the final test)
print("\nPaired Wilcoxon signed-rank across zones (two-sided):")
for h in HORIZONS:
    for a, b in [("N1_geo", "N3_random"), ("N2_pattern", "N3_random"), ("N2_pattern", "N1_geo"), ("N2_comove", "N1_geo")]:
        x, y = dR2[(a, h)], dR2[(b, h)]
        m = ~np.isnan(x) & ~np.isnan(y)
        stat, p = wilcoxon(x[m], y[m])
        print(f"  h={h}  {a:<11} vs {b:<10}: median diff={np.median(x[m]-y[m]):+.4f}, p={p:.2e}, n={m.sum()}")

# ---------------- Figure ----------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
taz_ll = taz.to_crs(epsg=4326)
ex_zone = ZONES[int(np.argmax([dist.values[i, NB_SETS["N2_pattern"][i]].mean() < 30000 for i in range(N_Z)]))]
ex_zone = 106 if 106 in ZONES else ex_zone
i0 = idx_of[ex_zone]
taz_ll.plot(ax=ax[0], color="whitesmoke", edgecolor="lightgrey", linewidth=0.2)
taz_ll.loc[[ZONES[j] for j in NB_SETS["N1_geo"][i0]]].plot(ax=ax[0], color="tab:blue", alpha=0.8)
taz_ll.loc[[ZONES[j] for j in NB_SETS["N2_pattern"][i0]]].plot(ax=ax[0], color="tab:orange", alpha=0.8)
taz_ll.loc[[ex_zone]].plot(ax=ax[0], color="red")
ax[0].legend([plt.Rectangle((0,0),1,1,color=c) for c in ["red","tab:blue","tab:orange"]],
             [f"zone {ex_zone}", "N1-geo (5 nearest)", "N2-pattern (5 most similar)"], fontsize=7, loc="lower right")
ax[0].set_title("Example: geographic vs usage-pattern neighbours")

for s, c in [("N1_geo","tab:blue"), ("N2_pattern","tab:orange"), ("N3_random_s0","grey"), ("N2_comove","tab:green")]:
    dd = [dist.values[i, NB_SETS[s][i]].mean()/1000 for i in range(N_Z)]
    ax[1].hist(dd, bins=30, alpha=0.5, color=c, label=s)
ax[1].set_xlabel("mean distance to neighbours (km)"); ax[1].set_ylabel("zones"); ax[1].legend(fontsize=7)
ax[1].set_title("Distance to neighbours by set")

piv = info.pivot(index="h", columns="set", values="median_dR2")
for s, c in [("N1_geo","tab:blue"), ("N1_adj","tab:cyan"), ("N2_pattern","tab:orange"),
             ("N2_comove","tab:green"), ("N3_random","grey")]:
    ax[2].plot(piv.index, piv[s], marker="o", color=c, label=s)
ax[2].axhline(0, color="k", lw=0.6); ax[2].set_xticks(HORIZONS); ax[2].set_xlabel("horizon h (hours)")
ax[2].set_ylabel("median out-of-sample ΔR²"); ax[2].set_title("Extra information from neighbours (val)")
ax[2].legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig_neighbour_sets.png", bbox_inches="tight"); plt.show()

# ---------------- Save ----------------
with open(f"{WORK}/neighbours.pkl", "wb") as fh:
    pickle.dump(dict(NB_SETS=NB_SETS, K=K, RAND_SEEDS=RAND_SEEDS, info=info, dR2=dR2), fh)
info.to_csv(f"{RES_DIR}/neighbour_info_oos.csv", index=False)
print("\nSaved neighbours.pkl") 

# %% [markdown]
# ## 8 · High-utilization definition, leakage-safe features and automated leakage test

# %%
# =====================================================================
# CELL 8 — High-utilization definition + leakage-safe feature builder
#          + automated temporal-leakage unit test (CP610 Ch.1)
# =====================================================================
R_full = rate_clean.values.astype(np.float32)               # T x Z, NaN = masked
TIMES = rate_clean.index
T = len(TIMES)
SPL = split_lab.values
TR = SPL == "train"
HOW = (TIMES.dayofweek * 24 + TIMES.hour).values

# ---------- TRAIN-only zone profile & thresholds ----------
PROF = (pd.DataFrame(R_full[TR]).groupby(HOW[TR]).mean()
        .reindex(range(168)).interpolate(limit_direction="both").values.astype(np.float32))   # 168 x Z
HU_Q = 0.90
HU_THR = np.nanquantile(R_full[TR], HU_Q, axis=0).astype(np.float32)                         # per-zone threshold
HU_ABS = 0.80
print(f"Zone-relative high-utilization threshold (train q{int(HU_Q*100)}): "
      f"min {HU_THR.min():.3f} | median {np.median(HU_THR):.3f} | max {HU_THR.max():.3f}")

# ---------- Static zone features ----------
STATIC = pd.DataFrame({
    "log_cap": np.log(cap.values),
    "dist_cbd": zone_meta["dist_cbd_km"].values,
    "zone_type_id": zone_meta["zone_type_id"].values,
    "mean_rate_train": np.nanmean(R_full[TR], axis=0),
}, index=ZONES).astype(np.float32)

E_PRICE = e_price[ZONES].values.astype(np.float32)
S_PRICE = s_price[ZONES].values.astype(np.float32)
HOLI = is_holiday.values.astype(np.float32)

# ---------- helpers ----------
def lag(M, k):
    """value at t-k (k>0 = past, k<0 = future)."""
    if k == 0: return M.copy()
    out = np.full_like(M, np.nan)
    if k > 0: out[k:] = M[:-k]
    else:     out[:k] = M[-k:]
    return out

def roll_mean(M, w):
    return pd.DataFrame(M).rolling(w, min_periods=1).mean().values.astype(np.float32)

def nb_agg(M, nb, how="mean"):
    out = np.full_like(M, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for i in range(M.shape[1]):
            if nb[i]:
                sub = M[:, nb[i]]
                out[:, i] = np.nanmean(sub, axis=1) if how == "mean" else np.nanmax(sub, axis=1)
    return out

def as_col(M):                    # T x Z -> long vector (row order: t-major, zone-minor)
    return M.reshape(-1)

def tile_time(v):                 # length-T vector -> T x Z
    return np.repeat(v[:, None], N_Z, axis=1).astype(np.float32)

def tile_zone(v):                 # length-Z vector -> T x Z
    return np.repeat(v[None, :], T, axis=0).astype(np.float32)

BASE_FEATS = ["r_lag0", "r_lag1", "r_lag2", "r_lag3", "r_tgt_lag24", "r_tgt_lag168",
              "r_roll6", "r_roll24", "anom_lag0", "anom_roll3", "prof_tgt",
              "tgt_hour", "tgt_dow", "tgt_weekend", "tgt_holiday",
              "e_price", "s_price", "log_cap", "dist_cbd", "zone_type_id", "mean_rate_train"]
NB_FEATS = ["nb_r_lag0", "nb_r_lag1", "nb_a_lag0", "nb_a_roll3", "nb_max_lag0", "nb_r_tgt_lag24"]
CAT_FEATS = ["zone_type_id"]

def feature_mats(Rm, h, nb=None):
    """All feature matrices (T x Z) for horizon h, computed from Rm using only info at time <= t
       (plus calendar/profile of the target hour, which are known in advance)."""
    A = Rm - PROF[HOW]                                     # anomaly vs TRAIN profile
    tgt_idx = np.clip(np.arange(T) + h, 0, T - 1)
    tgt_time = TIMES[tgt_idx]
    F = {
        "r_lag0": Rm, "r_lag1": lag(Rm, 1), "r_lag2": lag(Rm, 2), "r_lag3": lag(Rm, 3),
        "r_tgt_lag24": lag(Rm, 24 - h), "r_tgt_lag168": lag(Rm, 168 - h),
        "r_roll6": roll_mean(Rm, 6), "r_roll24": roll_mean(Rm, 24),
        "anom_lag0": A, "anom_roll3": roll_mean(A, 3),
        "prof_tgt": PROF[HOW[tgt_idx]],
        "tgt_hour": tile_time(tgt_time.hour.values), "tgt_dow": tile_time(tgt_time.dayofweek.values),
        "tgt_weekend": tile_time((tgt_time.dayofweek.values >= 5).astype(float)),
        "tgt_holiday": tile_time(HOLI[tgt_idx]),
        "e_price": E_PRICE, "s_price": S_PRICE,
        **{c: tile_zone(STATIC[c].values) for c in ["log_cap", "dist_cbd", "zone_type_id", "mean_rate_train"]},
    }
    if nb is not None:
        NBR, NBA, NBM = nb_agg(Rm, nb, "mean"), nb_agg(A, nb, "mean"), nb_agg(Rm, nb, "max")
        F.update({"nb_r_lag0": NBR, "nb_r_lag1": lag(NBR, 1), "nb_a_lag0": NBA,
                  "nb_a_roll3": roll_mean(NBA, 3), "nb_max_lag0": NBM, "nb_r_tgt_lag24": lag(NBR, 24 - h)})
    return F

# ---------- Row eligibility per horizon (same rows for EVERY model -> fair comparison) ----------
def row_meta(h):
    t = np.arange(T)
    ok_t = t + h < T
    ti = np.clip(t + h, 0, T - 1)
    same_split = (SPL == SPL[ti]) & (SPL != "gap") & ok_t
    Y = lag(R_full, -h)
    keep = tile_time(same_split.astype(float)).astype(bool) & ~np.isnan(Y) & ~np.isnan(R_full)
    meta = pd.DataFrame({
        "t_idx": as_col(tile_time(t.astype(float))).astype(int),
        "z_idx": as_col(tile_zone(np.arange(N_Z).astype(float))).astype(int),
        "y": as_col(Y),
    })
    meta["split"] = SPL[meta["t_idx"].values]
    meta["tgt_time"] = TIMES[np.clip(meta["t_idx"].values + h, 0, T - 1)]
    meta["hu"] = meta["y"].values >= HU_THR[meta["z_idx"].values]          # zone-relative
    meta["hu_abs"] = meta["y"].values >= HU_ABS                            # absolute (secondary)
    return meta[as_col(keep)].reset_index(drop=True), as_col(keep)

_NB_CACHE = {}
def make_dataset(h, nb_name=None):
    meta, keep = row_meta(h)
    nb = NB_SETS[nb_name] if nb_name else None
    F = feature_mats(R_full, h, nb)
    cols = BASE_FEATS + (NB_FEATS if nb is not None else [])
    X = pd.DataFrame({c: as_col(F[c])[keep] for c in cols}).astype(np.float32)
    return X, meta

# =====================================================================
# Leakage unit test: scramble the FUTURE after t0 -> features at t <= t0 must not change
# =====================================================================
def leakage_test(h, nb_name):
    rng = np.random.default_rng(SEED)
    t0 = int(np.where(SPL == "test")[0][200])
    R_mod = R_full.copy()
    R_mod[t0 + 1:] = rng.uniform(0, 1, size=R_mod[t0 + 1:].shape).astype(np.float32)
    nb = NB_SETS[nb_name]
    F0, F1 = feature_mats(R_full, h, nb), feature_mats(R_mod, h, nb)
    bad = []
    for c in BASE_FEATS + NB_FEATS:
        a, b = F0[c][:t0 + 1], F1[c][:t0 + 1]
        if not np.allclose(np.nan_to_num(a, nan=-9), np.nan_to_num(b, nan=-9)):
            bad.append(c)
    return bad

print("\nTEMPORAL-LEAKAGE UNIT TEST (scramble all values after t0; features at t<=t0 must be identical)")
for h in [1, 3, 6]:
    for s in ["N1_geo", "N2_pattern"]:
        bad = leakage_test(h, s)
        print(f"  h={h} {s:<11}: {'PASS' if not bad else 'FAIL -> ' + str(bad)}")

# ---------- Sanity checks on one dataset ----------
X1, M1 = make_dataset(1, "N1_geo")
i = 12345
t_i, z_i = M1.loc[i, "t_idx"], M1.loc[i, "z_idx"]
assert np.isclose(X1.loc[i, "r_lag0"], R_full[t_i, z_i]), "r_lag0 misaligned"
assert np.isclose(M1.loc[i, "y"], R_full[t_i + 1, z_i]), "target misaligned"
nb_vals = R_full[t_i, NB_SETS["N1_geo"][z_i]]
assert np.isclose(X1.loc[i, "nb_r_lag0"], np.nanmean(nb_vals)), "neighbour mean misaligned"
print("\nAlignment asserts: PASS (lag0, target, neighbour mean)")

# ---------- Dataset summary ----------
print(f"\nDataset h=1 with neighbours: X shape {X1.shape}")
summ = M1.groupby("split").agg(rows=("y", "size"), hu_share=("hu", "mean"), hu_abs_share=("hu_abs", "mean"),
                               mean_y=("y", "mean"))
print(summ.round(4).to_string())
nan_share = X1.isna().mean().sort_values(ascending=False)
print("\nFeature NaN share (top 8):\n", nan_share.head(8).round(4).to_string())

hu_by_type = M1[M1.split == "train"].assign(zt=zone_meta["zone_type"].values[M1[M1.split == "train"].z_idx]) \
                                    .groupby("zt")["hu"].mean().round(3)
print("\nHigh-utilization share by zone type (train):\n", hu_by_type.to_string())
hu_hour = M1[M1.split == "train"].groupby(M1[M1.split == "train"].tgt_time.dt.hour)["hu"].mean()
print("\nHigh-utilization share by target hour (train), top 5:\n", hu_hour.sort_values(ascending=False).head(5).round(3).to_string())
del X1, M1

# %% [markdown]
# ## 9 · Baselines (validation)

# %%
# =====================================================================
# CELL 9 — Baselines on VALIDATION (test is touched once, at the very end)
#   B1 persistence | B2 hour-of-week mean (train) | B3 seasonal naive 24h
#   B4 seasonal naive 168h | B5 routine + phi_h * current anomaly (phi fit on train)
# =====================================================================

# ---------- Shared evaluation helpers (re-used by every later cell) ----------
def metrics(y, p):
    e = p - y
    return dict(MAE=float(np.mean(np.abs(e))), RMSE=float(np.sqrt(np.mean(e ** 2))),
                bias=float(np.mean(e)), n=int(len(y)))

def evaluate(pred, meta, mask=None, tag=""):
    """Pooled metrics overall / high-util / normal, plus zone-averaged MAE (each zone weighted equally)."""
    m = np.ones(len(meta), bool) if mask is None else mask
    y, p, hu, z = meta["y"].values[m], np.asarray(pred)[m], meta["hu"].values[m], meta["z_idx"].values[m]
    out = {"model": tag}
    for name, sel in [("all", np.ones_like(hu)), ("HU", hu), ("normal", ~hu)]:
        r = metrics(y[sel], p[sel])
        out[f"MAE_{name}"], out[f"RMSE_{name}"] = r["MAE"], r["RMSE"]
    out["bias_HU"] = metrics(y[hu], p[hu])["bias"]
    zone_mae = pd.Series(np.abs(p - y)).groupby(z).mean()
    out["MAE_zone_avg"] = float(zone_mae.mean())
    out["n"] = int(m.sum()); out["n_HU"] = int(hu.sum())
    return out

def per_zone_abs_err(pred, meta, mask):
    return pd.Series(np.abs(np.asarray(pred)[mask] - meta["y"].values[mask])).groupby(meta["z_idx"].values[mask]).mean()

# ---------- Baselines ----------
def baseline_preds(X, meta, h):
    P = {}
    P["B1_persistence"] = X["r_lag0"].values
    P["B2_how_mean"] = X["prof_tgt"].values
    P["B3_seasonal_24h"] = np.where(np.isnan(X["r_tgt_lag24"]), X["prof_tgt"], X["r_tgt_lag24"])
    P["B4_seasonal_168h"] = np.where(np.isnan(X["r_tgt_lag168"]), X["prof_tgt"], X["r_tgt_lag168"])
    # B5: y - prof = phi_h * anomaly_now  (one global phi per horizon, least squares on TRAIN)
    tr = (meta["split"] == "train").values
    a, r = X["anom_lag0"].values[tr], (meta["y"].values - X["prof_tgt"].values)[tr]
    phi = float(np.dot(a, r) / np.dot(a, a))
    P["B5_routine_plus_anom"] = X["prof_tgt"].values + phi * X["anom_lag0"].values
    return {k: np.clip(v, 0, 1) for k, v in P.items()}, phi

BASE_RESULTS, BASE_VAL_PRED = [], {}
for h in HORIZONS:
    Xh, Mh = make_dataset(h, None)
    preds, phi = baseline_preds(Xh, Mh, h)
    va = (Mh["split"] == "val").values
    print(f"h={h}: phi_h (anomaly persistence) = {phi:.3f} | val rows = {va.sum():,} | val HU rows = {Mh['hu'][va].sum():,}")
    for name, p in preds.items():
        res = evaluate(p, Mh, va, tag=name); res["h"] = h
        BASE_RESULTS.append(res)
        BASE_VAL_PRED[(name, h)] = p[va]
    BASE_VAL_PRED[("meta", h)] = Mh[va].reset_index(drop=True)
    del Xh

base_df = pd.DataFrame(BASE_RESULTS)
cols = ["h", "model", "MAE_all", "RMSE_all", "MAE_HU", "RMSE_HU", "MAE_normal", "bias_HU", "MAE_zone_avg"]
print("\nVALIDATION RESULTS — BASELINES (rate units; ×100 = percentage points)")
for h in HORIZONS:
    print(f"\n--- horizon h = {h} ---")
    print(base_df[base_df.h == h][cols].sort_values("MAE_all").round(4).to_string(index=False))

# Best baseline per horizon = the bar LightGBM must beat
best_base = base_df.loc[base_df.groupby("h")["MAE_all"].idxmin(), ["h", "model", "MAE_all", "MAE_HU"]]
print("\nBest baseline per horizon (by overall MAE):\n", best_base.round(4).to_string(index=False))

# ---------- Figure: baseline MAE by horizon, overall vs high-utilization ----------
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=False)
for name in base_df["model"].unique():
    d = base_df[base_df.model == name].sort_values("h")
    ax[0].plot(d.h, d.MAE_all * 100, marker="o", label=name)
    ax[1].plot(d.h, d.MAE_HU * 100, marker="o", label=name)
for a, t in zip(ax, ["All validation hours", "High-utilization hours"]):
    a.set_xticks(HORIZONS); a.set_xlabel("horizon h (hours)"); a.set_ylabel("MAE (percentage points)"); a.set_title(t)
ax[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig_baselines_val.png", bbox_inches="tight"); plt.show()

base_df.to_csv(f"{RES_DIR}/baselines_val.csv", index=False) 

# %% [markdown]
# ## 10 · Hyper-parameter search on validation (no-neighbour model only), then freeze

# %%
# =====================================================================
# CELL 10 — Hyperparameter search on VALIDATION ONLY (CP610 Ch.1 step 4)
#   * tuned once, on the NO-NEIGHBOUR model (N0) at h=3 -> no tuning in
#     favour of any neighbour set
#   * loss function (l2 / l1 / huber) is part of the search
#   * winning params FROZEN for all horizons and all neighbour sets;
#     only the number of trees is set per horizon (early stopping, N0)
# =====================================================================
import time

N_TRIALS = 50
LR = 0.05
MAX_ROUNDS = 3000
ES_ROUNDS = 100

def lgb_params(cfg, seed=SEED):
    p = dict(cfg)
    if p["objective"] == "huber":
        p["alpha"] = 0.1                          # Huber transition point on the 0-1 rate scale
    p.update(dict(learning_rate=LR, metric="l1", verbosity=-1, seed=seed, bagging_seed=seed,
                  feature_fraction_seed=seed, data_random_seed=seed, deterministic=True,
                  force_row_wise=True, num_threads=os.cpu_count(), bagging_freq=1))
    return p

def lgb_fit(Xtr, ytr, cfg, Xva=None, yva=None, num_round=MAX_ROUNDS, seed=SEED):
    cats = [c for c in CAT_FEATS if c in Xtr.columns]
    dtr = lgb.Dataset(Xtr, ytr, categorical_feature=cats, free_raw_data=False)
    if Xva is not None:
        dva = lgb.Dataset(Xva, yva, reference=dtr, categorical_feature=cats)
        return lgb.train(lgb_params(cfg, seed), dtr, num_round, valid_sets=[dva],
                         callbacks=[lgb.early_stopping(ES_ROUNDS, verbose=False)])
    return lgb.train(lgb_params(cfg, seed), dtr, num_round)

def predict(model, X, num_iteration=None):
    return np.clip(model.predict(X, num_iteration=num_iteration), 0, 1)

# ---------- Search space ----------
SPACE = dict(num_leaves=[31, 63, 127, 255], min_data_in_leaf=[50, 100, 200, 500],
             feature_fraction=[0.6, 0.8, 1.0], bagging_fraction=[0.7, 0.8, 1.0],
             lambda_l2=[0.0, 1.0, 10.0], objective=["l2", "l1", "huber"])
rng = np.random.default_rng(SEED)
trials, seen = [], set()
while len(trials) < N_TRIALS:
    cfg = {k: (v[rng.integers(len(v))].item() if hasattr(v[0], "item") else v[rng.integers(len(v))])
           for k, v in SPACE.items()}
    key = tuple(sorted(cfg.items()))
    if key not in seen:
        seen.add(key); trials.append(cfg)

# ---------- Data for tuning (h = 3, N0) ----------
H_TUNE = 3
X3, M3 = make_dataset(H_TUNE, None)
tr3, va3 = (M3["split"] == "train").values, (M3["split"] == "val").values
print(f"Tuning data h={H_TUNE}: train {tr3.sum():,} rows, val {va3.sum():,} rows, {X3.shape[1]} features\n")

log = []
t_start = time.time()
for k, cfg in enumerate(trials):
    t0 = time.time()
    m = lgb_fit(X3[tr3], M3["y"][tr3], cfg, X3[va3], M3["y"][va3])
    p = predict(m, X3[va3], m.best_iteration)
    r = evaluate(p, M3[va3].reset_index(drop=True), tag=f"trial{k}")
    log.append({**cfg, "best_iter": m.best_iteration, "MAE_all": r["MAE_all"], "RMSE_all": r["RMSE_all"],
                "MAE_HU": r["MAE_HU"], "MAE_zone_avg": r["MAE_zone_avg"], "sec": round(time.time() - t0, 1)})
    print(f"[{k+1:>2}/{N_TRIALS}] {cfg['objective']:<5} leaves={cfg['num_leaves']:<3} minleaf={cfg['min_data_in_leaf']:<3} "
          f"ff={cfg['feature_fraction']} bf={cfg['bagging_fraction']} l2={cfg['lambda_l2']:<4} -> "
          f"MAE={r['MAE_all']:.4f} HU={r['MAE_HU']:.4f} iters={m.best_iteration} ({time.time()-t0:.0f}s)")
print(f"\nTotal search time: {(time.time()-t_start)/60:.1f} min")

log_df = pd.DataFrame(log).sort_values("MAE_all").reset_index(drop=True)
log_df.to_csv(f"{RES_DIR}/hparam_search_log.csv", index=False)
print("\nTop 5 configurations (val MAE, h=3, N0):")
print(log_df.head(5).round(4).to_string(index=False))
print("\nMean val MAE by objective:\n", log_df.groupby("objective")[["MAE_all", "RMSE_all", "MAE_HU"]].mean().round(4).to_string())

BEST_CFG = {k: log_df.loc[0, k] for k in SPACE}
for k in ["num_leaves", "min_data_in_leaf"]: BEST_CFG[k] = int(BEST_CFG[k])
for k in ["feature_fraction", "bagging_fraction", "lambda_l2"]: BEST_CFG[k] = float(BEST_CFG[k])
print("\nFROZEN hyperparameters:", BEST_CFG)
del X3

# ---------- Number of trees per horizon (early stopping with N0 on val), then frozen ----------
BEST_ITERS, N0_VAL = {}, []
for h in HORIZONS:
    Xh, Mh = make_dataset(h, None)
    tr, va = (Mh["split"] == "train").values, (Mh["split"] == "val").values
    m = lgb_fit(Xh[tr], Mh["y"][tr], BEST_CFG, Xh[va], Mh["y"][va])
    BEST_ITERS[h] = int(m.best_iteration)
    p = predict(m, Xh[va], m.best_iteration)
    r = evaluate(p, Mh[va].reset_index(drop=True), tag="N0_LightGBM"); r["h"] = h
    N0_VAL.append(r)
    imp = pd.Series(m.feature_importance("gain"), index=Xh.columns)
    print(f"\nh={h}: best_iter={BEST_ITERS[h]} | top features by gain share:")
    print((imp / imp.sum()).sort_values(ascending=False).head(8).round(3).to_string())
    del Xh

# ---------- N0 vs best baseline on validation ----------
n0_df = pd.DataFrame(N0_VAL)
comp = n0_df[["h", "MAE_all", "RMSE_all", "MAE_HU", "bias_HU", "MAE_zone_avg"]].merge(
    base_df.loc[base_df.groupby("h")["MAE_all"].idxmin(), ["h", "model", "MAE_all", "MAE_HU"]]
    .rename(columns={"model": "best_baseline", "MAE_all": "base_MAE_all", "MAE_HU": "base_MAE_HU"}), on="h")
comp["gain_vs_base_%"] = 100 * (1 - comp["MAE_all"] / comp["base_MAE_all"])
comp["gain_HU_vs_base_%"] = 100 * (1 - comp["MAE_HU"] / comp["base_MAE_HU"])
print("\nVALIDATION: N0 LightGBM vs best baseline")
print(comp.round(4).to_string(index=False))

with open(f"{WORK}/tuning.pkl", "wb") as fh:
    pickle.dump(dict(BEST_CFG=BEST_CFG, BEST_ITERS=BEST_ITERS, log_df=log_df, n0_val=n0_df), fh)
print("\nSaved tuning.pkl  |  BEST_ITERS:", BEST_ITERS)

# %% [markdown]
# ## 11 · Main controlled experiment — test set used once

# %%
# =====================================================================
# CELL 11 — MAIN CONTROLLED EXPERIMENT (test set used ONCE)
#   Fixed model (frozen hyperparams + frozen n_trees per horizon), trained on
#   TRAIN+VAL; only the neighbour set changes. Resumable checkpoints.
# =====================================================================
import time, glob
CKPT = f"{WORK}/ckpt"; os.makedirs(CKPT, exist_ok=True)

MAIN_VARIANTS = ["N0", "N1_geo", "N2_pattern"]
MAIN_SEEDS = [0, 1, 2, 3, 4]
SECONDARY = ["N1_adj", "N2_comove"]
RANDOMS = [f"N3_random_s{s}" for s in RAND_SEEDS]
H_ORDER = [6, 3, 1]

PLAN = []
for h in H_ORDER:
    for v in MAIN_VARIANTS + SECONDARY + RANDOMS:      # first pass: seed 0 of everything
        PLAN.append((h, v, 0))
    for s in MAIN_SEEDS[1:]:                           # then extra seeds for the main variants
        for v in MAIN_VARIANTS:
            PLAN.append((h, v, s))

def ck_path(h, v, s): return f"{CKPT}/h{h}_{v}_s{s}.npy"

def nb_feature_frame(h, nb_name, keep):
    nb = NB_SETS[nb_name]
    A = R_full - PROF[HOW]
    NBR, NBA, NBM = nb_agg(R_full, nb, "mean"), nb_agg(A, nb, "mean"), nb_agg(R_full, nb, "max")
    F = {"nb_r_lag0": NBR, "nb_r_lag1": lag(NBR, 1), "nb_a_lag0": NBA,
         "nb_a_roll3": roll_mean(NBA, 3), "nb_max_lag0": NBM, "nb_r_tgt_lag24": lag(NBR, 24 - h)}
    return pd.DataFrame({c: as_col(F[c])[keep] for c in NB_FEATS}).astype(np.float32)

todo = [p for p in PLAN if not os.path.exists(ck_path(*p))]
print(f"Planned fits: {len(PLAN)} | already done: {len(PLAN) - len(todo)} | to run: {len(todo)}")

IMPORTANCE = {}
imp_file = f"{CKPT}/importance.json"
if os.path.exists(imp_file):
    IMPORTANCE = {tuple(k.split("|")): v for k, v in json.load(open(imp_file)).items()}

t_all = time.time(); done_now = 0
for h in H_ORDER:
    todo_h = [p for p in todo if p[0] == h]
    meta_file = f"{CKPT}/meta_test_h{h}.pkl"
    if not todo_h and os.path.exists(meta_file):
        continue
    # ---- build base features once per horizon ----
    meta_h, keep_h = row_meta(h)
    Fb = feature_mats(R_full, h, None)
    Xb = pd.DataFrame({c: as_col(Fb[c])[keep_h] for c in BASE_FEATS}).astype(np.float32); del Fb
    tv = meta_h["split"].isin(["train", "val"]).values
    te = (meta_h["split"] == "test").values
    meta_h[te].reset_index(drop=True).to_pickle(meta_file)
    print(f"\n=== h={h}: train+val rows {tv.sum():,} | test rows {te.sum():,} | n_trees={BEST_ITERS[h]} ===")
    nb_cache = {}
    for (_, v, s) in todo_h:
        t0 = time.time()
        if v == "N0":
            X = Xb
        else:
            if v not in nb_cache:
                nb_cache[v] = nb_feature_frame(h, v, keep_h)
            X = pd.concat([Xb, nb_cache[v]], axis=1)
        model = lgb_fit(X[tv], meta_h["y"].values[tv], BEST_CFG, num_round=BEST_ITERS[h], seed=s)
        p = predict(model, X[te])
        np.save(ck_path(h, v, s), p.astype(np.float32))
        gain = pd.Series(model.feature_importance("gain"), index=X.columns)
        IMPORTANCE[(str(h), v, str(s))] = float(gain[[c for c in NB_FEATS if c in gain.index]].sum() / gain.sum())
        json.dump({"|".join(k): val for k, val in IMPORTANCE.items()}, open(imp_file, "w"))
        r = evaluate(p, meta_h[te].reset_index(drop=True))
        done_now += 1
        el = time.time() - t_all
        print(f"  [{done_now}/{len(todo)}] h={h} {v:<14} seed={s}: MAE={r['MAE_all']:.5f} HU={r['MAE_HU']:.5f} "
              f"nb_gain={IMPORTANCE[(str(h), v, str(s))]:.3f} ({time.time()-t0:.0f}s, elapsed {el/60:.1f} min)")
        del model
    del Xb, nb_cache

print(f"\nAll fits complete. Session time: {(time.time()-t_all)/60:.1f} min")

# =====================================================================
#                      ASSEMBLE TEST RESULTS
# =====================================================================
rows, TEST_PRED = [], {}
for h in HORIZONS:
    meta_te = pd.read_pickle(f"{CKPT}/meta_test_h{h}.pkl")
    TEST_PRED[("meta", h)] = meta_te
    # baselines on test (computed once, here)
    Xh, Mh = make_dataset(h, None)
    te = (Mh["split"] == "test").values
    bp, _ = baseline_preds(Xh, Mh, h)
    for name, p in bp.items():
        r = evaluate(p[te], meta_te, tag=name); r.update(h=h, variant=name, seed=0, family="baseline")
        rows.append(r); TEST_PRED[(name, h, 0)] = p[te]
    del Xh, Mh
    for (hh, v, s) in PLAN:
        if hh != h: continue
        p = np.load(ck_path(h, v, s))
        r = evaluate(p, meta_te, tag=v); r.update(h=h, variant=v, seed=s, family="lgbm",
                                                  nb_gain=IMPORTANCE.get((str(h), v, str(s)), 0.0))
        rows.append(r); TEST_PRED[(v, h, s)] = p
res = pd.DataFrame(rows)
res["group"] = res["variant"].where(~res["variant"].str.startswith("N3_random"), "N3_random")
res.to_csv(f"{RES_DIR}/test_results_all_fits.csv", index=False)

order = ["B1_persistence", "B2_how_mean", "B3_seasonal_24h", "B4_seasonal_168h", "B5_routine_plus_anom",
         "N0", "N1_geo", "N1_adj", "N2_pattern", "N2_comove", "N3_random"]
agg = (res.groupby(["h", "group"])
          .agg(n_runs=("MAE_all", "size"),
               MAE_all=("MAE_all", "mean"), MAE_all_sd=("MAE_all", "std"),
               MAE_HU=("MAE_HU", "mean"), MAE_HU_sd=("MAE_HU", "std"),
               MAE_normal=("MAE_normal", "mean"), RMSE_all=("RMSE_all", "mean"),
               bias_HU=("bias_HU", "mean"), MAE_zone_avg=("MAE_zone_avg", "mean"),
               nb_gain=("nb_gain", "mean"))
          .reset_index())
n0 = agg[agg.group == "N0"].set_index("h")
agg["dMAE_vs_N0_%"] = agg.apply(lambda r: 100 * (r.MAE_all / n0.loc[r.h, "MAE_all"] - 1), axis=1)
agg["dMAE_HU_vs_N0_%"] = agg.apply(lambda r: 100 * (r.MAE_HU / n0.loc[r.h, "MAE_HU"] - 1), axis=1)
agg["group"] = pd.Categorical(agg["group"], order, ordered=True)
agg = agg.sort_values(["h", "group"])
agg.to_csv(f"{RES_DIR}/test_results_summary.csv", index=False)

show = ["group", "n_runs", "MAE_all", "MAE_all_sd", "MAE_HU", "MAE_HU_sd", "MAE_normal",
        "bias_HU", "MAE_zone_avg", "dMAE_vs_N0_%", "dMAE_HU_vs_N0_%", "nb_gain"]
print("\nTEST RESULTS (mean over seeds / random sets; negative Δ = better than N0)")
for h in HORIZONS:
    print(f"\n--- horizon h = {h} ---")
    print(agg[agg.h == h][show].round(5).to_string(index=False))

with open(f"{WORK}/test_preds.pkl", "wb") as fh:
    pickle.dump(dict(TEST_PRED=TEST_PRED, res=res, agg=agg, PLAN=PLAN), fh)
print("\nSaved test_preds.pkl") 

# %% [markdown]
# ## 12 · Statistical significance (Wilcoxon, Holm, day-block bootstrap)

# %%
# =====================================================================
# CELL 12 — Statistical significance on TEST (CP610 Ch.1 step 7)
#   (1) paired Wilcoxon across zones + rank-biserial effect size + Holm
#   (2) day-block bootstrap 95% CI of pooled ΔMAE (respects autocorrelation)
#   (3) H3: is the relative gain larger in HU hours than in normal hours?
#   Sign convention: Δ = variant − reference; NEGATIVE = variant is better.
# =====================================================================
from scipy.stats import rankdata

MIN_ROWS_ALL, MIN_ROWS_HU = 168, 24
N_BOOT = 2000

def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p)
    adj = np.empty(m); running = 0
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i]); adj[i] = min(1.0, running)
    return adj

def rank_biserial(d):
    d = d[d != 0]
    if len(d) == 0: return 0.0
    r = rankdata(np.abs(d))
    return (r[d > 0].sum() - r[d < 0].sum()) / r.sum()

def runs_of(group, h):
    if group == "N3_random":
        return [(f"N3_random_s{s}", h, 0) for s in RAND_SEEDS]
    return [k for k in TEST_PRED if isinstance(k, tuple) and len(k) == 3 and k[0] == group and k[1] == h]

def zone_mae(group, h, mask):
    meta = TEST_PRED[("meta", h)]
    z = meta["z_idx"].values[mask]
    per_run = [pd.Series(np.abs(TEST_PRED[k][mask] - meta["y"].values[mask])).groupby(z).mean() for k in runs_of(group, h)]
    return pd.concat(per_run, axis=1).mean(axis=1)

def day_sums(group, h, mask):
    meta = TEST_PRED[("meta", h)]
    day = meta["tgt_time"].dt.normalize().values[mask]
    s = np.mean([pd.Series(np.abs(TEST_PRED[k][mask] - meta["y"].values[mask])).groupby(day).sum()
                 for k in runs_of(group, h)], axis=0)
    cnt = pd.Series(np.ones(mask.sum())).groupby(day).sum().values
    return s, cnt

COMPARISONS = [("N1_geo", "N0"), ("N2_pattern", "N0"), ("N1_geo", "N3_random"),
               ("N2_pattern", "N3_random"), ("N2_pattern", "N1_geo"),
               ("N1_adj", "N3_random"), ("N2_comove", "N3_random")]

rng_b = np.random.default_rng(SEED)
sig_rows = []
for h in HORIZONS:
    meta = TEST_PRED[("meta", h)]
    zc_all = meta.groupby("z_idx").size()
    zc_hu = meta[meta["hu"]].groupby("z_idx").size()
    subsets = {"all": (np.ones(len(meta), bool), zc_all[zc_all >= MIN_ROWS_ALL].index),
               "HU": (meta["hu"].values, zc_hu[zc_hu >= MIN_ROWS_HU].index),
               "normal": (~meta["hu"].values, zc_all[zc_all >= MIN_ROWS_ALL].index)}
    n_days = meta["tgt_time"].dt.normalize().nunique()
    boot_idx = rng_b.integers(0, n_days, size=(N_BOOT, n_days))
    for sub, (mask, zones_ok) in subsets.items():
        cache_z, cache_d = {}, {}
        for v, ref in COMPARISONS:
            for g in (v, ref):
                if g not in cache_z:
                    cache_z[g] = zone_mae(g, h, mask); cache_d[g] = day_sums(g, h, mask)
            zv, zr = cache_z[v].reindex(zones_ok), cache_z[ref].reindex(zones_ok)
            ok = zv.notna() & zr.notna()
            d = (zv[ok] - zr[ok]).values
            stat, p = wilcoxon(d) if np.any(d != 0) else (np.nan, 1.0)
            (sv, cnt), (sr, _) = cache_d[v], cache_d[ref]
            pooled_ref = sr.sum() / cnt.sum()
            delta = (sv.sum() - sr.sum()) / cnt.sum()
            boot = ((sv[boot_idx].sum(1) - sr[boot_idx].sum(1)) / cnt[boot_idx].sum(1)) / \
                   (sr[boot_idx].sum(1) / cnt[boot_idx].sum(1)) * 100
            sig_rows.append(dict(h=h, subset=sub, comparison=f"{v} vs {ref}", n_zones=int(ok.sum()),
                                 median_zone_dMAE_pp=np.median(d) * 100, share_zones_better=np.mean(d < 0),
                                 p_wilcoxon=p, r_rank_biserial=rank_biserial(d),
                                 pooled_dMAE_pct=100 * delta / pooled_ref,
                                 CI95_low=np.percentile(boot, 2.5), CI95_high=np.percentile(boot, 97.5)))
sig = pd.DataFrame(sig_rows)
sig["p_holm"] = np.nan
for (h, sub), g in sig.groupby(["h", "subset"]):
    sig.loc[g.index, "p_holm"] = holm(g["p_wilcoxon"].values)
sig["CI_excludes_0"] = (sig["CI95_low"] > 0) | (sig["CI95_high"] < 0)
sig.to_csv(f"{RES_DIR}/significance_tests.csv", index=False)

cols = ["comparison", "n_zones", "median_zone_dMAE_pp", "share_zones_better", "p_holm", "r_rank_biserial",
        "pooled_dMAE_pct", "CI95_low", "CI95_high", "CI_excludes_0"]
for h in HORIZONS:
    for sub in ["all", "HU"]:
        print(f"\n=== h={h} | {sub} hours ===")
        print(sig[(sig.h == h) & (sig.subset == sub)][cols].round(4).to_string(index=False))

# ---------------- (3) H3: relative gain in HU vs normal hours (same zones) ----------------
print("\n=== H3: is the relative change larger (more negative) in HU than in normal hours? ===")
h3_rows = []
for h in HORIZONS:
    meta = TEST_PRED[("meta", h)]
    hu = meta["hu"].values
    zc_hu = meta[hu].groupby("z_idx").size()
    zones_ok = zc_hu[zc_hu >= MIN_ROWS_HU].index
    for v, ref in [("N1_geo", "N0"), ("N2_pattern", "N0"), ("N1_geo", "N3_random"), ("N2_pattern", "N3_random")]:
        rel_hu = (zone_mae(v, h, hu) / zone_mae(ref, h, hu) - 1).reindex(zones_ok)
        rel_no = (zone_mae(v, h, ~hu) / zone_mae(ref, h, ~hu) - 1).reindex(zones_ok)
        ok = rel_hu.notna() & rel_no.notna()
        dd = (rel_hu[ok] - rel_no[ok]).values
        _, p = wilcoxon(dd)
        h3_rows.append(dict(h=h, comparison=f"{v} vs {ref}", n_zones=int(ok.sum()),
                            median_rel_change_HU_pct=100 * np.median(rel_hu[ok]),
                            median_rel_change_normal_pct=100 * np.median(rel_no[ok]),
                            median_diff_pct=100 * np.median(dd), p=p, r_rank_biserial=rank_biserial(dd)))
h3 = pd.DataFrame(h3_rows); h3["p_holm"] = holm(h3["p"].values)
print(h3.round(4).to_string(index=False))
h3.to_csv(f"{RES_DIR}/h3_test.csv", index=False)

# ---------------- Hypothesis verdicts (alpha = 0.05, Holm-corrected) ----------------
def verdict(h, sub, comp):
    r = sig[(sig.h == h) & (sig.subset == sub) & (sig.comparison == comp)].iloc[0]
    better = r.pooled_dMAE_pct < 0 and r.CI95_high < 0 and r.p_holm < 0.05
    worse = r.pooled_dMAE_pct > 0 and r.CI95_low > 0 and r.p_holm < 0.05
    return "BETTER (sig.)" if better else ("WORSE (sig.)" if worse else "no sig. difference")
print("\n=== HYPOTHESIS VERDICTS (Holm p < 0.05 AND bootstrap CI excludes 0) ===")
for h in HORIZONS:
    print(f"h={h}:")
    for sub in ["all", "HU"]:
        print(f"   [{sub:<3}] H1 geo vs random: {verdict(h, sub, 'N1_geo vs N3_random'):<20} | "
              f"pattern vs random: {verdict(h, sub, 'N2_pattern vs N3_random'):<20} | "
              f"H2 pattern vs geo: {verdict(h, sub, 'N2_pattern vs N1_geo')}")

# ---------------- Figure: forest plot of pooled ΔMAE (%) with 95% CI ----------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
comps_plot = ["N1_geo vs N0", "N2_pattern vs N0", "N1_geo vs N3_random", "N2_pattern vs N3_random",
              "N2_pattern vs N1_geo", "N2_comove vs N3_random"]
for ax, h in zip(axes, HORIZONS):
    for j, (sub, col, off) in enumerate([("all", "tab:blue", -0.15), ("HU", "tab:red", 0.15)]):
        d = sig[(sig.h == h) & (sig.subset == sub)].set_index("comparison").loc[comps_plot]
        y = np.arange(len(comps_plot)) + off
        ax.errorbar(d["pooled_dMAE_pct"], y, xerr=[d["pooled_dMAE_pct"] - d["CI95_low"], d["CI95_high"] - d["pooled_dMAE_pct"]],
                    fmt="o", color=col, ms=4, capsize=2, label=f"{sub} hours")
    ax.axvline(0, color="k", lw=0.8); ax.set_title(f"h = {h}"); ax.set_xlabel("pooled ΔMAE (%)  (<0 = first is better)")
axes[0].set_yticks(range(len(comps_plot))); axes[0].set_yticklabels(comps_plot, fontsize=8); axes[0].legend(fontsize=8)
plt.suptitle("Test-set ΔMAE with day-block bootstrap 95% CI", y=1.02)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig_significance_forest.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 13 · Robustness across urban conditions

# %%
# =====================================================================
# CELL 13 — Robustness across urban conditions (exploratory, test set)
#   For each subgroup: N0 MAE (difficulty) + pooled ΔMAE% [day-block 95% CI] for
#   N2_pattern vs N3_random, N1_geo vs N3_random, N2_pattern vs N0
# =====================================================================
N_BOOT_SG = 1000
rng_sg = np.random.default_rng(SEED + 7)

# ---- per-row mean absolute error over runs (cached) ----
ERR = {}
for h in HORIZONS:
    meta = TEST_PRED[("meta", h)]
    for g in ["N0", "N1_geo", "N2_pattern", "N3_random"]:
        ERR[(g, h)] = np.mean([np.abs(TEST_PRED[k] - meta["y"].values) for k in runs_of(g, h)], axis=0)

def sg_delta(h, v, ref, mask):
    meta = TEST_PRED[("meta", h)]
    day = meta["tgt_time"].dt.normalize().values[mask]
    sv = pd.Series(ERR[(v, h)][mask]).groupby(day).sum().values
    sr = pd.Series(ERR[(ref, h)][mask]).groupby(day).sum().values
    idx = rng_sg.integers(0, len(sv), size=(N_BOOT_SG, len(sv)))
    boot = 100 * (sv[idx].sum(1) - sr[idx].sum(1)) / sr[idx].sum(1)
    return 100 * (sv.sum() - sr.sum()) / sr.sum(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)

cap_terc = pd.qcut(cap, 3, labels=["small cap", "medium cap", "large cap"]).astype(str)

def subgroup_labels(meta):
    z = meta["z_idx"].values
    tt = meta["tgt_time"]
    hr = tt.dt.hour.values
    tod = np.select([hr <= 6, hr <= 16], ["night 0-6h", "day 7-16h"], "evening 17-23h")
    hol = is_holiday.reindex(tt).values
    dtype = np.where(hol, "holiday", np.where(tt.dt.dayofweek.values >= 5, "weekend", "workday"))
    period = np.select([tt < "2023-01-21", tt <= "2023-01-27 23:00"],
                       ["early Jan (2-20)", "Spring Festival (21-27)"], "post-festival (28 Jan-28 Feb)")
    return {"zone type": zone_meta["zone_type"].values[z], "urban intensity": zone_meta["intensity"].values[z],
            "capacity": cap_terc.values[z], "time of day": tod, "day type": dtype, "test sub-period": period}

COMP_SG = [("N2_pattern", "N3_random"), ("N1_geo", "N3_random"), ("N2_pattern", "N0")]
rows = []
for h in HORIZONS:
    meta = TEST_PRED[("meta", h)]
    labs = subgroup_labels(meta)
    for subset in ["all", "HU"]:
        base_mask = np.ones(len(meta), bool) if subset == "all" else meta["hu"].values
        for gname, lab in labs.items():
            for level in sorted(pd.unique(lab)):
                m = base_mask & (lab == level)
                if m.sum() < 500: continue
                r = dict(h=h, subset=subset, grouping=gname, level=level, n_rows=int(m.sum()),
                         n_zones=int(pd.unique(meta["z_idx"].values[m]).size),
                         N0_MAE_pp=100 * ERR[("N0", h)][m].mean())
                for v, ref in COMP_SG:
                    d, lo, hi = sg_delta(h, v, ref, m)
                    key = f"{v.split('_')[0]}_{v.split('_')[1][:3]}_vs_{ref.split('_')[0]}"
                    r[f"{key}_%"], r[f"{key}_lo"], r[f"{key}_hi"] = d, lo, hi
                rows.append(r)
rob = pd.DataFrame(rows)
rob.to_csv(f"{RES_DIR}/robustness_subgroups.csv", index=False)

def fmt(r, key):
    sig_mark = "*" if (r[f"{key}_lo"] > 0 or r[f"{key}_hi"] < 0) else " "
    return f"{r[f'{key}_%']:+.2f} [{r[f'{key}_lo']:+.2f},{r[f'{key}_hi']:+.2f}]{sig_mark}"

keys = [("N2_pat_vs_N3", "pattern vs random"), ("N1_geo_vs_N3", "geo vs random"), ("N2_pat_vs_N0", "pattern vs N0")]
for h in HORIZONS:
    for subset in ["all", "HU"]:
        d = rob[(rob.h == h) & (rob.subset == subset)]
        print(f"\n================ h={h} | {subset} hours  (ΔMAE %, 95% CI; * = CI excludes 0) ================")
        out = pd.DataFrame({"grouping": d.grouping, "level": d.level, "n_rows": d.n_rows,
                            "N0_MAE_pp": d.N0_MAE_pp.round(2)})
        for k, lbl in keys:
            out[lbl] = [fmt(r, k) for _, r in d.iterrows()]
        print(out.to_string(index=False))

# ---------------- Figure: pattern vs random across subgroups (HU hours, h=3 and 6) ----------------
fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
for ax, h in zip(axes, [3, 6]):
    d = rob[(rob.h == h) & (rob.subset == "HU")].reset_index(drop=True)
    ylab = [f"{g}: {l}" for g, l in zip(d.grouping, d.level)]
    y = np.arange(len(d))
    for key, col, off, lbl in [("N2_pat_vs_N3", "tab:orange", -0.15, "pattern vs random"),
                               ("N1_geo_vs_N3", "tab:blue", 0.15, "geo vs random")]:
        ax.errorbar(d[f"{key}_%"], y + off, xerr=[d[f"{key}_%"] - d[f"{key}_lo"], d[f"{key}_hi"] - d[f"{key}_%"]],
                    fmt="o", ms=3.5, capsize=2, color=col, label=lbl)
    ax.axvline(0, color="k", lw=0.8)
    for i in range(1, len(d)):
        if d.grouping[i] != d.grouping[i - 1]: ax.axhline(i - 0.5, color="grey", lw=0.4)
    ax.set_yticks(y); ax.set_yticklabels(ylab, fontsize=7); ax.invert_yaxis()
    ax.set_xlabel("ΔMAE in high-utilization hours (%)  (<0 = better than random neighbours)")
    ax.set_title(f"h = {h}")
axes[0].legend(fontsize=8)
plt.suptitle("Where do neighbours help? High-utilization hours, test set (95% day-block bootstrap CI)", y=1.01)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig_robustness_HU.png", bbox_inches="tight"); plt.show()

# ---------------- Figure: where is forecasting hard? (N0 MAE by subgroup, all hours, h=3) ----------------
d = rob[(rob.h == 3) & (rob.subset == "all")]
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh([f"{g}: {l}" for g, l in zip(d.grouping, d.level)], d.N0_MAE_pp, color="tab:grey")
ax.invert_yaxis(); ax.set_xlabel("N0 MAE (percentage points)"); ax.tick_params(axis="y", labelsize=7)
ax.set_title("Forecast difficulty by urban condition (N0, h=3, test)")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig_difficulty_by_condition.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 14 · Per-zone failure analysis

# %%
# =====================================================================
# CELL 14 — Per-zone failure & interpretation analysis (CP610 req. 5f)
#   Post-hoc diagnosis on test (no model is changed or selected here).
#   Main contrast: N2_pattern vs N3_random (and vs N0), h = 6 and h = 3.
# =====================================================================
A_full = R_full - PROF[HOW]                                    # anomaly vs TRAIN routine
te_t = SPL == "test"
pre_fest = te_t & (TIMES < "2023-01-21")
fest = (TIMES >= "2023-01-21") & (TIMES <= "2023-01-27 23:00")

def zone_rel(h, v, ref, mask):
    meta = TEST_PRED[("meta", h)]; z = meta["z_idx"].values[mask]
    sv = pd.Series(ERR[(v, h)][mask]).groupby(z).mean()
    sr = pd.Series(ERR[(ref, h)][mask]).groupby(z).mean()
    n = pd.Series(np.ones(mask.sum())).groupby(z).sum()
    return 100 * (sv / sr - 1), n

# ---------------- Zone attributes that could explain gains/losses ----------------
N2 = NB_SETS["N2_pattern"]
attr = pd.DataFrame(index=range(N_Z))
attr["zone"] = ZONES
attr["zone_type"] = zone_meta["zone_type"].values
attr["log_capacity"] = np.log(cap.values)
attr["mean_rate_train"] = np.nanmean(R_full[TR], axis=0)
attr["nb_similarity"] = [prof_corr[i, N2[i]].mean() for i in range(N_Z)]
attr["nb_distance_km"] = [dist.values[i, N2[i]].mean() / 1000 for i in range(N_Z)]

def corr_nan(a, b):
    m = ~np.isnan(a) & ~np.isnan(b)
    return np.corrcoef(a[m], b[m])[0, 1] if m.sum() > 50 else np.nan

nbA = nb_agg(A_full, N2, "mean")
attr["comove_train"] = [corr_nan(A_full[TR, i], nbA[TR, i]) for i in range(N_Z)]
attr["comove_test"] = [corr_nan(A_full[te_t & ~fest, i], nbA[te_t & ~fest, i]) for i in range(N_Z)]
attr["comove_drop"] = attr["comove_train"] - attr["comove_test"]

test_prof = pd.DataFrame(R_full[te_t & ~fest]).groupby(HOW[te_t & ~fest]).mean().reindex(range(168)).values
attr["routine_stability"] = [corr_nan(PROF[:, i], test_prof[:, i]) for i in range(N_Z)]

with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=RuntimeWarning)
    fest_ratio = np.nanmean(R_full[fest], axis=0) / np.nanmean(R_full[pre_fest], axis=0)
attr["festival_ratio"] = fest_ratio
attr["festival_mismatch"] = [abs(fest_ratio[i] - np.nanmean(fest_ratio[N2[i]])) for i in range(N_Z)]
attr["valid_test_share"] = valid_share["test"].values

print("Festival response: zone mean rate during festival / early January")
print(f"  median {np.nanmedian(fest_ratio):.3f} | 10th pct {np.nanpercentile(fest_ratio,10):.3f} | "
      f"90th pct {np.nanpercentile(fest_ratio,90):.3f}")
print("  by zone type:", pd.Series(fest_ratio).groupby(attr["zone_type"]).median().round(3).to_dict())
print(f"\nCo-movement with pattern neighbours: train median {attr.comove_train.median():.3f} -> "
      f"test (non-festival) median {attr.comove_test.median():.3f}")
print(f"Routine stability (train vs test profile corr): median {attr.routine_stability.median():.3f}")

# ---------------- Per-zone gains ----------------
targets = {}
for h in [3, 6]:
    meta = TEST_PRED[("meta", h)]
    hu = meta["hu"].values
    in_fest = meta["tgt_time"].between("2023-01-21", "2023-01-27 23:00").values
    g_hu, n_hu = zone_rel(h, "N2_pattern", "N3_random", hu & ~in_fest)
    targets[f"gainHU_vs_rand_h{h}"] = g_hu.where(n_hu >= MIN_ROWS_HU)
    g_f, n_f = zone_rel(h, "N2_pattern", "N3_random", in_fest)
    targets[f"festival_change_vs_rand_h{h}"] = g_f.where(n_f >= 48)
    g0, n0_ = zone_rel(h, "N2_pattern", "N0", hu & ~in_fest)
    targets[f"gainHU_vs_N0_h{h}"] = g0.where(n0_ >= MIN_ROWS_HU)
for k, v in targets.items():
    attr[k] = v.reindex(range(N_Z)).values

meta3 = TEST_PRED[("meta", 3)]
attr["N0_MAE_h3_pp"] = 100 * pd.Series(ERR[("N0", 3)]).groupby(meta3["z_idx"].values).mean().reindex(range(N_Z)).values

# ---------------- Spearman: which attributes explain the gains? ----------------
expl = ["log_capacity", "mean_rate_train", "nb_similarity", "nb_distance_km", "comove_train",
        "comove_test", "comove_drop", "routine_stability", "festival_mismatch", "valid_test_share"]
rows = []
for tgt in list(targets) + ["N0_MAE_h3_pp"]:
    for e in expl:
        m = attr[[tgt, e]].dropna()
        rho, p = spearmanr(m[tgt], m[e])
        rows.append(dict(target=tgt, attribute=e, rho=rho, p=p, n=len(m)))
sp = pd.DataFrame(rows)
sp["p_holm"] = np.nan
for t, g in sp.groupby("target"):
    sp.loc[g.index, "p_holm"] = holm(g["p"].values)
sp.to_csv(f"{RES_DIR}/failure_spearman.csv", index=False)
print("\nSPEARMAN ρ between per-zone outcome and zone attribute (Holm-corrected within each outcome)")
print("(for gain columns: NEGATIVE ρ = higher attribute -> larger improvement)")
piv = sp.pivot(index="attribute", columns="target", values="rho").round(3)
piv_p = sp.pivot(index="attribute", columns="target", values="p_holm")
print(piv.astype(str).where(piv_p >= 0.05, piv.astype(str) + "*").to_string())
print("* = Holm p < 0.05")

# ---------------- Gain by zone type (h=6, HU, excl. festival) ----------------
print("\nMedian per-zone HU gain vs random (h=6, excl. festival) by zone type:")
print(attr.groupby("zone_type")["gainHU_vs_rand_h6"].agg(["median", "count",
      lambda s: (s < 0).mean()]).rename(columns={"<lambda_0>": "share_improved"}).round(3).to_string())

# ---------------- Top gainers / losers ----------------
show_c = ["zone", "zone_type", "log_capacity", "nb_similarity", "comove_test", "routine_stability",
          "gainHU_vs_rand_h6", "gainHU_vs_N0_h6"]
print("\nTop 8 zones that GAIN most from pattern neighbours (h=6, HU, excl. festival):")
print(attr.dropna(subset=["gainHU_vs_rand_h6"]).nsmallest(8, "gainHU_vs_rand_h6")[show_c].round(3).to_string(index=False))
print("\nTop 8 zones that LOSE most:")
print(attr.dropna(subset=["gainHU_vs_rand_h6"]).nlargest(8, "gainHU_vs_rand_h6")[show_c].round(3).to_string(index=False))
attr.to_csv(f"{RES_DIR}/zone_failure_attributes.csv", index=False)

# ---------------- Figures ----------------
fig, ax = plt.subplots(2, 2, figsize=(13, 9))
taz_ll = taz.to_crs(epsg=4326)
gplot = taz_ll.join(attr.set_index("zone")[["gainHU_vs_rand_h6"]])
gplot.plot(column="gainHU_vs_rand_h6", ax=ax[0, 0], cmap="RdBu_r", vmin=-8, vmax=8, legend=True,
           missing_kwds={"color": "lightgrey"}, edgecolor="k", linewidth=0.1,
           legend_kwds={"label": "ΔMAE % in HU hours (blue = pattern helps)"})
ax[0, 0].set_title("Per-zone effect of pattern neighbours vs random (h=6, HU, excl. festival)")

m = attr.dropna(subset=["gainHU_vs_rand_h6", "comove_test"])
ax[0, 1].scatter(m.comove_test, m.gainHU_vs_rand_h6, s=12, alpha=0.6)
ax[0, 1].axhline(0, color="k", lw=0.6)
r_, p_ = spearmanr(m.comove_test, m.gainHU_vs_rand_h6)
ax[0, 1].set_xlabel("test-period co-movement with pattern neighbours (corr of anomalies)")
ax[0, 1].set_ylabel("ΔMAE % (HU, h=6)"); ax[0, 1].set_title(f"Gain vs realised co-movement (Spearman ρ={r_:.2f}, p={p_:.1e})")

m = attr.dropna(subset=["festival_change_vs_rand_h6", "festival_mismatch"])
ax[1, 0].scatter(m.festival_mismatch, m.festival_change_vs_rand_h6, s=12, alpha=0.6, color="tab:red")
ax[1, 0].axhline(0, color="k", lw=0.6)
r_, p_ = spearmanr(m.festival_mismatch, m.festival_change_vs_rand_h6)
ax[1, 0].set_xlabel("|festival response of zone − mean festival response of its pattern neighbours|")
ax[1, 0].set_ylabel("ΔMAE % during festival (h=6, all hours)")
ax[1, 0].set_title(f"Festival failure vs response mismatch (ρ={r_:.2f}, p={p_:.1e})")

# Example: zone with the largest HU gain and enough HU rows; one week of h=6 forecasts
meta6 = TEST_PRED[("meta", 6)]
cand = attr.dropna(subset=["gainHU_vs_rand_h6"]).nsmallest(10, "gainHU_vs_rand_h6")
ex_i = int(cand.index[0]); ex_z = ZONES[ex_i]
sel = (meta6["z_idx"].values == ex_i) & (meta6["tgt_time"] >= "2023-01-09") & (meta6["tgt_time"] < "2023-01-16")
tt = meta6["tgt_time"].values[sel]
p_n0 = np.mean([TEST_PRED[k][sel] for k in runs_of("N0", 6)], axis=0)
p_n2 = np.mean([TEST_PRED[k][sel] for k in runs_of("N2_pattern", 6)], axis=0)
ax[1, 1].plot(tt, meta6["y"].values[sel], color="k", lw=1.2, label="actual")
ax[1, 1].plot(tt, p_n0, color="tab:grey", lw=1, label="N0 (no neighbours)")
ax[1, 1].plot(tt, p_n2, color="tab:orange", lw=1, label="N2-pattern")
ax[1, 1].axhline(HU_THR[ex_i], color="tab:red", ls="--", lw=0.8, label="HU threshold")
ax[1, 1].set_title(f"Zone {ex_z} ({attr.zone_type[ex_i][:2]}), h=6 forecasts, 9-15 Jan 2023")
ax[1, 1].legend(fontsize=7); ax[1, 1].xaxis.set_major_formatter(mdates.DateFormatter("%a %d"))
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig_failure_analysis.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 15 · Sensitivity analysis (k, frozen-feed threshold)

# %%
# =====================================================================
# CELL 15 — Sensitivity analysis at h = 6 (CP610 Ch.1: robustness of conclusions)
#   (a) neighbourhood size k in {3, 10}   (main: 5)
#   (b) frozen-feed threshold L in {24, 72} h (main: 48) -> data re-cleaned, and
#       routine / HU thresholds / pattern neighbours rebuilt from the new TRAIN data
#   Comparison: N1_geo and N2_pattern vs mean of 3 random sets (same k, same data)
# =====================================================================
H_S = 6
SENS_RAND = [0, 1, 2]

def fit_predict(h, nb, seed=0):
    meta, keep = row_meta(h)
    F = feature_mats(R_full, h, nb)
    cols = BASE_FEATS + (NB_FEATS if nb is not None else [])
    X = pd.DataFrame({c: as_col(F[c])[keep] for c in cols}).astype(np.float32); del F
    tv = meta["split"].isin(["train", "val"]).values; te = (meta["split"] == "test").values
    mdl = lgb_fit(X[tv], meta["y"].values[tv], BEST_CFG, num_round=BEST_ITERS[h], seed=seed)
    return predict(mdl, X[te]), meta[te].reset_index(drop=True)

def summarize(preds, meta, setting):
    y = meta["y"].values; hu = meta["hu"].values
    fest_m = meta["tgt_time"].between("2023-01-21", "2023-01-27 23:00").values
    err = {k: np.abs(p - y) for k, p in preds.items()}
    err["RAND"] = np.mean([err[k] for k in preds if k.startswith("rand")], axis=0)
    day = meta["tgt_time"].dt.normalize().values; z = meta["z_idx"].values
    out = []
    for v in [k for k in ["N0", "N1_geo", "N2_pattern"] if k in err]:
        r = dict(setting=setting, comparison=f"{v} vs random", n_test_rows=len(y))
        for name, m in [("all", np.ones_like(hu)), ("HU", hu), ("HU_excl_fest", hu & ~fest_m), ("festival", fest_m)]:
            r[f"dMAE_{name}_%"] = 100 * (err[v][m].sum() / err["RAND"][m].sum() - 1)
        m = hu & ~fest_m
        sv = pd.Series(err[v][m]).groupby(day[m]).sum().values
        sr = pd.Series(err["RAND"][m]).groupby(day[m]).sum().values
        idx = np.random.default_rng(SEED).integers(0, len(sv), (1000, len(sv)))
        boot = 100 * (sv[idx].sum(1) / sr[idx].sum(1) - 1)
        r["CI_low"], r["CI_high"] = np.percentile(boot, 2.5), np.percentile(boot, 97.5)
        zv = pd.Series(err[v][m]).groupby(z[m]).agg(["mean", "size"])
        zr = pd.Series(err["RAND"][m]).groupby(z[m]).mean()
        ok = zv["size"] >= MIN_ROWS_HU
        d = (zv.loc[ok, "mean"] - zr[ok.index[ok]]).values
        r["share_zones_better"] = np.mean(d < 0)
        r["p_wilcoxon_zones"] = wilcoxon(d)[1]
        out.append(r)
    return out

SENS = []

# ---------- Reference: main run, seed 0 (k=5, L=48) ----------
ref_preds = {"N0": TEST_PRED[("N0", H_S, 0)], "N1_geo": TEST_PRED[("N1_geo", H_S, 0)],
             "N2_pattern": TEST_PRED[("N2_pattern", H_S, 0)],
             **{f"rand{s}": TEST_PRED[(f"N3_random_s{s}", H_S, 0)] for s in SENS_RAND}}
SENS += summarize(ref_preds, TEST_PRED[("meta", H_S)], "MAIN k=5, L=48h")

# ---------- (a) neighbourhood size ----------
for k_alt in [3, 10]:
    t0 = time.time()
    sets_k = build_neighbour_sets(k_alt)
    preds, meta_k = {}, None
    for name, key in [("N1_geo", "N1_geo"), ("N2_pattern", "N2_pattern")] + \
                     [(f"rand{s}", f"N3_random_s{s}") for s in SENS_RAND]:
        preds[name], meta_k = fit_predict(H_S, sets_k[key])
    SENS += summarize(preds, meta_k, f"k={k_alt}, L=48h")
    print(f"k={k_alt} done ({(time.time()-t0)/60:.1f} min)")

# ---------- (b) frozen-feed threshold: re-clean data, rebuild train-derived objects ----------
_orig = dict(R_full=R_full, PROF=PROF, HU_THR=HU_THR, STATIC=STATIC.copy())
try:
    for L_alt in [24, 72]:
        t0 = time.time()
        stuck_alt = build_stuck_mask(occ, L_alt)
        stuck_alt.loc[restart, :] = True
        R_alt = occ.mask(stuck_alt).div(cap, axis=1).values.astype(np.float32)
        # rebuild every TRAIN-derived object for this cleaning rule
        R_full = R_alt
        PROF = (pd.DataFrame(R_full[TR]).groupby(HOW[TR]).mean()
                .reindex(range(168)).interpolate(limit_direction="both").values.astype(np.float32))
        HU_THR = np.nanquantile(R_full[TR], HU_Q, axis=0).astype(np.float32)
        STATIC = _orig["STATIC"].copy(); STATIC["mean_rate_train"] = np.nanmean(R_full[TR], axis=0)
        prof_corr_alt = np.corrcoef(PROF.T)
        nb_pattern_alt = topk_from_score(prof_corr_alt, K, larger_is_better=True)
        print(f"L={L_alt}h: masked share {stuck_alt.values.mean():.2%} | "
              f"pattern-neighbour overlap with main sets (Jaccard) "
              f"{np.mean([jaccard(nb_pattern_alt[i], NB_SETS['N2_pattern'][i]) for i in range(N_Z)]):.3f}")
        preds, meta_L = {}, None
        preds["N0"], meta_L = fit_predict(H_S, None)
        preds["N1_geo"], _ = fit_predict(H_S, NB_SETS["N1_geo"])
        preds["N2_pattern"], _ = fit_predict(H_S, nb_pattern_alt)
        for s in SENS_RAND:
            preds[f"rand{s}"], _ = fit_predict(H_S, NB_SETS[f"N3_random_s{s}"])
        SENS += summarize(preds, meta_L, f"k=5, L={L_alt}h")
        print(f"L={L_alt}h done ({(time.time()-t0)/60:.1f} min)")
finally:
    R_full, PROF, HU_THR, STATIC = _orig["R_full"], _orig["PROF"], _orig["HU_THR"], _orig["STATIC"]
    print("Restored main-analysis globals (L=48h).")

sens = pd.DataFrame(SENS)
sens.to_csv(f"{RES_DIR}/sensitivity_h6.csv", index=False)
cols = ["setting", "comparison", "n_test_rows", "dMAE_all_%", "dMAE_HU_%", "dMAE_HU_excl_fest_%",
        "CI_low", "CI_high", "dMAE_festival_%", "share_zones_better", "p_wilcoxon_zones"]
print("\nSENSITIVITY (h=6). ΔMAE % vs mean of 3 random neighbour sets; negative = better.")
print("CI = day-block bootstrap 95% CI for HU hours excluding the festival.")
print(sens[cols].round(3).to_string(index=False))

# ---------- Figure ----------
fig, ax = plt.subplots(figsize=(9, 4))
d = sens[sens.comparison == "N2_pattern vs random"].reset_index(drop=True)
g = sens[sens.comparison == "N1_geo vs random"].reset_index(drop=True)
y = np.arange(len(d))
ax.errorbar(d["dMAE_HU_excl_fest_%"], y - 0.12, xerr=[d["dMAE_HU_excl_fest_%"] - d.CI_low, d.CI_high - d["dMAE_HU_excl_fest_%"]],
            fmt="o", color="tab:orange", capsize=3, label="N2-pattern vs random")
ax.errorbar(g["dMAE_HU_excl_fest_%"], y + 0.12, xerr=[g["dMAE_HU_excl_fest_%"] - g.CI_low, g.CI_high - g["dMAE_HU_excl_fest_%"]],
            fmt="o", color="tab:blue", capsize=3, label="N1-geo vs random")
ax.scatter(d["dMAE_festival_%"], y - 0.12, marker="x", color="tab:red", label="N2-pattern, festival week")
ax.axvline(0, color="k", lw=0.8); ax.set_yticks(y); ax.set_yticklabels(d.setting); ax.invert_yaxis()
ax.set_xlabel("ΔMAE % vs random neighbours (HU hours excl. festival; × = festival week)")
ax.set_title("Sensitivity of the main finding (h = 6)"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig_sensitivity.png", bbox_inches="tight"); plt.show() 

# %% [markdown]
# ## 16 · Final outputs: main figure, LaTeX tables, FINDINGS.md, zip

# %%
# =====================================================================
# CELL 16 — Final outputs: corrected festival test, main figure,
#           LaTeX tables (IEEE/booktabs), FINDINGS.md, downloadable zip
# =====================================================================
import zipfile

# ---------------- (1) Corrected festival-mismatch test ----------------
with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=RuntimeWarning)
    pre_mean = np.nanmean(R_full[pre_fest], axis=0)
    fest_mean = np.nanmean(R_full[fest], axis=0)
ok_base = (pre_mean >= 0.05) & ~np.isnan(fest_mean)
log_ratio = np.where(ok_base, np.log((fest_mean + 0.01) / (pre_mean + 0.01)), np.nan)
attr["festival_log_ratio"] = log_ratio
attr["festival_mismatch_log"] = [abs(log_ratio[i] - np.nanmean(log_ratio[N2[i]])) if ok_base[i] else np.nan
                                 for i in range(N_Z)]
print("(1) CORRECTED FESTIVAL TEST (log ratio, zones with pre-festival mean rate >= 0.05)")
print(f"    zones used: {int(ok_base.sum())} | festival log-ratio median {np.nanmedian(log_ratio):.3f} "
      f"(= {100*(np.exp(np.nanmedian(log_ratio))-1):+.1f}% change)")
FEST_TEST = {}
for h in [3, 6]:
    for e in ["festival_mismatch_log", "nb_similarity", "routine_stability"]:
        m = attr[[f"festival_change_vs_rand_h{h}", e]].dropna()
        rho, p = spearmanr(m.iloc[:, 0], m.iloc[:, 1]); FEST_TEST[(h, e)] = (rho, p, len(m))
        print(f"    h={h}: Spearman(festival ΔMAE vs random, {e:<22}) = {rho:+.3f} (p={p:.2e}, n={len(m)})")

# ---------------- (2) Main report figure ----------------
panel_rows = []
for h in HORIZONS:
    meta = TEST_PRED[("meta", h)]
    hu = meta["hu"].values
    fm = meta["tgt_time"].between("2023-01-21", "2023-01-27 23:00").values
    for sub, mask in [("All hours", np.ones_like(hu)), ("High-util. (excl. festival)", hu & ~fm),
                      ("Festival week", fm)]:
        for v, lbl in [("N1_geo", "Geographic"), ("N2_pattern", "Usage-pattern")]:
            d, lo, hi = sg_delta(h, v, "N3_random", mask)
            panel_rows.append(dict(h=h, subset=sub, nb=lbl, d=d, lo=lo, hi=hi))
pan = pd.DataFrame(panel_rows); pan.to_csv(f"{RES_DIR}/main_figure_data.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
cols_nb = {"Geographic": "tab:blue", "Usage-pattern": "tab:orange"}
for ax, sub in zip(axes, ["All hours", "High-util. (excl. festival)", "Festival week"]):
    for j, nb in enumerate(["Geographic", "Usage-pattern"]):
        d = pan[(pan.subset == sub) & (pan.nb == nb)].sort_values("h")
        x = np.arange(3) + (j - 0.5) * 0.25
        ax.bar(x, d.d, width=0.25, color=cols_nb[nb], alpha=0.85, label=nb)
        ax.errorbar(x, d.d, yerr=[d.d - d.lo, d.hi - d.d], fmt="none", ecolor="k", capsize=3, lw=0.8)
    ax.axhline(0, color="k", lw=0.8); ax.set_xticks(range(3)); ax.set_xticklabels([f"h={h}" for h in HORIZONS])
    ax.set_title(sub)
axes[0].set_ylabel("ΔMAE vs random neighbours (%)\n(<0 = more informative than random)")
axes[0].legend(fontsize=8)
plt.suptitle("Which neighbours matter? Test set, 95% day-block bootstrap CI", y=1.03)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig_MAIN_which_neighbours_matter.png", bbox_inches="tight", dpi=200); plt.show()

# ---------------- (3) LaTeX tables (booktabs) ----------------
def to_tex(df, caption, label, colfmt=None):
    colfmt = colfmt or "l" + "r" * (df.shape[1] - 1)
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{colfmt}}}", r"\toprule", " & ".join(esc(c) for c in df.columns) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(esc(v) for v in r.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)

name_map = {"B1_persistence": "Persistence", "B5_routine_plus_anom": "Routine+anomaly",
            "N0": "N0 (no neighbours)", "N1_geo": "N1 geographic", "N1_adj": "N1 adjacency",
            "N2_pattern": "N2 usage-pattern", "N2_comove": "N2 co-movement", "N3_random": "N3 random"}
t1 = agg[agg.group.isin(list(name_map))].copy()
t1["Model"] = t1.group.map(name_map)
pm = lambda m, s: f"{100*m:.3f}" + ("" if pd.isna(s) else f" $\\pm$ {100*s:.3f}")
t1["MAE all (pp)"] = [pm(m, s) for m, s in zip(t1.MAE_all, t1.MAE_all_sd)]
t1["MAE HU (pp)"] = [pm(m, s) for m, s in zip(t1.MAE_HU, t1.MAE_HU_sd)]
t1["$\\Delta$ vs N0 (\\%)"] = t1["dMAE_vs_N0_%"].map(lambda v: f"{v:+.2f}")
t1["$\\Delta$HU vs N0 (\\%)"] = t1["dMAE_HU_vs_N0_%"].map(lambda v: f"{v:+.2f}")
t1 = t1[["h", "Model", "MAE all (pp)", "MAE HU (pp)", "$\\Delta$ vs N0 (\\%)", "$\\Delta$HU vs N0 (\\%)"]]
tex1 = to_tex(t1, "Test-set MAE (percentage points of occupancy rate; mean $\\pm$ sd over 5 seeds or 5 random sets).",
              "tab:main").replace(r"\$", "$").replace(r"\textbackslash ", "\\")

t2 = sig[sig.comparison.isin(["N1_geo vs N3_random", "N2_pattern vs N3_random", "N2_pattern vs N1_geo"]) &
         sig.subset.isin(["all", "HU"])].copy()
t2["Comparison"] = t2.comparison.str.replace("N3_random", "random").str.replace("N1_geo", "geo").str.replace("N2_pattern", "pattern")
t2["$\\Delta$MAE \\% [95\\% CI]"] = [f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]" for d, lo, hi in zip(t2.pooled_dMAE_pct, t2.CI95_low, t2.CI95_high)]
t2["Holm $p$"] = t2.p_holm.map(lambda p: "<0.001" if p < 0.001 else f"{p:.3f}")
t2["$r_{rb}$"] = t2.r_rank_biserial.map(lambda v: f"{v:+.2f}")
t2["Zones better"] = t2.share_zones_better.map(lambda v: f"{100*v:.0f}\\%")
t2 = t2[["h", "subset", "Comparison", "$\\Delta$MAE \\% [95\\% CI]", "Holm $p$", "$r_{rb}$", "Zones better"]]
tex2 = to_tex(t2, "Paired tests across zones (Wilcoxon, Holm-corrected) and pooled $\\Delta$MAE with day-block bootstrap CI.",
              "tab:sig").replace(r"\$", "$").replace(r"\textbackslash ", "\\")

t3 = sens[sens.comparison != "N0 vs random"].copy()
t3["$\\Delta$HU excl. fest. [95\\% CI]"] = [f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]" for d, lo, hi in
                                           zip(t3["dMAE_HU_excl_fest_%"], t3.CI_low, t3.CI_high)]
t3["Festival $\\Delta$"] = t3["dMAE_festival_%"].map(lambda v: f"{v:+.2f}")
t3["Zones better"] = t3.share_zones_better.map(lambda v: f"{100*v:.0f}\\%")
t3 = t3[["setting", "comparison", "$\\Delta$HU excl. fest. [95\\% CI]", "Festival $\\Delta$", "Zones better"]]
tex3 = to_tex(t3, "Sensitivity at $h=6$: neighbourhood size $k$ and frozen-feed threshold $L$ (vs random neighbours).",
              "tab:sens").replace(r"\$", "$").replace(r"\textbackslash ", "\\")
with open(f"{RES_DIR}/latex_tables.tex", "w") as fh:
    fh.write("% Requires \\usepackage{booktabs}\n\n" + tex1 + "\n\n" + tex2 + "\n\n" + tex3 + "\n")
print("\n(3) LaTeX tables written -> results/latex_tables.tex")

# ---------------- (4) FINDINGS.md (numbers pulled from results) ----------------
def S(h, sub, comp, col): return sig[(sig.h == h) & (sig.subset == sub) & (sig.comparison == comp)][col].iloc[0]
def A(h, grp, col): return agg[(agg.h == h) & (agg.group == grp)][col].iloc[0]
sp_get = lambda tgt, a: sp[(sp.target == tgt) & (sp.attribute == a)]["rho"].iloc[0]
lines = [
"# FINDINGS — Which Neighbours Matter? (CP610)", "",
"## Data quality (CP610 Ch.2)",
f"- 275 zones x 4,344 h (Sep 2022 - Feb 2023), no NaNs/duplicates/over-capacity values.",
f"- Frozen feeds: constant runs >= {STUCK_MIN_H} h masked ({stuck.values.mean():.2%} of zone-hours; "
f"train {stuck[split_lab=='train'].values.mean():.1%}, test {stuck[split_lab=='test'].values.mean():.1%}). "
"Two system-wide outages (~25 Oct-1 Nov; from 20 Jan). Some zones frozen at 100% capacity for weeks.",
f"- Missingness is MAR: small zones masked far more (Spearman with capacity rho={RHO_MISSING:.2f}); results reported per subgroup.",
"- 1 feed-restart hour (1 Nov) masked by a pre-stated rule; 691 non-integer (interpolated) cells flagged.", "",
"## Urban structure (EDA)",
"- Charging peaks ~01:00 and bottoms ~18:00 (inverse of traffic; consistent with overnight/off-peak charging).",
"- Zone hour-of-week routine explains 74% of train variance.",
f"- Spatial autocorrelation: raw rate Moran's I ~{np.nanmedian(I_raw):.3f}, anomalies only ~{np.nanmedian(I_anom):.3f}.",
"- Routine similarity does not decay with distance; pattern neighbours are ~18.5 km away vs ~2 km for geographic; Jaccard overlap 0.03.",
"- Central road-dense zones (T3) have the LOWEST, flattest utilization; peripheral residential/food zones are busiest and nocturnal.",
"- TF-IDF on POIs degenerates (3 categories present in every zone -> constant IDF); replaced by location quotients + densities.", "",
"## Main results (test, fixed LightGBM, frozen hyper-parameters)",
*[f"- h={h}: N0 MAE {100*A(h,'N0','MAE_all'):.2f} pp (best baseline beaten by "
  f"{100*(1-A(h,'N0','MAE_all')/min(A(h,b,'MAE_all') for b in ['B1_persistence','B5_routine_plus_anom'])):.1f}%)." for h in HORIZONS],
"- H1 (neighbours help overall): NOT supported. All neighbour variants are slightly worse than N0 overall "
"(+0.2% to +0.9%); geographic neighbours are never better than random.",
*[f"- h={h} HU: pattern vs random {S(h,'HU','N2_pattern vs N3_random','pooled_dMAE_pct'):+.2f}% "
  f"[{S(h,'HU','N2_pattern vs N3_random','CI95_low'):+.2f}, {S(h,'HU','N2_pattern vs N3_random','CI95_high'):+.2f}], "
  f"Holm p={S(h,'HU','N2_pattern vs N3_random','p_holm'):.3g}, r={S(h,'HU','N2_pattern vs N3_random','r_rank_biserial'):+.2f}; "
  f"geo vs random {S(h,'HU','N1_geo vs N3_random','pooled_dMAE_pct'):+.2f}% (p={S(h,'HU','N1_geo vs N3_random','p_holm'):.3g})." for h in HORIZONS],
"- H2 (pattern > geo): supported only in high-utilization hours at h=3 and h=6.",
"- H3 (larger gain in HU): supported for pattern neighbours at h=3/6 (see results/h3_test.csv); not for geographic.",
"- Co-movement neighbours (built from correlated surprises) are significantly WORSE: short-run correlations do not persist.", "",
"## Where / why (robustness + failure analysis)",
"- Pattern gains concentrate in dense food-service zones (T1), high-density and large-capacity zones, night peak hours, workdays.",
f"- Gains larger for zones with more similar neighbours (rho={sp_get('gainHU_vs_rand_h6','nb_similarity'):+.2f}) and stable routines "
f"(rho={sp_get('gainHU_vs_rand_h6','routine_stability'):+.2f}).",
f"- RELIANCE TRADE-OFF: during the Spring Festival pattern neighbours HURT (+1.4% to +3.0% vs random), and the zones with the most similar "
f"neighbours are hurt most (rho={FEST_TEST[(6,'nb_similarity')][0]:+.2f}, p={FEST_TEST[(6,'nb_similarity')][1]:.1e}). "
"A behaviour-based graph trades accuracy under stable conditions for fragility under distribution shift.",
f"- Festival 'response mismatch' hypothesis (corrected log-ratio): rho={FEST_TEST[(6,'festival_mismatch_log')][0]:+.2f} "
f"(p={FEST_TEST[(6,'festival_mismatch_log')][1]:.2g}).",
f"- Forecast difficulty is driven by zone size (N0 MAE vs log capacity rho={sp_get('N0_MAE_h3_pp','log_capacity'):+.2f}): one charger = a large rate step in small zones.",
"- Persistence still beats all models in HU hours at h=1 (failure case).", "",
"## Sensitivity (h=6)",
*[f"- {r.setting}: pattern vs random HU excl. festival {r['dMAE_HU_excl_fest_%']:+.2f}% [{r.CI_low:+.2f}, {r.CI_high:+.2f}], "
  f"festival {r['dMAE_festival_%']:+.2f}%" for _, r in sens[sens.comparison == 'N2_pattern vs random'].iterrows()],
"", "## Limitations",
"- One city, ~6 months, zone-level (not station-level) data; frozen-feed outages remove ~11% of test zone-hours (MAR).",
"- Neighbour information enters as 6 summary features of a fixed model; a GNN might use it differently (optional extension).",
"- Festival analysis rests on one festival week; similarity was learned in autumn only.",
"- Road-length units in the shapefile appear to be km (density units off by 1e3; clustering unaffected after standardization).",
]
with open(f"{RES_DIR}/FINDINGS.md", "w") as fh:
    fh.write("\n".join(lines))
print("\n(4) FINDINGS.md written. Preview:\n")
print("\n".join(lines))

# ---------------- (5) Zip everything for download ----------------
zip_path = f"{WORK}/cp610_outputs.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for folder in [FIG_DIR, RES_DIR]:
        for f in sorted(os.listdir(folder)):
            zf.write(os.path.join(folder, f), arcname=f"{os.path.basename(folder)}/{f}")
print(f"\n(5) Download this file from the Kaggle 'Output' panel: {zip_path} "
      f"({os.path.getsize(zip_path)/1e6:.1f} MB)")
print("Figures:", sorted(os.listdir(FIG_DIR)))

