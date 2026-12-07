# Data

This project uses the **UrbanEV** dataset. The raw data is not stored in this repository.

- **Original source (Dryad, CC0 licence):** https://doi.org/10.5061/dryad.np5hqc04z
- **Copy used by the code (official GitHub):** https://github.com/IntelligentSystemsLab/UrbanEV
- **Paper:** H. Li, H. Qu, X. Tan, L. You, R. Zhu, W. Fan, “UrbanEV: An open benchmark dataset for urban electric vehicle charging demand prediction,” *Scientific Data*, vol. 12, art. 523, 2025.

## How the notebook gets the data

Cell 1 first looks for `occupancy.csv` under `/kaggle/input`. If it is not there, it runs:

```bash
git clone --depth 1 https://github.com/IntelligentSystemsLab/UrbanEV.git
```

and reads the files from `UrbanEV/data/`. No manual download is needed as long as internet access is on.

## Files used

| File | Contents | Used for |
|---|---|---|
| `occupancy.csv` | Busy chargers per zone per hour (275 zones × 4,344 h) | Forecast target (÷ capacity) and zone routines |
| `inf.csv` | 1,362 stations: location, charger count, zone | Zone capacity and location |
| `distance.csv`, `adj.csv` | Zone-to-zone distances and adjacency | Geographic neighbour sets, Moran’s I |
| `poi.csv`, `SZ_districts/` | 712k POIs; zone polygons with road length | Zone types |
| `e_price.csv`, `s_price.csv` | Electricity price and service fee | Model features |
| `weather_central.csv`, `duration.csv`, `volume.csv` | Context series | Audited only |
