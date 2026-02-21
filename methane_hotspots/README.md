# Project 1 — Spatiotemporal Methane Hotspot Modeling & Risk Map

**FidesInnova | Environmental Monitoring Division**

A geospatial data pipeline that ingests methane sensor readings with spatial and temporal coordinates, applies multi-stage quality control, detects emission hotspots via DBSCAN clustering and Kernel Density Estimation, and produces a spatially-explicit risk surface as a GeoTIFF raster.

---

## Problem

Methane is a potent greenhouse gas, and the Powder River Basin in Wyoming is a major emission source due to coal mining and coalbed methane (CBM) extraction. Identifying emission hotspots from distributed sensor data requires spatially-aware analysis — proper coordinate reference systems, distance-based clustering, and continuous risk surface generation.

## Methodology

### 1. Sensor Deployment & Data Generation
- 200 sensors deployed across the Powder River Basin (42.5°N–45.5°N, 104.5°W–107.5°W)
- 90 sensors clustered near 5 known emission sources (coal mines, CBM fields, gas processing, pipelines)
- 110 background sensors randomly distributed
- 24,000 readings over 30 days at 6-hour intervals

### 2. Data Cleaning & QC
- Sensor fault removal (flagged readings: -999, 9999, NaN)
- Physical range checks (0 < CH₄ < 1000 ppm)
- Temporal spike detection (>50 ppm jump between consecutive readings)
- **Result:** 98.9% of readings passed QC

### 3. CRS Transformation
- Input: **WGS84 (EPSG:4326)** — geographic coordinates in degrees
- Projected to: **UTM Zone 13N (EPSG:32613)** — metric coordinates in meters
- **Why:** DBSCAN `eps` parameter requires metric distances. Using degrees would produce incorrect clusters because 1° longitude ≠ 1° latitude in distance, especially at mid-latitudes.

### 4. Hotspot Detection (DBSCAN)
- Applied DBSCAN clustering on projected (UTM) coordinates of elevated sensors
- Parameters: `eps=30,000m` (30 km radius), `min_samples=3`
- Generated convex hull polygons with 5 km buffer for each cluster
- **Result:** 2 hotspot clusters identified from 90 elevated sensors

### 5. Risk Surface (KDE → GeoTIFF)
- Kernel Density Estimation on elevated sensor locations (projected CRS)
- Bandwidth: 20 km (Gaussian kernel)
- Output: 130×174 pixel raster at 2 km resolution
- Written as **GeoTIFF** with embedded CRS metadata (EPSG:32613)

### 6. Validation
- **Event detection metrics:** Precision=0.68, Recall=0.99, F1=0.81
- **Spatial block cross-validation:** Study area split into 4 spatial quadrants to avoid autocorrelation leakage (standard random CV would overestimate performance due to spatial dependence)

## Results

| Metric | Value |
|--------|-------|
| Sensors deployed | 200 |
| Readings processed | 24,000 |
| QC pass rate | 98.9% |
| Hotspot clusters detected | 2 |
| Precision | 0.68 |
| Recall | 0.99 |
| F1 Score | 0.81 |

## Outputs

| File | Type | CRS | Description |
|------|------|-----|-------------|
| `methane_risk_surface.tif` | Raster (GeoTIFF) | EPSG:32613 | KDE risk surface, 2 km resolution |
| `hotspot_zones.geojson` | Vector (GeoJSON) | EPSG:4326 | Hotspot cluster polygons |
| `sensor_summary.csv` | Table | — | Per-sensor aggregated statistics |
| `fig1_sensors_and_hotspots.png` | Figure | — | Sensor network + DBSCAN clusters |
| `fig2_risk_surface.png` | Figure | — | KDE methane risk surface map |
| `fig3_metrics_and_validation.png` | Figure | — | Confusion matrix, CH₄ distribution, spatial CV blocks |

## Run

```bash
cd project1_methane_hotspots
python methane_hotspot_analysis.py
```

## Software & Libraries

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.12 | Core language |
| NumPy | ≥1.24 | Numerical computation |
| Pandas | ≥2.0 | Data manipulation, time-series aggregation |
| GeoPandas | ≥0.13 | Geospatial vector data (GeoDataFrames, spatial joins) |
| Shapely | ≥2.0 | Geometric operations (convex hulls, buffers, point-in-polygon) |
| PyProj | ≥3.5 | CRS definitions and coordinate transformations |
| Rasterio | ≥1.3 | GeoTIFF raster I/O with CRS embedding |
| Scikit-learn | ≥1.3 | DBSCAN clustering, KDE, classification metrics |
| Matplotlib | ≥3.7 | Publication-quality cartographic visualization |

## Key Geospatial Concepts

- **CRS:** WGS84 (EPSG:4326) → UTM 13N (EPSG:32613) for all distance-based operations
- **Raster:** KDE risk surface written as GeoTIFF with proper transform and CRS
- **Vector:** Hotspot polygons as GeoJSON (convex hull + buffer)
- **Spatial CV:** Block-based cross-validation to prevent spatial autocorrelation leakage
- **Clustering:** DBSCAN with `eps` in meters, not degrees
