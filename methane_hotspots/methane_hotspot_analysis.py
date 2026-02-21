"""
Spatiotemporal Methane Hotspot Modeling & Risk Map
===================================================
FidesInnova | Environmental Monitoring Division

Pipeline that ingests methane sensor readings (lat/lon + time), applies
geospatial QC, detects emission hotspots via DBSCAN clustering and KDE
density estimation, and produces a spatially-explicit risk surface.

Key geospatial concepts demonstrated:
- CRS handling: WGS84 (EPSG:4326) → projected CRS (EPSG:32613, UTM 13N)
  for distance-based operations
- Spatial clustering (DBSCAN with haversine / Euclidean in meters)
- Kernel Density Estimation for continuous risk surfaces
- Spatial cross-validation (spatial blocking to avoid data leakage)
- Raster output (GeoTIFF risk surface with proper CRS metadata)
- Vector output (hotspot polygons as GeoJSON)

Author: Benjamin Nweke
Date: February 2026
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from shapely.geometry import Point, Polygon, box, MultiPoint
from shapely.ops import unary_union
from sklearn.cluster import DBSCAN
from sklearn.neighbors import KernelDensity
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import KFold
import rasterio
from rasterio.transform import from_bounds
from pyproj import Transformer
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
import os
OUT = os.path.dirname(os.path.abspath(__file__))


# ============================================================================
# CONFIG
# ============================================================================
# Wyoming / Powder River Basin study area (major methane emission region)
STUDY_AREA = {
    'name': 'Powder River Basin, Wyoming',
    'min_lon': -107.5, 'max_lon': -104.5,
    'min_lat': 42.5, 'max_lat': 45.5,
    'crs_geographic': 'EPSG:4326',
    'crs_projected': 'EPSG:32613',  # UTM Zone 13N (meters)
}

N_SENSORS = 200
N_DAYS = 30
METHANE_BACKGROUND_PPM = 1.9  # Atmospheric background ~1.9 ppm
HOTSPOT_THRESHOLD_PPM = 5.0   # Elevated reading threshold

print("=" * 70)
print("SPATIOTEMPORAL METHANE HOTSPOT MODELING & RISK MAP")
print(f"Study Area: {STUDY_AREA['name']}")
print(f"CRS: {STUDY_AREA['crs_geographic']} → {STUDY_AREA['crs_projected']}")
print("=" * 70)

# ============================================================================
# STEP 1: SENSOR DEPLOYMENT & DATA GENERATION
# ============================================================================
print("\n[STEP 1] Sensor Deployment & Data Generation")
print("-" * 50)

# Deploy sensors with clustered + random distribution
# Known methane source areas in Powder River Basin
emission_sources = [
    {'name': 'Coal Mine Complex A', 'lon': -106.2, 'lat': 44.8, 'strength': 15, 'n_sensors': 25},
    {'name': 'CBM Field North', 'lon': -106.8, 'lat': 44.2, 'strength': 10, 'n_sensors': 20},
    {'name': 'Gas Processing Plant', 'lon': -105.5, 'lat': 43.5, 'strength': 20, 'n_sensors': 15},
    {'name': 'CBM Field South', 'lon': -105.8, 'lat': 43.0, 'strength': 8, 'n_sensors': 18},
    {'name': 'Pipeline Corridor', 'lon': -106.5, 'lat': 43.8, 'strength': 6, 'n_sensors': 12},
]

sensors = []
sid = 0

# Sensors near known sources
for src in emission_sources:
    for _ in range(src['n_sensors']):
        lon = src['lon'] + np.random.normal(0, 0.3)
        lat = src['lat'] + np.random.normal(0, 0.2)
        lon = np.clip(lon, STUDY_AREA['min_lon'], STUDY_AREA['max_lon'])
        lat = np.clip(lat, STUDY_AREA['min_lat'], STUDY_AREA['max_lat'])
        sensors.append({'sensor_id': f'PRB-{sid:04d}', 'longitude': lon, 'latitude': lat,
                       'nearest_source': src['name'], 'source_strength': src['strength']})
        sid += 1

# Background sensors (randomly distributed)
n_background = N_SENSORS - sid
for _ in range(n_background):
    lon = np.random.uniform(STUDY_AREA['min_lon'], STUDY_AREA['max_lon'])
    lat = np.random.uniform(STUDY_AREA['min_lat'], STUDY_AREA['max_lat'])
    sensors.append({'sensor_id': f'PRB-{sid:04d}', 'longitude': lon, 'latitude': lat,
                   'nearest_source': 'background', 'source_strength': 0})
    sid += 1

sensors_df = pd.DataFrame(sensors)
sensors_gdf = gpd.GeoDataFrame(
    sensors_df,
    geometry=gpd.points_from_xy(sensors_df.longitude, sensors_df.latitude),
    crs=STUDY_AREA['crs_geographic']
)

print(f"  Deployed {len(sensors_gdf)} sensors")
print(f"  CRS: {sensors_gdf.crs}")
print(f"  Near sources: {(sensors_df['nearest_source'] != 'background').sum()}")
print(f"  Background: {(sensors_df['nearest_source'] == 'background').sum()}")

# Generate time-series readings
start_date = datetime(2025, 6, 1)
timestamps = [start_date + timedelta(hours=h*6) for h in range(N_DAYS * 4)]  # 6-hourly

readings = []
for _, sensor in sensors_df.iterrows():
    for ts in timestamps:
        # Base methane concentration
        ch4 = METHANE_BACKGROUND_PPM

        # Source proximity effect
        if sensor['nearest_source'] != 'background':
            # Emission plume: elevated readings with temporal variation
            hour = ts.hour
            # Diurnal pattern: emissions higher during operations (daytime)
            diurnal = 1.0 + 0.3 * np.sin((hour - 6) * np.pi / 12) if 6 <= hour <= 18 else 0.7
            # Wind dispersion (random)
            dispersion = np.random.exponential(0.5)
            ch4 += sensor['source_strength'] * diurnal * np.exp(-dispersion) * np.random.uniform(0.3, 1.5)

        # Random atmospheric variation
        ch4 += np.random.normal(0, 0.3)
        ch4 = max(0.5, ch4)

        # Inject sensor faults (~1%)
        qc = 'valid'
        if np.random.random() < 0.01:
            ch4 = np.random.choice([-999, 9999, np.nan])
            qc = 'fault'

        readings.append({
            'sensor_id': sensor['sensor_id'],
            'timestamp': ts,
            'methane_ppm': ch4,
            'longitude': sensor['longitude'],
            'latitude': sensor['latitude'],
            'qc_flag': qc
        })

readings_df = pd.DataFrame(readings)
print(f"  Generated {len(readings_df):,} readings over {N_DAYS} days")

# ============================================================================
# STEP 2: DATA CLEANING & QC
# ============================================================================
print("\n[STEP 2] Data Cleaning & Quality Control")
print("-" * 50)

n_raw = len(readings_df)

# Remove sensor faults
readings_clean = readings_df[readings_df['qc_flag'] == 'valid'].copy()
n_faults = n_raw - len(readings_clean)

# Range check: 0 < CH4 < 1000 ppm
mask_range = (readings_clean['methane_ppm'] > 0) & (readings_clean['methane_ppm'] < 1000)
readings_clean = readings_clean[mask_range].copy()
n_range = n_raw - n_faults - len(readings_clean)

# Temporal spike detection: >50 ppm jump between consecutive readings
readings_clean = readings_clean.sort_values(['sensor_id', 'timestamp'])
readings_clean['ch4_diff'] = readings_clean.groupby('sensor_id')['methane_ppm'].diff().abs()
mask_spike = readings_clean['ch4_diff'] < 50
readings_clean = readings_clean[mask_spike | readings_clean['ch4_diff'].isna()].copy()
n_spikes = n_raw - n_faults - n_range - len(readings_clean) + len(readings_clean[readings_clean['ch4_diff'].isna()])

print(f"  Raw readings:     {n_raw:,}")
print(f"  Sensor faults:    {n_faults:,} removed")
print(f"  Range failures:   {n_range:,} removed")
print(f"  Clean readings:   {len(readings_clean):,} ({len(readings_clean)/n_raw*100:.1f}%)")

# ============================================================================
# STEP 3: CRS TRANSFORMATION (Critical for spatial operations)
# ============================================================================
print("\n[STEP 3] CRS Transformation")
print("-" * 50)

# Create GeoDataFrame in WGS84
readings_gdf = gpd.GeoDataFrame(
    readings_clean,
    geometry=gpd.points_from_xy(readings_clean.longitude, readings_clean.latitude),
    crs=STUDY_AREA['crs_geographic']
)
print(f"  Input CRS: {readings_gdf.crs} (geographic, degrees)")

# *** PROJECT TO UTM FOR DISTANCE-BASED OPERATIONS ***
# This is critical: DBSCAN eps parameter needs meters, not degrees
readings_projected = readings_gdf.to_crs(STUDY_AREA['crs_projected'])
print(f"  Projected CRS: {readings_projected.crs} (projected, meters)")
print(f"  Why: DBSCAN eps requires metric distances; 1° ≠ equal distance at all latitudes")

# Also project sensors
sensors_projected = sensors_gdf.to_crs(STUDY_AREA['crs_projected'])

# Extract projected coordinates
readings_projected['x_utm'] = readings_projected.geometry.x
readings_projected['y_utm'] = readings_projected.geometry.y

print(f"  X range (UTM): {readings_projected['x_utm'].min():.0f} - {readings_projected['x_utm'].max():.0f} m")
print(f"  Y range (UTM): {readings_projected['y_utm'].min():.0f} - {readings_projected['y_utm'].max():.0f} m")

# ============================================================================
# STEP 4: HOTSPOT DETECTION VIA DBSCAN
# ============================================================================
print("\n[STEP 4] Hotspot Detection (DBSCAN Clustering)")
print("-" * 50)

# Aggregate per-sensor: compute mean and max methane
sensor_agg = readings_clean.groupby('sensor_id').agg(
    mean_ch4=('methane_ppm', 'mean'),
    max_ch4=('methane_ppm', 'max'),
    std_ch4=('methane_ppm', 'std'),
    n_elevated=('methane_ppm', lambda x: (x > HOTSPOT_THRESHOLD_PPM).sum()),
    pct_elevated=('methane_ppm', lambda x: (x > HOTSPOT_THRESHOLD_PPM).mean() * 100),
).reset_index()

sensor_agg = sensor_agg.merge(sensors_df[['sensor_id', 'longitude', 'latitude', 'nearest_source']], on='sensor_id')

# Create projected GeoDataFrame for clustering
sensor_agg_gdf = gpd.GeoDataFrame(
    sensor_agg,
    geometry=gpd.points_from_xy(sensor_agg.longitude, sensor_agg.latitude),
    crs=STUDY_AREA['crs_geographic']
).to_crs(STUDY_AREA['crs_projected'])

sensor_agg_gdf['x_utm'] = sensor_agg_gdf.geometry.x
sensor_agg_gdf['y_utm'] = sensor_agg_gdf.geometry.y

# Label "elevated" sensors (ground truth for evaluation)
sensor_agg_gdf['is_elevated'] = sensor_agg_gdf['mean_ch4'] > HOTSPOT_THRESHOLD_PPM

# DBSCAN on elevated sensors using projected coordinates
elevated_sensors = sensor_agg_gdf[sensor_agg_gdf['is_elevated']].copy()
coords_utm = elevated_sensors[['x_utm', 'y_utm']].values

# eps = 30km (clustering radius), min_samples = 3
dbscan = DBSCAN(eps=30000, min_samples=3)
elevated_sensors['cluster'] = dbscan.fit_predict(coords_utm)

n_clusters = len(set(elevated_sensors['cluster'])) - (1 if -1 in elevated_sensors['cluster'] else 0)
n_noise = (elevated_sensors['cluster'] == -1).sum()

print(f"  Elevated sensors (mean > {HOTSPOT_THRESHOLD_PPM} ppm): {len(elevated_sensors)}")
print(f"  DBSCAN parameters: eps=30,000m (30km), min_samples=3")
print(f"  Clusters found: {n_clusters}")
print(f"  Noise points: {n_noise}")

# Create convex hull polygons for each cluster
hotspot_polygons = []
for cid in sorted(elevated_sensors['cluster'].unique()):
    if cid == -1:
        continue
    cluster_points = elevated_sensors[elevated_sensors['cluster'] == cid]
    if len(cluster_points) >= 3:
        hull = MultiPoint(cluster_points.geometry.tolist()).convex_hull.buffer(5000)  # 5km buffer
    else:
        hull = unary_union(cluster_points.geometry.buffer(10000))
    
    hotspot_polygons.append({
        'cluster_id': cid,
        'n_sensors': len(cluster_points),
        'mean_ch4': cluster_points['mean_ch4'].mean(),
        'max_ch4': cluster_points['max_ch4'].max(),
        'geometry': hull
    })

hotspots_gdf = gpd.GeoDataFrame(hotspot_polygons, crs=STUDY_AREA['crs_projected'])
# Convert back to WGS84 for output
hotspots_wgs84 = hotspots_gdf.to_crs(STUDY_AREA['crs_geographic'])

print(f"\n  Hotspot zones (convex hulls + 5km buffer):")
for _, h in hotspots_gdf.iterrows():
    area_km2 = h.geometry.area / 1e6
    print(f"    Cluster {h['cluster_id']}: {h['n_sensors']} sensors, "
          f"mean={h['mean_ch4']:.1f} ppm, area={area_km2:.0f} km²")

# ============================================================================
# STEP 5: KDE RISK SURFACE (Raster Output)
# ============================================================================
print("\n[STEP 5] Kernel Density Estimation — Risk Surface")
print("-" * 50)

# Use ALL sensors with their mean CH4 as weights for KDE
# Work in projected CRS for proper distance calculations
all_coords = sensor_agg_gdf[['x_utm', 'y_utm']].values
weights = sensor_agg_gdf['mean_ch4'].values

# Normalize weights
weights_norm = (weights - weights.min()) / (weights.max() - weights.min() + 1e-10)

# Create raster grid in projected coordinates
x_min, y_min = sensor_agg_gdf.geometry.total_bounds[:2]
x_max, y_max = sensor_agg_gdf.geometry.total_bounds[2:]
pixel_size = 2000  # 2km resolution
x_grid = np.arange(x_min - 10000, x_max + 10000, pixel_size)
y_grid = np.arange(y_min - 10000, y_max + 10000, pixel_size)
xx, yy = np.meshgrid(x_grid, y_grid)
grid_points = np.column_stack([xx.ravel(), yy.ravel()])

# Fit weighted KDE
# Use elevated sensors only for hotspot risk surface
elevated_coords = sensor_agg_gdf[sensor_agg_gdf['is_elevated']][['x_utm', 'y_utm']].values
if len(elevated_coords) > 0:
    kde = KernelDensity(bandwidth=20000, kernel='gaussian')  # 20km bandwidth
    kde.fit(elevated_coords)
    log_density = kde.score_samples(grid_points)
    density = np.exp(log_density).reshape(xx.shape)
    # Normalize to 0-1
    density = (density - density.min()) / (density.max() - density.min() + 1e-10)
else:
    density = np.zeros(xx.shape)

# Flip y-axis for raster convention (top-left origin)
density_raster = np.flipud(density)

# Write GeoTIFF with proper CRS
raster_path = f'{OUT}/methane_risk_surface.tif'
transform = from_bounds(x_grid.min(), y_grid.min(), x_grid.max(), y_grid.max(),
                        len(x_grid), len(y_grid))

with rasterio.open(
    raster_path, 'w', driver='GTiff',
    height=density_raster.shape[0], width=density_raster.shape[1],
    count=1, dtype='float32',
    crs=STUDY_AREA['crs_projected'],
    transform=transform,
    nodata=-9999
) as dst:
    dst.write(density_raster.astype('float32'), 1)
    dst.update_tags(
        DESCRIPTION='Methane emission risk surface (KDE)',
        UNITS='normalized_density_0to1',
        BANDWIDTH='20000m',
        CRS=STUDY_AREA['crs_projected']
    )

print(f"  Raster dimensions: {density_raster.shape[1]} x {density_raster.shape[0]} pixels")
print(f"  Pixel size: {pixel_size}m ({pixel_size/1000}km)")
print(f"  CRS: {STUDY_AREA['crs_projected']} (UTM Zone 13N)")
print(f"  Output: {raster_path}")

# Verify the raster
with rasterio.open(raster_path) as src:
    print(f"  Verification — CRS: {src.crs}, shape: {src.shape}, bounds: {src.bounds}")

# ============================================================================
# STEP 6: SPATIAL CROSS-VALIDATION (Avoid Spatial Leakage)
# ============================================================================
print("\n[STEP 6] Spatial Cross-Validation & Event Detection Metrics")
print("-" * 50)

# Binary classification: is this sensor in a hotspot zone?
# Ground truth: sensors near known sources with elevated readings
sensor_agg_gdf['true_hotspot'] = (sensor_agg_gdf['nearest_source'] != 'background') & \
                                  (sensor_agg_gdf['mean_ch4'] > HOTSPOT_THRESHOLD_PPM)

# Predicted hotspot: sensor falls within a DBSCAN cluster polygon
sensor_agg_gdf['pred_hotspot'] = False
for _, hotspot in hotspots_gdf.iterrows():
    mask = sensor_agg_gdf.geometry.within(hotspot.geometry)
    sensor_agg_gdf.loc[mask, 'pred_hotspot'] = True

# Overall metrics
y_true = sensor_agg_gdf['true_hotspot'].astype(int)
y_pred = sensor_agg_gdf['pred_hotspot'].astype(int)

precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)
cm = confusion_matrix(y_true, y_pred)

print(f"  Event Detection Performance (DBSCAN clusters vs known sources):")
print(f"    Precision: {precision:.3f}")
print(f"    Recall:    {recall:.3f}")
print(f"    F1 Score:  {f1:.3f}")
print(f"    Confusion Matrix:")
print(f"      TN={cm[0,0]}  FP={cm[0,1]}")
print(f"      FN={cm[1,0]}  TP={cm[1,1]}")

# Spatial blocking cross-validation
# Split study area into spatial blocks (4 quadrants) to avoid leakage
print(f"\n  Spatial Block Cross-Validation (4 spatial folds):")
print(f"  Why: Random CV leaks spatial autocorrelation; blocked CV is honest")

x_mid = sensor_agg_gdf['x_utm'].median()
y_mid = sensor_agg_gdf['y_utm'].median()

sensor_agg_gdf['spatial_block'] = 0
sensor_agg_gdf.loc[(sensor_agg_gdf['x_utm'] >= x_mid) & (sensor_agg_gdf['y_utm'] >= y_mid), 'spatial_block'] = 1
sensor_agg_gdf.loc[(sensor_agg_gdf['x_utm'] < x_mid) & (sensor_agg_gdf['y_utm'] < y_mid), 'spatial_block'] = 2
sensor_agg_gdf.loc[(sensor_agg_gdf['x_utm'] >= x_mid) & (sensor_agg_gdf['y_utm'] < y_mid), 'spatial_block'] = 3

for block in range(4):
    test_mask = sensor_agg_gdf['spatial_block'] == block
    train_mask = ~test_mask
    
    # Train DBSCAN on train set
    train_elevated = sensor_agg_gdf[train_mask & sensor_agg_gdf['is_elevated']]
    if len(train_elevated) >= 3:
        db = DBSCAN(eps=30000, min_samples=3)
        train_coords = train_elevated[['x_utm', 'y_utm']].values
        db.fit(train_coords)
        
        # Predict on test set
        test_set = sensor_agg_gdf[test_mask]
        if len(test_set) > 0 and y_true[test_mask].sum() > 0:
            # Simple: test sensor is "predicted hotspot" if within 30km of any train cluster center
            test_pred = np.zeros(len(test_set))
            for cid in set(db.labels_) - {-1}:
                cluster_center = train_coords[db.labels_ == cid].mean(axis=0)
                dists = np.sqrt(((test_set[['x_utm', 'y_utm']].values - cluster_center) ** 2).sum(axis=1))
                test_pred[dists < 30000] = 1
            
            block_f1 = f1_score(y_true[test_mask], test_pred, zero_division=0)
            print(f"    Block {block}: n_test={len(test_set)}, F1={block_f1:.3f}")
        else:
            print(f"    Block {block}: n_test={test_mask.sum()}, insufficient positive samples")
    else:
        print(f"    Block {block}: insufficient training data")

# ============================================================================
# STEP 7: VISUALIZATIONS
# ============================================================================
print("\n[STEP 7] Generating Visualizations")
print("-" * 50)

# Study area boundary in WGS84
study_box = box(STUDY_AREA['min_lon'], STUDY_AREA['min_lat'],
                STUDY_AREA['max_lon'], STUDY_AREA['max_lat'])
study_gdf = gpd.GeoDataFrame(geometry=[study_box], crs=STUDY_AREA['crs_geographic'])

# Convert hotspots back to WGS84 for plotting
sensor_agg_wgs84 = sensor_agg_gdf.to_crs(STUDY_AREA['crs_geographic'])

# ---- FIGURE 1: Sensor Network + Methane Readings ----
fig, axes = plt.subplots(1, 2, figsize=(18, 8))

# Left: Raw sensor locations colored by mean CH4
ax = axes[0]
study_gdf.plot(ax=ax, facecolor='#f5f5f5', edgecolor='black', linewidth=1.5)
ch4_cmap = LinearSegmentedColormap.from_list('ch4', ['#2166ac', '#67a9cf', '#fddbc7', '#ef8a62', '#b2182b', '#67001f'])
sc = ax.scatter(sensor_agg_wgs84.geometry.x, sensor_agg_wgs84.geometry.y,
                c=sensor_agg_wgs84['mean_ch4'], cmap=ch4_cmap, s=30,
                edgecolors='black', linewidth=0.3, zorder=5, vmin=1.5, vmax=15)
plt.colorbar(sc, ax=ax, shrink=0.7, label='Mean CH₄ (ppm)')
for src in emission_sources:
    ax.plot(src['lon'], src['lat'], 'r^', markersize=12, markeredgecolor='black',
            markeredgewidth=1, zorder=6)
    ax.annotate(src['name'], (src['lon'], src['lat']), fontsize=6,
                xytext=(5, 5), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='yellow', alpha=0.7))
ax.set_title('Sensor Network & Mean Methane Concentration', fontsize=13, fontweight='bold')
ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude')
legend_elements = [Line2D([0], [0], marker='^', color='w', markerfacecolor='red',
                          markersize=10, markeredgecolor='black', label='Known Emission Sources')]
ax.legend(handles=legend_elements, loc='lower right', fontsize=8)

# Right: Elevated vs background
ax = axes[1]
study_gdf.plot(ax=ax, facecolor='#f5f5f5', edgecolor='black', linewidth=1.5)
bg = sensor_agg_wgs84[~sensor_agg_wgs84['is_elevated']]
el = sensor_agg_wgs84[sensor_agg_wgs84['is_elevated']]
bg.plot(ax=ax, color='#67a9cf', markersize=15, alpha=0.5, edgecolor='none', label='Background')
el.plot(ax=ax, color='#b2182b', markersize=30, alpha=0.8, edgecolor='black', linewidth=0.5, label='Elevated')
# Plot hotspot polygons
hotspots_wgs84.plot(ax=ax, facecolor='red', alpha=0.15, edgecolor='red', linewidth=2)
ax.set_title(f'DBSCAN Hotspot Clusters (eps=30km, n≥3)\n{n_clusters} clusters identified',
             fontsize=13, fontweight='bold')
ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude')
legend_elements = [
    mpatches.Patch(facecolor='#67a9cf', alpha=0.5, label=f'Background ({len(bg)})'),
    mpatches.Patch(facecolor='#b2182b', alpha=0.8, label=f'Elevated ({len(el)})'),
    mpatches.Patch(facecolor='red', alpha=0.15, edgecolor='red', linewidth=2, label='Hotspot Zone'),
]
ax.legend(handles=legend_elements, loc='lower right', fontsize=8)

plt.tight_layout()
plt.savefig(f'{OUT}/fig1_sensors_and_hotspots.png', dpi=200, bbox_inches='tight')
plt.close()
print("  Saved: fig1_sensors_and_hotspots.png")

# ---- FIGURE 2: KDE Risk Surface ----
fig, ax = plt.subplots(figsize=(14, 10))

# Plot risk surface (in WGS84 for readability)
# Transform grid corners back to WGS84 for plotting
transformer = Transformer.from_crs(STUDY_AREA['crs_projected'], STUDY_AREA['crs_geographic'], always_xy=True)
lon_min, lat_min = transformer.transform(x_grid.min(), y_grid.min())
lon_max, lat_max = transformer.transform(x_grid.max(), y_grid.max())

risk_cmap = LinearSegmentedColormap.from_list('risk', [
    '#ffffff', '#fff7bc', '#fec44f', '#fe9929', '#ec7014', '#cc4c02', '#8c2d04'
])

im = ax.imshow(density_raster, extent=[lon_min, lon_max, lat_min, lat_max],
               cmap=risk_cmap, alpha=0.8, aspect='auto', origin='upper')
plt.colorbar(im, ax=ax, shrink=0.7, label='Methane Risk Index (0-1)')

study_gdf.boundary.plot(ax=ax, color='black', linewidth=2)
# Overlay sensors
sensor_agg_wgs84.plot(ax=ax, color='black', markersize=5, alpha=0.3, zorder=5)
# Overlay hotspot boundaries
hotspots_wgs84.boundary.plot(ax=ax, color='red', linewidth=2, linestyle='--', zorder=6)

for src in emission_sources:
    ax.plot(src['lon'], src['lat'], 'r^', markersize=14, markeredgecolor='black',
            markeredgewidth=1.5, zorder=7)

ax.set_title('Methane Emission Risk Surface (KDE)\nPowder River Basin, Wyoming',
             fontsize=16, fontweight='bold', pad=15)
ax.set_xlabel('Longitude (°W)', fontsize=11)
ax.set_ylabel('Latitude (°N)', fontsize=11)

legend_elements = [
    Line2D([0], [0], marker='^', color='w', markerfacecolor='red', markersize=10,
           markeredgecolor='black', label='Known Sources'),
    Line2D([0], [0], color='red', linewidth=2, linestyle='--', label='DBSCAN Hotspot Zones'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='black', markersize=5,
           alpha=0.3, label='Sensor Locations'),
]
ax.legend(handles=legend_elements, loc='lower right', fontsize=9, framealpha=0.9)

# Add CRS annotation
ax.text(0.02, 0.02, f'Risk Surface CRS: {STUDY_AREA["crs_projected"]} (UTM 13N)\nDisplay CRS: WGS84',
        transform=ax.transAxes, fontsize=8, fontfamily='monospace',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.tight_layout()
plt.savefig(f'{OUT}/fig2_risk_surface.png', dpi=200, bbox_inches='tight')
plt.close()
print("  Saved: fig2_risk_surface.png")

# ---- FIGURE 3: Performance Metrics & Spatial CV ----
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# A: Confusion matrix
ax = axes[0]
im = ax.imshow(cm, cmap='Blues', interpolation='nearest')
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(['Not Hotspot', 'Hotspot']); ax.set_yticklabels(['Not Hotspot', 'Hotspot'])
ax.set_xlabel('Predicted', fontsize=11); ax.set_ylabel('Actual', fontsize=11)
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=20, fontweight='bold',
                color='white' if cm[i, j] > cm.max()/2 else 'black')
ax.set_title(f'Confusion Matrix\nP={precision:.2f} R={recall:.2f} F1={f1:.2f}', fontsize=12, fontweight='bold')

# B: CH4 distribution
ax = axes[1]
bg_ch4 = sensor_agg_gdf[~sensor_agg_gdf['true_hotspot']]['mean_ch4']
hs_ch4 = sensor_agg_gdf[sensor_agg_gdf['true_hotspot']]['mean_ch4']
ax.hist(bg_ch4, bins=30, alpha=0.6, color='#67a9cf', label=f'Background (n={len(bg_ch4)})', density=True)
ax.hist(hs_ch4, bins=20, alpha=0.6, color='#b2182b', label=f'Hotspot (n={len(hs_ch4)})', density=True)
ax.axvline(x=HOTSPOT_THRESHOLD_PPM, color='black', linestyle='--', linewidth=2,
           label=f'Threshold ({HOTSPOT_THRESHOLD_PPM} ppm)')
ax.set_xlabel('Mean CH₄ (ppm)', fontsize=11)
ax.set_ylabel('Density', fontsize=11)
ax.set_title('CH₄ Distribution: Background vs Hotspot', fontsize=12, fontweight='bold')
ax.legend(fontsize=8)

# C: Spatial blocks visualization
ax = axes[2]
block_colors = ['#1b9e77', '#d95f02', '#7570b3', '#e7298a']
for block in range(4):
    block_data = sensor_agg_wgs84[sensor_agg_gdf['spatial_block'] == block]
    ax.scatter(block_data.geometry.x, block_data.geometry.y,
              c=block_colors[block], s=20, alpha=0.7, label=f'Block {block}')
ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude')
ax.set_title('Spatial Cross-Validation Blocks\n(Avoids spatial autocorrelation leakage)', fontsize=12, fontweight='bold')
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(f'{OUT}/fig3_metrics_and_validation.png', dpi=200, bbox_inches='tight')
plt.close()
print("  Saved: fig3_metrics_and_validation.png")

# ============================================================================
# STEP 8: EXPORT
# ============================================================================
print("\n[STEP 8] Exporting Outputs")
print("-" * 50)

# GeoJSON hotspots
hotspots_wgs84.to_file(f'{OUT}/hotspot_zones.geojson', driver='GeoJSON')
print(f"  Vector output: hotspot_zones.geojson (CRS: WGS84)")
print(f"  Raster output: methane_risk_surface.tif (CRS: {STUDY_AREA['crs_projected']})")

# Summary CSV
sensor_agg_gdf.drop(columns=['geometry']).to_csv(f'{OUT}/sensor_summary.csv', index=False)
print(f"  Table output: sensor_summary.csv")

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)
print(f"""
Key Geospatial Concepts Applied:
1. CRS: WGS84 (EPSG:4326) → UTM 13N (EPSG:32613) for distance operations
2. Clustering: DBSCAN with eps in meters (not degrees)
3. Risk Surface: KDE → GeoTIFF raster with embedded CRS
4. Validation: Spatial blocking CV to avoid autocorrelation leakage
5. Outputs: Vector (GeoJSON) + Raster (GeoTIFF) + Table (CSV)

Event Detection: Precision={precision:.2f}, Recall={recall:.2f}, F1={f1:.2f}
""")
