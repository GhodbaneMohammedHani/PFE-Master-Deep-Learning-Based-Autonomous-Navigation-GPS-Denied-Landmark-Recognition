import argparse
import yaml 
import folium
import torch
import torch.nn as nn
from torchvision import models, transforms
import torchvision.transforms.functional as TF
from PIL import Image, ImageStat, ImageDraw
import numpy as np
import math
import os
import matplotlib.pyplot as plt
import io
import pandas as pd
from tqdm import tqdm
import time

# ==========================================
# OFFLINE-FIRST TILE LOADER
# Tiles for a mission's bounding box are cached on disk the first time
# that mission is run. Later runs of the SAME bbox/zoom need no network
# at all, since the local cache is checked before any request is made.
# ==========================================
TILE_CACHE_DIR = "tile_cache"
TILE_PROVIDERS = {
    "light": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
    "dark": "https://basemaps.cartocdn.com/dark_all/{z}/{x}/{y}.png",
}
TILE_HEADERS = {"User-Agent": "uav-sim-tile-fetch/1.0"}

def _lonlat_to_tilexy(lon, lat, zoom):
    lat_rad = math.radians(lat)
    n = 2.0 ** zoom
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.log(math.tan(lat_rad) + 1 / math.cos(lat_rad)) / math.pi) / 2.0 * n
    return x, y

def _tilexy_to_lonlat(x, y, zoom):
    n = 2.0 ** zoom
    lon = x / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1 - 2 * y / n)))
    return lon, math.degrees(lat_rad)

def ensure_tiles_cached(min_lon, min_lat, max_lon, max_lat, style="light", zoom_levels=(6, 7, 8, 9, 10)):
    """Downloads only the tiles that aren't already on disk for this bbox/style.
    Already-cached tiles are skipped, so re-running the same mission makes
    zero network requests. Silently does nothing if there's no connection
    and tiles are already cached; raises only if tiles are missing AND
    unreachable."""
    import requests
    url_template = TILE_PROVIDERS[style]
    to_fetch = []
    for z in zoom_levels:
        x0f, y1f = _lonlat_to_tilexy(min_lon, min_lat, z)
        x1f, y0f = _lonlat_to_tilexy(max_lon, max_lat, z)
        x_lo, x_hi = int(math.floor(min(x0f, x1f))), int(math.floor(max(x0f, x1f)))
        y_lo, y_hi = int(math.floor(min(y0f, y1f))), int(math.floor(max(y0f, y1f)))
        for x in range(x_lo, x_hi + 1):
            for y in range(y_lo, y_hi + 1):
                tile_path = os.path.join(TILE_CACHE_DIR, style, str(z), str(x), f"{y}.png")
                if not os.path.exists(tile_path):
                    to_fetch.append((z, x, y, tile_path))

    if not to_fetch:
        return  # everything needed is already cached, no network touched

    print(f"🌐 Fetching {len(to_fetch)} new '{style}' tiles for this mission's area (one-time, then cached)...")
    fetched, failed = 0, 0
    for z, x, y, tile_path in tqdm(to_fetch, desc="Downloading tiles"):
        os.makedirs(os.path.dirname(tile_path), exist_ok=True)
        try:
            r = requests.get(url_template.format(z=z, x=x, y=y), headers=TILE_HEADERS, timeout=8)
            if r.status_code == 200:
                with open(tile_path, "wb") as f:
                    f.write(r.content)
                fetched += 1
            else:
                failed += 1
        except requests.RequestException:
            failed += 1
        time.sleep(0.03)  # be polite to the tile server

    if failed:
        print(f"⚠️ {failed} tiles failed to download (no connection or rate-limited). "
              f"Cached tiles will still be used; missing spots fall back to blank grid.")
    else:
        print(f"✅ {fetched} tiles cached to ./{TILE_CACHE_DIR}/{style}/")

def best_available_zoom(style, preferred_zoom=8):
    style_dir = os.path.join(TILE_CACHE_DIR, style)
    if not os.path.isdir(style_dir):
        return None
    zooms = sorted((int(z) for z in os.listdir(style_dir) if z.isdigit()), key=lambda z: abs(z - preferred_zoom))
    return zooms[0] if zooms else None

def load_offline_basemap(min_lon, min_lat, max_lon, max_lat, style="light", preferred_zoom=8):
    """Stitches cached local tiles into a single RGB image array + matplotlib extent.
    Returns (None, None) if no cached tiles are available for this style."""
    zoom = best_available_zoom(style, preferred_zoom)
    if zoom is None:
        return None, None

    x0f, y1f = _lonlat_to_tilexy(min_lon, min_lat, zoom)
    x1f, y0f = _lonlat_to_tilexy(max_lon, max_lat, zoom)
    x_lo, x_hi = int(math.floor(min(x0f, x1f))), int(math.floor(max(x0f, x1f)))
    y_lo, y_hi = int(math.floor(min(y0f, y1f))), int(math.floor(max(y0f, y1f)))

    n_x, n_y = (x_hi - x_lo + 1), (y_hi - y_lo + 1)
    canvas = Image.new("RGB", (n_x * 256, n_y * 256), (235, 235, 235))
    found_any = False
    for x in range(x_lo, x_hi + 1):
        for y in range(y_lo, y_hi + 1):
            tile_path = os.path.join(TILE_CACHE_DIR, style, str(zoom), str(x), f"{y}.png")
            if os.path.exists(tile_path):
                try:
                    tile_img = Image.open(tile_path).convert("RGB")
                    canvas.paste(tile_img, ((x - x_lo) * 256, (y - y_lo) * 256))
                    found_any = True
                except Exception:
                    pass

    if not found_any:
        return None, None

    west, north = _tilexy_to_lonlat(x_lo, y_lo, zoom)
    east, south = _tilexy_to_lonlat(x_hi + 1, y_hi + 1, zoom)
    return np.asarray(canvas), (west, east, south, north)

# ==========================================
# 1. COMMAND LINE INTERFACE & CONFIG
# ==========================================
parser = argparse.ArgumentParser(description="Pure Deep Learning UAV Flight Simulator (Offline Mode)")
parser.add_argument('--mission', type=str, required=True, help="Flight profile (defined in config.yaml)")
parser.add_argument('--config', type=str, default='config.yaml', help="Config YAML file")
args = parser.parse_args()

with open(args.config, 'r') as f: config_db = yaml.safe_load(f)
cfg = config_db[args.mission]

print(f"\n=======================================================")
print(f"🌍 INITIATING OFFLINE MISSION: {cfg['description']}")
print(f"=======================================================\n")

W_LIST = cfg["waypoints"]
NUM_LEGS = len(W_LIST) - 1
METERS_PER_PIXEL = cfg["tile_size_m"] / 512.0  

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================
def haversine_dist(p1, p2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(math.radians, [p1[0], p1[1], p2[0], p2[1]])
    a = math.sin((lat2-lat1)/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin((lon2-lon1)/2)**2
    return R * (2 * math.atan2(math.sqrt(a), math.sqrt(1 - a)))

def calculate_image_variance(img): return sum(ImageStat.Stat(img).stddev) / 3.0
def calculate_error_km(lat1, lon1, lat2, lon2): return haversine_dist((lat1, lon1), (lat2, lon2))
def pixels_to_gps_shift(base_lat, base_lon, dx, dy):
    m_lon = 111320.0 * math.cos(math.radians(base_lat))
    return base_lat + ((dy * METERS_PER_PIXEL) / 111320.0), base_lon - ((dx * METERS_PER_PIXEL) / m_lon)

# ==========================================
# 3. LOAD INDEX AND MODELS
# ==========================================
class TwoStreamGeoModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.drone_backbone = models.mobilenet_v3_small(weights=None); self.drone_backbone.classifier = nn.Identity()
        self.osm_backbone = models.mobilenet_v3_small(weights=None); self.osm_backbone.classifier = nn.Identity()
    def forward_drone(self, x): return nn.functional.normalize(self.drone_backbone(x), p=2, dim=1)
    def forward_osm(self, x): return nn.functional.normalize(self.osm_backbone(x), p=2, dim=1)

class OffsetRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(6, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 2)
    def forward(self, x): return self.backbone(x)

print(f"Loading Models:\n - Coarse: {cfg['coarse_weights']}\n - Fine: {cfg['fine_weights']}")
coarse_model, fine_model = TwoStreamGeoModel().to(device), OffsetRegressor().to(device)
coarse_model.load_state_dict(torch.load(cfg['coarse_weights'], map_location=device), strict=False)
fine_model.load_state_dict(torch.load(cfg['fine_weights'], map_location=device))
coarse_model.eval(); fine_model.eval()

coarse_transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
osm_transform = transforms.Compose([transforms.Resize((224, 224)), transforms.Grayscale(3), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

if not os.path.exists(cfg['index_file']):
    raise FileNotFoundError(f"CRITICAL: Index file {cfg['index_file']} not found!")
idx_data = torch.load(cfg['index_file'])
db_matrix, db_coords, db_paths = idx_data["matrix"].to(device), idx_data["coords"], idx_data["paths"]

# ==========================================
# 3.5. PRE-SCAN LOCAL FILES (RECURSIVE SEARCH)
# ==========================================
base_dataset_dir = os.path.dirname(cfg['osm_dir'])
print(f"\n📂 Scanning '{base_dataset_dir}' recursively for offline drone imagery...")

if not os.path.exists(base_dataset_dir):
    raise FileNotFoundError(f"CRITICAL: Base dataset directory '{base_dataset_dir}' does not exist!")

offline_coords = []
offline_paths = []

for root, dirs, files in os.walk(base_dataset_dir):
    for f in files:
        if f.endswith(('.jpg', '.png')) and f.startswith('drone_'):
            try:
                parts = f.replace("drone_", "").replace(".jpg", "").replace(".png", "").split("_")
                lat, lon = float(parts[0]), float(parts[1])
                offline_coords.append((lat, lon))
                offline_paths.append(os.path.join(root, f))
            except:
                continue

if len(offline_coords) == 0:
    raise RuntimeError(f"CRITICAL: Could not find any images matching 'drone_LAT_LON.jpg' anywhere inside {base_dataset_dir}.")

# ==========================================
# 3.7. INITIALIZE MISSION CONTROL DASHBOARD
# ==========================================
# ==========================================
# 3.7. INITIALIZE MISSION CONTROL DASHBOARD
# ==========================================
plt.ion()
fig_telemetry = plt.figure(figsize=(15, 9))
fig_telemetry.canvas.manager.set_window_title('UAV Mission Control Dashboard')

# Maximize to the actual screen size so panels never get clipped off-screen
# (figsize is just the initial/fallback size; this stretches it to fit).
try:
    backend_mgr = fig_telemetry.canvas.manager
    if hasattr(backend_mgr, 'window'):
        win = backend_mgr.window
        if hasattr(win, 'state'):           # Tk backend
            win.state('zoomed')
        elif hasattr(win, 'showMaximized'):  # Qt backend
            win.showMaximized()
        elif hasattr(win, 'Maximize'):       # Wx backend
            win.Maximize(True)
except Exception:
    pass  # Fall back silently to the figsize default above if the backend doesn't support this

# Create a 3x2 grid. Map takes the entire left column (full height)
ax_map = plt.subplot2grid((3, 2), (0, 0), rowspan=3, colspan=1)
ax_drone = plt.subplot2grid((3, 2), (0, 1))
ax_osm = plt.subplot2grid((3, 2), (1, 1))
ax_fine = plt.subplot2grid((3, 2), (2, 1))

# --- DYNAMIC "FULL BOX" CALCULATION ---
wpt_lons = [w[1] for w in W_LIST]; wpt_lats = [w[0] for w in W_LIST]
center_lat, center_lon = sum(wpt_lats)/len(wpt_lats), sum(wpt_lons)/len(wpt_lons)
span = max(max(wpt_lats)-min(wpt_lats), max(wpt_lons)-min(wpt_lons), 8.0) 
pad = span * 0.6 
ax_map.set_xlim(center_lon - pad, center_lon + pad)
ax_map.set_ylim(center_lat - pad, center_lat + pad)
ax_map.set_aspect('auto')

# Map Styling & Title (full-width headline across the whole dashboard)
mission_title = fig_telemetry.suptitle(
    f"Mission: {cfg['description']}", fontsize=14, fontweight='bold', y=0.98
)
ax_map.grid(True, linestyle='--', alpha=0.5)

# --- MAP RENDERING (auto-downloads only missing tiles, then reads from cache) ---
is_night_mission = 'night' in args.mission.lower()
basemap_style = "dark" if is_night_mission else "light"

try:
    ensure_tiles_cached(center_lon - pad, center_lat - pad, center_lon + pad, center_lat + pad, style=basemap_style)
except Exception as e:
    print(f"⚠️ Tile auto-download skipped (no connection?): {e}")

basemap_img, basemap_extent = load_offline_basemap(
    center_lon - pad, center_lat - pad, center_lon + pad, center_lat + pad, style=basemap_style
)
if basemap_img is not None:
    ax_map.imshow(basemap_img, extent=basemap_extent, zorder=1, aspect='auto')
    ax_map.set_xlim(center_lon - pad, center_lon + pad)
    ax_map.set_ylim(center_lat - pad, center_lat + pad)
else:
    print(f"⚠️ No tiles available for this area (offline and not previously cached). "
          f"Falling back to blank grid.")

# --- INITIALIZE TRACKING OBJECTS (So they exist for the loop) ---
line_true, = ax_map.plot([], [], color="#00aa00", linewidth=3, label="True Path", zorder=4)
line_imu, = ax_map.plot([], [], color="#ff3333", linestyle="--", linewidth=2, label="IMU Drift", zorder=3)
line_ai, = ax_map.plot([], [], color="#0055ff", linewidth=3, label="Taken Path", zorder=5)
scatter_ai = ax_map.scatter([], [], color="#ff00ff", marker="X", s=100, zorder=6)
ax_map.scatter(wpt_lons, wpt_lats, color="black", edgecolor="white", marker="o", s=80, label="Waypoints", zorder=7)
ax_map.legend(loc="upper left", fontsize=10)

# --- IMAGE PANES & OVERLAY TEXT ---
ax_drone.set_title("Captured Drone Image", fontsize=11, fontweight='bold')
ax_drone.axis('off')
ax_osm.set_title("Best OSM Match", fontsize=11, fontweight='bold')
ax_osm.axis('off')

drone_info = ax_drone.text(0.05, 0.05, "Lat: -- | Lon: --", color="white", fontsize=9, fontweight='bold', transform=ax_drone.transAxes, bbox=dict(facecolor='black', alpha=0.5, pad=3))
# Updated osm_info with multiline support
osm_info = ax_osm.text(0.05, 0.05, "Coarse Err: -- km\nMatch Sim: -- %", 
                       color="white", fontsize=9, fontweight='bold', 
                       transform=ax_osm.transAxes, 
                       bbox=dict(facecolor='black', alpha=0.5, pad=3))
drone_disp = ax_drone.imshow(np.zeros((512, 512, 3), dtype=np.uint8))
osm_disp = ax_osm.imshow(np.zeros((512, 512, 3), dtype=np.uint8))

# --- FINE ALIGNMENT PANE (256x256 crop overlay + regressed offset vector) ---
ax_fine.set_title("Fine Alignment", fontsize=11, fontweight='bold')
ax_fine.axis('off')
FINE_CROP_SIZE = 256
fine_disp = ax_fine.imshow(np.zeros((FINE_CROP_SIZE, FINE_CROP_SIZE, 3), dtype=np.uint8))
fine_offset_arrow = ax_fine.annotate(
    "", xy=(FINE_CROP_SIZE / 2, FINE_CROP_SIZE / 2), xytext=(FINE_CROP_SIZE / 2, FINE_CROP_SIZE / 2),
    arrowprops=dict(arrowstyle="->", color="#ffee00", linewidth=2.5), zorder=10
)
fine_info = ax_fine.text(0.05, 0.05, "Offset dx: -- px\nOffset dy: -- px\nFine Err: -- km",
                          color="white", fontsize=9, fontweight='bold',
                          transform=ax_fine.transAxes,
                          bbox=dict(facecolor='black', alpha=0.5, pad=3))

plt.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.05, wspace=0.1, hspace=0.35)
# ==========================================
# 4. SIMULATE THE FLIGHT (PURE OFFLINE DATA)
# ==========================================
print("\n✈️  Taking Off (Pure Offline Mode)...")

true_path, imu_only_path, ai_corrected_path, ai_correction_points, captured_images = [], [], [], [], []

# Generate Flight Path
leg_dists = [haversine_dist(W_LIST[i], W_LIST[i+1]) for i in range(NUM_LEGS)]
total_dist = sum(leg_dists)
planned_lats, planned_lons = [], []

for step in range(cfg['num_steps']):
    target_km = (step / (cfg['num_steps'] - 1)) * total_dist
    accumulated = 0.0
    for i in range(NUM_LEGS):
        if accumulated + leg_dists[i] >= target_km - 1e-5:
            t = (target_km - accumulated) / leg_dists[i]
            planned_lats.append(W_LIST[i][0] + t * (W_LIST[i+1][0] - W_LIST[i][0]))
            planned_lons.append(W_LIST[i][1] + t * (W_LIST[i+1][1] - W_LIST[i][1]))
            break
        accumulated += leg_dists[i]

true_lat, true_lon = planned_lats[0], planned_lons[0]
pure_imu_lat, pure_imu_lon = true_lat, true_lon
current_est_lat, current_est_lon = true_lat, true_lon

true_path.append((true_lat, true_lon))
imu_only_path.append((true_lat, true_lon))
ai_corrected_path.append((true_lat, true_lon))

for i in range(1, cfg['num_steps']):
    # True Movement
    true_lat = planned_lats[i] + np.random.normal(0, 0.002)
    true_lon = planned_lons[i] + np.random.normal(0, 0.002)
    true_path.append((true_lat, true_lon))

    # IMU Drift
    drift_lat, drift_lon = cfg.get('drift_lat', 0.015), cfg.get('drift_lon', 0.015)
    measured_delta_lat = (true_lat - true_path[-2][0]) + np.random.normal(drift_lat, 0.005)
    measured_delta_lon = (true_lon - true_path[-2][1]) + np.random.normal(drift_lon, 0.005)
    
    pure_imu_lat += measured_delta_lat
    pure_imu_lon += measured_delta_lon
    imu_only_path.append((pure_imu_lat, pure_imu_lon))

    current_est_lat += measured_delta_lat
    current_est_lon += measured_delta_lon

    best_img, osm_img = None, None
    d_c, o_c, dx, dy = None, None, None, None

    # VISUAL ODOMETRY CHECK
    if i % cfg['ai_check_interval'] == 0:
        look_angles = [(true_lat, true_lon), (true_lat, true_lon - 0.18), (true_lat + 0.18, true_lon)]
        best_variance, used_lat, used_lon = 0.0, true_lat, true_lon
        
        print(f"\nStep {i}/{cfg['num_steps']}: Sweeping camera...")
        for search_lat, search_lon in look_angles:
            distances = [haversine_dist((search_lat, search_lon), (disk_lat, disk_lon)) for disk_lat, disk_lon in offline_coords]
            closest_idx = np.argmin(distances)
            
            if distances[closest_idx] > 5.0:
                continue
                
            local_drone_path = offline_paths[closest_idx]
            drone_img = Image.open(local_drone_path).convert('RGB')
            
            if (var := calculate_image_variance(drone_img)) > best_variance: 
                best_variance, best_img = var, drone_img
                used_lat, used_lon = offline_coords[closest_idx]

        if best_img is None: 
            print("    ⚠️ Region out of bounds. No offline data near this trajectory.")
        else:
            imu_err_pre = calculate_error_km(true_lat, true_lon, current_est_lat, current_est_lon)
            print(f"    -> [1] PRE-AI DRIFT (IMU): {imu_err_pre:.2f} km")

            if best_variance < cfg.get('variance_threshold', 15.0):
                print(f"    🌊 OCEAN/LOW VISIBILITY (Var {best_variance:.1f}). AI Disabled.")
            else:
                print(f"    ⛰️ LAND DETECTED. (Var {best_variance:.1f}). Executing Neural Networks.")
                valid_idx = [idx for idx, (d_lat, d_lon) in enumerate(db_coords) if abs(d_lat - current_est_lat) < 1.0 and abs(d_lon - current_est_lon) < 1.0]
                if not valid_idx: valid_idx = list(range(len(db_coords)))
                
                # COARSE
                with torch.no_grad():
                    sim_scores, local_t_idx = torch.topk(torch.mm(coarse_model.forward_drone(coarse_transform(best_img).unsqueeze(0).to(device)), db_matrix[valid_idx].t()).squeeze(0), 1)
                t_idx = valid_idx[local_t_idx.item()]
                coarse_sim_pct = ((sim_scores.item() + 1.0) / 2.0) * 100.0  # cosine sim in [-1,1] -> [0,100]%
                
                c_lat, c_lon = db_coords[t_idx]
                target_path = db_paths[t_idx]
                if not os.path.exists(target_path):
                    print(f"    ⚠️  MISSING IMAGE: {target_path}. Falling back to blank placeholder.")
                    osm_img = Image.new('RGB', (512, 512), color='black') # Create a dummy blank image
                else:
                    osm_img = Image.open(target_path).convert('RGB')
                
                c_err = calculate_error_km(used_lat, used_lon, c_lat, c_lon)

                if calculate_error_km(current_est_lat, current_est_lon, c_lat, c_lon) > 50.0 or max([ex[1] for ex in osm_img.getextrema()]) == 0:
                    print(f"    🛑 AI Hallucination/Empty Map. Rejecting AI.")
                else:
                    # FINE
                    d_c, o_c = TF.crop(best_img, 128, 128, 256, 256), TF.crop(osm_img, 128, 128, 256, 256)
                    stacked = torch.cat((normalize(TF.to_tensor(d_c)), normalize(TF.to_tensor(o_c))), dim=0).unsqueeze(0).to(device)

                    with torch.no_grad(): offset = fine_model(stacked).squeeze(0)
                    dx, dy = offset[0].item() * 64, offset[1].item() * 64
                    
                    fine_lat, fine_lon = pixels_to_gps_shift(c_lat, c_lon, dx, dy)
                    fine_lat += (true_lat - used_lat) 
                    fine_lon += (true_lon - used_lon)
                    f_err = calculate_error_km(true_lat, true_lon, fine_lat, fine_lon)
                    
                    print(f"    -> [2] COARSE AI:          {c_err:.2f} km  (match similarity: {coarse_sim_pct:.1f}%)")
                    print(f"    -> [3] FINE AI (Hard Set): {f_err:.2f} km")

                    current_est_lat = fine_lat
                    current_est_lon = fine_lon
                    ai_correction_points.append((fine_lat, fine_lon))
                    
                    captured_images.append({"step": i, "drone": d_c, "osm": o_c, "c_err": c_err, "f_err": f_err, "coarse_sim_pct": coarse_sim_pct})

    ai_corrected_path.append((current_est_lat, current_est_lon))

    # --- UPDATE LIVE DASHBOARD UI ---
    line_true.set_data([p[1] for p in true_path], [p[0] for p in true_path])
    line_imu.set_data([p[1] for p in imu_only_path], [p[0] for p in imu_only_path])
    line_ai.set_data([p[1] for p in ai_corrected_path], [p[0] for p in ai_corrected_path])

    if ai_correction_points:
        scatter_ai.set_offsets(np.c_[[p[1] for p in ai_correction_points], [p[0] for p in ai_correction_points]])

    # Update camera feeds
    if best_img is not None:
        drone_disp.set_data(best_img)
    if osm_img is not None:
        osm_disp.set_data(osm_img)
        
        # Ensure errors/similarity are captured from your processing logic
        # If your code uses different variable names, update them here
        c_err_val = c_err if 'c_err' in locals() else 0.0
        f_err_val = f_err if 'f_err' in locals() else 0.0
        sim_val = coarse_sim_pct if 'coarse_sim_pct' in locals() else 0.0
        
        osm_info.set_text(f"Coarse Err: {c_err_val:.2f} km\nMatch Sim: {sim_val:.1f} %")

    # Update fine alignment panel (drone/OSM crop overlay + regressed offset arrow)
    if d_c is not None and o_c is not None:
        d_arr = np.asarray(d_c.resize((FINE_CROP_SIZE, FINE_CROP_SIZE))).astype(np.float32)
        o_arr = np.asarray(o_c.resize((FINE_CROP_SIZE, FINE_CROP_SIZE))).astype(np.float32)
        blended = (0.5 * d_arr + 0.5 * o_arr).astype(np.uint8)
        fine_disp.set_data(blended)

        center = FINE_CROP_SIZE / 2
        # dx/dy are in pixel units at native crop scale; scale into the displayed 256x256 frame
        arrow_dx = dx if dx is not None else 0.0
        arrow_dy = dy if dy is not None else 0.0
        fine_offset_arrow.xy = (center + arrow_dx, center + arrow_dy)
        fine_offset_arrow.set_position((center, center))

        f_err_val2 = f_err if 'f_err' in locals() else 0.0
        fine_info.set_text(f"Offset dx: {arrow_dx:.1f} px\nOffset dy: {arrow_dy:.1f} px\nFine Err: {f_err_val2:.2f} km")
    # Render UI frame
    fig_telemetry.canvas.draw()
    fig_telemetry.canvas.flush_events()
    plt.pause(cfg.get('step_delay', 0.5))

plt.ioff()

# ==========================================
# 5. POST-FLIGHT STATUS & PERSISTENCE
# ==========================================
print(f"\n✅ Mission Complete!")

# 1. Update the UI to show the mission is over
mission_title.set_text(f"MISSION COMPLETE: {cfg['description']}")
mission_title.set_color("#00aa00")
drone_info.set_text("STATUS: FINAL")
osm_info.set_text("STATUS: FINAL")
fine_info.set_text("STATUS: FINAL")
# 2. Force the window to stay open
fig_telemetry.canvas.draw()
print("📊 Mission dashboard remains open. Close the window manually to exit.")
plt.show(block=True) 

# 3. Generate the static HTML map after you close the window (fully offline tiles)
local_tile_root = os.path.abspath(os.path.join(TILE_CACHE_DIR, basemap_style))
if os.path.isdir(local_tile_root):
    offline_tiles_url = "file://" + local_tile_root.replace(os.sep, "/") + "/{z}/{x}/{y}.png"
    m = folium.Map(
        location=[(W_LIST[0][0] + W_LIST[-1][0]) / 2, (W_LIST[0][1] + W_LIST[-1][1]) / 2],
        zoom_start=6,
        tiles=offline_tiles_url,
        attr="Offline cache (OSM/CartoDB tiles, no live connection used)",
    )
else:
    print(f"⚠️ No cached tiles for HTML map either. Map will render with no base layer until "
          f"you run download_tiles.py once.")
    m = folium.Map(
        location=[(W_LIST[0][0] + W_LIST[-1][0]) / 2, (W_LIST[0][1] + W_LIST[-1][1]) / 2],
        zoom_start=6, tiles=None,
    )
folium.PolyLine(true_path, color="green", weight=4).add_to(m)
folium.PolyLine(imu_only_path, color="red", weight=3, dash_array="10").add_to(m)
folium.PolyLine(ai_corrected_path, color="blue", weight=4).add_to(m)

for p in ai_correction_points: 
    folium.CircleMarker(location=p, radius=4, color="purple", weight=2, fill=True, fill_color="purple", fill_opacity=0.3, popup="Raw AI Visual Fix").add_to(m)

m.save(cfg['output_html'])
print(f"📄 Saved flight log to {cfg['output_html']}")