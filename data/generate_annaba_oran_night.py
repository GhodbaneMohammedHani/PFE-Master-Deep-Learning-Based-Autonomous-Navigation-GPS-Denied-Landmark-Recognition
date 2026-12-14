import osmium
import shapely.wkb
import math
import os
import random
import requests
import time
import ee
from shapely.geometry import box
from shapely.strtree import STRtree
from PIL import Image, ImageDraw
import pandas as pd
from tqdm import tqdm

# ==========================================
# 1. INITIALIZE EARTH ENGINE
# ==========================================
print("Connecting to Google Earth Engine...")
try:
    ee.Initialize()
except Exception:
    ee.Authenticate()
    ee.Initialize()

# VIIRS DNB — captures emitted city lights at night.
# Gaussian blur smooths the 500m blocks into glowing orbs,
# exactly matching the working pipeline from generate_dataset.py.
raw_night = ee.ImageCollection("NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG") \
    .filterDate('2023-01-01', '2023-12-31') \
    .select('avg_rad') \
    .median()

smoothed_night = raw_night.convolve(ee.Kernel.gaussian(radius=3, sigma=1.5, units='pixels'))

gee_night = smoothed_night.visualize(
    min=0.5,
    max=12.0,
    palette=['000000', '000033', '800080', 'ffaa00', 'ffffff']
)

# ==========================================
# 2. CONFIGURATION (ANNABA -> ORAN, NIGHT)
# ==========================================
PBF_FILE         = "algeria-260309.osm.pbf"
OUTPUT_DIR_OSM   = "dataset_annaba_oran_night/osm_paired"
OUTPUT_DIR_DRONE = "dataset_annaba_oran_night/drone"
CSV_PATH         = "dataset_annaba_oran_night/labels.csv"

os.makedirs(OUTPUT_DIR_OSM, exist_ok=True)
os.makedirs(OUTPUT_DIR_DRONE, exist_ok=True)

W_LIST = [
    (36.90, 7.76),   # Annaba
    (35.69, -0.63)   # Oran
]
NUM_LEGS = len(W_LIST) - 1

NUM_TILES     = 2500
TILE_SIZE_M   = 40000
IMG_SIZE      = 512
LATERAL_NOISE = 0.15

# ==========================================
# 3. OSM HANDLER & RASTERIZER
# ==========================================
class MapHandler(osmium.SimpleHandler):
    def __init__(self):
        super(MapHandler, self).__init__()
        self.wkbfab = osmium.geom.WKBFactory()
        self.roads  = []

    def way(self, w):
        if 'highway' in w.tags:
            try:
                geom = shapely.wkb.loads(self.wkbfab.create_linestring(w), hex=False)
                self.roads.append(geom)
            except Exception:
                pass

def create_coarse_tile(lat, lon, road_tree, road_list):
    lat_span = TILE_SIZE_M / 111320.0
    lon_span = TILE_SIZE_M / (111320.0 * math.cos(math.radians(lat)))

    minx, miny = lon - lon_span / 2, lat - lat_span / 2
    maxx, maxy = lon + lon_span / 2, lat + lat_span / 2
    bbox = box(minx, miny, maxx, maxy)

    r_idx       = road_tree.query(bbox)
    local_roads = [road_list[i] for i in r_idx]

    img  = Image.new('L', (IMG_SIZE, IMG_SIZE), color=0)
    draw = ImageDraw.Draw(img)

    def px(x, y):
        return (
            int(((x - minx) / (maxx - minx)) * IMG_SIZE),
            int((1 - (y - miny) / (maxy - miny)) * IMG_SIZE)
        )

    for road in local_roads:
        if road.geom_type == 'LineString':
            draw.line([px(x, y) for x, y in road.coords], fill=255, width=3)
        elif road.geom_type == 'MultiLineString':
            for line in road.geoms:
                draw.line([px(x, y) for x, y in line.coords], fill=255, width=3)

    return img



# ==========================================
# 5. GENERATE TARGET COORDINATES (Run Once)
# ==========================================
def haversine_dist(p1, p2):
    R = 6371.0
    lat1, lon1 = math.radians(p1[0]), math.radians(p1[1])
    lat2, lon2 = math.radians(p2[0]), math.radians(p2[1])
    a = math.sin((lat2 - lat1) / 2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2)**2
    return R * (2 * math.atan2(math.sqrt(a), math.sqrt(1 - a)))

if not os.path.exists(CSV_PATH):
    print("📍 Calculating true distances for flight path...")
    leg_distances    = [haversine_dist(W_LIST[i], W_LIST[i + 1]) for i in range(NUM_LEGS)]
    total_route_dist = sum(leg_distances)
    print(f"✈️  Total Flight Distance: {total_route_dist:.1f} km")

    print(f"📍 Generating {NUM_TILES} equally distributed night flight coordinates...")
    labels_data = []

    for _ in range(NUM_TILES):
        rand_km     = random.uniform(0, total_route_dist)
        accumulated = 0.0

        for i in range(NUM_LEGS):
            if accumulated + leg_distances[i] >= rand_km:
                t          = (rand_km - accumulated) / leg_distances[i]
                start, end = W_LIST[i], W_LIST[i + 1]
                break
            accumulated += leg_distances[i]

        lat = start[0] + t * (end[0] - start[0]) + random.uniform(-LATERAL_NOISE, LATERAL_NOISE)
        lon = start[1] + t * (end[1] - start[1]) + random.uniform(-LATERAL_NOISE, LATERAL_NOISE)

        labels_data.append({
            "image_id"  : f"osm_{lat:.5f}_{lon:.5f}.png",
            "latitude"  : lat,
            "longitude" : lon
        })

    pd.DataFrame(labels_data).to_csv(CSV_PATH, index=False)
    print("✅ Coordinates generated and locked into CSV!")

# ==========================================
# 6. EXECUTE PIPELINE (Crash-Proof / Resumable)
# ==========================================
print("\n🗺️  Loading Algeria OSM Roads into RAM (~1 minute)...")
handler = MapHandler()
handler.apply_file(PBF_FILE, locations=True)

print("⚙️  Building Spatial Index...")
road_tree = STRtree(handler.roads)

df = pd.read_csv(CSV_PATH)
print(f"\n🚀 Processing {len(df)} locations (OSM Maps & VIIRS Night Images)...")

for _, row in tqdm(df.iterrows(), total=len(df)):
    lat, lon = row['latitude'], row['longitude']

    osm_path   = os.path.join(OUTPUT_DIR_OSM,   row['image_id'])
    drone_path = os.path.join(OUTPUT_DIR_DRONE, f"drone_{lat:.5f}_{lon:.5f}.jpg")

    # A) Generate OSM Tile (if missing)
    if not os.path.exists(osm_path):
        img = create_coarse_tile(lat, lon, road_tree, handler.roads)
        img.save(osm_path)

    # B) Download VIIRS Night Image + postprocess (if missing)
    if not os.path.exists(drone_path):
        region = ee.Geometry.Point([lon, lat]).buffer(20000).bounds()

        for attempt in range(4):
            try:
                url      = gee_night.getThumbURL({'region': region, 'dimensions': 512, 'format': 'jpg'})
                response = requests.get(url, timeout=30)

                if response.status_code == 200:
                    with open(drone_path, 'wb') as f:
                        f.write(response.content)
                    break

                elif response.status_code == 429:
                    time.sleep(5 * (attempt + 1))
                else:
                    time.sleep(2)

            except requests.exceptions.RequestException as e:
                print(f"\n  [Warning] Attempt {attempt + 1}: {e}. Retrying...")
                time.sleep(3)

        time.sleep(0.5)

print("\n🎉 Night dataset complete! Ready for PyTorch Training.")