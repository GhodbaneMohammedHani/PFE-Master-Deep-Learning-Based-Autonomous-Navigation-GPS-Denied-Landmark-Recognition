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
try: 
    ee.Initialize()
except Exception: 
    ee.Authenticate()
    ee.Initialize()

gee_day = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED") \
    .filterDate('2023-06-01', '2023-09-30') \
    .median() \
    .visualize(bands=['B4', 'B3', 'B2'], min=0, max=3000)

# ==========================================
# 2. CONFIGURATION (HIGH-RES COASTAL ROUTE)
# ==========================================
PBF_FILE = "western_med.osm.pbf" 
OUTPUT_DIR_OSM = "dataset_med/osm_paired"
OUTPUT_DIR_DRONE = "dataset_med/drone"
CSV_PATH = "dataset_med/med_labels.csv"

os.makedirs(OUTPUT_DIR_OSM, exist_ok=True)
os.makedirs(OUTPUT_DIR_DRONE, exist_ok=True)

# 18 Waypoints perfectly tracing the Moroccan and Spanish coastlines
W_LIST = [
    (35.69, -0.63),  # 1. Oran (Algeria)
    (35.31, -1.14),  # 2. Ain Temouchent
    (35.08, -2.18),  # 3. Ghazaouet
    (35.28, -2.93),  # 4. Nador (Morocco)
    (35.24, -3.93),  # 5. Al Hoceima
    (35.22, -4.38),  # 6. El Jebha 
    (35.45, -4.90),  # 7. Oued Laou 
    (35.75, -5.32),  # 8. Fnideq / Tetouan coast
    (35.89, -5.30),  # 9. Ceuta / Strait of Gibraltar
    (36.43, -5.15),  # 10. Estepona (Spain)
    (36.75, -2.81),  # 11. Almeria
    (37.60, -0.98),  # 12. Cartagena
    (38.85,  0.10),  # 13. Denia / Javea
    (39.43, -0.30),  # 14. Valencia 
    (39.95,  0.05),  # 15. Castellon 
    (40.70,  0.85),  # 16. Ebro Delta 
    (41.10,  1.25),  # 17. Tarragona 
    (41.38,  2.16)   # 18. Barcelona (Landing)
]
NUM_LEGS = len(W_LIST) - 1

NUM_TILES = 5000  
TILE_SIZE_M = 40000        # 40x40 km area
IMG_SIZE = 512             # Output Resolution
LATERAL_NOISE = 0.20       # +/- 20 km drift buffer

# ==========================================
# 3. OSM HANDLER & RASTERIZER
# ==========================================
class MapHandler(osmium.SimpleHandler):
    def __init__(self):
        super(MapHandler, self).__init__()
        self.wkbfab = osmium.geom.WKBFactory()
        self.roads = []
        
    def way(self, w):
        # We extract ONLY roads for the 40km high-altitude CNN matching
        if 'highway' in w.tags:
            try:
                geom = shapely.wkb.loads(self.wkbfab.create_linestring(w), hex=False)
                self.roads.append(geom)
            except Exception: pass

def create_coarse_tile(lat, lon, road_tree, road_list):
    lat_span = TILE_SIZE_M / 111320.0
    lon_span = TILE_SIZE_M / (111320.0 * math.cos(math.radians(lat)))
    
    minx, miny = lon - lon_span/2, lat - lat_span/2
    maxx, maxy = lon + lon_span/2, lat + lat_span/2
    bbox = box(minx, miny, maxx, maxy)
    
    # Fast Spatial Query
    r_idx = road_tree.query(bbox)
    local_roads = [road_list[i] for i in r_idx] 
    
    img = Image.new('L', (IMG_SIZE, IMG_SIZE), color=0)
    draw = ImageDraw.Draw(img)
    
    def px(x, y):
        return (int(((x - minx) / (maxx - minx)) * IMG_SIZE), 
                int((1 - (y - miny) / (maxy - miny)) * IMG_SIZE))

    # Draw Roads
    for road in local_roads:
        if road.geom_type == 'LineString':
            draw.line([px(x, y) for x, y in road.coords], fill=255, width=1)
        elif road.geom_type == 'MultiLineString':
            for line in road.geoms:
                draw.line([px(x, y) for x, y in line.coords], fill=255, width=1)

    return img

# ==========================================
# 4. GENERATE TARGET COORDINATES (Run Once)
# ==========================================
if not os.path.exists(CSV_PATH):
    print(f"📍 Generating {NUM_TILES} high-res coastal flight coordinates...")
    labels_data = []
    
    for _ in range(NUM_TILES):
        # Pick a random leg to ensure even geographic distribution
        leg_idx = random.randint(0, NUM_LEGS - 1)
        start = W_LIST[leg_idx]
        end = W_LIST[leg_idx + 1]
            
        t = random.uniform(0, 1)
        lat = start[0] + t * (end[0] - start[0]) + random.uniform(-LATERAL_NOISE, LATERAL_NOISE)
        lon = start[1] + t * (end[1] - start[1]) + random.uniform(-LATERAL_NOISE, LATERAL_NOISE)
        
        labels_data.append({"image_id": f"osm_med_{lat:.5f}_{lon:.5f}.png", "latitude": lat, "longitude": lon})
    
    pd.DataFrame(labels_data).to_csv(CSV_PATH, index=False)
    print("✅ Coordinates generated and locked into CSV!")

# ==========================================
# 5. EXECUTE PIPELINE (Crash-Proof / Resumable)
# ==========================================
print("\n🗺️ Loading Western Mediterranean OSM Roads into RAM (This takes ~1 minute)...")
handler = MapHandler()
handler.apply_file(PBF_FILE, locations=True)

print("⚙️ Building Spatial Index...")
road_tree = STRtree(handler.roads)

df = pd.read_csv(CSV_PATH)
print(f"\n🚀 Processing {len(df)} locations (OSM Maps & Satellite Images)...")

for idx, row in tqdm(df.iterrows(), total=len(df)):
    lat, lon = row['latitude'], row['longitude']
    
    osm_path = os.path.join(OUTPUT_DIR_OSM, row['image_id'])
    drone_path = os.path.join(OUTPUT_DIR_DRONE, f"drone_{lat:.5f}_{lon:.5f}.jpg")
    
    # A) Generate OSM Tile (if missing)
    if not os.path.exists(osm_path):
        img = create_coarse_tile(lat, lon, road_tree, handler.roads)
        img.save(osm_path)
        
    # B) Download Satellite Drone Image (if missing)
    if not os.path.exists(drone_path):
        region = ee.Geometry.Point([lon, lat]).buffer(20000).bounds() # 20km radius = 40km box
        
        # Robust Google Earth Engine Retry Loop
        for attempt in range(4):
            try:
                url = gee_day.getThumbURL({'region': region, 'dimensions': 512, 'format': 'jpg'})
                response = requests.get(url, timeout=30)
                
                if response.status_code == 200:
                    with open(drone_path, 'wb') as f:
                        f.write(response.content)
                    break # Success, exit retry loop
                elif response.status_code == 429:
                    time.sleep(5) # Hit Rate Limit, cool down
            except Exception as e:
                time.sleep(3) # Connection dropped, wait and retry
                
        # Be polite to Google servers
        time.sleep(0.5) 

print("\n🎉 Grand Coastal Dataset completely finished! ")