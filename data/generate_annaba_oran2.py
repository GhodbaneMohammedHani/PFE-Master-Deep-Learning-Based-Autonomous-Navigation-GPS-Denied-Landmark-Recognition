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

# Fetch optical imagery from Summer 2023 (low cloud cover)
gee_day = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED") \
    .filterDate('2023-06-01', '2023-09-30') \
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 5)) \
    .median() \
    .visualize(bands=['B4', 'B3', 'B2'], min=0, max=3000)

# ==========================================
# 2. CONFIGURATION (ANNABA -> ORAN)
# ==========================================
PBF_FILE = "algeria-260309.osm.pbf" # Your local Algeria OSM file
OUTPUT_DIR_OSM = "dataset_annaba_oran/osm_paired"
OUTPUT_DIR_DRONE = "dataset_annaba_oran/drone"
CSV_PATH = "dataset_annaba_oran/labels.csv"

os.makedirs(OUTPUT_DIR_OSM, exist_ok=True)
os.makedirs(OUTPUT_DIR_DRONE, exist_ok=True)

# Northern Algeria Corridor
W_LIST = [
    (36.90, 7.76),  # Annaba
    (35.69, -0.63)  # Oran
]
NUM_LEGS = len(W_LIST) - 1

NUM_TILES = 2500           # 2,500 images for the 800km route
TILE_SIZE_M = 40000        # 40x40 km physical footprint
IMG_SIZE = 512             # Output Resolution
LATERAL_NOISE = 0.15       # +/- 15 km drift buffer (Creates a 30km wide corridor)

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

    # Draw Roads (Thickness = 3 for Deep Homography Gradient Convergence)
    for road in local_roads:
        if road.geom_type == 'LineString':
            draw.line([px(x, y) for x, y in road.coords], fill=255, width=3)
        elif road.geom_type == 'MultiLineString':
            for line in road.geoms:
                draw.line([px(x, y) for x, y in line.coords], fill=255, width=3)

    return img

# ==========================================
# 4. GENERATE TARGET COORDINATES (Run Once)
# ==========================================
def haversine_dist(p1, p2):
    R = 6371.0
    lat1, lon1 = math.radians(p1[0]), math.radians(p1[1])
    lat2, lon2 = math.radians(p2[0]), math.radians(p2[1])
    a = math.sin((lat2-lat1)/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin((lon2-lon1)/2)**2
    return R * (2 * math.atan2(math.sqrt(a), math.sqrt(1 - a)))

if not os.path.exists(CSV_PATH):
    print(f"📍 Calculating true distances for flight path...")
    
    leg_distances = [haversine_dist(W_LIST[i], W_LIST[i+1]) for i in range(NUM_LEGS)]
    total_route_dist = sum(leg_distances)
    print(f"✈️ Total Flight Distance: {total_route_dist:.1f} km")
    
    print(f"📍 Generating {NUM_TILES} equally distributed flight coordinates...")
    labels_data = []
    
    for _ in range(NUM_TILES):
        rand_km = random.uniform(0, total_route_dist)
        
        accumulated = 0.0
        for i in range(NUM_LEGS):
            if accumulated + leg_distances[i] >= rand_km:
                t = (rand_km - accumulated) / leg_distances[i]
                start, end = W_LIST[i], W_LIST[i+1]
                break
            accumulated += leg_distances[i]
            
        # Interpolate the exact GPS coordinate and add lateral drift noise
        lat = start[0] + t * (end[0] - start[0]) + random.uniform(-LATERAL_NOISE, LATERAL_NOISE)
        lon = start[1] + t * (end[1] - start[1]) + random.uniform(-LATERAL_NOISE, LATERAL_NOISE)
        
        # Consistent unified naming convention (matches coastal dataset structure)
        labels_data.append({
            "image_id": f"osm_{lat:.5f}_{lon:.5f}.png",
            "latitude": lat,
            "longitude": lon
        })
    
    pd.DataFrame(labels_data).to_csv(CSV_PATH, index=False)
    print("✅ Coordinates generated and locked into CSV!")

# ==========================================
# 5. EXECUTE PIPELINE (Crash-Proof / Resumable)
# ==========================================
print("\n🗺️ Loading Algeria OSM Roads into RAM (This takes ~1 minute)...")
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

print("\n🎉 Dataset completely finished! Ready for PyTorch Training.")