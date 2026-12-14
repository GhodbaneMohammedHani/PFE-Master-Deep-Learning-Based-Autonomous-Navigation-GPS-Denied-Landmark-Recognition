import osmium
import shapely.wkb
import math
import os
from shapely.geometry import box
from shapely.strtree import STRtree
from PIL import Image, ImageDraw
import pandas as pd
from tqdm import tqdm

PBF_FILE = "algeria-260309.osm.pbf"
CSV_PATH = "dataset/labels.csv"
OUTPUT_DIR = "dataset/osm_paired"
os.makedirs(OUTPUT_DIR, exist_ok=True)
IMG_SIZE, TILE_SIZE_M = 512, 40000

# ==========================================
# 1. OPTIMIZED OSM HANDLER (Roads Only)
# ==========================================
class MapHandler(osmium.SimpleHandler):
    def __init__(self):
        super(MapHandler, self).__init__()
        self.wkbfab = osmium.geom.WKBFactory()
        self.roads = []

    def way(self, w):
        # We only keep roads. Buildings are sub-pixel at 40km and cause massive lag.
        if 'highway' in w.tags:
            try:
                geom = shapely.wkb.loads(self.wkbfab.create_linestring(w), hex=False)
                self.roads.append(geom)
            except Exception: pass

# ==========================================
# 2. LIGHTNING-FAST RASTERIZER
# ==========================================
def create_coarse_tile(lat, lon, road_tree, road_list):
    lat_span = TILE_SIZE_M / 111320.0
    lon_span = TILE_SIZE_M / (111320.0 * math.cos(math.radians(lat)))

    minx, miny = lon - lon_span/2, lat - lat_span/2
    maxx, maxy = lon + lon_span/2, lat + lat_span/2
    bbox = box(minx, miny, maxx, maxy)

    # Fast Spatial Query
    r_idx = road_tree.query(bbox)
    local_roads = [road_list[i] for i in r_idx]

    # Black canvas
    img = Image.new('L', (IMG_SIZE, IMG_SIZE), color=0)
    draw = ImageDraw.Draw(img)

    # Fast Coordinate-to-Pixel mapper
    def px(x, y):
        return (int(((x - minx) / (maxx - minx)) * IMG_SIZE),
                int((1 - (y - miny) / (maxy - miny)) * IMG_SIZE))

    # Draw Roads directly (No expensive Shapely .intersection() math)
    for road in local_roads:
        if road.geom_type == 'LineString':
            pts = [px(x, y) for x, y in road.coords]
            draw.line(pts, fill=255, width=1)
        elif road.geom_type == 'MultiLineString':
            for line in road.geoms:
                pts = [px(x, y) for x, y in line.coords]
                draw.line(pts, fill=255, width=1)

    return img

# ==========================================
# 3. EXECUTE
# ==========================================
print("Loading OSM Roads into RAM (Skipping buildings for speed)...")
handler = MapHandler()
handler.apply_file(PBF_FILE, locations=True)

print("Building Spatial Index...")
road_tree = STRtree(handler.roads)

df = pd.read_csv(CSV_PATH)
print(f"Generating {len(df)} Exact Matched OSM Tiles...")

for idx, row in tqdm(df.iterrows(), total=len(df)):
    img = create_coarse_tile(row['latitude'], row['longitude'], road_tree, handler.roads)
    img.save(os.path.join(OUTPUT_DIR, f"osm_{row['latitude']:.5f}_{row['longitude']:.5f}.png"))

print("✅ Done! That should have been much faster.")