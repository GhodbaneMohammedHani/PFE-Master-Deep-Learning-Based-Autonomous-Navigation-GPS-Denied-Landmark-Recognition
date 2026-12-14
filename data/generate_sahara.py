import osmium, shapely.wkb, math, os, random
from shapely.geometry import box
from shapely.strtree import STRtree
from PIL import Image, ImageDraw
import pandas as pd
from tqdm import tqdm

PBF_FILE = "algeria-260309.osm.pbf"
OUTPUT_DIR = "dataset_sahara"
CSV_PATH = "dataset_sahara/sahara_labels.csv"
os.makedirs(OUTPUT_DIR, exist_ok=True)

START_POS = (32.49, 3.67)  # Ghardaïa
END_POS = (27.87, -0.29)   # Adrar

NUM_TILES = 2500 # 1000 tiles is enough for the desert
TILE_SIZE_M, IMG_SIZE, LATERAL_NOISE = 40000, 512, 0.20

class MapHandler(osmium.SimpleHandler):
    def __init__(self):
        super(MapHandler, self).__init__()
        self.wkbfab = osmium.geom.WKBFactory()
        self.roads = []
    def way(self, w):
        if 'highway' in w.tags:
            try: self.roads.append(shapely.wkb.loads(self.wkbfab.create_linestring(w), hex=False))
            except: pass

def create_coarse_tile(lat, lon, road_tree, road_list):
    lat_span = TILE_SIZE_M / 111320.0
    lon_span = TILE_SIZE_M / (111320.0 * math.cos(math.radians(lat)))
    minx, miny = lon - lon_span/2, lat - lat_span/2
    maxx, maxy = lon + lon_span/2, lat + lat_span/2
    bbox = box(minx, miny, maxx, maxy)
    r_idx = road_tree.query(bbox)
    local_roads = [road_list[i] for i in r_idx]
    img = Image.new('L', (IMG_SIZE, IMG_SIZE), color=0)
    draw = ImageDraw.Draw(img)
    def px(x, y): return (int(((x - minx) / (maxx - minx)) * IMG_SIZE), int((1 - (y - miny) / (maxy - miny)) * IMG_SIZE))
    for road in local_roads:
        if road.geom_type == 'LineString': draw.line([px(x, y) for x, y in road.coords], fill=255, width=1)
        elif road.geom_type == 'MultiLineString':
            for line in road.geoms: draw.line([px(x, y) for x, y in line.coords], fill=255, width=1)
    return img

print("Loading OSM Roads...")
handler = MapHandler()
handler.apply_file(PBF_FILE, locations=True)
road_tree = STRtree(handler.roads)

labels_data = []
print(f"Generating {NUM_TILES} Sahara tiles...")
for i in tqdm(range(NUM_TILES)):
    t = random.uniform(0, 1)
    lat = START_POS[0] + t * (END_POS[0] - START_POS[0]) + random.uniform(-LATERAL_NOISE, LATERAL_NOISE)
    lon = START_POS[1] + t * (END_POS[1] - START_POS[1]) + random.uniform(-LATERAL_NOISE, LATERAL_NOISE)

    img = create_coarse_tile(lat, lon, road_tree, handler.roads)
    filename = f"osm_sahara_{lat:.5f}_{lon:.5f}.png"
    img.save(os.path.join(OUTPUT_DIR, filename))
    labels_data.append({"image_id": filename, "latitude": lat, "longitude": lon})

pd.DataFrame(labels_data).to_csv(CSV_PATH, index=False)
print("Done!")
import ee, os, requests, time
import pandas as pd
from tqdm import tqdm

# 1. Initialize Earth Engine
try:
    ee.Initialize(project='long-range-navigation-system')
except Exception:
    ee.Authenticate()
    ee.Initialize(project='long-range-navigation-system')

CSV_PATH = "dataset_sahara/sahara_labels.csv"
OUTPUT_DIR = "dataset_sahara/drone"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 2. Define Satellite Source
gee_day = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED") \
    .filterDate('2023-06-01', '2023-09-30') \
    .median().visualize(bands=['B4', 'B3', 'B2'], min=0, max=3000)

df = pd.read_csv(CSV_PATH)
print(f"Downloading {len(df)} Saharan Drone Images...")

# 3. Robust Download Function
def download_robustly(region, img_path, max_retries=4):
    for attempt in range(max_retries):
        try:
            # Get the dynamic URL
            url = gee_day.getThumbURL({'region': region, 'dimensions': 512, 'format': 'jpg'})

            # INCREASED TIMEOUT TO 30 SECONDS
            response = requests.get(url, timeout=30)

            if response.status_code == 200:
                with open(img_path, 'wb') as f:
                    f.write(response.content)
                return True
            elif response.status_code == 429: # Rate limit hit
                time.sleep(5 * (attempt + 1))
            else:
                time.sleep(2)

        except requests.exceptions.RequestException as e:
            # If it times out or disconnects, just print a warning and try again
            print(f"\n  [Warning] Connection issue on attempt {attempt+1}: {e}. Retrying...")
            time.sleep(3)

    return False

# 4. Main Loop
for idx, row in tqdm(df.iterrows(), total=len(df)):
    img_name = f"drone_{row['latitude']:.5f}_{row['longitude']:.5f}.jpg"
    img_path = os.path.join(OUTPUT_DIR, img_name)

    # Skip if already downloaded (Allows you to resume after stopping!)
    if os.path.exists(img_path):
        continue

    # 20km radius = 40x40km bounding box
    region = ee.Geometry.Point([row['longitude'], row['latitude']]).buffer(20000).bounds()

    success = download_robustly(region, img_path)

    if not success:
        print(f"\n❌ Failed to download {img_name} after 4 retries. Skipping.")

    # Respect Google API limits
    time.sleep(0.5)

print("\n✅ Saharan drone images downloaded!")