import osmium
import shapely.wkb
from shapely.geometry import box
from shapely.strtree import STRtree
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import math
import time


PBF_FILE = "./algeria-260309.osm.pbf" # Make sure this matches your file name!
LAT, LON = 35.69, -0.63             # Target Location (Oran, Algeria)
TILE_SIZE_M = 40000                 # 40x40 km physical footprint
IMG_SIZE = 512                      # CNN Image Resolution

# ==========================================
# 2. OSM DATA EXTRACTOR
# ==========================================
class RoadHandler(osmium.SimpleHandler):
    def __init__(self):
        super(RoadHandler, self).__init__()
        self.wkbfab = osmium.geom.WKBFactory()
        self.roads = []

    def way(self, w):
        # Extract only highways/roads
        if 'highway' in w.tags:
            try:
                geom = shapely.wkb.loads(self.wkbfab.create_linestring(w), hex=False)
                self.roads.append(geom)
            except Exception:
                pass

print(f"Loading OSM data from {PBF_FILE} into RAM...")
start_time = time.time()
handler = RoadHandler()
handler.apply_file(PBF_FILE, locations=True)
print(f"Loaded {len(handler.roads)} roads in {time.time() - start_time:.2f} seconds.")

# Build Spatial Index for lightning-fast querying
road_tree = STRtree(handler.roads)

# ==========================================
# 3. GEOSPATIAL MATH (Bounding Box)
# ==========================================
# Convert 40km into decimal degrees, accounting for Earth's curvature (Cosine of Latitude)
lat_span = TILE_SIZE_M / 111320.0
lon_span = TILE_SIZE_M / (111320.0 * math.cos(math.radians(LAT)))

minx, miny = LON - lon_span/2, LAT - lat_span/2
maxx, maxy = LON + lon_span/2, LAT + lat_span/2
bbox = box(minx, miny, maxx, maxy)

# Query only the roads that physically intersect our 40km box
r_idx = road_tree.query(bbox)
local_roads = [handler.roads[i].intersection(bbox) for i in r_idx if handler.roads[i].intersects(bbox)]

# ==========================================
# 4. RASTERIZATION (Vector to Pixel Grid)
# ==========================================
# Create a blank black image matrix
img = Image.new('L', (IMG_SIZE, IMG_SIZE), color=0)
draw = ImageDraw.Draw(img)

# Mathematical mapper from GPS coords to Pixel coordinates
def map_to_pixels(x, y):
    px = int(((x - minx) / (maxx - minx)) * IMG_SIZE)
    # Image Y-axis goes down, so we subtract from 1
    py = int((1 - (y - miny) / (maxy - miny)) * IMG_SIZE) 
    return px, py

# "Burn" the vectors into the image pixels (width=3 for gradient optimization)
for road in local_roads:
    if road.geom_type == 'LineString':
        pts = [map_to_pixels(x, y) for x, y in road.coords]
        draw.line(pts, fill=255, width=3)
    elif road.geom_type == 'MultiLineString':
        for line in road.geoms:
            pts = [map_to_pixels(x, y) for x, y in line.coords]
            draw.line(pts, fill=255, width=3)

# ==========================================
# 5. MATPLOTLIB VISUALIZATION
# ==========================================
print("Rendering plots...")
fig, axes = plt.subplots(1, 2, figsize=(14, 7))

# --- PLOT 1: The Raw Vector Data ---
# Plotting the raw mathematical coordinates
for road in local_roads:
    if road.geom_type == 'LineString':
        x, y = road.xy
        axes[0].plot(x, y, color='blue', linewidth=0.8)
    elif road.geom_type == 'MultiLineString':
        for line in road.geoms:
            x, y = line.xy
            axes[0].plot(x, y, color='blue', linewidth=0.8)

# Set axes limits to the bounding box
axes[0].set_xlim(minx, maxx)
axes[0].set_ylim(miny, maxy)
# Adjust aspect ratio based on latitude so it doesn't look stretched
axes[0].set_aspect(1 / math.cos(math.radians(LAT)))
axes[0].set_title(f"1. Raw Topological Vectors (OSM)\nCoordinates: Float64 [Lat, Lon]", fontsize=12, fontweight='bold')
axes[0].set_xlabel("Longitude")
axes[0].set_ylabel("Latitude")
axes[0].grid(True, linestyle='--', alpha=0.5)

# --- PLOT 2: The CNN Raster Input ---
# Plotting the resulting image matrix
axes[1].imshow(img, cmap='gray')
axes[1].set_title(f"2. Rasterized Tensor Image\nMatrix: {IMG_SIZE}x{IMG_SIZE} Pixels [0, 255]", fontsize=12, fontweight='bold')
axes[1].axis('off') # Hide axes because it's now just pixels, not GPS coordinates

plt.suptitle(f"Vector-to-Raster Conversion Pipeline (Target: Oran, Algeria)", fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()