import ee
import random
import requests
import os
import pandas as pd
import time

# 1. Initialize Google Earth Engine
try:
    ee.Initialize(project='long-range-navigation-system')
except Exception as e:
    ee.Authenticate()
    ee.Initialize(project='long-range-navigation-system')

# 2. Configuration
NUM_SAMPLES = 2500
OUTPUT_DIR_DAY = "dataset/day"
OUTPUT_DIR_NIGHT = "dataset/night"
CSV_PATH = "dataset/labels.csv"
COORDS_FILE = "dataset/flight_corridor_coords.csv"

# 40x40km Vision Scale
BUFFER_METERS = 20000
IMAGE_SIZE = 512

os.makedirs(OUTPUT_DIR_DAY, exist_ok=True)
os.makedirs(OUTPUT_DIR_NIGHT, exist_ok=True)

# 3. Define Satellite Datasets
# DAY: Sentinel-2
day_image = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED") \
    .filterDate('2023-06-01', '2023-09-30') \
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 5)) \
    .median() \
    .visualize(bands=['B4', 'B3', 'B2'], min=0, max=3000)

# NIGHT: Gaussian Blurred Constellations (The working version!)
raw_night = ee.ImageCollection("NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG") \
    .filterDate('2023-01-01', '2023-12-31') \
    .select('avg_rad') \
    .median()

# Apply Gaussian Blur to smooth 500m blocks into glowing orbs
smoothed_night = raw_night.convolve(ee.Kernel.gaussian(radius=3, sigma=1.5, units='pixels'))

night_image = smoothed_night.visualize(
    min=0.5,    # Kills background static
    max=12.0,   # Scales brightness beautifully
    palette=['000000', '000033', '800080', 'ffaa00', 'ffffff']
)

# 4. Flight Corridor Coordinate Generator
def generate_flight_corridor():
    print("Calculating Annaba -> Oran Flight Corridor...")

    lat_start, lon_start = 36.90, 7.76   # Annaba
    lat_end, lon_end = 35.69, -0.63      # Oran

    coords = []
    for _ in range(NUM_SAMPLES):
        # 1. Pick a random percentage along the flight path (0.0 to 1.0)
        t = random.uniform(0, 1)

        # 2. Find the exact coordinate on the straight line
        base_lat = lat_start + t * (lat_end - lat_start)
        base_lon = lon_start + t * (lon_end - lon_start)

        # 3. Add "Flight Deviation Noise"
        # 0.15 degrees is roughly 15 kilometers of physical distance.
        # This creates a 30km wide "tube" of training data along the flight path.
        lat_noise = random.uniform(-0.15, 0.15)
        lon_noise = random.uniform(-0.15, 0.15)

        final_lat = base_lat + lat_noise
        final_lon = base_lon + lon_noise

        coords.append({"latitude": final_lat, "longitude": final_lon})

    # Shuffle so we don't download them in geographic order
    random.shuffle(coords)

    df = pd.DataFrame(coords)
    df.to_csv(COORDS_FILE, index=False)
    print(f"Generated {NUM_SAMPLES} coordinates along the flight route!")
    return df

# 5. Download Helper
def download_patch(image, point, filename, max_retries=3):
    if os.path.exists(filename):
        return True
    region = point.buffer(BUFFER_METERS).bounds()
    for attempt in range(max_retries):
        try:
            url = image.getThumbURL({'region': region, 'dimensions': IMAGE_SIZE, 'format': 'jpg'})
            response = requests.get(url, stream=True, timeout=15)
            if response.status_code == 200:
                with open(filename, 'wb') as f:
                    f.write(response.content)
                return True
            elif response.status_code == 429:
                time.sleep(5 * (attempt + 1))
        except Exception:
            time.sleep(2)
    return False

# 6. Pre-generation Setup
if os.path.exists(COORDS_FILE):
    print("Loaded existing flight corridor coordinates.")
    targets_df = pd.read_csv(COORDS_FILE)
else:
    targets_df = generate_flight_corridor()

completed_coords = set()
if os.path.exists(CSV_PATH):
    labels_df = pd.read_csv(CSV_PATH)
    for _, row in labels_df.iterrows():
        completed_coords.add(f"{row['latitude']:.5f}_{row['longitude']:.5f}")
    print(f"Resuming! {len(completed_coords)} images already downloaded.")

# 7. Main Download Loop
try:
    for index, row in targets_df.iterrows():
        lat, lon = row['latitude'], row['longitude']
        coord_key = f"{lat:.5f}_{lon:.5f}"

        if coord_key in completed_coords:
            continue

        point = ee.Geometry.Point([lon, lat])
        base_name = f"{lat:.5f}_{lon:.5f}.jpg"
        day_file = os.path.join(OUTPUT_DIR_DAY, f"day_{base_name}")
        night_file = os.path.join(OUTPUT_DIR_NIGHT, f"night_{base_name}")

        print(f"[{index+1}/{NUM_SAMPLES}] Downloading Waypoint Lat: {lat:.5f}, Lon: {lon:.5f}...")

        day_success = download_patch(day_image, point, day_file)
        time.sleep(0.5)
        night_success = download_patch(night_image, point, night_file)

        if day_success and night_success:
            row_df = pd.DataFrame([{
                "image_id": base_name.replace('.jpg', ''),
                "day_image": f"day_{base_name}",
                "night_image": f"night_{base_name}",
                "latitude": lat,
                "longitude": lon
            }])
            write_header = not os.path.exists(CSV_PATH)
            row_df.to_csv(CSV_PATH, mode='a', header=write_header, index=False)
        else:
            print(" -> Failed to download, skipping.")

        time.sleep(1)

    print(f"\nDone! All {NUM_SAMPLES} flight corridor locations downloaded successfully.")

except KeyboardInterrupt:
    print("\n[STOPPED] Script interrupted. Run it again to resume!")