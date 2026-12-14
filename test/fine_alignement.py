import os
import math
import pandas as pd
import torch
import torch.nn as nn
from torchvision import models, transforms
import torchvision.transforms.functional as TF
from PIL import Image
import matplotlib.pyplot as plt

# ==========================================
# 1. CONFIGURATION
# ==========================================
DRONE_DIR = "dataset/day"
OSM_DIR = "dataset/osm_paired"
CSV_PATH = "dataset/labels.csv"

COARSE_WEIGHTS = "models/siamese_crossview_final.pth"
FINE_WEIGHTS = "models/fine_alignment_offset.pth"
INDEX_FILE = "/osm_triplet_index.pt"

TILE_SIZE_M = 40000  # 40km physical size
IMG_SIZE = 512
CROP_SIZE = 256
MAX_SHIFT = 64

# Math: How many physical meters does 1 pixel represent?
# We use the CROP_SIZE relative to the TILE_SIZE_M
METERS_PER_PIXEL = TILE_SIZE_M / IMG_SIZE

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"🚀 Testing Full Pipeline on device: {device}")

# ==========================================
# 2. MODEL DEFINITIONS
# ==========================================
# A. COARSE LOCALIZATION MODEL (Two-Stream Siamese)
class TwoStreamGeoModel(nn.Module):
    def __init__(self):
        super(TwoStreamGeoModel, self).__init__()
        self.drone_backbone = models.mobilenet_v3_small(weights=None)
        self.drone_backbone.classifier = nn.Identity()
    def forward_drone(self, x):
        return nn.functional.normalize(self.drone_backbone(x), p=2, dim=1)

# B. FINE ALIGNMENT MODEL (6-Channel Early Fusion ResNet18)
class OffsetRegressor(nn.Module):
    def __init__(self):
        super(OffsetRegressor, self).__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(6, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 2)
    def forward(self, x):
        return self.backbone(x)

# Load Weights
print("Loading Models...")
coarse_model = TwoStreamGeoModel().to(device)
coarse_model.load_state_dict(torch.load(COARSE_WEIGHTS, map_location=device), strict=False)
coarse_model.eval()

fine_model = OffsetRegressor().to(device)
fine_model.load_state_dict(torch.load(FINE_WEIGHTS, map_location=device))
fine_model.eval()

# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================
def calculate_error_km(lat1, lon1, lat2, lon2):
    """Haversine distance in kilometers"""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi, dlam = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlam/2)**2
    return R * (2 * math.atan2(math.sqrt(a), math.sqrt(1 - a)))

def pixels_to_gps_shift(base_lat, base_lon, dx_pixels, dy_pixels):
    """Converts pixel offsets back into physical Latitude/Longitude coordinates"""

    # X axis shift (Longitude).
    # If network predicts +dx, the OSM crop was shifted right, meaning Coarse is EAST of True.
    # Therefore, we must move WEST (subtract).
    m_per_deg_lon = 111320.0 * math.cos(math.radians(base_lat))
    shift_lon_deg = -(dx_pixels * METERS_PER_PIXEL) / m_per_deg_lon

    # Y axis shift (Latitude).
    # If network predicts -dy, the OSM crop was shifted UP, meaning Coarse is NORTH of True.
    # Therefore, we must move SOUTH (subtract).
    m_per_deg_lat = 111320.0
    shift_lat_deg = (dy_pixels * METERS_PER_PIXEL) / m_per_deg_lat

    return base_lat + shift_lat_deg, base_lon + shift_lon_deg
# Transforms
coarse_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

# Load Coarse Index
index_data = torch.load(INDEX_FILE)
db_matrix = index_data["matrix"].to(device)
db_coords = index_data["coords"]
db_paths = index_data["paths"]

# ==========================================
# 4. LIVE INFERENCE EXECUTION
# ==========================================
# Pick a random sample
df = pd.read_csv(CSV_PATH)
sample = df.sample(1).iloc[0]
true_lat, true_lon = sample['latitude'], sample['longitude']

print(f"\n🎯 TRUE DRONE LOCATION: Lat {true_lat:.4f}, Lon {true_lon:.4f}")

# --- STEP 1: COARSE LOCALIZATION ---
drone_img = Image.open(os.path.join(DRONE_DIR, sample['day_image'])).convert('RGB')
tensor = coarse_transform(drone_img).unsqueeze(0).to(device)

with torch.no_grad():
    query_feat = coarse_model.forward_drone(tensor)
    similarities = torch.mm(query_feat, db_matrix.t()).squeeze(0)
    top_score, top_idx = torch.topk(similarities, 1)

coarse_lat, coarse_lon = db_coords[top_idx.item()]
coarse_map_path = db_paths[top_idx.item()]

coarse_error_km = calculate_error_km(true_lat, true_lon, coarse_lat, coarse_lon)
print(f"🗺️ COARSE GUESS (Top Match): Lat {coarse_lat:.4f}, Lon {coarse_lon:.4f}  |  Error: {coarse_error_km:.2f} km")


# --- STEP 2: FINE ALIGNMENT CORRECTION ---
osm_img = Image.open(coarse_map_path).convert('RGB')

# Center crop both images to 256x256 (This forces them into the same coordinate frame)
drone_crop = TF.crop(drone_img, top=128, left=128, height=CROP_SIZE, width=CROP_SIZE)
osm_crop = TF.crop(osm_img, top=128, left=128, height=CROP_SIZE, width=CROP_SIZE)

drone_tensor = normalize(TF.to_tensor(drone_crop))
osm_tensor = normalize(TF.to_tensor(osm_crop))
stacked_tensor = torch.cat((drone_tensor, osm_tensor), dim=0).unsqueeze(0).to(device)

with torch.no_grad():
    offset_pred = fine_model(stacked_tensor).squeeze(0) # Returns shape (2)

# De-normalize the output back into physical pixels
dx_pixels = offset_pred[0].item() * MAX_SHIFT
dy_pixels = offset_pred[1].item() * MAX_SHIFT

print(f"🔍 FINE ALIGNMENT SAYS: The OSM map is misaligned by dx={dx_pixels:.1f} px, dy={dy_pixels:.1f} px")

# Calculate Final Refined Coordinate
fine_lat, fine_lon = pixels_to_gps_shift(coarse_lat, coarse_lon, dx_pixels, dy_pixels)
fine_error_km = calculate_error_km(true_lat, true_lon, fine_lat, fine_lon)

print(f"🎯 REFINED FINAL LOCATION: Lat {fine_lat:.4f}, Lon {fine_lon:.4f}  |  Error: {fine_error_km:.2f} km")

# ==========================================
# 5. VISUALIZE IMPROVEMENT
# ==========================================
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Image 1: Drone View
axes[0].imshow(drone_img)
axes[0].set_title(f"Drone Camera View\nTrue Pos: {true_lat:.3f}, {true_lon:.3f}")
axes[0].axis('off')

# Image 2: Coarse Guess
axes[1].imshow(osm_img)
axes[1].set_title(f"Coarse Localization Match\nError: {coarse_error_km:.2f} km", color='red' if coarse_error_km > 2.0 else 'orange')
axes[1].axis('off')

# Image 3: The Correction Diagram
axes[2].imshow(osm_crop, alpha=0.5)
axes[2].imshow(drone_crop, alpha=0.5) # Blended view
axes[2].set_title(f"Fine Alignment Correction\nFinal Error: {fine_error_km:.2f} km", color='green' if fine_error_km < coarse_error_km else 'red', fontweight='bold')
axes[2].axis('off')

# Add an arrow showing the predicted shift
center_x, center_y = CROP_SIZE / 2, CROP_SIZE / 2
axes[2].arrow(center_x, center_y, dx_pixels, dy_pixels, head_width=10, head_length=10, fc='yellow', ec='yellow', linewidth=2)

plt.tight_layout()
plt.savefig("fine_alignment_plot.png", dpi=300, bbox_inches="tight")
plt.show()