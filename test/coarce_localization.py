import os
import random
import math
import pandas as pd
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm

# ==========================================
# 1. CONFIGURATION
# ==========================================
DRONE_DIR = "dataset/day"
OSM_DIR = "dataset/osm_paired"
CSV_PATH = "dataset/labels.csv"
MODEL_WEIGHTS = "models/siamese_crossview_final.pth"
INDEX_FILE = "/osm_triplet_index.pt" # Separate index file for the trained model

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"🚀 Testing on device: {device}")

# ==========================================
# 2. TWO-STREAM MODEL DEFINITION
# ==========================================
# MUST exactly match the architecture from your training script!
class TwoStreamGeoModel(nn.Module):
    def __init__(self):
        super(TwoStreamGeoModel, self).__init__()
        self.drone_backbone = models.mobilenet_v3_small(weights=None) # No weights, we load our own
        self.drone_backbone.classifier = nn.Identity()

        self.osm_backbone = models.mobilenet_v3_small(weights=None)
        self.osm_backbone.classifier = nn.Identity()

    def forward_drone(self, x):
        return nn.functional.normalize(self.drone_backbone(x), p=2, dim=1)

    def forward_osm(self, x):
        return nn.functional.normalize(self.osm_backbone(x), p=2, dim=1)

print("Loading Trained Weights...")
model = TwoStreamGeoModel().to(device)
try:
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=device))
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit()

model.eval() # CRITICAL for testing

# ==========================================
# 3. TRANSFORMS (NO DATA AUGMENTATION!)
# ==========================================
# Notice: We removed ColorJitter because we are testing, not training!
drone_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

osm_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ==========================================
# 4. BUILD OR LOAD OSM MAP INDEX
# ==========================================
df = pd.read_csv(CSV_PATH)

if os.path.exists(INDEX_FILE):
    print(f"📂 Loading existing OSM index from {INDEX_FILE}...")
    index_data = torch.load(INDEX_FILE)
    db_matrix = index_data["matrix"].to(device)
    db_coords = index_data["coords"]
    db_paths = index_data["paths"]
else:
    print(f"⚙️ Building new OSM Database Index using the trained model...")
    osm_features = []
    db_coords = []
    db_paths = []

    with torch.no_grad():
        for idx, row in tqdm(df.iterrows(), total=len(df)):
            lat, lon = row['latitude'], row['longitude']
            osm_path = f"osm_{lat:.5f}_{lon:.5f}.png"
            full_path = os.path.join(OSM_DIR, osm_path)

            if not os.path.exists(full_path): continue

            # Load and encode OSM image using the OSM STREAM
            img = Image.open(full_path).convert('RGB')
            tensor = osm_transform(img).unsqueeze(0).to(device)
            feat = model.forward_osm(tensor)

            osm_features.append(feat.cpu())
            db_coords.append((lat, lon))
            db_paths.append(full_path)

    db_matrix = torch.cat(osm_features, dim=0).to(device)
    torch.save({"matrix": db_matrix.cpu(), "coords": db_coords, "paths": db_paths}, INDEX_FILE)

# ==========================================
# 5. HAVERSINE DISTANCE HELPER
# ==========================================
def calculate_error_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi, dlam = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlam/2)**2
    return R * (2 * math.atan2(math.sqrt(a), math.sqrt(1 - a)))

# ==========================================
# 6. LIVE INFERENCE & VISUALIZATION
# ==========================================
# Pick a random drone image
sample_row = df.sample(1).iloc[0]
true_lat, true_lon = sample_row['latitude'], sample_row['longitude']
query_path = os.path.join(DRONE_DIR, sample_row['day_image'])

print(f"\n🔍 Querying Drone Image at True Location: ({true_lat:.3f}, {true_lon:.3f})")

# Encode using the DRONE STREAM
query_img = Image.open(query_path).convert('RGB')
tensor = drone_transform(query_img).unsqueeze(0).to(device)

with torch.no_grad():
    query_feat = model.forward_drone(tensor)

# Matrix Dot Product Search (Instant)
similarities = torch.mm(query_feat, db_matrix.t()).squeeze(0)
top_scores, top_indices = torch.topk(similarities, 3)

# Display Results
fig, axes = plt.subplots(1, 4, figsize=(16, 4))

# Plot Query
axes[0].imshow(query_img)
axes[0].set_title(f"QUERY: Drone View\nGround Truth: {true_lat:.3f}, {true_lon:.3f}", color='blue')
axes[0].axis('off')

# Plot Matches
for i in range(3):
    score = top_scores[i].item()
    idx = top_indices[i].item()

    match_lat, match_lon = db_coords[idx]
    match_path = db_paths[idx]

    error_km = calculate_error_km(true_lat, true_lon, match_lat, match_lon)

    match_img = Image.open(match_path)
    axes[i+1].imshow(match_img, cmap='gray')

    # Color code text: Green if error is < 10km, Red if > 10km
    title_color = 'green' if error_km < 10.0 else 'red'

    axes[i+1].set_title(f"Rank {i+1} Match ({(score*100):.1f}%)\nError: {error_km:.1f} km", color=title_color, fontweight='bold')
    axes[i+1].axis('off')

plt.tight_layout()
plt.savefig("coarse_plot.png", dpi=300, bbox_inches="tight")
plt.show()