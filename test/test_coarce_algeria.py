import os
import math
import random
import numpy as np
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
DRONE_DIR     = "dataset_annaba_oran/drone"
OSM_DIR       = "dataset_annaba_oran/osm_paired"
CSV_PATH      = "dataset_annaba_oran/labels.csv"
MODEL_WEIGHTS = "models/siamese_algeria.pth"
INDEX_FILE    = "osm_triplet_index_algeria.pt"

CORRECT_THRESH_KM = 10.0

device = torch.device(
    "cuda" if torch.cuda.is_available() else
    "mps"  if torch.backends.mps.is_available() else
    "cpu"
)
print(f"🚀 Testing on device: {device}")

# ==========================================
# 2. TWO-STREAM MODEL DEFINITION
# ==========================================
class TwoStreamGeoModel(nn.Module):
    def __init__(self):
        super(TwoStreamGeoModel, self).__init__()
        self.drone_backbone = models.mobilenet_v3_small(weights=None)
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

model.eval()

# ==========================================
# 3. TRANSFORMS  (NO DATA AUGMENTATION)
# ==========================================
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
    db_matrix  = index_data["matrix"].to(device)
    db_coords  = index_data["coords"]
    db_paths   = index_data["paths"]
else:
    print("⚙️ Building new OSM Database Index using the trained model...")
    osm_features, db_coords, db_paths = [], [], []

    with torch.no_grad():
        for _, row in tqdm(df.iterrows(), total=len(df)):
            osm_path = os.path.join(OSM_DIR, row["image_id"])
            if not os.path.exists(osm_path):
                continue
            try:
                img = Image.open(osm_path).convert("RGB")
            except Exception:
                os.remove(osm_path)  # delete corrupted file so generator refills it
                continue
            tensor = osm_transform(img).unsqueeze(0).to(device)
            feat   = model.forward_osm(tensor)
            osm_features.append(feat.cpu())
            db_coords.append((row["latitude"], row["longitude"]))
            db_paths.append(osm_path)

    db_matrix = torch.cat(osm_features, dim=0).to(device)
    torch.save({"matrix": db_matrix.cpu(), "coords": db_coords, "paths": db_paths}, INDEX_FILE)
    print(f"✅ Index built and saved → {INDEX_FILE}  ({len(db_coords)} entries)")

# ==========================================
# 5. DISTANCE HELPER
# ==========================================
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2)**2
    return R * (2 * math.atan2(math.sqrt(a), math.sqrt(1 - a)))

# ==========================================
# 6. FULL-DATASET EVALUATION
# ==========================================

K_VALUES     = [1, 5, 10]
K_PCT_VALUES = [1]
DB_SIZE      = len(db_coords)

print(f"\n📊 Running full-dataset evaluation over {len(df)} queries  (DB size = {DB_SIZE})...")

# Accumulators
recall_hits     = {k: 0 for k in K_VALUES}   # R@K
recall_pct_hits = {k: 0 for k in K_PCT_VALUES} # R@K%
ap_list         = []   # Average Precision per query
top1_errors_m   = []   # Top-1 error in metres (for RMSE)
median_errors_m = []   # Top-1 error in metres (for Median)
n_evaluated     = 0

with torch.no_grad():
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating"):
        true_lat   = row["latitude"]
        true_lon   = row["longitude"]
        drone_path = os.path.join(DRONE_DIR, f"drone_{true_lat:.5f}_{true_lon:.5f}.jpg")

        if not os.path.exists(drone_path):
            continue

        img    = Image.open(drone_path).convert("RGB")
        tensor = drone_transform(img).unsqueeze(0).to(device)
        feat   = model.forward_drone(tensor)

        sims           = torch.mm(feat, db_matrix.t()).squeeze(0)
        sorted_indices = torch.argsort(sims, descending=True).cpu().tolist()

        # Per-rank correctness: True if retrieved tile is within threshold
        correctness = [
            haversine_km(true_lat, true_lon, *db_coords[i]) < CORRECT_THRESH_KM
            for i in sorted_indices
        ]

        # --- R@K ---
        for k in K_VALUES:
            if any(correctness[:k]):
                recall_hits[k] += 1

        # --- R@K% ---
        for k_pct in K_PCT_VALUES:
            cutoff = max(1, int(math.ceil(k_pct / 100.0 * DB_SIZE)))
            if any(correctness[:cutoff]):
                recall_pct_hits[k_pct] += 1

        # --- Average Precision (AP) ---
        tp, precision_sum = 0, 0.0
        n_relevant = sum(correctness)
        if n_relevant > 0:
            for rank, correct in enumerate(correctness, start=1):
                if correct:
                    tp += 1
                    precision_sum += tp / rank
            ap_list.append(precision_sum / n_relevant)
        else:
            ap_list.append(0.0)

        # --- RMSE & Median: top-1 error in metres ---
        top1_lat, top1_lon = db_coords[sorted_indices[0]]
        err_m = haversine_km(true_lat, true_lon, top1_lat, top1_lon) * 1000.0
        top1_errors_m.append(err_m)
        median_errors_m.append(err_m)

        n_evaluated += 1

# ==========================================
# 7. COMPUTE & PRINT METRICS
# ==========================================

print(f"\n{'='*52}")
print(f"  EVALUATION RESULTS  —  Annaba → Oran Dataset")
print(f"  Queries evaluated : {n_evaluated}")
print(f"  Index size (DB)   : {DB_SIZE}")
print(f"  Correct threshold : {CORRECT_THRESH_KM} km")
print(f"{'='*52}")

print("\n📌 Recall@K  (R@K)")
for k in K_VALUES:
    print(f"   R@{k:<3} = {recall_hits[k] / n_evaluated * 100:.2f}%")

print("\n📌 Recall@K%  (R@K%)")
for k_pct in K_PCT_VALUES:
    cutoff = max(1, int(math.ceil(k_pct / 100.0 * DB_SIZE)))
    print(f"   R@{k_pct}%  (top {cutoff} results) = {recall_pct_hits[k_pct] / n_evaluated * 100:.2f}%")

mean_ap = float(np.mean(ap_list)) * 100
print(f"\n📌 Mean Average Precision (mAP)")
print(f"   mAP = {mean_ap:.2f}%")

rmse_m       = float(np.sqrt(np.mean(np.array(top1_errors_m) ** 2)))
median_err_m = float(np.median(median_errors_m))
print(f"\n📌 RMSE  (top-1 prediction)")
print(f"   RMSE         = {rmse_m:.1f} m  ({rmse_m/1000:.3f} km)")
print(f"   Median Error = {median_err_m:.1f} m  ({median_err_m/1000:.3f} km)")
print(f"{'='*52}\n")

# ==========================================
# 8. SINGLE-SAMPLE VISUALIZATION
# ==========================================

valid_rows = [
    row for _, row in df.iterrows()
    if os.path.exists(os.path.join(DRONE_DIR, f"drone_{row['latitude']:.5f}_{row['longitude']:.5f}.jpg"))
]
sample_row = random.choice(valid_rows)
true_lat   = sample_row["latitude"]
true_lon   = sample_row["longitude"]
query_path = os.path.join(DRONE_DIR, f"drone_{true_lat:.5f}_{true_lon:.5f}.jpg")

print(f"🔍 Visualizing sample query at ({true_lat:.3f}, {true_lon:.3f})")

query_img = Image.open(query_path).convert("RGB")
with torch.no_grad():
    feat = model.forward_drone(drone_transform(query_img).unsqueeze(0).to(device))

sims                    = torch.mm(feat, db_matrix.t()).squeeze(0)
top_scores, top_indices = torch.topk(sims, 3)

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
fig.suptitle(
    f"Coarse Localization — Annaba → Oran Dataset  |  RMSE: {rmse_m:.0f} m  |  R@1: {recall_hits[1]/n_evaluated*100:.1f}%",
    fontsize=12
)

axes[0].imshow(query_img)
axes[0].set_title(
    f"QUERY: Drone View\nGround Truth: {true_lat:.3f}°N, {true_lon:.3f}°E",
    color="blue", fontsize=9
)
axes[0].axis("off")

for i in range(3):
    score                = top_scores[i].item()
    idx                  = top_indices[i].item()
    match_lat, match_lon = db_coords[idx]
    error_km             = haversine_km(true_lat, true_lon, match_lat, match_lon)
    match_img            = Image.open(db_paths[idx])
    title_color          = "green" if error_km < CORRECT_THRESH_KM else "red"

    axes[i + 1].imshow(match_img, cmap="gray")
    axes[i + 1].set_title(
        f"Rank {i+1}  ({score*100:.1f}%)\n"
        f"Pred: {match_lat:.3f}°N, {match_lon:.3f}°E\n"
        f"Error: {error_km:.1f} km",
        color=title_color, fontweight="bold", fontsize=9
    )
    axes[i + 1].axis("off")

plt.tight_layout()
plt.savefig("coarse_plot_annaba_oran.png", dpi=300, bbox_inches="tight")
print("📊 Visualization saved → coarse_plot_annaba_oran.png")
plt.show()