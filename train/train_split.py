import os
import pandas as pd
import random
import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt

# ==========================================
# 1. CONFIGURATION
# ==========================================
DRONE_DIR = "dataset_annaba_oran/drone"
OSM_DIR = "dataset_annaba_oran/osm_paired"
CSV_PATH = "dataset_annaba_oran/labels.csv"

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

print(f"Training Algerian Dataset Model on: {device}")

# ==========================================
# 2. SIAMESE MODEL
# ==========================================
class TwoStreamGeoModel(nn.Module):
    def __init__(self):
        super(TwoStreamGeoModel, self).__init__()
        self.drone_backbone = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.DEFAULT
        )
        self.drone_backbone.classifier = nn.Identity()

        self.osm_backbone = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.DEFAULT
        )
        self.osm_backbone.classifier = nn.Identity()

    def forward_drone(self, x):
        return nn.functional.normalize(self.drone_backbone(x), p=2, dim=1)

    def forward_osm(self, x):
        return nn.functional.normalize(self.osm_backbone(x), p=2, dim=1)


model = TwoStreamGeoModel().to(device)

# ==========================================
# 3. DATASET CLASS (Data Leakage Prevented)
# ==========================================
def haversine_dist(lat1, lon1, lat2, lon2):
    R = 6371.0
    a = math.sin(math.radians(lat2 - lat1) / 2) ** 2 + \
        math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * \
        math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return R * (2 * math.atan2(math.sqrt(a), math.sqrt(1 - a)))


class CrossViewTripletDataset(Dataset):
    def __init__(self, dataframe, drone_dir, osm_dir, is_train=True):
        self.data = dataframe.reset_index(drop=True)
        self.drone_dir, self.osm_dir = drone_dir, osm_dir

        if is_train:
            self.d_tf = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ColorJitter(0.2, 0.2, 0.2),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])
            ])
        else:
            self.d_tf = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])
            ])

        self.o_tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.Grayscale(3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        drone_name = f"drone_{row['latitude']:.5f}_{row['longitude']:.5f}.jpg"

        anchor_img = Image.open(
            os.path.join(self.drone_dir, drone_name)
        ).convert('RGB')

        pos_img = Image.open(
            os.path.join(self.osm_dir, row['image_id'])
        ).convert('RGB')

        # negative sampling (geographic separation)
        while True:
            neg_row = self.data.iloc[random.randint(0, len(self.data) - 1)]
            if haversine_dist(
                row['latitude'], row['longitude'],
                neg_row['latitude'], neg_row['longitude']
            ) > 15.0:
                break

        neg_img = Image.open(
            os.path.join(self.osm_dir, neg_row['image_id'])
        ).convert('RGB')

        return (
            self.d_tf(anchor_img),
            self.o_tf(pos_img),
            self.o_tf(neg_img)
        )


# ==========================================
# 4. DATA SPLIT
# ==========================================
df = pd.read_csv(CSV_PATH)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

split_idx = int(0.8 * len(df))
train_df = df.iloc[:split_idx]
val_df = df.iloc[split_idx:]

train_dataset = CrossViewTripletDataset(train_df, DRONE_DIR, OSM_DIR, is_train=True)
val_dataset = CrossViewTripletDataset(val_df, DRONE_DIR, OSM_DIR, is_train=False)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

print(f"📦 Training on {len(train_df)} | Validating on {len(val_df)}")

# ==========================================
# 5. TRAINING SETUP
# ==========================================
criterion = nn.TripletMarginLoss(margin=1.0, p=2)
optimizer = optim.Adam(model.parameters(), lr=1e-4)

EPOCHS = 30
best_val_loss = float('inf')

train_losses = []
val_losses = []

# ==========================================
# 6. TRAIN LOOP
# ==========================================
for epoch in range(EPOCHS):

    # -------- TRAIN --------
    model.train()
    running_loss = 0.0

    for anchor_imgs, pos_imgs, neg_imgs in train_loader:
        anchor_imgs = anchor_imgs.to(device)
        pos_imgs = pos_imgs.to(device)
        neg_imgs = neg_imgs.to(device)

        optimizer.zero_grad()

        loss = criterion(
            model.forward_drone(anchor_imgs),
            model.forward_osm(pos_imgs),
            model.forward_osm(neg_imgs)
        )

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)

    # -------- VALIDATION --------
    model.eval()
    val_loss_total = 0.0

    with torch.no_grad():
        for anchor_imgs, pos_imgs, neg_imgs in val_loader:
            anchor_imgs = anchor_imgs.to(device)
            pos_imgs = pos_imgs.to(device)
            neg_imgs = neg_imgs.to(device)

            loss = criterion(
                model.forward_drone(anchor_imgs),
                model.forward_osm(pos_imgs),
                model.forward_osm(neg_imgs)
            )

            val_loss_total += loss.item()

    val_loss = val_loss_total / len(val_loader)

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    print(f"Epoch [{epoch+1:02d}/{EPOCHS}] "
          f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "siamese_algeria.pth")
        print("   🌟 New best model saved!")

# ==========================================
# 7. FINAL PLOT
# ==========================================
plt.figure(figsize=(8, 5))
plt.plot(range(1, EPOCHS + 1), train_losses, label="Train Loss")
plt.plot(range(1, EPOCHS + 1), val_losses, label="Val Loss")

plt.xlabel("Epoch")
plt.ylabel("Triplet Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.grid(True)

plt.savefig("training_curve.png", dpi=300, bbox_inches="tight")
plt.show()

print("\n📈 Saved training curve as training_curve.png")
print("✅ Triplet Training Complete! Model saved as 'siamese_algeria.pth'")