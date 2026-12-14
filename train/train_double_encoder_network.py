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

# ==========================================
# 1. CONFIGURATION & DEVICE
# ==========================================
DRONE_DIR = "dataset/day"
OSM_DIR = "dataset/osm_paired"
CSV_PATH = "dataset/labels.csv"

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"🚀 Training on device: {device}")

# ==========================================
# 2. TWO-STREAM SIAMESE NETWORK
# ==========================================
class TwoStreamGeoModel(nn.Module):
    def __init__(self):
        super(TwoStreamGeoModel, self).__init__()

        # STREAM 1: Drone Image Encoder
        self.drone_backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        self.drone_backbone.classifier = nn.Identity() # Outputs 576-dim vector

        # STREAM 2: OSM Map Encoder
        self.osm_backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        self.osm_backbone.classifier = nn.Identity() # Outputs 576-dim vector

    def forward_drone(self, x):
        return nn.functional.normalize(self.drone_backbone(x), p=2, dim=1)

    def forward_osm(self, x):
        return nn.functional.normalize(self.osm_backbone(x), p=2, dim=1)

# ==========================================
# 3. TRIPLET DATASET
# ==========================================
def haversine_dist(lat1, lon1, lat2, lon2):
    """Calculates distance in km to ensure our Negative sample is actually far away."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlam/2)**2
    return R * (2 * math.atan2(math.sqrt(a), math.sqrt(1 - a)))

class CrossViewTripletDataset(Dataset):
    def __init__(self, csv_file, drone_dir, osm_dir):
        self.data = pd.read_csv(csv_file)
        self.drone_dir = drone_dir
        self.osm_dir = osm_dir

        # Drone Images get ColorJitter so the AI ignores lighting/season changes
        self.drone_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # OSM Images are B&W, so we just convert to 3-channel grayscale tensors
        self.osm_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        # 1. ANCHOR (The Drone Image)
        anchor_path = os.path.join(self.drone_dir, row['day_image'])
        anchor_img = Image.open(anchor_path).convert('RGB')

        # 2. POSITIVE (The OSM Map at the exact same location)
        pos_path = os.path.join(self.osm_dir, f"osm_{row['latitude']:.5f}_{row['longitude']:.5f}.png")
        pos_img = Image.open(pos_path).convert('RGB')

        # 3. NEGATIVE (An OSM Map from a completely different location)
        while True:
            neg_idx = random.randint(0, len(self.data) - 1)
            neg_row = self.data.iloc[neg_idx]

            # Ensure the negative map is at least 15km away from the Anchor
            dist = haversine_dist(row['latitude'], row['longitude'], neg_row['latitude'], neg_row['longitude'])
            if dist > 15.0:
                break

        neg_path = os.path.join(self.osm_dir, f"osm_{neg_row['latitude']:.5f}_{neg_row['longitude']:.5f}.png")
        neg_img = Image.open(neg_path).convert('RGB')

        return self.drone_transform(anchor_img), self.osm_transform(pos_img), self.osm_transform(neg_img)

# ==========================================
# 4. TRAINING SETUP
# ==========================================
print("Loading dataset...")
dataset = CrossViewTripletDataset(CSV_PATH, DRONE_DIR, OSM_DIR)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=2)

model = TwoStreamGeoModel().to(device)
print(model.osm_backbone)
# Triplet Margin Loss: The "Margin" forces the positive distance to be at least 1.0 unit
# smaller than the negative distance.
criterion = nn.TripletMarginLoss(margin=1.0, p=2)

# We optimize both the drone stream and the OSM stream simultaneously
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# ==========================================
# 5. TRAINING LOOP
# ==========================================
EPOCHS = 30

print(f"\n🔥 Starting Triplet Loss Training for {EPOCHS} Epochs...")

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0

    for anchor_imgs, pos_imgs, neg_imgs in dataloader:
        anchor_imgs = anchor_imgs.to(device)
        pos_imgs = pos_imgs.to(device)
        neg_imgs = neg_imgs.to(device)

        optimizer.zero_grad()

        # Pass Anchor through Drone Stream
        anchor_embed = model.forward_drone(anchor_imgs)

        # Pass Positive and Negative through OSM Stream
        pos_embed = model.forward_osm(pos_imgs)
        neg_embed = model.forward_osm(neg_imgs)

        # Calculate Triplet Loss
        loss = criterion(anchor_embed, pos_embed, neg_embed)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(dataloader)
    print(f"Epoch [{epoch+1}/{EPOCHS}] - Triplet Loss: {avg_loss:.4f}")

    # Save the model every 5 epochs
    if (epoch + 1) % 5 == 0:
        torch.save(model.state_dict(), f"siamese_crossview_epoch_{epoch+1}.pth")

torch.save(model.state_dict(), "siamese_crossview_final.pth")
print("\n✅ Training Complete! Model saved as 'siamese_crossview_final.pth'")