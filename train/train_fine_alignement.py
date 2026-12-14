import os
import random
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
import torchvision.transforms.functional as TF
from PIL import Image

# ==========================================
# 1. CONFIGURATION
# ==========================================
DRONE_DIR = "dataset/day"
OSM_DIR = "dataset/osm_paired"
CSV_PATH = "dataset/labels.csv"

# Training params
CROP_SIZE = 256      # The size of the image fed into the CNN
MAX_SHIFT = 64       # Maximum pixel shift (+/- 64 pixels)
EPOCHS = 100

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"🚀 Training Fine Alignment on device: {device}")

# ==========================================
# 2. DATASET WITH ON-THE-FLY MISALIGNMENT
# ==========================================
class FineAlignmentDataset(Dataset):
    def __init__(self, csv_file, drone_dir, osm_dir):
        self.data = pd.read_csv(csv_file)
        self.drone_dir = drone_dir
        self.osm_dir = osm_dir

        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                              std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        # Load perfectly aligned base images (512x512)
        drone_img = Image.open(os.path.join(self.drone_dir, row['day_image'])).convert('RGB')
        osm_img = Image.open(os.path.join(self.osm_dir, f"osm_{row['latitude']:.5f}_{row['longitude']:.5f}.png")).convert('RGB')

        # 1. Drone Crop (Always exactly in the center)
        # 512/2 = 256. Center crop is top_left=(128, 128), size=(256, 256)
        drone_crop = TF.crop(drone_img, top=128, left=128, height=CROP_SIZE, width=CROP_SIZE)

        # 2. Generate Random Pixel Shift (dx, dy)
        dx = random.randint(-MAX_SHIFT, MAX_SHIFT)
        dy = random.randint(-MAX_SHIFT, MAX_SHIFT)

        # 3. OSM Crop (Shifted by dx, dy)
        osm_top = 128 + dy
        osm_left = 128 + dx
        osm_crop = TF.crop(osm_img, top=osm_top, left=osm_left, height=CROP_SIZE, width=CROP_SIZE)

        # Convert to Tensors and Normalize
        drone_tensor = self.normalize(TF.to_tensor(drone_crop))
        osm_tensor = self.normalize(TF.to_tensor(osm_crop))

        # Stack into a 6-channel tensor! (3 channels drone + 3 channels OSM)
        stacked_tensor = torch.cat((drone_tensor, osm_tensor), dim=0)

        # Labels: We normalize dx, dy to be between -1.0 and 1.0 to help the network learn faster
        label = torch.tensor([dx / MAX_SHIFT, dy / MAX_SHIFT], dtype=torch.float32)

        return stacked_tensor, label

# ==========================================
# 3. 6-CHANNEL RESNET REGRESSION MODEL
# ==========================================
class OffsetRegressor(nn.Module):
    def __init__(self):
        super(OffsetRegressor, self).__init__()

        # Load standard ResNet-18
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        # MAGIC TRICK: Modify the first layer to accept 6 channels instead of 3
        old_conv1 = self.backbone.conv1
        self.backbone.conv1 = nn.Conv2d(6, 64, kernel_size=7, stride=2, padding=3, bias=False)

        # Copy the pre-trained weights to both halves of the new 6-channel layer
        with torch.no_grad():
            self.backbone.conv1.weight[:, :3, :, :] = old_conv1.weight.clone() # Drone channels
            self.backbone.conv1.weight[:, 3:, :, :] = old_conv1.weight.clone() # OSM channels

        # Modify the classification head to output exactly 2 numbers (dx, dy)
        num_ftrs = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_ftrs, 2)

    def forward(self, x):
        return self.backbone(x)

# ==========================================
# 4. TRAINING SETUP
# ==========================================
print("Loading Data...")
dataset = FineAlignmentDataset(CSV_PATH, DRONE_DIR, OSM_DIR)

# 80/20 Train-Validation Split
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

model = OffsetRegressor().to(device)

# Mean Squared Error is perfect for Cartesian coordinate offsets
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0002)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
# ==========================================
# 5. TRAINING LOOP
# ==========================================
print(f"\n🔥 Starting Offset Regression Training for {EPOCHS} Epochs...")
best_val_loss = float('inf')

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()
        train_loss += loss.item() * inputs.size(0)

    train_loss /= len(train_dataset)

    # Validation Phase
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * inputs.size(0)

    val_loss /= len(val_dataset)

    # Translate loss back into real pixel error for easy reading
    # Since labels are normalized by MAX_SHIFT, actual pixel error is roughly sqrt(MSE) * MAX_SHIFT
    pixel_error = (val_loss ** 0.5) * MAX_SHIFT

    print(f"Epoch [{epoch+1:02d}/{EPOCHS}] - Train MSE: {train_loss:.4f} | Val MSE: {val_loss:.4f} -> Avg Error: ~{pixel_error:.1f} pixels")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "fine_alignment_offset.pth")

    scheduler.step()

print("\n✅ Training Complete! Model saved as 'fine_alignment_offset.pth'")