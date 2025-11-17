"""
PyTorch FiLM U-Net + Early Stopping + Metrics + Graph Plotting
✔ user_vec = [protan, deutan, tritan, deltaE] (4D)
✔ severity 제거
✔ train/val split + early stopping
✔ SSIM / PSNR 평가
✔ 그래프 자동 저장 (loss / SSIM / PSNR)
"""

import os
import cv2
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import torch.nn.functional as F
import matplotlib.pyplot as plt


# ============================================================
# Dataset
# ============================================================

class CVDataset(Dataset):
    def __init__(self, root="data", size=256):
        self.size = size

        orig_dir = os.path.join(root, "images_orig")
        p_dir = os.path.join(root, "images_cb-p-daltonize")
        d_dir = os.path.join(root, "images_cb-d-daltonize")
        t_dir = os.path.join(root, "images_cb-t-daltonize")

        self.data = []

        for fname in sorted(os.listdir(orig_dir)):
            orig = os.path.join(orig_dir, fname)
            p = os.path.join(p_dir, fname)
            d = os.path.join(d_dir, fname)
            t = os.path.join(t_dir, fname)

            if not (os.path.exists(p) and os.path.exists(d) and os.path.exists(t)):
                continue

            self.data.append(("protan", p, orig))
            self.data.append(("deutan", d, orig))
            self.data.append(("tritan", t, orig))

        print("총 샘플:", len(self.data))

    def load_img(self, path):
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.size, self.size))
        return (img.astype(np.float32) / 255.0).transpose(2,0,1)

    def __getitem__(self, idx):
        label, cvd_path, gt_path = self.data[idx]

        cvd = self.load_img(cvd_path)
        gt = self.load_img(gt_path)

        deltaE = 1.0  # placeholder

        if label == "protan":
            user = [1,0,0,deltaE]
        elif label == "deutan":
            user = [0,1,0,deltaE]
        else:
            user = [0,0,1,deltaE]

        return torch.tensor(cvd), torch.tensor(user), torch.tensor(gt)

    def __len__(self):
        return len(self.data)


# ============================================================
# FiLM Layer
# ============================================================

class FiLM(nn.Module):
    def __init__(self, channels, user_dim=4, hidden=32):
        super().__init__()
        self.fc1 = nn.Linear(user_dim, hidden)
        self.fc2 = nn.Linear(hidden, channels * 2)

    def forward(self, feat, user_vec):
        h = torch.relu(self.fc1(user_vec))
        gamma, beta = self.fc2(h).chunk(2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return feat * gamma + beta


# ============================================================
# UNet + FiLM
# ============================================================

def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(out_ch, out_ch, 3, padding=1),
        nn.ReLU(),
    )

class FiLM_UNet(nn.Module):
    def __init__(self, user_dim=4, base=32):
        super().__init__()

        self.e1 = conv_block(3, base)
        self.p1 = nn.MaxPool2d(2)

        self.e2 = conv_block(base, base*2)
        self.p2 = nn.MaxPool2d(2)

        self.e3 = conv_block(base*2, base*4)
        self.p3 = nn.MaxPool2d(2)

        self.bottleneck = conv_block(base*4, base*8)
        self.film = FiLM(base*8, user_dim=user_dim)

        self.up3 = nn.ConvTranspose2d(base*8, base*4, 2, stride=2)
        self.d3 = conv_block(base*8, base*4)

        self.up2 = nn.ConvTranspose2d(base*4, base*2, 2, stride=2)
        self.d2 = conv_block(base*4, base*2)

        self.up1 = nn.ConvTranspose2d(base*2, base, 2, stride=2)
        self.d1 = conv_block(base*2, base)

        self.out = nn.Conv2d(base, 3, 1)

    def forward(self, x, user_vec):
        e1 = self.e1(x)
        p1 = self.p1(e1)

        e2 = self.e2(p1)
        p2 = self.p2(e2)

        e3 = self.e3(p2)
        p3 = self.p3(e3)

        b = self.bottleneck(p3)
        b = self.film(b, user_vec)

        u3 = self.up3(b)
        d3 = self.d3(torch.cat([u3, e3], dim=1))

        u2 = self.up2(d3)
        d2 = self.d2(torch.cat([u2, e2], dim=1))

        u1 = self.up1(d2)
        d1 = self.d1(torch.cat([u1, e1], dim=1))

        return torch.sigmoid(self.out(d1))


# ============================================================
# Loss + Metrics
# ============================================================

def ssim_loss(pred, gt):
    C1 = 0.01**2
    C2 = 0.03**2
    mu_pred = F.avg_pool2d(pred, 3, 1, 1)
    mu_gt = F.avg_pool2d(gt, 3, 1, 1)

    sigma_pred = F.avg_pool2d(pred * pred, 3, 1, 1) - mu_pred**2
    sigma_gt = F.avg_pool2d(gt * gt, 3, 1, 1) - mu_gt**2
    sigma_pred_gt = F.avg_pool2d(pred * gt, 3, 1, 1) - mu_pred * mu_gt

    ssim = ((2 * mu_pred * mu_gt + C1) * (2 * sigma_pred_gt + C2)) / \
           ((mu_pred**2 + mu_gt**2 + C1) * (sigma_pred + sigma_gt + C2))

    return 1 - ssim.mean()


def psnr(pred, gt):
    mse = F.mse_loss(pred, gt)
    return 20 * torch.log10(1.0 / torch.sqrt(mse))


def total_loss(pred, gt):
    return torch.abs(pred - gt).mean() + 0.1 * ssim_loss(pred, gt)


# ============================================================
# Train
# ============================================================

def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    full = CVDataset()

    # Train/Val split
    n_total = len(full)
    n_val = int(n_total * 0.1)
    n_train = n_total - n_val

    train_set, val_set = random_split(full, [n_train, n_val])

    train_loader = DataLoader(train_set, batch_size=8, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_set, batch_size=8, shuffle=False, num_workers=4)

    model = FiLM_UNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    best_val = float('inf')
    patience = 5
    patience_count = 0

    train_losses, val_losses = [], []
    train_psnrs, val_psnrs = [], []
    train_ssims, val_ssims = [], []

    for epoch in range(100):

        # ============================
        # TRAIN
        # ============================
        model.train()
        train_loss = 0
        train_psnr = 0
        train_ssim = 0

        for img, user, gt in tqdm(train_loader):
            img, gt, user = img.to(device), gt.to(device), user.to(device)

            pred = model(img, user)
            loss = total_loss(pred, gt)

            optimizer.zero_grad()
            loss.backward()
            optimizer
            optimizer.step()

            train_loss += loss.item()
            train_psnr += psnr(pred, gt).item()
            train_ssim += (1 - ssim_loss(pred, gt)).item()

        train_loss /= len(train_loader)
        train_psnr /= len(train_loader)
        train_ssim /= len(train_loader)

        # ============================
        # VALIDATION
        # ============================
        model.eval()
        val_loss = 0
        val_psnr = 0
        val_ssim = 0

        with torch.no_grad():
            for img, user, gt in val_loader:
                img, gt, user = img.to(device), gt.to(device), user.to(device)

                pred = model(img, user)
                val_loss += total_loss(pred, gt).item()
                val_psnr += psnr(pred, gt).item()
                val_ssim += (1 - ssim_loss(pred, gt)).item()

        val_loss /= len(val_loader)
        val_psnr /= len(val_loader)
        val_ssim /= len(val_loader)

        print(f"[Epoch {epoch+1}] "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Train SSIM: {train_ssim:.4f} | Val SSIM: {val_ssim:.4f} | "
              f"Train PSNR: {train_psnr:.2f} | Val PSNR: {val_psnr:.2f}"
        )

        # 로그 저장
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_psnrs.append(train_psnr)
        val_psnrs.append(val_psnr)
        train_ssims.append(train_ssim)
        val_ssims.append(val_ssim)

        # ============================
        # EARLY STOPPING
        # ============================
        if val_loss < best_val:
            best_val = val_loss
            patience_count = 0
            torch.save(model.state_dict(), "film_unet_best.pth")
            print("  → Best model saved!")
        else:
            patience_count += 1
            print(f"  → No improvement ({patience_count}/{patience})")

            if patience_count >= patience:
                print("🎉 Early Stopping Triggered!")
                break

    # ============================================================
    # PLOT GRAPHS
    # ============================================================

    # Loss Curve
    plt.figure(figsize=(6,4))
    plt.plot(train_losses)
    plt.plot(val_losses)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train vs Val Loss")
    plt.legend(["Train", "Val"])
    plt.savefig("loss_curve.png", dpi=200)
    plt.close()

    # SSIM Curve
    plt.figure(figsize=(6,4))
    plt.plot(train_ssims)
    plt.plot(val_ssims)
    plt.xlabel("Epoch")
    plt.ylabel("SSIM")
    plt.title("Train vs Val SSIM")
    plt.legend(["Train", "Val"])
    plt.savefig("ssim_curve.png", dpi=200)
    plt.close()

    # PSNR Curve
    plt.figure(figsize=(6,4))
    plt.plot(train_psnrs)
    plt.plot(val_psnrs)
    plt.xlabel("Epoch")
    plt.ylabel("PSNR")
    plt.title("Train vs Val PSNR")
    plt.legend(["Train", "Val"])
    plt.savefig("psnr_curve.png", dpi=200)
    plt.close()

    print("🎉 그래프 저장 완료: loss_curve.png, ssim_curve.png, psnr_curve.png")


if __name__ == "__main__":
    train()
