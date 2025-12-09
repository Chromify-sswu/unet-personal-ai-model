"""
PyTorch FiLM U-Net Training Script (Final Corrected Version)
✔ Import Model from film_unet.py (Lightweight Base=16)
✔ Random Severity Training (alpha 0.0 ~ 1.0)
✔ Early Stopping: Patience = 2 (Fast Mode)
"""

import os
import cv2
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import torch.nn.functional as F

# ★★★ 중요: train.py 내부의 모델 정의를 지우고, 외부 파일에서 가져옵니다. ★★★
from film_unet import FiLM_UNet

# ============================================================
# 1. Dataset (Random Severity)
# ============================================================
class CVDataset(Dataset):
    def __init__(self, root="data", size=256):
        self.size = size
        
        orig_dir = os.path.join(root, "images_orig")
        p_dir = os.path.join(root, "images_cb-p-daltonize")
        d_dir = os.path.join(root, "images_cb-d-daltonize")
        t_dir = os.path.join(root, "images_cb-t-daltonize")

        self.data = []

        if not os.path.exists(orig_dir):
            print(f"Error: {orig_dir} 경로를 찾을 수 없습니다.")
            return

        for fname in sorted(os.listdir(orig_dir)):
            orig_path = os.path.join(orig_dir, fname)
            p_path = os.path.join(p_dir, fname)
            d_path = os.path.join(d_dir, fname)
            t_path = os.path.join(t_dir, fname)

            if os.path.exists(p_path) and os.path.exists(d_path) and os.path.exists(t_path):
                self.data.append(("protan", p_path, orig_path))
                self.data.append(("deutan", d_path, orig_path))
                self.data.append(("tritan", t_path, orig_path))

        print(f"총 데이터 샘플: {len(self.data)}개")

    def load_img(self, path):
        img = cv2.imread(path)
        if img is None: return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.size, self.size))
        return (img.astype(np.float32) / 255.0).transpose(2, 0, 1)

    def __getitem__(self, idx):
        label, corrected_path, orig_path = self.data[idx]

        img_input = self.load_img(orig_path)
        img_full = self.load_img(corrected_path)

        # 0.0 ~ 1.0 사이 랜덤 강도 (Random Severity)
        alpha = np.random.uniform(0.0, 1.0)
        
        # 정답 섞기 (Interpolation)
        img_target = (1 - alpha) * img_input + alpha * img_full

        if label == "protan":
            user_vec = [1, 0, 0, alpha]
        elif label == "deutan":
            user_vec = [0, 1, 0, alpha]
        else: # tritan
            user_vec = [0, 0, 1, alpha]

        return torch.tensor(img_input).float(), torch.tensor(user_vec).float(), torch.tensor(img_target).float()

    def __len__(self):
        return len(self.data)


# ============================================================
# 2. Loss Functions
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

def total_loss(pred, gt):
    return torch.abs(pred - gt).mean() + 0.1 * ssim_loss(pred, gt)

def psnr(pred, gt):
    mse = F.mse_loss(pred, gt)
    if mse == 0: return 100
    return 20 * torch.log10(1.0 / torch.sqrt(mse))


# ============================================================
# 3. Training Loop
# ============================================================
def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"사용 장치(Device): {device}")

    full_dataset = CVDataset()
    if len(full_dataset) == 0: return

    n_val = int(len(full_dataset) * 0.1)
    n_train = len(full_dataset) - n_val
    train_set, val_set = random_split(full_dataset, [n_train, n_val])

    train_loader = DataLoader(train_set, batch_size=8, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=8, shuffle=False, num_workers=2)

    # ★ 중요: film_unet.py와 똑같이 base=16 설정
    print("🤖 모델 초기화 (Base: 16, Patience: 2)")
    model = FiLM_UNet(user_dim=4, base=16).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_loss = float('inf')
    
    # ★ 얼리 스탑 설정 (2회만 참음)
    patience = 2
    patience_count = 0
    
    history = {'train_loss':[], 'val_loss':[], 'val_psnr':[]}

    print("🚀 학습 시작...")
    for epoch in range(100):
        # --- TRAIN ---
        model.train()
        t_loss = 0
        for img, user, gt in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            img, gt, user = img.to(device), gt.to(device), user.to(device)
            pred = model(img, user)
            loss = total_loss(pred, gt)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            t_loss += loss.item()
        t_loss /= len(train_loader)

        # --- VAL ---
        model.eval()
        v_loss = 0
        v_psnr = 0
        with torch.no_grad():
            for img, user, gt in val_loader:
                img, gt, user = img.to(device), gt.to(device), user.to(device)
                pred = model(img, user)
                v_loss += total_loss(pred, gt).item()
                v_psnr += psnr(pred, gt).item()
        v_loss /= len(val_loader)
        v_psnr /= len(val_loader)

        print(f"   Train Loss: {t_loss:.4f} | Val Loss: {v_loss:.4f} | Val PSNR: {v_psnr:.2f}")
        
        # Save Best Model
        if v_loss < best_loss:
            best_loss = v_loss
            patience_count = 0
            torch.save(model.state_dict(), "film_unet_best.pth")
            print("   💾 Best Model Saved!")
        else:
            patience_count += 1
            print(f"   ⚠️ No Improvement ({patience_count}/{patience})")
            if patience_count >= patience:
                print("🛑 Early Stopping Triggered!")
                break
    
    # Graph
    plt.plot(history['train_loss'], label='Train')
    plt.plot(history['val_loss'], label='Val')
    plt.legend()
    plt.savefig("training_results.png")
    print("🎉 학습 완료!")

if __name__ == "__main__":
    train()