import torch
from film_unet import FiLM_UNet

# 1. Load model structure
model = FiLM_UNet(user_dim=4)

# 2. Load trained weights
model.load_state_dict(torch.load("film_unet_best.pth", map_location="cpu"))
model.eval()

# 3. Trace model with example inputs
example_img = torch.randn(1, 3, 256, 256)
example_user = torch.randn(1, 4)

traced = torch.jit.trace(model, (example_img, example_user))

# 4. Save for mobile
traced.save("film_unet_mobile.pt")

print("🎉 Done! Saved film_unet_mobile.pt")
