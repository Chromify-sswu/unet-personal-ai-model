import torch
import cv2
import numpy as np
import os

# ★ 우리가 만든 경량화 모델 가져오기
from film_unet import FiLM_UNet

# ==========================================
# 설정 (Configuration)
# ==========================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "film_unet_best.pth"  # 학습된 가중치 파일
INPUT_IMAGE = "test.jpg"           # 테스트할 이미지 파일명 (준비 필요!)
IMG_SIZE = 256                     # 학습할 때 썼던 사이즈 (256)
BASE_CHANNELS = 16                 # ★ 중요: 경량화 모델이므로 16으로 설정

# ==========================================
# 1. 모델 로드 함수
# ==========================================
def load_trained_model():
    print(f"🔄 모델 로딩 중... (Device: {DEVICE}, Base: {BASE_CHANNELS})")
    
    # 모델 구조 생성 (학습 때와 똑같이 base=16)
    model = FiLM_UNet(user_dim=4, base=BASE_CHANNELS).to(DEVICE)
    
    # 가중치 불러오기
    if not os.path.exists(MODEL_PATH):
        print(f"❌ 오류: '{MODEL_PATH}' 파일이 없습니다. 학습(train.py)을 먼저 돌려주세요.")
        return None
        
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model.eval() # 평가 모드로 전환 (Dropout, BN 고정)
        print("✅ 모델 로드 성공!")
        return model
    except Exception as e:
        print(f"❌ 모델 로드 중 오류 발생: {e}")
        print("   -> 힌트: 혹시 base=32로 학습된 옛날 파일 아닌가요? 삭제 후 재학습 해보세요.")
        return None

# ==========================================
# 2. 이미지 처리 함수
# ==========================================
def process_image(model, img_path, user_vec, output_name):
    # (1) 이미지 읽기
    if not os.path.exists(img_path):
        print(f"❌ 오류: '{img_path}' 이미지가 없습니다. 폴더에 넣어주세요.")
        return

    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # (2) 전처리: 리사이징 & 0~1 정규화 & 텐서 변환
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_float = img_resized.astype(np.float32) / 255.0
    # (H, W, C) -> (C, H, W) -> (1, C, H, W)
    img_tensor = torch.from_numpy(img_float).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

    # (3) 사용자 정보 텐서 변환
    # 리스트 [1, 0, 0, 1.0] -> 텐서 (1, 4)
    user_tensor = torch.tensor([user_vec], dtype=torch.float32).to(DEVICE)

    # (4) 추론 (Inference)
    with torch.no_grad():
        output = model(img_tensor, user_tensor)

    # (5) 후처리: 텐서 -> 이미지 파일 저장
    # (1, C, H, W) -> (C, H, W) -> (H, W, C)
    out_np = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
    out_np = (out_np * 255).clip(0, 255).astype(np.uint8)
    out_img = cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)

    # 저장
    cv2.imwrite(output_name, out_img)
    print(f"🎉 저장 완료: {output_name} (설정: {user_vec})")

# ==========================================
# 3. 메인 실행
# ==========================================
if __name__ == "__main__":
    # 1. 모델 준비
    model = load_trained_model()

    if model is not None:
        print("\n🚀 테스트 시작...")

        # 시나리오 1: 적색맹(Protan) 강도 1.0 (최대 보정)
        # [Protan(1), Deutan(0), Tritan(0), Severity(1.0)]
        process_image(model, INPUT_IMAGE, [1, 0, 0, 1.0], "result_protan_strong.png")

        # 시나리오 2: 적색맹(Protan) 강도 0.5 (약한 보정)
        process_image(model, INPUT_IMAGE, [1, 0, 0, 0.5], "result_protan_weak.png")

        # 시나리오 3: 녹색맹(Deutan) 강도 1.0
        process_image(model, INPUT_IMAGE, [0, 1, 0, 1.0], "result_deutan.png")

        print("\n✨ 모든 작업이 끝났습니다. 생성된 이미지들을 확인해보세요!")