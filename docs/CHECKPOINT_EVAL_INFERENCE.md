# 모델 가중치 저장, 평가, 추론 가이드

## 목차

1. [모델 가중치 (체크포인트)](#1-모델-가중치-체크포인트)
2. [평가 (Evaluation)](#2-평가-evaluation)
3. [추론 (Inference)](#3-추론-inference)

---

## 1. 모델 가중치 (체크포인트)

### 1.1 저장 위치

체크포인트는 config의 `training.ckpt_dir`에 지정된 경로에 저장된다.

| 실험 | Config | 저장 경로 |
|------|--------|-----------|
| Server Baseline | `stage1_config.yaml` | `checkpoints/` |
| PC Experiment | `stage1_exp_large.yaml` | `checkpoints_exp_large/` |

각 디렉토리 내 파일 구성:

```
checkpoints_exp_large/
├── best.pt                    # 가장 높은 Val PSNR 달성 시점의 가중치
├── stage1_epoch005.pt         # 5 에포크마다 저장 (save_interval: 5)
├── stage1_epoch010.pt
├── stage1_epoch015.pt
├── stage1_epoch020.pt
├── stage1_epoch025.pt
└── stage1_epoch030.pt         # 마지막 에포크는 항상 저장
```

### 1.2 저장 조건

`train_stage1.py:470-486`에서 두 가지 조건으로 저장한다:

**a) 정기 저장 (`stage1_epochXXX.pt`)**

```python
if (epoch + 1) % t_cfg["save_interval"] == 0 or epoch + 1 == t_cfg["epochs"]:
```

- `save_interval` 에포크마다 저장 (기본값: 5)
- 마지막 에포크는 무조건 저장

**b) 최고 성능 저장 (`best.pt`)**

```python
if val_metrics and val_metrics.get("val/psnr", 0) >= best_val_psnr:
```

- Validation PSNR이 이전 최고치 이상일 때 덮어쓰기

### 1.3 체크포인트 내부 구조

**정기 저장 (`stage1_epochXXX.pt`)** — 학습 재개용, 모든 상태 포함:

```python
{
    "epoch": int,              # 완료된 에포크 번호 (0-based)
    "global_step": int,        # 현재까지의 총 iteration 수
    "best_val_psnr": float,    # 현재까지의 최고 Val PSNR
    "model": OrderedDict,      # model.state_dict() — 모델 가중치 전체
    "optimizer": dict,         # optimizer.state_dict() — Adam 내부 상태 (m, v)
    "scaler": dict,            # GradScaler 상태 (AMP용)
    "config": dict,            # 학습에 사용된 전체 config (yaml 내용)
    "scheduler": dict,         # (선택) cosine LR 스케줄러 상태
}
```

**최고 성능 저장 (`best.pt`)** — 추론/평가용, 경량:

```python
{
    "epoch": int,
    "global_step": int,
    "best_val_psnr": float,
    "model": OrderedDict,      # 모델 가중치만
    "config": dict,            # config 포함 → inference.py에서 자동으로 모델 구성 가능
}
```

> **핵심 차이**: `best.pt`에는 optimizer/scaler/scheduler가 없다.
> 학습 재개에는 `stage1_epochXXX.pt`를, 추론에는 `best.pt`를 사용한다.

### 1.4 체크포인트 로드 방법

```python
import torch
from models.tex_vqvae import TexVQVAE

device = torch.device("cuda")

# 방법 1: config + 가중치 분리 로드 (evaluate.py 방식)
ckpt = torch.load("checkpoints_exp_large/best.pt", map_location=device, weights_only=False)
cfg = ckpt["config"]
model = TexVQVAE(cfg).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

# 방법 2: inference.py의 load_model() 사용
from inference import load_model
model, cfg = load_model("checkpoints_exp_large/best.pt", device)
```

### 1.5 체크포인트 파일 크기

| 파일 유형 | 크기 | 이유 |
|-----------|------|------|
| `best.pt` | ~18 MB | 모델 가중치 + config만 |
| `stage1_epochXXX.pt` | ~53 MB | + optimizer 상태 (Adam은 m, v 두 벌 저장) |

모델 파라미터: 4,364,758개 (약 17MB in float32).
Adam optimizer는 파라미터당 2개의 텐서(1st/2nd moment)를 추가 저장하므로 3배.

### 1.6 학습 재개 (Resume)

```bash
python train_stage1.py \
    --config configs/stage1_exp_large.yaml \
    --resume checkpoints_exp_large/stage1_epoch015.pt
```

`train_stage1.py:238-248`에서 복원하는 항목:

| 항목 | 복원 대상 | 효과 |
|------|-----------|------|
| `model` | 모델 가중치 | 학습된 파라미터 복원 |
| `optimizer` | Adam 내부 상태 | momentum 유지 (cold restart 방지) |
| `scaler` | AMP scaler | loss scale 복원 |
| `scheduler` | LR 스케줄러 | cosine 위치 복원 |
| `epoch` | 에포크 번호 | start_epoch = epoch + 1 |
| `global_step` | 누적 iteration | TensorBoard 연속성 |
| `best_val_psnr` | 최고 PSNR | best.pt 갱신 기준 유지 |

> **주의**: `best.pt`로는 학습 재개가 불가능하다 (optimizer/scaler 없음).
> 반드시 `stage1_epochXXX.pt`를 사용해야 한다.

---

## 2. 평가 (Evaluation)

### 2.1 기본 사용법

```bash
# 기본 평가 (메트릭만 출력)
python evaluate.py \
    --config configs/stage1_exp_large.yaml \
    --ckpt checkpoints_exp_large/best.pt

# 비교 이미지 저장 포함
python evaluate.py \
    --config configs/stage1_exp_large.yaml \
    --ckpt checkpoints_exp_large/best.pt \
    --save_images \
    --output_dir eval_results
```

### 2.2 CLI 인자

| 인자 | 기본값 | 설명 |
|------|--------|------|
| `--config` | `configs/stage1_config.yaml` | 데이터 경로 및 모델 구조 정보 |
| `--ckpt` | (필수) | 체크포인트 경로 |
| `--save_images` | `False` | 비교 이미지 저장 여부 |
| `--output_dir` | `eval_results` | 이미지 저장 디렉토리 |

### 2.3 평가 과정 상세

`evaluate.py`는 다음 순서로 동작한다:

```
1. Config 로드 → 테스트셋 준비
2. 모델 로드 (ckpt["model"] → TexVQVAE)
3. LPIPS 네트워크 로드 (AlexNet 기반)
4. 테스트셋 전체 순회 (batch_size=1):
   └─ 각 프레임에 대해:
      a. model(lr_prev, lr_curr, lr_next, hr_curr) → x_hat, x_coarse
      b. PSNR, SSIM, LPIPS, PSNR_coarse 계산
      c. (선택) 비교 이미지 저장 (최대 50장)
5. 전체 평균 메트릭 출력
6. 코드북 건강도 출력 (마지막 배치 기준)
```

### 2.4 평가 메트릭

| 메트릭 | 계산 위치 | 수식 | 범위 | 의미 |
|--------|-----------|------|------|------|
| **PSNR** | `compute_psnr()` | `-10 * log10(MSE)` | 높을수록 좋음 (dB) | 픽셀 수준 복원 정확도 |
| **SSIM** | `compute_ssim()` | 구조적 유사도 (Gaussian window) | 0~1, 높을수록 좋음 | 구조/밝기/대비 유사성 |
| **LPIPS** | `lpips.LPIPS(net="alex")` | AlexNet feature 거리 | 0~1, 낮을수록 좋음 | 인간 지각 기반 유사도 |
| **PSNR_coarse** | `compute_psnr()` | Coarse SR의 PSNR | 높을수록 좋음 (dB) | VQ 이전 기본 SR 성능 |

각 메트릭의 해석:

```
PSNR:         45 dB 이상 = 매우 우수, 35~45 = 양호, 30 미만 = 열악
SSIM:         0.95+ = 우수, 0.90~0.95 = 양호, 0.85 미만 = 열악
LPIPS:        0.05 미만 = 우수, 0.05~0.15 = 양호, 0.15 이상 = 열악
PSNR_coarse:  PSNR보다 낮아야 정상 (VQ + Decoder의 텍스처 보강 효과 확인)
```

### 2.5 테스트셋 구성

`evaluate.py:67-69`에서 `split_by_video()`로 분리:

```python
_, _, test_recs = split_by_video(records, train_ratio=0.90, val_ratio=0.05)
# → test_ratio = 0.05 (나머지)
```

- **영상 단위**로 분할 (프레임 단위가 아님)
- 한 영상의 모든 프레임은 반드시 같은 split에 속함
- 영상 이름 기준 정렬 후 순차 분할 → 재현 가능
- 테스트셋 크기: 전체 191,299 프레임의 5% ≈ 약 9,565 프레임

### 2.6 평가 시 주의사항

**a) 평가에서는 HR 이미지가 필요하다**

`evaluate.py`는 `model(lr_prev, lr_curr, lr_next, hr_curr)` — 학습과 동일한 forward를 호출한다.
이는 HR을 Encoder에 넣어 VQ 코드를 추출하는 방식이므로, **ground truth HR이 반드시 필요**하다.

```
평가 파이프라인:
  HR → Encoder → z → VQ → z_q ─┐
                                 ├─ Decoder → x_hat (← 이것의 PSNR 측정)
  LR triplet → Coarse-SR ──────┘
```

> 이 방식은 "주어진 HR에서 얼마나 잘 복원하는가" (auto-encoding 품질)를 측정한다.
> 실제 SR 성능(HR 없이)은 inference 모드에서 확인한다.

**b) `--config`와 `--ckpt`의 config 불일치 주의**

- `--config`: 데이터셋 경로(frame_list_csv), crop 크기, split 비율 결정
- `--ckpt` 내부의 config: 모델 구조(codebook_size, codebook_dim 등) 결정
- 모델 구조는 `--ckpt` 내부 config 대신 `--config`에서 읽으므로, **동일한 config를 사용해야 함**

```bash
# 올바른 사용: 같은 config
python evaluate.py --config configs/stage1_exp_large.yaml \
    --ckpt checkpoints_exp_large/best.pt

# 잘못된 사용: config 불일치 → state_dict 키 불일치로 에러
python evaluate.py --config configs/stage1_config.yaml \
    --ckpt checkpoints_exp_large/best.pt
```

**c) LPIPS 의존성**

첫 실행 시 AlexNet 가중치를 다운로드한다. 오프라인 환경에서는 미리 다운로드 필요.

### 2.7 비교 이미지 출력

`--save_images` 사용 시 최대 50장의 비교 이미지를 저장한다.

각 이미지는 4개 패널을 가로로 이어붙인 형태:

```
┌──────────────┬──────────────┬──────────────┬──────────────┐
│  LR (bicubic │  Coarse SR   │  Final SR    │  GT (HR)     │
│  upscale)    │  (x_coarse)  │  (x_hat)     │              │
└──────────────┴──────────────┴──────────────┴──────────────┘
```

- LR bicubic: 단순 보간 (4x). 가장 흐릿함
- Coarse SR: SRResNet 출력. LR보다 선명하지만 텍스처 부족
- Final SR: VQ 코드북 텍스처 보강 후. 가장 선명해야 함
- GT: Ground Truth HR

### 2.8 출력 예시

```
Test set: 9565 frames
...
==================================================
Evaluation Results
==================================================
           psnr: 45.3217
           ssim: 0.9812
          lpips: 0.0234
   psnr_coarse: 32.4100
==================================================

Codebook metrics (last batch):
  Utilization:     100.00%
  Perplexity:      706
  Dead codes:      0
  Top-10 dominance:9.59%
```

---

## 3. 추론 (Inference)

### 3.1 기본 사용법

```bash
# 비디오 파일 → SR 프레임 + 출력 비디오
python inference.py \
    --ckpt checkpoints_exp_large/best.pt \
    --input /path/to/lr_video.mp4 \
    --output /path/to/output_dir

# 이미지 디렉토리 → SR 이미지
python inference.py \
    --ckpt checkpoints_exp_large/best.pt \
    --input /path/to/lr_frames/ \
    --output /path/to/sr_frames/
```

### 3.2 CLI 인자

| 인자 | 기본값 | 설명 |
|------|--------|------|
| `--ckpt` | (필수) | 체크포인트 경로 |
| `--input` | (필수) | 입력 비디오(.mp4/.avi/.mkv/.mov) 또는 이미지 디렉토리 |
| `--output` | (필수) | 출력 디렉토리 |

### 3.3 추론 파이프라인 (평가와의 핵심 차이)

추론 시에는 **HR 이미지가 없으므로**, 평가와 다른 파이프라인을 사용한다.

`tex_vqvae.py:114-125`의 `inference()` 메서드:

```
추론 파이프라인 (HR 없음):
  LR triplet → Coarse-SR → x_coarse ─┬─ Encoder → z → VQ → z_q ─┐
                                      │                            │
                                      └────────────────────────────┤
                                                                   ▼
                                                              Decoder → x_hat
```

```python
def inference(self, lr_prev, lr_curr, lr_next):
    lr_concat = torch.cat([lr_prev, lr_curr, lr_next], dim=1)
    x_coarse = self.coarse_sr(lr_concat)

    # 핵심: HR 대신 x_coarse를 Encoder에 입력
    z = self.encoder(x_coarse)      # ← 학습 시에는 self.encoder(hr_curr)
    z_q, _, indices, _ = self.quantize(z)
    x_hat = self.decoder(z_q, x_coarse)
    return x_hat, x_coarse
```

| 단계 | 학습/평가 (`forward()`) | 추론 (`inference()`) |
|------|-------------------------|----------------------|
| Encoder 입력 | `hr_curr` (GT) | `x_coarse` (Coarse SR 출력) |
| 목적 | GT의 텍스처 코드 학습 | Coarse 결과에서 텍스처 보강 |
| HR 필요 여부 | 필요 | 불필요 |
| 반환값 | losses + metrics 포함 dict | `(x_hat, x_coarse)` tuple |

> **왜 x_coarse를 Encoder에 넣는가?**
> 학습 단계에서 Encoder는 HR의 텍스처 패턴을 코드북 인덱스로 변환하는 법을 학습했다.
> 추론 시에는 HR이 없으므로, Coarse SR 결과(HR의 근사치)를 넣어
> 가장 유사한 텍스처 코드를 찾는다. 코드북에 저장된 고품질 텍스처가
> Decoder를 통해 최종 출력에 반영된다.

### 3.4 비디오 처리 과정

`inference.py:35-89`의 `process_video()`:

```
1. cv2.VideoCapture로 모든 프레임 로드 (BGR → RGB → Tensor)
2. 각 프레임 t에 대해:
   - prev = max(0, t-1)  → 첫 프레임이면 자기 자신
   - next = min(N-1, t+1) → 마지막 프레임이면 자기 자신
   - model.inference(lr_prev, lr_curr, lr_next) → SR 프레임
3. 개별 프레임 저장: sr_000000.png, sr_000001.png, ...
4. 출력 비디오 생성: output.mp4 (입력과 동일 FPS, mp4v 코덱)
```

출력 디렉토리 구조:
```
output_dir/
├── sr_000000.png          # 개별 SR 프레임
├── sr_000001.png
├── ...
└── output.mp4             # SR 비디오 (자동 생성)
```

### 3.5 이미지 디렉토리 처리 과정

`inference.py:92-124`의 `process_image_dir()`:

```
1. 디렉토리 내 이미지 정렬 (png, jpg, jpeg, bmp)
2. 각 이미지 i에 대해:
   - 시간적 이웃 프레임 참조 (비디오와 동일 로직)
   - model.inference() → SR 이미지
3. 원본과 동일한 파일명으로 저장
```

> **단일 이미지 추론 시**: 디렉토리에 1장만 넣으면 prev = curr = next로 처리된다.
> temporal fusion 효과는 없지만 동작은 정상.

### 3.6 추론 시 주의사항

**a) 입력 해상도 제약**

- 입력 LR 이미지의 해상도에 제약은 없으나, Encoder의 stride-2 다운샘플과
  Decoder의 2x 업샘플이 있으므로 **높이/너비가 짝수**여야 한다.
- Coarse SR은 4x PixelShuffle을 사용하므로 입력이 너무 작으면 (< 16x16) 품질 저하.

**b) Config 자동 로드**

`inference.py:27-32`에서 체크포인트 내부의 config를 자동으로 읽는다:

```python
def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]    # ← ckpt 내부에서 config 자동 추출
    model = TexVQVAE(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    ...
```

따라서 `evaluate.py`와 달리 `--config` 인자가 **불필요**하다.
체크포인트 파일 하나만 있으면 추론 가능.

**c) 메모리 사용량**

비디오 처리 시 **모든 프레임을 메모리에 로드**한다 (`frames` 리스트).
긴 비디오(수천 프레임)의 경우 RAM 부족 가능. 이 경우 sliding window로 수정 필요.

**d) 출력 비디오 코덱**

기본 코덱은 `mp4v` (MPEG-4). 브라우저 호환성이 필요하면 `H264`로 변경:
```python
fourcc = cv2.VideoWriter_fourcc(*"avc1")  # H.264
```
단, H.264 사용 시 OpenCV가 ffmpeg 백엔드로 빌드되어야 한다.

### 3.7 추론 예시 시나리오

**시나리오 1: 저해상도 비디오 4x 업스케일링**

```bash
# 360p → 1440p (4x)
python inference.py \
    --ckpt checkpoints_exp_large/best.pt \
    --input my_video_360p.mp4 \
    --output sr_output/
```

**시나리오 2: LR 프레임 세트 처리**

```bash
# data/frames/sdr/video_001/ 내의 LR 프레임들을 SR
python inference.py \
    --ckpt checkpoints_exp_large/best.pt \
    --input /path/to/lr_frames/ \
    --output /path/to/sr_frames/
```

**시나리오 3: Python 코드에서 직접 사용**

```python
import torch
from inference import load_model
from torchvision import transforms
from PIL import Image

device = torch.device("cuda")
model, cfg = load_model("checkpoints_exp_large/best.pt", device)

to_tensor = transforms.ToTensor()

# 3장의 연속 프레임 로드
prev = to_tensor(Image.open("frame_prev.png")).unsqueeze(0).to(device)
curr = to_tensor(Image.open("frame_curr.png")).unsqueeze(0).to(device)
next_ = to_tensor(Image.open("frame_next.png")).unsqueeze(0).to(device)

# SR 수행
with torch.no_grad():
    sr, coarse = model.inference(prev, curr, next_)
    sr = sr.clamp(0, 1)

# 저장
sr_img = transforms.ToPILImage()(sr.squeeze(0).cpu())
sr_img.save("sr_output.png")
```

---

## 부록: 파일 간 관계도

```
train_stage1.py
  ├─ 체크포인트 저장 ──→ checkpoints_exp_large/
  │   ├─ stage1_epochXXX.pt  (학습 재개용, optimizer 포함)
  │   └─ best.pt             (추론/평가용, 가중치만)
  │
  └─ training_state.json ──→ runs_exp_large/ (monitor.py가 읽음)

evaluate.py
  ├─ 입력: --config (데이터 경로) + --ckpt (가중치)
  ├─ 호출: model.forward(lr_prev, lr_curr, lr_next, hr_curr)
  │        → HR을 Encoder에 입력 (auto-encoding 품질 측정)
  ├─ 출력: PSNR, SSIM, LPIPS 평균값 콘솔 출력
  └─ 선택: eval_results/result_XXXX.png (비교 이미지)

inference.py
  ├─ 입력: --ckpt (가중치, config 내장) + --input (비디오 or 이미지 디렉토리)
  ├─ 호출: model.inference(lr_prev, lr_curr, lr_next)
  │        → x_coarse를 Encoder에 입력 (HR 불필요)
  └─ 출력: SR 프레임 + output.mp4 (비디오 입력 시)
```
