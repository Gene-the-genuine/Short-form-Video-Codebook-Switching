# LAR-SR Video Super-Resolution - 코드 학습 가이드

## 1. 프로젝트 개요

LAR-SR (CVPR 2022) 논문의 **Stage 1**을 비디오 SR에 맞게 재구현한 프로젝트.
원본 논문은 단일 이미지 SR이지만, 본 프로젝트는 **인접 프레임 3장 (t-1, t, t+1)**을 활용하는 비디오 SR로 확장했다.

### 논문과의 핵심 차이

| 항목 | 원본 LAR-SR | 본 프로젝트 |
|------|:---:|:---:|
| 입력 | 단일 LR 이미지 | LR 프레임 트리플렛 (t-1, t, t+1) |
| Coarse-SR | RRDB | SRResNet + temporal fusion |
| Codebook | 64D, EMA만 사용 | 8D factorized + L2 norm + entropy reg + dead code replace |
| 데이터 | DIV2K + Flickr2K | SDR + HDR2SDR 영상 + REDS + DIV2K |

---

## 2. 디렉토리 구조와 파일별 역할

```
lar_sr_video/
├── configs/
│   ├── stage1_config.yaml          # Baseline 설정 (K=512, D=8, crop=160)
│   └── stage1_exp_large.yaml       # 실험 설정 (K=1024, D=16, crop=256, cosine LR)
│
├── data/
│   ├── __init__.py
│   ├── extract_frames.py           # [전처리] 영상 -> 프레임 추출
│   └── dataset.py                  # [데이터] Dataset + Sampler 정의
│
├── models/
│   ├── __init__.py
│   ├── blocks.py                   # [기초] ResBlock 정의
│   ├── encoder.py                  # [모델] VQ 인코더
│   ├── decoder.py                  # [모델] VQ 디코더
│   ├── quantize.py                 # [핵심] Factorized L2-Norm VQ 코드북
│   ├── coarse_sr.py                # [모델] Coarse SR 네트워크
│   └── tex_vqvae.py                # [통합] Stage 1 전체 모델
│
├── train_stage1.py                 # [학습] 메인 학습 루프
├── evaluate.py                     # [평가] 테스트셋 PSNR/SSIM/LPIPS
├── inference.py                    # [추론] 실제 영상/이미지에 SR 적용
├── monitor.py                      # [도구] 학습 진행 대시보드
└── requirements.txt
```

---

## 3. 전체 파이프라인 흐름

### 3.1 데이터 준비 단계

```
[MP4 영상들]
    │
    ▼  extract_frames.py
[PNG 프레임들] + frame_list.csv
    │
    ▼  dataset.py (VideoSRDataset)
[LR 트리플렛 + HR] 텐서 배치
```

**`extract_frames.py`**: 각 영상에서 30프레임을 균등 간격으로 추출.
`ProcessPoolExecutor`로 8개 워커 병렬 처리. 출력은 `frames/{source}/{video_name}/frame_XXXX.png`.

**`dataset.py`**: `frame_list.csv`를 읽어 영상별로 프레임을 그룹화.
각 샘플은 시간적 트리플렛 (t-1, t, t+1)으로 구성:
1. HR 프레임 3장에서 동일 위치를 랜덤 crop (hr_crop_size x hr_crop_size)
2. Bicubic 다운샘플링으로 LR 생성 (hr_crop_size / scale_factor)
3. 랜덤 수평 뒤집기 (augmentation)
4. 반환: `(lr_prev, lr_curr, lr_next, hr_curr)` - 모두 [0,1] 범위 텐서

**`VideoAwareSampler`**: 같은 배치에 같은 영상의 프레임이 몰리지 않도록 round-robin 샘플링.
영상별 프레임 큐를 만들고 번갈아가며 하나씩 추출.

### 3.2 학습 단계 (train_stage1.py)

```
lr_prev ─┐
lr_curr ──┤──→ [CoarseSR] ──→ x_coarse ─────────────┐
lr_next ─┘                                           │
                                                      ▼
hr_curr ──→ [Encoder] ──→ z ──→ [VQ] ──→ z_q ──→ [Decoder] ──→ x_hat
                                  │
                                  ├── commit_loss
                                  └── entropy_loss

L_total = L1(x_hat, hr) + L1(x_coarse, hr) + commit_loss + λ * entropy_loss
```

### 3.3 추론 단계 (inference.py)

학습 때는 HR을 인코더에 넣지만, 추론 때는 HR이 없으므로 x_coarse를 인코더에 넣는다:

```
lr_prev ─┐
lr_curr ──┤──→ [CoarseSR] ──→ x_coarse ──→ [Encoder] ──→ z ──→ [VQ] ──→ z_q ─┐
lr_next ─┘                        │                                             │
                                  └─────────────────────────────────────────────┤
                                                                                ▼
                                                                          [Decoder] ──→ x_hat
```

---

## 4. 모델 아키텍처 상세

### 4.1 blocks.py - ResBlock

```python
class ResBlock:
    Conv2d(ch, ch, 3x3) → ReLU → Conv2d(ch, ch, 3x3) + skip connection
```

모든 모듈의 기본 빌딩 블록. 입력과 출력의 채널 수가 같고, skip connection으로 기울기 소실 방지.

### 4.2 encoder.py - Encoder

```
입력: (B, 3, H, W)        예: (B, 3, 160, 160)
  │
  ▼ Conv2d(3→128, stride=2)  ← 공간 해상도 절반으로 축소
  ▼ ReLU
  ▼ ResBlock x 4              ← 텍스처 특징 추출
  ▼ Conv2d(128→64, 1x1)      ← 채널 축소 (projection)
  │
출력: (B, 64, H/2, W/2)   예: (B, 64, 80, 80)
```

**핵심 역할**: HR 이미지에서 텍스처 정보를 64차원 특징 맵으로 압축.
stride=2 하나로 공간 해상도를 절반으로 줄이고, 1x1 conv로 128→64 채널 projection.

### 4.3 quantize.py - FactorizedL2VQ (핵심 모듈)

이 파일이 프로젝트의 핵심. VQ-VAE의 코드북 학습을 담당한다.

#### 전체 흐름 (forward)

```
z (B, 64, H/2, W/2)     ← 인코더 출력
  │
  ▼ proj_down: Conv2d(64→D, 1x1)    ← Factorized projection
  │
z_low (B, D, H/2, W/2)
  │
  ▼ reshape → (B*H/2*W/2, D)
  ▼ L2 normalize                      ← 단위 초구면 위에 배치
  │
z_low_norm (N, D)
  │
  ▼ cdist(z_low_norm, codebook_norm)  ← 코사인 거리 계산
  ▼ argmin                             ← 가장 가까운 코드 선택
  │
indices (N,)
  │
  ▼ codebook lookup
  ▼ straight-through estimator         ← 역전파 가능하게
  │
z_q_low (B, D, H/2, W/2)
  │
  ▼ proj_up: Conv2d(D→64, 1x1)       ← 원래 차원으로 복원
  │
z_q (B, 64, H/2, W/2)               ← 디코더 입력
```

#### 4가지 안정화 기법

**1. Factorized Projection (proj_down/proj_up)**
- 64차원 → D차원 (기본 8, 실험에서 16) 으로 축소 후 양자화
- 저차원에서 거리 계산이 더 안정적 (차원의 저주 완화)
- 양자화 후 다시 64차원으로 복원

**2. L2 Normalization**
- 인코더 출력과 코드북 벡터를 모두 단위 구면 위로 정규화
- 거리 비교가 방향(각도) 기반이 되어 스케일 불변
- float32 강제: `z_low_flat.float()`, `self.embedding.weight.float()` (Blackwell GPU AMP 호환)

**3. EMA (Exponential Moving Average) Update**
```python
cluster_size = decay * cluster_size + (1-decay) * batch_cluster_size
embed_avg    = decay * embed_avg    + (1-decay) * (encodings.T @ z_flat)
embedding    = embed_avg / cluster_size
```
- 그래디언트 대신 지수 이동 평균으로 코드북 갱신 (학습 안정성)
- `@torch.amp.autocast('cuda', enabled=False)` 데코레이터: float16에서 행렬곱 정밀도 문제 방지

**4. Entropy Regularization**
```python
entropy_loss = log(K) - H(usage)    # 최대 엔트로피 - 현재 엔트로피
```
- 코드 사용 빈도가 균일할수록 entropy_loss → 0
- 스케줄: 초반 0.1 (강하게) → 중반 0.01 → 후반 0.001 (약하게)

#### Dead Code Replacement
- 매 500 iteration마다 사용량이 threshold 미만인 코드를 감지
- 해당 코드를 현재 배치의 인코더 출력 중 랜덤 샘플로 교체
- `tex_vqvae.py`의 `forward()`에서 호출

#### K-means 초기화
- 학습 시작 전 10,000개 (또는 4,000개) 샘플의 인코더 출력으로 K-means 클러스터링
- 결과 중심점을 코드북 초기값으로 설정
- 랜덤 초기화 대비 수렴 속도와 초기 utilization 대폭 개선

### 4.4 coarse_sr.py - CoarseSRNet

```
입력: (B, 9, lr_h, lr_w)    ← 3프레임 x 3채널 concat
  │
  ▼ Conv2d(9→64, 3x3)       ← temporal fusion (9채널→64채널)
  ▼ ReLU
  ├──────────────────┐
  ▼                  │
  ResBlock x 16      │       ← 깊은 특징 추출
  ▼                  │
  Conv2d(64→64)      │
  ▼                  │
  + (global skip) ←──┘       ← SRResNet 구조의 핵심
  │
  ▼ PixelShuffle(2) x 2     ← 2x + 2x = 4x 업스케일
  ▼ Conv2d(64→3)
  │
출력: (B, 3, hr_h, hr_w)    예: (B, 3, 160, 160)
```

**핵심 설계**:
- 3프레임을 채널 방향으로 concat (9ch) → 첫 번째 Conv에서 시간 정보 융합
- SRResNet 구조: 16개 ResBlock + global skip connection
- PixelShuffle: Conv로 채널 수를 4배로 늘린 후 공간적으로 재배치 (sub-pixel convolution)

### 4.5 decoder.py - Decoder

```
x_coarse (B, 3, H, W)                z_q (B, 64, H/2, W/2)
  │                                     │
  ▼ coarse_encoder                      │
  Conv2d(3→64, stride=2) → ReLU        │
  Conv2d(64→64) → ReLU                 │
  │                                     │
  ▼ coarse_feat (B, 64, H/2, W/2)      │
  │                                     │
  └─────────── concat ─────────────────┘
                  │
                  ▼ (B, 128, H/2, W/2)
  Conv2d(128→128, 3x3)
  ResBlock x 4
  ConvTranspose2d(128→128, stride=2)   ← 2x 업샘플
  Conv2d(128→3)
                  │
                  ▼
           x_hat (B, 3, H, W)
```

**핵심 설계**:
- Coarse SR 결과를 stride=2 인코딩하여 VQ 특징과 같은 해상도로 맞춤
- 두 특징을 채널 방향 concat → 텍스처(VQ) + 구조(Coarse) 정보 결합
- ConvTranspose2d로 원래 HR 해상도로 복원

### 4.6 tex_vqvae.py - TexVQVAE (통합 모델)

```python
def forward(lr_prev, lr_curr, lr_next, hr_curr):
    # 1. Coarse SR: 3프레임 → 거친 HR
    x_coarse = self.coarse_sr(concat(lr_prev, lr_curr, lr_next))

    # 2. Encode: HR 텍스처 추출
    z = self.encoder(hr_curr)

    # 3. Quantize: 코드북에서 가장 가까운 코드 선택
    z_q, commit_loss, indices, metrics = self.quantize(z)

    # 4. Decode: VQ 텍스처 + Coarse 구조 → 최종 HR
    x_hat = self.decoder(z_q, x_coarse)

    # 5. Dead code replacement (매 500 iter)
    # 6. 손실 계산: L1(x_hat, hr) + L1(x_coarse, hr) + commit + entropy
```

**학습 vs 추론 차이**:
- **학습**: `hr_curr`을 인코더에 넣어 텍스처 코드북을 학습
- **추론**: `x_coarse`를 인코더에 넣어 코드북에서 텍스처 검색 (`inference()` 메서드)

---

## 5. 학습 스크립트 상세 (train_stage1.py)

### 5.1 초기화 순서

```
1. Config 로드 (YAML)
2. 데이터셋 구성 (CSV → train/val/test 분할, 영상 단위)
3. 모델 생성 + Adam 옵티마이저 + AMP GradScaler
4. [선택] Cosine LR 스케줄러 설정 (config에 lr_scheduler: cosine 있을 때)
5. [선택] 체크포인트에서 재개 (--resume)
6. [선택] K-means 코드북 초기화 (첫 학습 시만)
7. TensorBoard 라이터 + TrainingState (JSON 모니터링)
```

### 5.2 학습 루프 (에폭당)

```
for epoch in range(epochs):
    1. entropy_weight 결정 (스케줄: 0.1 → 0.01 → 0.001)

    for batch in train_loader:
        2. AMP autocast 하에서 forward pass
        3. total_loss = recon + coarse + commit + entropy_weight * entropy
        4. GradScaler로 backward + step

    5. [선택] LR 스케줄러 step (cosine)
    6. 에폭 평균 loss/codebook 메트릭 계산
    7. Validation (매 에폭): val loss + PSNR 계산
    8. Best PSNR 갱신 시 best.pt 저장
    9. 매 5 에폭마다 정기 체크포인트 저장
    10. TrainingState JSON 갱신 (monitor.py용)
```

### 5.3 Entropy Weight 스케줄

```python
def get_entropy_weight(epoch, total_epochs, cfg):
    ratio = epoch / total_epochs
    if ratio < 0.4:   return 0.1    # 처음 40%: 코드북 균일 사용 강제
    elif ratio < 0.8: return 0.01   # 중간 40%: 복원 품질에 집중
    else:              return 0.001  # 마지막 20%: 미세 조정
```

초반에 엔트로피 가중치를 높여 코드북 collapse(소수 코드만 사용되는 현상)를 방지하고,
후반에는 가중치를 낮춰 복원 품질 최적화에 집중한다.

### 5.4 Validation

```python
def validate(model, val_loader, device):
    # forward pass (hr_curr를 인코더에 넣는 학습 모드)
    # 산출: val/recon_loss, val/coarse_loss, val/psnr, val/psnr_coarse
    # 첫 배치 4장의 LR|Coarse|SR|HR 비교 이미지 → TensorBoard
```

### 5.5 체크포인트 구조

```python
{
    "epoch": int,
    "global_step": int,
    "best_val_psnr": float,
    "model": state_dict,
    "optimizer": state_dict,
    "scaler": state_dict,
    "scheduler": state_dict,  # cosine LR 사용 시
    "config": dict,           # 재현을 위한 설정 보존
}
```

---

## 6. 손실 함수 설명

```
L_total = L_recon + L_coarse + L_commit + lambda * L_entropy
```

| 손실 | 수식 | 역할 |
|------|------|------|
| `L_recon` | L1(x_hat, HR) | 최종 복원과 GT의 차이. **주요 목표** |
| `L_coarse` | L1(x_coarse, HR) | Coarse SR도 직접 HR과 비교하여 학습 |
| `L_commit` | 0.25 * MSE(sg[z_q], z) | 인코더 출력을 코드북 쪽으로 당기는 힘 |
| `L_entropy` | log(K) - H(usage) | 코드 사용 빈도의 균일성 강제 |

- `sg[]` = stop-gradient. 코드북은 EMA로 갱신하므로 commitment loss의 기울기는 인코더만 갱신
- Straight-through estimator: `z_q = z + (z_q - z).detach()` → forward는 z_q, backward는 z의 기울기 사용

---

## 7. 코드북 건강 지표 해석

학습 중 tqdm 진행 표시줄에 실시간으로 표시되는 지표:

```
L=0.050 rec=0.006 crs=0.012 pplx=706/1024 util=100% dead=0
```

| 지표 | 의미 | 건강 | 주의 | 위험 |
|------|------|:---:|:---:|:---:|
| `pplx` (Perplexity) | exp(entropy). 실질적으로 사용되는 코드 수 | >K/2 | K/10~K/2 | <K/10 |
| `util` (Utilization) | 현재 배치에서 1번이라도 사용된 코드 비율 | >90% | 50-90% | <50% |
| `dead` (Dead codes) | EMA 누적 사용량이 threshold 미만인 코드 수 | 0 | 1-50 | >50 |
| `top10` | 상위 10개 코드가 차지하는 사용 비율 | <5% | 5-20% | >20% |

**Perplexity가 낮으면**: 소수 코드만 반복 사용 → 텍스처 다양성 부족
**Dead codes가 많으면**: 코드북의 상당 부분이 낭비 → dead code replacement가 해결

---

## 8. Config 파일 설명

### stage1_config.yaml (Baseline)

```yaml
data:
  frame_list_csv: ...          # 프레임 메타데이터 CSV 경로
  frames_per_video: 30         # 영상당 추출 프레임 수
  train_ratio: 0.90            # 영상 단위 분할 비율

sr:
  scale_factor: 4              # 4배 업스케일
  hr_crop_size: 160            # HR 랜덤 크롭 크기
  lr_crop_size: 40             # = hr_crop_size / scale_factor

model:
  codebook_size: 512           # 코드북 벡터 수 (K)
  codebook_dim: 8              # factorized 차원 (D)
  embed_dim: 64                # 인코더 출력 / 디코더 입력 차원
  encoder_ch: 128              # 인코더 내부 채널 수
  encoder_n_res_blocks: 4      # 인코더 ResBlock 수
  vq_decay: 0.99               # EMA 감쇄율
  commitment_cost: 0.25        # commitment loss 계수 (beta)
  dead_code_threshold: 2.0     # dead code 판정 기준
  dead_code_replace_freq: 500  # dead code 교체 주기 (iterations)
  coarse_sr_n_res_blocks: 16   # Coarse SR의 ResBlock 수

training:
  batch_size: 32
  epochs: 30
  lr: 1.0e-4
  amp: true                    # Mixed Precision (float16)
  entropy_loss_weight_init: 0.1    # 에폭 0-40%
  entropy_loss_weight_mid: 0.01    # 에폭 40-80%
  entropy_loss_weight_final: 0.001 # 에폭 80-100%
  kmeans_init: true            # K-means 코드북 초기화 사용
```

### stage1_exp_large.yaml (실험 C)

Baseline과의 차이점만:

```yaml
model:
  codebook_size: 1024          # 512 → 1024 (2배)
  codebook_dim: 16             # 8 → 16 (2배)

sr:
  hr_crop_size: 256            # 160 → 256 (넓은 컨텍스트)

training:
  batch_size: 24               # 32 → 24 (VRAM 제약)
  lr_scheduler: cosine         # constant → cosine annealing
  lr_min: 1.0e-6               # cosine 최소 LR
  kmeans_n_samples: 4000       # 10000 → 4000 (VRAM 제약)
  log_dir: .../runs_exp_large          # 별도 로그
  ckpt_dir: .../checkpoints_exp_large  # 별도 체크포인트
```

---

## 9. 학습 결과 요약

### Baseline (서버, RTX PRO 6000)

| 항목 | 값 |
|------|-----|
| Config | K=512, D=8, crop=160, constant LR |
| Best Val PSNR | **42.93 dB** (Epoch 29) |
| Final Recon Loss | 0.0048 |
| Codebook | perplexity=323/512, util=100%, dead=0 |
| 학습 시간 | 16.7h |

### 실험 C (PC, RTX 5080)

| 항목 | 값 |
|------|-----|
| Config | K=1024, D=16, crop=256, cosine LR |
| Best Val PSNR | **45.61 dB** (Epoch 30) |
| Final Recon Loss | 0.0030 |
| Codebook | perplexity=706/1024, util=100%, dead=0 |
| 학습 시간 | 15.9h |

**실험 C가 +2.68 dB 우수.** 큰 코드북 + 넓은 컨텍스트 + cosine LR의 종합 효과.

---

## 10. 파일 간 의존 관계 (import 그래프)

```
train_stage1.py
  ├── data/dataset.py
  │     └── (CSV 파일 읽기, PIL, torchvision)
  └── models/tex_vqvae.py
        ├── models/coarse_sr.py
        │     └── models/blocks.py (ResBlock)
        ├── models/encoder.py
        │     └── models/blocks.py (ResBlock)
        ├── models/decoder.py
        │     └── models/blocks.py (ResBlock)
        └── models/quantize.py
              └── (sklearn.cluster - K-means 초기화 시만)

evaluate.py
  ├── data/dataset.py
  ├── models/tex_vqvae.py (위와 동일)
  └── lpips (외부 패키지)

inference.py
  └── models/tex_vqvae.py (위와 동일)

monitor.py
  └── (독립 - training_state.json만 읽음)

data/extract_frames.py
  └── (독립 - OpenCV로 영상 프레임 추출)
```

---

## 11. 핵심 설계 결정과 근거

### Q1. 왜 Factorized VQ인가? (64D → 8D)

고차원에서는 모든 벡터 간 거리가 비슷해지는 "차원의 저주" 발생.
8차원으로 축소하면 512개 코드 간 평균 각도 분리가 5.1°로 충분하고,
nearest neighbor 검색이 의미있는 차별화를 만든다.
ViT-VQGAN (Google, 2021) 논문에서 제안한 기법.

### Q2. 왜 L2 Normalization인가?

코드북 벡터의 크기(magnitude)가 아닌 방향(direction)만으로 매칭.
스케일 불변성 확보 + EMA 업데이트 시 벡터 크기 발산 방지.
코사인 유사도와 동치: `L2_dist(normalize(a), normalize(b))² = 2 - 2*cos(a,b)`

### Q3. 왜 EMA인가? (gradient 기반 codebook update 대신)

VQ-VAE 원본 논문(van den Oord, 2017)에서 제안.
Gradient 기반 업데이트는 straight-through estimator의 근사 오차로 불안정.
EMA는 실제 인코더 출력의 이동 평균을 직접 추적하므로 더 안정적.

### Q4. 왜 Coarse SR에 temporal fusion인가?

원본 LAR-SR은 단일 이미지 SR이므로 RRDB 사용.
비디오 SR에서는 인접 프레임의 보완 정보(움직임, 가려진 영역)를 활용하면
Coarse SR 품질이 향상된다. 3프레임을 채널 concat (9ch)하여 첫 Conv에서 융합.

### Q5. 왜 `@torch.amp.autocast('cuda', enabled=False)`인가?

RTX PRO 6000 (Blackwell)에서 float16 행렬곱 `encodings.T @ z_flat`이
cuBLAS 에러를 발생시킴. EMA 업데이트와 거리 계산을 float32로 강제하여 해결.
정밀도가 중요한 VQ 연산은 float16 절약보다 정확성이 우선.

---

## 12. 실행 방법 요약

```bash
# 환경 설정
cd lar_sr_video
pip install -r requirements.txt

# 1. 프레임 추출 (최초 1회)
python -m data.extract_frames --config configs/stage1_config.yaml

# 2. 학습
python train_stage1.py --config configs/stage1_config.yaml

# 3. 모니터링 (별도 터미널)
python monitor.py --watch

# 4. 평가
python evaluate.py --config configs/stage1_config.yaml \
    --ckpt checkpoints/best.pt --save_images

# 5. 추론
python inference.py --ckpt checkpoints/best.pt \
    --input video.mp4 --output sr_output/
```
