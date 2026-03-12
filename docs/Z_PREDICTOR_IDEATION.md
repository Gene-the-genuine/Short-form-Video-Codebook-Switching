# z-Predictor Ideation: LAR 대체 경량 모듈

## 1. 문제 정의

### 1.1 배경

LAR-SR 추론 파이프라인에서 Encoder(HR)가 생성하는 z를 추론 시에는 HR 없이 예측해야 한다.
원본 논문은 LAR(Local Autoregressive) 모듈로 z_q 인덱스를 순차 생성하지만,
autoregressive 특성상 모바일에서 latency가 폭발한다.

### 1.2 목표

LAR을 대체하는 **비자기회귀(non-AR) 경량 z-predictor**를 설계한다.

```
[기존 LAR-SR 추론]
LR → Coarse-SR → x_coarse → LAR (순차, 느림) → z_q → Decoder → SR

[목표 파이프라인]
LR → Coarse-SR → [z-Predictor (병렬, 빠름)] → z → VQ → Decoder → SR
```

### 1.3 핵심 제약

- **Coarse-SR / VQ / Decoder는 기존 가중치 그대로 유지 (frozen)**
- z-Predictor만 신규 설계 및 학습
- Teacher: 학습된 `Encoder(HR)` → z ground truth 생성
- 모바일(Snapdragon 8 Elite) 실시간 추론 가능한 latency

---

## 2. 차원 분석

### 2.1 공간 해상도 관계 (256x256 HR 기준)

```
LR (64x64)
  │
  ├─ Coarse-SR head     → (64, 64x64)    ← LR 해상도, 64ch
  ├─ Coarse-SR res+skip → (64, 64x64)    ← 중간 feature 후보 ★
  ├─ Coarse-SR upsample → (64, 256x256)  ← HR 해상도, 64ch
  └─ x_coarse (final)   → (3, 256x256)   ← HR 해상도, 3ch

z 타겟 (Encoder(HR))   → (64, 128x128)  ← HR/2 해상도, 64ch
```

| 입력 후보 | 크기 | z 타겟까지 | 정보 품질 |
|-----------|------|-----------|----------|
| Coarse 중간 feature | (64, 64x64) | 2x upsample 필요 | 풍부 (64ch, 텍스처 정보) |
| x_coarse (최종) | (3, 256x256) | stride-2 처리 필요 | 제한적 (3ch RGB만) |

### 2.2 예측 타겟 선택지

| 타겟 | 차원 | 출력 크기 (128x128 기준) | 복잡도 |
|------|------|-------------------------|--------|
| **A. z (64ch)** | 연속 64D 벡터 | 1,048,576 values | 회귀, 고차원 |
| **B. z_low (16ch)** | 연속 16D + L2 norm | 262,144 values | 회귀, 저차원, 단위구 제약 |
| **C. VQ indices** | 이산 K=1024 분류 | 16,384 positions | 분류, 매우 컴팩트 |

---

## 3. 아키텍처 제안

### 3.1 Option A: Feature Adapter (Coarse 중간 feature → z)

Coarse-SR의 ResBlock 출력(64ch, LR 해상도)을 z 공간으로 변환.

```
Coarse-SR 중간 feature (64ch, 64x64)
  │
  ├─ DWSep Conv 3x3 (64→64)
  ├─ PixelShuffle 2x       → (16, 128x128)
  ├─ DWSep Conv 3x3 (16→64)
  └─ Conv 1x1 (64→64)      → z_pred (64, 128x128)
```

**장점:**
- Coarse-SR 내부 feature 재활용 → 추가 연산 최소
- 이미 동일 채널(64ch), 2x upsample만 하면 됨
- 약 **~20K params** (Encoder 1.19M의 1.7%)

**단점:**
- Coarse-SR 내부를 수정(feature tap)해야 함
- 중간 feature가 z와 다른 표현 공간에 있을 수 있음

**예상 latency:** < 1ms (GPU), < 3ms (모바일 NPU)

---

### 3.2 Option B: MicroEncoder (x_coarse → z)

x_coarse(3ch, HR)를 입력받아 z를 직접 예측하는 초경량 CNN.

```
x_coarse (3ch, 256x256)
  │
  ├─ Conv 3x3 stride 2 (3→32)   → (32, 128x128)
  ├─ DWSep Conv 3x3 (32→64)
  ├─ ResBlock (64ch) x 1
  └─ Conv 1x1 (64→64)           → z_pred (64, 128x128)
```

**장점:**
- Coarse-SR 수정 불필요, 인터페이스 깔끔
- x_coarse만 있으면 동작
- 약 **~50K params**

**단점:**
- 3ch RGB에서 64ch z를 예측 → 정보 손실 가능
- stride-2 conv가 추가 연산

**예상 latency:** ~2ms (GPU), ~5ms (모바일 NPU)

---

### 3.3 Option C: Dual-Path Fusion (중간 feature + x_coarse → z)

두 입력을 결합하여 z를 예측.

```
Coarse 중간 feature (64ch, 64x64) ─── PixelShuffle 2x ─→ (16, 128x128) ─┐
                                                                           ├─ Cat → (19, 128x128)
x_coarse (3ch, 256x256) ──── AvgPool stride 2 ────────→ (3, 128x128)  ─┘
                                                                           │
                                                              Conv 1x1 (19→64)
                                                              DWSep Conv 3x3 (64→64)
                                                              Conv 1x1 (64→64)
                                                                           │
                                                                    z_pred (64, 128x128)
```

**장점:**
- 중간 feature의 풍부한 정보 + x_coarse의 고해상도 디테일 결합
- 약 **~35K params**

**단점:**
- 두 경로 → 약간 복잡한 구조
- Coarse-SR 수정 필요

**예상 latency:** ~1.5ms (GPU), ~4ms (모바일 NPU)

---

### 3.4 Option D: Index Predictor (분류 방식)

z를 예측하는 대신, VQ 코드북 인덱스를 직접 분류 예측.

```
Coarse 중간 feature (64ch, 64x64)
  │
  ├─ PixelShuffle 2x        → (16, 128x128)
  ├─ Conv 3x3 (16→128)
  ├─ Conv 1x1 (128→K)       → logits (1024, 128x128)
  └─ argmax per position    → indices (128x128)
      │
      └─ codebook lookup    → z_q (64, 128x128)  ← VQ skip 가능
```

**장점:**
- **VQ 연산을 완전히 건너뜀** (인덱스 → 직접 lookup)
- 분류 문제는 회귀보다 학습이 쉬울 수 있음
- Teacher label = `Encoder(HR) → VQ → indices` (이산값, 명확한 GT)

**단점:**
- K=1024 분류 → 마지막 conv의 출력 채널이 1024로 큼
- 1024-class softmax 연산이 모바일에서 의외로 무거울 수 있음
- 약 **~150K params** (1024-way conv 때문)

**개선:** Top-K sparse prediction 또는 2단계 분류(coarse 32 + fine 32 = 1024)

**예상 latency:** ~3ms (GPU), ~8ms (모바일 NPU)

---

### 3.5 Option E: Projected Space Predictor (z_low 예측)

64ch z 대신 16ch z_low(proj_down 후)를 예측. 더 컴팩트한 타겟.

```
Coarse 중간 feature (64ch, 64x64)
  │
  ├─ PixelShuffle 2x         → (16, 128x128)
  ├─ DWSep Conv 3x3 (16→16)
  ├─ L2 Normalize
  └─ proj_up (16→64)         → z_pred (64, 128x128)
```

**장점:**
- **가장 가벼움** (~5K params)
- 16D 단위 초구면 위의 점 → 기하학적으로 명확한 학습 타겟
- proj_up은 기존 VQ 모듈 재사용

**단점:**
- proj_down → L2 norm → proj_up 경로가 정보 손실을 유발할 수 있음
- 16D에서의 작은 오차가 proj_up 후 증폭될 수 있음

**예상 latency:** < 0.5ms (GPU), < 2ms (모바일 NPU)

---

## 4. 지식 증류 전략

### 4.1 Strategy 1: Feature-Level Distillation

```python
z_teacher = frozen_encoder(HR).detach()         # GT
z_student = predictor(coarse_features)           # 예측

L_feat = MSE(z_student, z_teacher)               # L2 거리
# 또는
L_feat = 1 - cosine_similarity(z_student, z_teacher)  # 방향 유사도
```

- 가장 단순, 안정적
- z 공간에서 직접 정렬

### 4.2 Strategy 2: VQ-Aware Index Distillation

```python
z_teacher = frozen_encoder(HR)
indices_teacher = frozen_vq(z_teacher).indices    # GT 인덱스

z_student = predictor(coarse_features)
indices_student = frozen_vq(z_student).indices    # 예측 인덱스

L_idx = CrossEntropy(vq_logits_student, indices_teacher)
```

- 최종 목표(올바른 코드 선택)에 직접 최적화
- VQ의 이산 특성 때문에 straight-through estimator 필요
- **Option D(Index Predictor)와 자연스럽게 결합**

### 4.3 Strategy 3: End-to-End Quality Distillation

```python
z_student = predictor(coarse_features)
z_q_student = frozen_vq(z_student)
sr_student = frozen_decoder(z_q_student, x_coarse)

L_recon = L1(sr_student, HR)                     # 최종 SR 품질
L_percep = LPIPS(sr_student, HR)                  # 지각 품질 (선택)
```

- SR 품질을 직접 최적화 → 가장 실용적
- VQ를 통과하는 gradient가 필요 → straight-through estimator
- 학습이 불안정할 수 있음 → feature distillation과 병행 권장

### 4.4 Strategy 4: Multi-Level (권장)

```python
L_total = α * L_feat + β * L_idx + γ * L_recon

# Schedule:
#   초기: α=1.0, β=0.5, γ=0.0   (feature 공간 정렬 우선)
#   중기: α=0.5, β=0.5, γ=0.5   (품질 최적화 도입)
#   후기: α=0.1, β=0.3, γ=1.0   (최종 품질 중심)
```

---

## 5. 모바일 최적화 기법

### 5.1 경량 연산자

| 기법 | 효과 | 적용 대상 |
|------|------|----------|
| Depthwise Separable Conv | FLOPs 8~9x 감소 | 모든 3x3 conv |
| Conv 1x1 (Pointwise) | 채널 mixing만 | 차원 변환용 |
| PixelShuffle (vs TransposeConv) | artifact 없는 upsample | 2x 해상도 확장 |
| ReLU6 (vs ReLU) | INT8 양자화 친화적 | 모든 활성화 |

### 5.2 양자화

| 방식 | 정밀도 | 속도 향상 | 품질 영향 |
|------|--------|---------|---------|
| FP16 | 16-bit | 2x | 거의 없음 |
| INT8 (PTQ) | 8-bit | 3~4x | 소폭 하락 |
| INT8 (QAT) | 8-bit | 3~4x | 최소화 가능 |
| INT4 (NPU) | 4-bit | 6~8x | 주의 필요, z_low 예측에는 가능 |

**권장:** z-Predictor는 INT8 QAT. VQ lookup은 FP16 유지.

### 5.3 NPU 활용

Snapdragon 8 Elite의 Hexagon NPU 특성:
- INT8/INT16 연산에 최적화
- Conv + ReLU fusion 지원
- 배치 크기 1에 최적화 (모바일 특성)

z-Predictor를 NPU에서 실행하고, VQ lookup + Decoder는 GPU에서 실행하는
**이종 컴퓨팅** 전략이 유효.

---

## 6. 종합 비교

| Option | 입력 | 타겟 | Params | 예상 latency (모바일) | 구현 난이도 | 품질 기대치 |
|--------|------|------|-------:|--------------------:|:----------:|:----------:|
| **A. Feature Adapter** | 중간 feature | z (64ch) | ~20K | ~3ms | 중 | 높음 |
| **B. MicroEncoder** | x_coarse | z (64ch) | ~50K | ~5ms | 낮음 | 중 |
| **C. Dual-Path** | 둘 다 | z (64ch) | ~35K | ~4ms | 중 | 높음 |
| **D. Index Predictor** | 중간 feature | indices | ~150K | ~8ms | 높음 | 중상 |
| **E. Projected Space** | 중간 feature | z_low (16ch) | ~5K | ~2ms | 낮음 | 중 |

---

## 7. 권장 접근: A + E 하이브리드

### 7.1 이유

- **Option E**의 극한 경량성(5K params, <2ms) + **Option A**의 feature 재활용
- z_low(16ch)를 예측하면 VQ와 동일한 공간에서 직접 매칭 가능
- proj_up은 기존 VQ 모듈의 선형 변환 재사용

### 7.2 구체적 아키텍처: FeatureProjector

```
Coarse-SR 중간 feature (64ch, H/4 x W/4)
  │
  ├─ Conv 1x1 (64→16)            채널 축소
  ├─ PixelShuffle 2x              → (4, H/2 x W/2)
  ├─ DWSep Conv 3x3 (4→16)       공간 정제
  ├─ L2 Normalize (dim=channel)   단위 초구면 투영
  │
  └─ z_low_pred (16ch, H/2 x W/2)
      │
      ├─ VQ codebook lookup       → z_q (기존 VQ 재사용)
      └─ proj_up (16→64)          → z_q_full (64ch)
          │
          └─ Decoder (frozen)     → SR output
```

**총 파라미터:** ~3,500 (Encoder 1.19M의 **0.3%**)
**예상 FLOPs:** ~1.1M (Encoder 대비 **0.5%**)
**예상 모바일 latency:** 1~2ms

### 7.3 학습 방법

```python
# Frozen: Encoder, Coarse-SR, VQ, Decoder (모두 기학습 가중치)
# Trainable: FeatureProjector만

for lr, hr in dataloader:
    x_coarse, coarse_feat = coarse_sr_with_feat(lr)   # 중간 feature 추출

    # Teacher
    z_teacher = encoder(hr)
    z_low_teacher = vq.proj_down(z_teacher)
    z_low_teacher = l2_normalize(z_low_teacher)
    _, _, indices_teacher, _ = vq(z_teacher)

    # Student
    z_low_student = feature_projector(coarse_feat)     # 예측

    # Loss
    L_feat = 1 - cosine_sim(z_low_student, z_low_teacher)  # 방향 정렬
    L_idx  = CE(vq_distances(z_low_student), indices_teacher)  # 인덱스 정렬

    # (선택) End-to-end
    z_q_student = vq.lookup(z_low_student)  # nearest code
    sr_student = decoder(vq.proj_up(z_q_student), x_coarse)
    L_recon = L1(sr_student, hr)

    L = L_feat + 0.5 * L_idx + 0.5 * L_recon
```

### 7.4 기대 성능

| 시나리오 | Coarse PSNR | SR PSNR | VQ 보강 |
|----------|-------------|---------|---------|
| 현재 inference (Encoder(Coarse)) | 39.42 | 39.42 | +0.00 dB |
| 이상적 상한 (Encoder(HR)) | 39.42 | 50.58 | +11.16 dB |
| **FeatureProjector 기대** | **39.42** | **44~47** | **+5~8 dB** |

---

## 8. 실험 우선순위

### Phase 1: PoC (1~2일)
1. Coarse-SR에 feature tap 추가 (중간 feature 출력)
2. Option E (Projected Space) 최소 구현 (~5K params)
3. Feature-level cosine distillation으로 학습
4. 내부 테스트셋에서 VQ 보강 효과 측정

### Phase 2: 품질 개선 (2~3일)
5. Multi-level distillation (feat + idx + recon) 적용
6. Option A (Feature Adapter) 또는 C (Dual-Path) 시도
7. 외부 벤치마크(Set5/14, BSD100, Urban100) 평가

### Phase 3: 모바일 최적화 (3~5일)
8. INT8 QAT 적용
9. ONNX 변환 → NNAPI/QNN 벤치마크
10. 실기기 latency 측정

---

## 9. 리스크 및 대안

### 리스크 1: z_low 예측만으로 올바른 코드 선택이 안 될 수 있음
- 16D 공간에서 미세한 오차 → 다른 코드 선택
- **대안:** Temperature scaling + soft VQ로 학습, 추론 시 hard argmin

### 리스크 2: Coarse 중간 feature가 z와 충분히 상관 없을 수 있음
- Coarse-SR은 RGB 복원용, Encoder는 텍스처 코딩용 → 목적이 다름
- **대안:** Option B (x_coarse 직접 입력)로 전환

### 리스크 3: 코드북 1024개 중 실제 사용되는 코드 편중
- 335/1024 codes만 사용 (1 frame 기준)
- **대안:** 코드북 pruning (K=256~512로 축소) → Index Predictor 경량화
