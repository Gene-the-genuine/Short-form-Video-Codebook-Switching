# Multi-Stage Training Pipeline: 취약점 진단 및 실현 가능 스펙

## 0. LAR-SR (CVPR 2022) 원본 핵심 개념

원본 코드 분석 기반 (`github.com/haoningwu3639/LAR-SR`).

### 0.1 Stage 1: tex-VQVAE

```
학습 시:
  HR + Coarse-SR(LR) ─┬─ cat(6ch) ─→ Encoder(stride-2) ─→ z_E (64ch, H/2×W/2)
                       │                                         │
                       │                                    VQ (K=1024, D=64)
                       │                                         │
                       │                                    z_Q (64ch, H/2×W/2)
                       │                                         │
  Coarse-SR(LR) ──────┤─→ enc_t(stride-2) ─→ 128ch ────cat─────┤
                       │                                         │
                       │                                    Decoder(TransConv)
                       │                                         │
                       └─────── + (residual) ────────────── X_final
```

핵심 차이점:
- 원본 Encoder 입력: `cat(HR, Coarse-SR)` = **6채널** (텍스처 잔차 학습)
- 우리 Encoder 입력: `HR` = **3채널** (절대 텍스처 학습)
- 원본 Decoder 조건: `enc_t(Coarse-SR)` = 128ch 별도 인코더
- 우리 Decoder 조건: `coarse_encoder(x_coarse)` = 64ch stride-2 conv

### 0.2 Stage 2: LAR (Local Autoregressive) 모듈

```
추론 시:
  LR ─→ Coarse-SR ─→ cause_sr_output (3ch, HR 해상도)
                           │
                      sr_encode (UNet + stride-2)  ─→ sr_feature (64ch, H/2×W/2)
                           │
                      unfold (4×4 패치 분해)  ─→ (B, 64, 16, H/8, W/8)
                           │
                    ┌──────┴──────┐
                    │  16-step AR  │  ← 패치 내 순차, 패치 간 병렬
                    │  per patch   │
                    └──────┬──────┘
                           │
                      fold (패치 재조합)  ─→ indices (H/2 × W/2)
                           │
                      codebook lookup  ─→ z_q
                           │
                      Decoder + Coarse-SR  ─→ SR output
```

**"Local"의 의미:**
- 이미지를 4×4 패치로 분할
- **패치 내부**: 16개 위치를 순차적(autoregressive) 예측 — O(16) sequential steps
- **패치 간**: 완전 병렬 — 전체 이미지에 대해 동시 처리
- 원래 Full-AR의 O(H×W) → O(16)으로 시간복잡도 대폭 감소

**LAR 모듈 구조 (파라미터 ~수백만):**
- sr_encode: UNet(3→64) + Conv stride-2 ≈ 1M+ params
- gate_conv_group: 10~12 × split_gate_layer (또는 attention_gate_layer) ≈ 수M params
- 모바일에서 16 sequential forward pass → **레이턴시 폭발** (수십~수백 ms)

---

## 1. 사용자 아키텍처 도식 분석

### 1.1 Stage 0 (완료): Train Texture VQ-VAE

현재 구현 (`tex_vqvae.py`). 성공적으로 학습 완료.

| 항목 | 현재 스펙 |
|------|----------|
| Encoder | 3ch→128ch stride-2, 4 ResBlocks, proj 64ch |
| VQ | K=1024, D_code=16, D_embed=64, L2-norm, EMA |
| Decoder | (z_q 64ch + coarse_feat 64ch)→128ch, 4 ResBlocks, TransConv 2x |
| Coarse-SR | 9ch(temporal 3frame), 64ch, 16 ResBlocks, PixelShuffle 4x |
| PSNR | Forward 45.61 dB (내부), Set5 33.30 dB (외부, forward) |

### 1.2 Stage 1: Router + I matrix Estimator 학습

도식의 의도:
- **Router**: x_downed → Softmax → K개 Expert 중 선택 (STE로 미분 가능)
- **K개 SR Expert Block**: 각각 {Coarse-SR, I matrix Estimator, Codebook, Decoder} 보유
- **학습 대상**: Router + 각 Expert의 I matrix Estimator
- **Frozen**: Decoder, Coarse-SR

### 1.3 Stage 2: Estimator + Decoder 학습

도식의 의도:
- **선택된 Expert Block N** 하나만 학습
- **학습 대상**: I matrix Estimator + Decoder
- **Frozen**: Router, Coarse-SR
- **목적**: Estimator의 오류를 Decoder가 보상하도록 공동 최적화

### 1.4 Mobile Inference: Single Expert Block

최종 배포 형태:
```
x_downed → Coarse-SR → (x_middle, x_uped) → I matrix Estimator → Codebook lookup → Decoder → X_final
```
- Router 불필요 (배포 시 Expert 고정)
- Encoder 완전 제거

---

## 2. 취약점 및 모호성 진단

### [V1] ★★★ Estimator + Router 공동 학습의 안정성

**핵심 동학:** K개 Estimator와 Router가 모두 **random init에서 scratch 학습**.
frozen 모듈(Decoder, Coarse-SR, Codebook)은 안정적 기반을 제공하고,
**학습의 주체는 Estimator + Router의 공동 진화**이다.

Expert 분화는 자연스럽게 발생:
1. 각 Estimator의 random init → 초기부터 서로 다른 예측 성향
2. Router가 "이 데이터에서 어떤 Estimator가 더 정확한가"를 학습
3. 잘 맞는 데이터가 집중 → 해당 Estimator가 그 분포에 더 특화
4. 양성 피드백 루프로 전문화 심화 (표준 MoE 패러다임)

**실질적 리스크: 공동 학습 초기 불안정성**
- 학습 초기에 모든 Estimator가 비슷하게 나쁨 → Router에게 유의미한 성능 차이가 없음
- Router가 random한 라우팅 → Estimator도 random한 데이터 분포 → 수렴 지연
- Expert collapse: Router가 1~2개 Expert에만 집중 → 나머지 Expert 사장

**해결안:**
- (A) **Load balancing loss** (필수): Expert 간 균등 할당 유도
  → `L_balance = K * sum(f_i * P_i)` (Switch Transformer 방식)
- (B) **Warm-up 단계**: 처음 수 epoch는 Router 없이 모든 Estimator를 전체 데이터로 학습
  → 각 Estimator가 기본 예측 능력 확보 후 Router 도입
- (C) **Router temperature annealing**: 초기 높은 tau → soft routing (탐색)
  → 점진적으로 낮은 tau → hard routing (착취)

**권장:** (A) + (B) + (C) 조합.

---

### [V2] ★★★ Router 학습 신호의 비효율성

**문제:** Router를 "Expert의 실제 성능 기반"으로 학습하려면:
1. 각 입력에 대해 **K개 Expert 전부** forward pass 실행
2. 각 Expert의 SR 품질(PSNR/LPIPS) 비교
3. 최고 성능 Expert에 라우팅하도록 학습

→ **K배 연산 비용** + per-sample 품질 평가 불안정

**해결안:**
- (A) **Gumbel-Softmax Top-1**: 학습 중 soft selection → 모든 Expert에 gradient 전달,
  but weighted → top-1 Expert에 집중. 모든 Expert forward 필요하지만 gradient는 효율적.
- (B) **Load balancing loss** (Switch Transformer 방식):
  `L_balance = K * sum(f_i * P_i)` where f_i = fraction routed, P_i = mean probability
  → Expert 간 균등 분배 유도
- (C) **2단계 학습**: 먼저 모든 Expert를 전체 데이터로 학습 → 각 Expert 성능 profile 확보
  → Router를 이 profile로 supervised 학습

**권장:** (A) Gumbel-Softmax + (B) Load balancing. 검증된 MoE 학습 기법.

---

### [V3] ★★★ x_middle 정의 모호

**문제:** "Coarse-SR의 중간 출력"이 정확히 어디인지 미정의.

CoarseSRNet 내부 경로:
```
(B,9,H/4,W/4) → head(64ch) → 16 ResBlocks → res_tail → skip connection → upsample(PixelShuffle 4x) → tail(3ch)
                    ↑                ↑              ↑               ↑                    ↑
                 x_head          x_res          x_skip         x_after_up1           x_uped
               (64,H/4,W/4)   (64,H/4,W/4)   (64,H/4,W/4)   (64,H/2,W/2)        (3,H,W)
```

**후보:**

| 위치 | 크기 | 특성 | z 타겟과의 관계 |
|------|------|------|----------------|
| x_skip (ResBlocks+skip 후) | (64, H/4, W/4) | 풍부한 구조정보, LR 해상도 | 2x upsample 필요 |
| x_after_up1 (첫 PixelShuffle 후) | (64, H/2, W/2) | 중간 해상도 | z와 동일 해상도! ★ |
| x_uped (최종 출력) | (3, H, W) | RGB 공간, 정보 제한적 | stride-2 필요 |

**권장:** `x_after_up1` (첫 번째 PixelShuffle 후, 64ch, H/2×W/2).
이유: **z 타겟과 동일한 공간 해상도**, 64ch 풍부한 feature, 추가 up/down 불필요.

**구현:** CoarseSRNet의 upsample을 2단으로 분리하여 중간 feature 추출.

```python
# 현재: self.upsample = Sequential(Conv+PS+ReLU, Conv+PS+ReLU) — 4x = 2x+2x
# 변경: self.upsample_1 = Sequential(Conv+PS+ReLU)  — 2x (H/4 → H/2)
#       self.upsample_2 = Sequential(Conv+PS+ReLU)  — 2x (H/2 → H)

def forward_with_middle(self, x):
    h = self.head(x)
    res = self.res_blocks(h)
    res = self.res_tail(res)
    h = h + res                          # (64, H/4, W/4)
    x_middle = self.upsample_1(h)         # (64, H/2, W/2) ← z와 동일 해상도
    h = self.upsample_2(x_middle)         # (64, H, W)
    x_uped = self.tail(h)                # (3, H, W)
    return x_uped, x_middle
```

---

### [V4] ★★ I matrix Estimator 출력 공간 선택

**문제:** Estimator가 예측하는 것이 정확히 무엇인지:
- (a) 연속 z 벡터 (64ch) → VQ argmin으로 양자화
- (b) 연속 z_low 벡터 (16ch, L2-normalized) → VQ argmin
- (c) 이산 인덱스 logits (1024-class softmax)
- (d) 이산 인덱스 logits (factorized: sqrt(1024)=32-class × 2)

**분석:**

| 방식 | 장점 | 단점 | 모바일 비용 |
|------|------|------|-----------|
| (a) z 64ch | VQ 호환, STE 불필요 | 고차원 회귀 어려움 | 중 |
| (b) z_low 16ch | 저차원, codebook 공간에 직접 | L2 norm 제약 | 저 |
| (c) 1024-class | 명확한 GT, CE loss | 1024채널 conv 무거움 | 고 |
| (d) factorized | (c)보다 경량 | 코드북 구조 변경 필요 | 중 |

**권장:** **(b) z_low 16ch + Soft VQ** 조합.

```python
# Estimator 출력: z_low_pred (16ch, H/2, W/2)
z_low_pred = estimator(x_middle, x_uped)      # (B, 16, H/2, W/2)
z_low_pred = F.normalize(z_low_pred, dim=1)     # L2 norm on unit hypersphere

# Soft VQ (학습 시): temperature-scaled softmax over codebook distances
dist = torch.cdist(z_low_pred_flat, codebook)    # (BHW, 1024)
soft_assign = F.softmax(-dist / tau, dim=-1)     # tau: temperature
z_q_soft = soft_assign @ codebook                # (BHW, 16) — soft weighted sum

# Hard VQ (추론 시): argmin
indices = dist.argmin(dim=-1)
z_q_hard = codebook[indices]

# proj_up으로 64ch 복원 (기존 VQ 모듈 재사용)
z_q = proj_up(z_q_hard)  # (B, 64, H/2, W/2)
```

이점:
- **16ch → 경량** (1024ch 대비 64배 가벼움)
- **L2 norm → 기하학적 학습 타겟** (단위 초구면)
- **Soft VQ → 미분 가능** (STE 없이 end-to-end gradient)
- **proj_up 재사용** → 추가 파라미터 불필요

---

### [V5] ★★ Posterior Probability Loss 정의 불명확

**문제:** "Posterior Probability"가 구체적으로 무엇인지 미정의.

**해석 1: Cross-Entropy against Teacher Indices**
```python
# Teacher: Encoder(HR) → VQ → indices_teacher (H/2 × W/2)
# Student: Estimator → z_low_pred → VQ distances → logits (1024-class)
L_CE = CrossEntropy(logits_student, indices_teacher)
```
이것은 도식의 "Cross-Entropy for I matrix"와 중복.

**해석 2: Posterior of Correct Code Given Prediction**
```python
# Student가 예측한 z_low에서, teacher의 정답 코드가 얼마나 가까운지
dist = cdist(z_low_pred, codebook)  # (BHW, 1024)
prob = softmax(-dist / tau, dim=-1)  # posterior over codes
L_post = -log(prob[range(N), indices_teacher])  # NLL of correct index
```
이것이 CE와 사실상 동일.

**권장 해석 및 구현:**
"Posterior Probability + Cross-Entropy"는 **동일한 loss의 두 가지 표현**.
하나로 통합: **Soft NLL Loss (temperature-scaled CE)**

```python
dist = cdist(z_low_pred, codebook_normalized)  # (BHW, K)
logits = -dist / tau                            # temperature scaling
L_index = F.cross_entropy(logits, indices_teacher)
```

---

### [V6] ★★ Router의 PSNR/LPIPS Loss 미분 불가 문제

**문제:** PSNR과 LPIPS는 최종 SR 이미지의 품질 지표.
Router의 출력은 Expert 선택 확률 (softmax).
"이 입력은 Expert k에게" → PSNR(Expert_k_output, HR)을 maximize.

하지만:
1. **Hard selection**: argmax → 미분 불가
2. **Soft selection**: weighted sum of expert outputs → 추론과 불일치
3. **PSNR 자체**: 미분 가능하지만, Expert frozen 상태에서 Router만으로 PSNR 개선 불가

**해결안:**

```python
# Gumbel-Softmax 기반 라우팅
router_logits = router(x_downed)                    # (B, K)
weights = F.gumbel_softmax(router_logits, tau=1.0, hard=True)  # (B, K) — one-hot-like

# 각 Expert forward
expert_outputs = [expert_k(x) for k in range(K)]    # K × (B, 3, H, W)
expert_outputs = torch.stack(expert_outputs, dim=1)  # (B, K, 3, H, W)

# Weighted sum (hard=True에서 STE 적용)
sr_output = (weights.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * expert_outputs).sum(dim=1)

# Pixel loss + Perceptual loss
L_recon = L1(sr_output, HR)
L_percep = LPIPS(sr_output, HR)

# Load balancing (Switch Transformer)
f = weights.mean(dim=0)                              # (K,) fraction per expert
P = F.softmax(router_logits, dim=-1).mean(dim=0)     # (K,) mean probability
L_balance = K * (f * P).sum()

L_router = L_recon + λ_percep * L_percep + λ_balance * L_balance
```

---

### [V7] ★★ Stage 2에서 Decoder 학습 시 Codebook 동결 여부

**문제:** Stage 2에서 Estimator + Decoder를 학습하면:
- Estimator → z_low_pred → **Codebook lookup** → z_q → Decoder
- Codebook은 frozen? trainable?

**If Codebook frozen:**
- z_q는 항상 기존 코드 중 하나 → Decoder는 기존 코드에 적응
- Estimator 오류 = 잘못된 코드 선택 → Decoder가 보상
- ✅ Stage 0 학습 보존, 안정적

**If Codebook trainable:**
- Codebook이 Estimator 오류 방향으로 이동 → Stage 0 VQ 품질 훼손
- ❌ 위험

**권장:** Codebook **frozen**. Stage 0에서 학습한 discrete texture space 보존.

---

### [V8] ★ MoE 필요성 재검토

**문제:** K Expert × (Coarse-SR + Estimator + Decoder) = 거대한 학습 자원.
각 Expert의 Coarse-SR + Decoder가 frozen이면, 차이는 **Estimator 하나**.
Estimator가 ~5K params 수준이면, K개 Estimator는 총 ~5K×K params.

**K=4 Expert 예시:**
| 모듈 | 단일 Expert | K=4 |
|------|------------|-----|
| Coarse-SR (frozen) | 1.19M | 4.76M (사실상 공유 가능) |
| Estimator (trainable) | ~5K | ~20K |
| Codebook (frozen) | 16K | 64K (사실상 공유 가능) |
| Decoder (frozen→trainable) | 0.37M | 1.48M |

→ Coarse-SR과 Codebook을 **공유**하면, Expert별 차이는 Estimator(5K) + Decoder(370K).

**의사결정:**
- MoE **유지**: 콘텐츠별 전문화로 index accuracy 향상 가능. 단, Coarse-SR/Codebook 공유 필수.
- MoE **제거**: 단일 Estimator + Decoder로 단순화. 먼저 baseline 확보 후 MoE 실험.

**권장:** **Phase 1에서 MoE 없이 단일 Expert로 PoC** → 성능 확인 후 Phase 2에서 MoE 도입.

---

### [V9] ★ STE Gradient 흐름 모호

**문제:** 도식에 "Softmax + STE"가 명시되어 있지만, STE가 적용되는 위치가 2곳:
1. **Router → Expert 선택** (Gumbel-Softmax STE)
2. **Estimator → VQ → z_q** (VQ STE, 기존 straight-through)

두 STE가 중첩되면 gradient가 2중으로 approximation됨 → 학습 불안정 가능.

**해결안:**
- Router STE: Gumbel-Softmax (temperature annealing: 1.0 → 0.1)
- VQ STE: Soft VQ 사용 시 불필요 (미분 가능)
- 따라서 **Soft VQ를 사용하면 STE 1개만 필요** (Router만)

---

### [V10] ★ Stage 1→2 전환 기준 미정

**문제:** Stage 1을 언제 종료하고 Stage 2로 전환하는지 기준이 없다.

**권장 기준:**
```
Stage 1 → Stage 2 전환 조건 (모두 충족):
  1. Router의 Expert 할당이 안정화 (할당 변동률 < 5% per epoch)
  2. 각 Expert의 Estimator index accuracy > 60% (top-1)
  3. 최소 Expert 할당 비율 > 10% (load balancing 확인)
  4. Validation loss 3 epoch 연속 정체
```

---

## 3. 실현 가능 스펙: 2-Phase 접근

### Phase 1: Single Expert (MoE 없음) — PoC

MoE의 복잡성을 배제하고, 핵심 모듈(I matrix Estimator)의 실현 가능성을 먼저 검증.

#### 3.1 아키텍처

```
[학습 시]
x_downed (LR triplet) → Coarse-SR (frozen) → x_middle (64ch, H/2×W/2)
                                              x_uped   (3ch, H×W)
                                                │   │
                                        I matrix Estimator
                                                │
                                        z_low_pred (16ch, H/2×W/2)
                                                │
                                        L2 normalize
                                                │
                                        Soft VQ (학습) / Hard VQ (추론)
                                                │
                                        z_q (64ch, via proj_up)
                                                │
                                        Decoder → X_final

[Teacher 신호]
HR → Encoder (frozen) → z_E → VQ (frozen) → z_Q_teacher, indices_teacher
```

#### 3.2 I matrix Estimator 구체 설계

**입력:** x_middle (64ch, H/2×W/2)
**출력:** z_low_pred (16ch, H/2×W/2)

x_uped는 x_middle과 **동일 해상도가 아님** (x_uped는 H×W).
x_middle이 z 타겟과 이미 동일 해상도(H/2×W/2)이므로, **x_middle만 사용**이 효율적.

```python
class IMatrixEstimator(nn.Module):
    """Lightweight estimator: Coarse-SR 중간 feature → z_low prediction.

    Input:  x_middle (B, 64, H/2, W/2) — Coarse-SR 첫 PixelShuffle 후
    Output: z_low_pred (B, 16, H/2, W/2) — L2-normalized codebook space
    """
    def __init__(self, in_ch=64, mid_ch=32, out_ch=16):
        super().__init__()
        self.net = nn.Sequential(
            # 채널 축소 + 공간 정제
            nn.Conv2d(in_ch, mid_ch, 1),              # 64→32, 1×1
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, 3, padding=1,   # 32→32, DWSep 3×3
                      groups=mid_ch),
            nn.Conv2d(mid_ch, out_ch, 1),              # 32→16, 1×1
        )

    def forward(self, x_middle):
        z_low = self.net(x_middle)
        return F.normalize(z_low, p=2, dim=1)  # L2 norm per-pixel
```

**파라미터 수:**
- Conv 1×1 (64→32): 64×32 + 32 = 2,080
- DWSep 3×3 (32): 32×9 + 32 = 320
- Conv 1×1 (32→16): 32×16 + 16 = 528
- **총: ~2,928 params** (Encoder 1.19M의 0.25%)

**추가 옵션 (x_uped 병용 시):**
x_uped를 사용하고 싶다면, stride-2 conv로 H/2×W/2로 맞춘 후 concat:
```python
class IMatrixEstimatorDual(nn.Module):
    def __init__(self, in_ch_mid=64, in_ch_uped=3, mid_ch=32, out_ch=16):
        super().__init__()
        self.uped_down = nn.Sequential(
            nn.Conv2d(in_ch_uped, mid_ch, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(in_ch_mid + mid_ch, mid_ch, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, 3, padding=1, groups=mid_ch),
            nn.Conv2d(mid_ch, out_ch, 1),
        )

    def forward(self, x_middle, x_uped):
        uped_feat = self.uped_down(x_uped)
        h = torch.cat([x_middle, uped_feat], dim=1)
        z_low = self.fuse(h)
        return F.normalize(z_low, p=2, dim=1)
```
추가 파라미터: ~4,000. 총 ~7,000 params.

#### 3.3 Loss Functions (Phase 1)

**Stage 1a: Feature-level Distillation (첫 10 epochs)**

Estimator가 teacher의 z_low 공간에 정렬되도록 학습. Decoder frozen.

```python
# Teacher
z_teacher = frozen_encoder(HR)
z_low_teacher = frozen_vq.proj_down(z_teacher)
z_low_teacher = F.normalize(z_low_teacher, dim=1)
_, _, indices_teacher, _ = frozen_vq(z_teacher)

# Student
z_low_pred = estimator(x_middle)

# Loss 1: Cosine distance (방향 정렬)
L_cosine = (1 - F.cosine_similarity(z_low_pred, z_low_teacher, dim=1)).mean()

# Loss 2: Index cross-entropy (코드 선택 정확도)
dist = torch.cdist(
    z_low_pred.permute(0,2,3,1).reshape(-1, 16),
    F.normalize(frozen_vq.embedding.weight, dim=-1)
)
logits = -dist / 0.1  # tau = 0.1
L_index = F.cross_entropy(logits, indices_teacher.reshape(-1))

L_stage1a = L_cosine + 0.5 * L_index
```

**Stage 1b: End-to-End Quality (이후 20 epochs)**

Estimator의 z_low → VQ → Decoder 전체 경로를 통해 SR 품질 직접 최적화.
Decoder **unfrozen** (Stage 2 해당).

```python
# Student pipeline
z_low_pred = estimator(x_middle)

# Soft VQ (미분 가능)
dist = torch.cdist(z_low_pred_flat, codebook_normalized)
soft_assign = F.softmax(-dist / tau, dim=-1)  # (BHW, K)
z_q_low_soft = soft_assign @ codebook_normalized  # (BHW, 16)
z_q = frozen_vq.proj_up(z_q_low_soft.reshape(B, H2, W2, 16).permute(0,3,1,2))

# Decoder (trainable)
x_hat = decoder(z_q, x_coarse)

# Losses
L_recon = F.l1_loss(x_hat, HR)
L_percep = lpips_fn(x_hat, HR)  # optional

# 계속 index 정렬도 유지
L_index = F.cross_entropy(logits, indices_teacher.reshape(-1))

L_stage1b = L_recon + 0.1 * L_percep + 0.1 * L_index
```

#### 3.4 학습 하이퍼파라미터 (Phase 1)

```yaml
# Stage 1a: Estimator only (feature distillation)
stage1a:
  trainable: [estimator]
  frozen: [encoder, vq, decoder, coarse_sr]
  epochs: 10
  lr: 3e-4  # Estimator 작으므로 큰 lr 가능
  optimizer: AdamW
  scheduler: cosine (min_lr: 1e-5)
  batch_size: 24  # Stage 0과 동일
  loss: L_cosine + 0.5 * L_index

# Stage 1b: Estimator + Decoder (end-to-end quality)
stage1b:
  trainable: [estimator, decoder]
  frozen: [encoder, vq.embedding, vq.proj_down, vq.proj_up, coarse_sr]
  epochs: 20
  lr_estimator: 1e-4
  lr_decoder: 5e-5  # 기학습 Decoder는 작은 lr
  optimizer: AdamW
  scheduler: cosine (min_lr: 1e-6)
  batch_size: 24
  loss: L_recon + 0.1 * L_percep + 0.1 * L_index
  soft_vq_tau: 0.1 → 0.01 (annealing)
```

#### 3.5 기대 성능

| 시나리오 | VQ 보강 (내부) | VQ 보강 (외부 Set5) |
|----------|--------------|-------------------|
| 현재 inference (Encoder(Coarse)) | +0.00 dB | +0.00 dB |
| Stage 1a 목표 (Estimator only) | +3~5 dB | +2~4 dB |
| Stage 1b 목표 (Estimator+Decoder) | +5~8 dB | +4~6 dB |
| 이론적 상한 (Encoder(HR) forward) | +11.16 dB | +10~12 dB |

---

### Phase 2: MoE (K Expert Blocks) — 확장

Phase 1에서 단일 Expert 성능이 확인된 후 MoE로 확장.

#### 3.6 MoE 아키텍처

```
x_downed → Coarse-SR (shared, frozen) → x_middle, x_uped
                                              │
x_downed → Router → Gumbel-Softmax → weights (K,)
                                              │
                                    ┌─────────┴─────────┐
                             Expert 1    ...       Expert K
                           (Estimator₁+          (Estimator_K+
                            Decoder₁)             Decoder_K)
                                    │                    │
                              sr₁ (B,3,H,W)       sr_K (B,3,H,W)
                                    │                    │
                                    └────── weighted ────┘
                                              sum
                                               │
                                           X_final
```

**핵심: Coarse-SR와 Codebook은 공유.** Expert별 차이는 Estimator + Decoder만.

#### 3.7 Router 구조

```python
class Router(nn.Module):
    """Content-adaptive expert selector.

    Input:  x_downed 중간 feature 또는 x_downed 자체
    Output: expert selection logits (B, K)
    """
    def __init__(self, in_ch=64, K=4):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_ch, 32),
            nn.ReLU(),
            nn.Linear(32, K),
        )

    def forward(self, x_middle):
        h = self.pool(x_middle).flatten(1)  # (B, 64)
        return self.fc(h)                    # (B, K)
```

**파라미터:** 64×32 + 32 + 32×4 + 4 = **2,212 params**

**Router 입력을 x_downed가 아닌 x_middle로 변경하는 이유:**
- x_downed은 LR 이미지(3ch) — content 정보 부족
- x_middle은 Coarse-SR의 풍부한 feature(64ch) — 더 나은 라우팅 가능
- Coarse-SR은 frozen이므로 x_middle은 deterministic

#### 3.8 Expert 초기 분화 전략

```python
# 학습 데이터를 K개 cluster로 사전 분류
from sklearn.cluster import KMeans

# Coarse-SR feature의 global average로 클러스터링
features = []
for lr, hr in dataloader:
    x_coarse, x_middle = coarse_sr.forward_with_middle(lr)
    feat = x_middle.mean(dim=[2,3])  # (B, 64)
    features.append(feat)
features = torch.cat(features)

kmeans = KMeans(n_clusters=K)
cluster_ids = kmeans.fit_predict(features.numpy())

# 각 Expert를 해당 cluster 데이터로 warm-up (5 epochs)
for k in range(K):
    cluster_data = dataset[cluster_ids == k]
    train_expert_k(expert[k], cluster_data, epochs=5)
```

---

## 4. 구현 로드맵

### Week 1: Phase 1 PoC
1. **CoarseSRNet 수정**: `forward_with_middle()` 추가 (x_middle tap)
2. **IMatrixEstimator** 구현 (~3K params)
3. **Stage 1a 학습 스크립트**: feature distillation
4. **평가**: 내부 + 외부 벤치마크에서 VQ 보강 효과 측정

### Week 2: Phase 1 완성
5. **Soft VQ** 구현 (temperature-scaled)
6. **Stage 1b 학습**: Estimator + Decoder end-to-end
7. **Dual input 실험**: x_middle only vs x_middle + x_uped
8. **모바일 latency 프로파일링**

### Week 3: Phase 2 MoE (선택)
9. **Router** 구현
10. **K Expert 학습**: Gumbel-Softmax + load balancing
11. **비교**: Single Expert vs MoE
12. **최종 모바일 파이프라인 구축**

---

## 5. 요약: 핵심 설계 결정

| 항목 | 원본 LAR-SR | 사용자 도식 | 권장 스펙 |
|------|------------|-----------|----------|
| Encoder 대체 | LAR (AR, 16steps) | I matrix Estimator (non-AR) | I matrix Estimator (non-AR) |
| 예측 타겟 | 1024-class indices | I matrix (모호) | **z_low 16ch + L2 norm** |
| MoE | 없음 | K experts + Router | **Phase 1: 없음 → Phase 2: 도입** |
| Estimator 입력 | Coarse-SR (3ch RGB) | x_middle + x_uped | **x_middle (64ch, H/2×W/2)** |
| Decoder 학습 | Stage 1에서 완료 | Stage 2에서 재학습 | **Stage 1b에서 함께 학습** |
| Codebook | Stage 1에서 학습 | Expert별 보유 | **공유, frozen** |
| VQ gradient | STE (hard) | STE (hard) | **Soft VQ (tau annealing)** |
| 모바일 latency | 16 sequential steps | 1 forward pass | **1 forward pass, <2ms** |
| 총 추가 params | ~수M (UNet+attention) | ? | **~3K (Estimator) + ~2K (Router)** |
