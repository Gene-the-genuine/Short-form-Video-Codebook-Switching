# LAR-SR Video Super-Resolution (Stage 1)

LAR-SR (CVPR 2022) 기반 Video Super-Resolution 학습 파이프라인.
tex-VQVAE (Encoder + Decoder + Codebook) + Coarse-SR (SRResNet) 을 학습하여
저해상도 영상 프레임으로부터 고해상도 프레임을 복원한다.

## 브랜치 구조

| 브랜치 | 내용 | Config | 핵심 결과 |
|--------|------|--------|-----------|
| `main` | 공통 코드 + 양쪽 config | - | - |
| `server-baseline` | Baseline 실험 결과 | `stage1_config.yaml` | PSNR 42.93 dB (RTX PRO 6000) |
| `pc-experiment` | Large 실험 결과 | `stage1_exp_large.yaml` | PSNR **45.61 dB** (RTX 5080) |

각 브랜치의 `results/` 디렉토리에 `RESULTS.md`(결과 요약)와 `training_state.json`(전체 학습 이력)이 포함되어 있다.

## 원본 논문과의 차이

| 항목 | LAR-SR (원본) | 본 프로젝트 |
|------|:---:|:---:|
| 입력 | 단일 이미지 | 영상 (MP4 -> 프레임) |
| SR 배율 | 4x | 4x |
| Coarse-SR | RRDB | SRResNet (temporal fusion) |
| 시간 정보 | 없음 | 인접 프레임 참조 (t-1, t, t+1) |
| Codebook 크기 | 128 (일반) / 1024 (얼굴) | 512 (baseline) / 1024 (exp) |
| Codebook 차원 | 64 | 8 or 16 (factorized) + L2 norm |
| Patch 크기 | 4x4 | 8x8 |
| 안정화 기법 | EMA | EMA + L2 Norm + Entropy Reg + Dead Code Replace + K-means Init |
| 데이터셋 | DIV2K + Flickr2K | SDR + HDR2SDR 영상 + REDS + DIV2K |

## 프로젝트 구조

```
lar_sr_video/
├── configs/
│   ├── stage1_config.yaml      # Baseline 학습 설정 (K=512, D=8, crop=160)
│   └── stage1_exp_large.yaml   # Experiment 설정 (K=1024, D=16, crop=256, cosine LR)
├── data/
│   ├── extract_frames.py       # 영상 -> 프레임 추출
│   └── dataset.py              # Dataset + VideoAwareSampler
├── models/
│   ├── blocks.py               # ResBlock
│   ├── encoder.py              # tex-VQVAE Encoder
│   ├── decoder.py              # tex-VQVAE Decoder
│   ├── quantize.py             # Factorized L2-Norm VQ (핵심)
│   ├── coarse_sr.py            # SRResNet + temporal fusion
│   └── tex_vqvae.py            # Stage 1 통합 모델
├── train_stage1.py             # 학습 스크립트
├── monitor.py                  # 실시간 학습 진행도 대시보드
├── evaluate.py                 # 평가 (PSNR / SSIM / LPIPS)
├── inference.py                # 추론 (영상 또는 이미지)
├── GUIDE.md                    # 프로젝트 인수인계 가이드
└── requirements.txt
```

## 설치

```bash
cd lar_sr_video
pip install -r requirements.txt
```

## 실행 순서

### 1. 프레임 추출

영상에서 영상당 30프레임을 균등 간격으로 추출한다.

```bash
python -m data.extract_frames --config configs/stage1_config.yaml
```

- 입력: `sdr/*.mp4`, `hdr2sdr/*.mp4`
- 출력: `frames/` + `frame_list.csv`

데이터셋 구성 (총 191,299 프레임):

| 소스 | 영상 수 | 프레임 수 | 설명 |
|------|------:|--------:|------|
| SDR | 2,659 | 79,770 | YouTube Shorts SDR 원본 |
| HDR2SDR | 2,788 | 83,629 | HDR→SDR 톤매핑 영상 |
| REDS | 270 | 27,000 | REDS 데이터셋 (train+val) |
| DIV2K | 900 | 900 | DIV2K 이미지 (1프레임/장) |
| **합계** | **6,617** | **191,299** | |

### 2. 학습

```bash
python train_stage1.py --config configs/stage1_config.yaml
```

이어서 학습:
```bash
python train_stage1.py --config configs/stage1_config.yaml --resume checkpoints/stage1_epoch015.pt
```

### 3. 학습 모니터링

세 가지 방법으로 진행 상황을 확인할 수 있다.

```bash
# 방법 1: 실시간 대시보드 (5초 간격 갱신)
python monitor.py --watch

# 방법 2: 현재 상태 1회 출력
python monitor.py

# 방법 3: TensorBoard (그래프 + 이미지)
tensorboard --logdir runs
```

`monitor.py` 출력 예시:
```
  ╔══════════════════════════════════════════════════════════════════╗
  ║           LAR-SR Video SR  -  Stage 1 Training Monitor          ║
  ╚══════════════════════════════════════════════════════════════════╝

  Status: RUNNING    ETA: 8.2h    Best PSNR: 26.50 dB

  Epoch  [█████░░░░░░░░░░░░░░░░░░░░░░░░░] 5/30
  Iter   [█████░░░░░░░░░░░░░░░░░░░░░░░░░] 5,000/30,000

  ┌─── Codebook Health (K=512) ────────────────────────────────┐
  │  Utilization  [██████████████████░░]  92.0%    OK  │
  │  Perplexity   [████████████████░░░░]   420/512  │
  │  Dead codes     12/512                              OK  │
  │  Top-10 share [█░░░░░░░░░░░░░░░░░░░]   4.0%    OK  │
  └───────────────────────────────────────────────────────────────┘
```

TensorBoard 에서 확인 가능한 항목:
- `train/` : recon_loss, coarse_loss, commit_loss, entropy_loss, total_loss
- `codebook/` : perplexity, utilization, dead_codes, top10_dominance, entropy
- `val/` : PSNR, coarse_PSNR, recon_loss
- `val/LR_Coarse_SR_HR` : 비교 이미지 (LR upscale | Coarse SR | Final SR | GT)

### 4. 평가

```bash
python evaluate.py --config configs/stage1_config.yaml \
    --ckpt checkpoints/best.pt --save_images
```

테스트셋에 대한 PSNR / SSIM / LPIPS를 측정하고, `eval_results/`에 비교 이미지를 저장한다.

### 5. 추론

```bash
# 영상 파일
python inference.py --ckpt checkpoints/best.pt \
    --input /path/to/video.mp4 --output /path/to/output_dir

# 이미지 디렉토리
python inference.py --ckpt checkpoints/best.pt \
    --input /path/to/lr_frames/ --output /path/to/sr_frames/
```

## 모델 아키텍처

```
Input: LR frames (t-1, t, t+1) [40x40]    HR frame (t) [160x160]
       │                                    │
       ▼                                    ▼
  ┌─────────────┐                    ┌──────────┐
  │  CoarseSR   │                    │  Encoder  │
  │ (SRResNet)  │                    │ 3->128->64│
  │ 9ch->3ch 4x │                    │ stride 2  │
  └──────┬──────┘                    └─────┬────┘
         │ x_coarse [160x160]              │ z [80x80, 64dim]
         │                                 ▼
         │                     ┌───────────────────────┐
         │                     │  Factorized L2-Norm VQ │
         │                     │  64dim -> Ddim project │
         │                     │  L2 normalize          │
         │                     │  Codebook K codes, D dim│
         │                     │  Ddim -> 64dim project │
         │                     └───────────┬───────────┘
         │                                 │ z_q [80x80, 64dim]
         │                                 │
         ▼                                 ▼
  ┌─────────────────────────────────────────────┐
  │                  Decoder                     │
  │  coarse_enc(x_coarse) [80x80] + z_q [80x80] │
  │  -> ResBlocks -> TransposeConv 2x            │
  └──────────────────────┬──────────────────────┘
                         │
                         ▼
                   x_hat [160x160]  (reconstructed HR)
```

## Codebook 안정화 기법

비디오 데이터의 높은 시간적 중복성으로 인한 codebook collapse를 방지하기 위해
4가지 기법을 결합 적용한다.

| 기법 | 역할 |
|------|------|
| **Factorized Projection** | 64dim -> D dim으로 축소, 저차원에서 K개 코드 효율적 활용 |
| **L2 Normalization** | 코드북 공간을 단위 초구면에 균일 배치, 방향 기반 매칭 |
| **Entropy Regularization** | 코드 사용 빈도의 균일성을 직접 강제 (schedule: 0.1 -> 0.01 -> 0.001) |
| **Dead Code Replacement** | 매 500 iter마다 미사용 코드를 인코더 출력으로 교체 |

추가 전략:
- **K-means 초기화**: 학습 시작 전 인코더 출력으로 K-means → 코드북 초기값 (batch 단위 CPU 처리)
- **VideoAwareSampler**: 배치 내 같은 영상에서 복수 프레임이 포함되지 않도록 round-robin

Codebook 건강도 판단 기준:

| 지표 | 건강 | 주의 | 위험 |
|------|:---:|:---:|:---:|
| Utilization | > 90% | 50-90% | < 50% |
| Perplexity | > 256 | 50-256 | < 50 |
| Top-10 dominance | < 5% | 5-20% | > 20% |
| Dead codes | 0 | 1-50 | > 50 |

## 손실 함수

```
L_total = L_recon + L_coarse + L_commit + lambda_ent * L_entropy

L_recon   = L1(x_hat, HR)            # 최종 복원 손실
L_coarse  = L1(x_coarse, HR)         # Coarse-SR 손실
L_commit  = beta * MSE(sg[z_q], z)   # Commitment 손실 (beta=0.25)
L_entropy = log(K) - H(usage)        # 코드북 엔트로피 정규화

lambda_ent schedule:
  epoch  0-40% : 0.1   (강하게 균일 유도)
  epoch 40-80% : 0.01  (복원 품질 우선)
  epoch 80-100%: 0.001 (미세 조정)
```

## 학습 설정

두 가지 실험 설정으로 학습을 진행하였다.

| 항목 | Baseline (`stage1_config`) | Experiment (`stage1_exp_large`) |
|------|:---:|:---:|
| Codebook K | 512 | 1024 |
| Codebook D | 8 | 16 |
| HR Crop | 160x160 | 256x256 |
| LR Crop | 40x40 | 64x64 |
| Batch Size | 32 | 24 |
| LR Scheduler | Constant (1e-4) | Cosine Annealing (1e-4 → 1e-6) |
| K-means samples | 10,000 | 4,000 |
| Optimizer | Adam (beta1=0.9, beta2=0.99) | 동일 |
| Weight Decay | 1e-7 | 동일 |
| Epochs | 30 | 동일 |
| AMP | Enabled | 동일 |
| Train/Val/Test | 90% / 5% / 5% (영상 단위) | 동일 |

## 학습 결과

| 항목 | Baseline | Experiment |
|------|:---:|:---:|
| Best Val PSNR | 42.93 dB | **45.61 dB** |
| GPU | RTX PRO 6000 (48GB) | RTX 5080 (16GB) |
| 학습 시간 | 16.7h | 15.9h |
| Codebook Utilization | ~92% | ~95% |

## 데이터

```
data/
├── sdr/           # SDR 원본 영상 (2,659개 MP4)
├── hdr2sdr/       # HDR->SDR 변환 영상 (2,788개 MP4)
├── reds/          # REDS 데이터셋 (270 시퀀스, 각 100프레임)
├── div2k/         # DIV2K 이미지 (900장)
└── frames/        # 추출된 프레임 (extract_frames.py 실행 후 생성)
    ├── sdr/{video_name}/frame_XXXX.png
    ├── hdr2sdr/{video_name}/frame_XXXX.png
    ├── reds/{seq_name}/frame_XXXX.png
    └── div2k/{img_name}/frame_0000.png
```

## 참고

- [LAR-SR 논문](https://openaccess.thecvf.com/content/CVPR2022/papers/Guo_LAR-SR_A_Local_Autoregressive_Model_for_Image_Super-Resolution_CVPR_2022_paper.pdf) (CVPR 2022)
- [LAR-SR 공식 코드](https://github.com/haoningwu3639/LAR-SR)
- [VQ-VAE](https://arxiv.org/abs/1711.00937) (van den Oord et al., 2017)
- [ViT-VQGAN](https://arxiv.org/abs/2110.04627) - L2 Norm + Factorized codebook
- [FSQ](https://arxiv.org/abs/2309.15505) - Finite Scalar Quantization (codebook-free alternative)
