# Server Baseline 결과 (K=512, D=8, Crop=160, Constant LR)

## 실험 환경

| 항목 | 값 |
|------|------|
| GPU | NVIDIA RTX PRO 6000 Blackwell (48GB) |
| Config | `configs/stage1_config.yaml` |
| Codebook K | 512 |
| Codebook D | 8 |
| HR Crop | 160x160 |
| LR Crop | 40x40 |
| Batch Size | 32 |
| LR Scheduler | Constant (1e-4) |
| K-means samples | 10,000 |
| 총 학습 시간 | 16.7h |

## 최종 결과

| 지표 | 값 |
|------|------|
| **Best Val PSNR** | **42.93 dB** (epoch 29) |
| Best Val Coarse PSNR | 31.84 dB |
| Final Recon Loss | 0.0055 |
| Final Coarse Loss | 0.0139 |
| Final Commit Loss | 0.0003 |

## Codebook 건강도 (최종)

| 지표 | 값 | 상태 |
|------|------|------|
| Utilization | 100% | OK |
| Perplexity | 322.8 / 512 | OK |
| Dead codes | 0 | OK |
| Top-10 dominance | 11.4% | 주의 |
| Entropy | 5.77 / 6.24 (max) | OK |

## PSNR 추이

| Epoch | Val PSNR | Coarse PSNR | Recon Loss |
|------:|--------:|-----------:|---------:|
| 1 | 34.48 | 28.37 | 0.0125 |
| 5 | 37.54 | 30.40 | 0.0097 |
| 10 | 39.85 | 31.24 | 0.0069 |
| 15 | 41.42 | 31.31 | 0.0052 |
| 20 | 42.39 | 31.59 | 0.0045 |
| 25 | 42.74 | 31.66 | 0.0043 |
| 29 | 42.93 | 31.84 | 0.0043 |
| 30 | 41.72 | 31.91 | 0.0055 |

## 관찰 사항

- Epoch 29에서 best PSNR 달성 후 epoch 30에서 소폭 하락 (42.93 → 41.72)
- Constant LR 사용으로 후반부 미세 조정이 부족했을 가능성
- Codebook utilization 100% 달성, dead code 0개로 안정적

## PC Experiment 대비 비교

| 지표 | Server Baseline | PC Experiment | 차이 |
|------|:---:|:---:|:---:|
| Best Val PSNR | 42.93 dB | **45.61 dB** | **+2.68 dB** |
| Codebook K | 512 | 1024 | 2x |
| Codebook D | 8 | 16 | 2x |
| HR Crop | 160 | 256 | 1.6x |
| LR Scheduler | Constant | Cosine | - |
| Perplexity / K | 63.0% | 69.0% | +6%p |
| 학습 시간 | 16.7h | 15.9h | -0.8h |

## 재현 명령어

```bash
python train_stage1.py --config configs/stage1_config.yaml
```
