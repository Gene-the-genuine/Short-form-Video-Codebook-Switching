# PC Experiment 결과 (K=1024, D=16, Crop=256, Cosine LR)

## 실험 환경

| 항목 | 값 |
|------|------|
| GPU | NVIDIA RTX 5080 (16GB) |
| Config | `configs/stage1_exp_large.yaml` |
| Codebook K | 1024 |
| Codebook D | 16 |
| HR Crop | 256x256 |
| LR Crop | 64x64 |
| Batch Size | 24 |
| LR Scheduler | Cosine Annealing (1e-4 → 1e-6) |
| K-means samples | 4,000 |
| 총 학습 시간 | 15.9h |

## 최종 결과

| 지표 | 값 |
|------|------|
| **Best Val PSNR** | **45.61 dB** (epoch 30) |
| Best Val Coarse PSNR | 32.43 dB |
| Final Recon Loss | 0.0039 |
| Final Coarse Loss | 0.0131 |
| Final Commit Loss | 0.0003 |

## Codebook 건강도 (최종)

| 지표 | 값 | 상태 |
|------|------|------|
| Utilization | 100% | OK |
| Perplexity | 706.3 / 1024 | OK |
| Dead codes | 0 | OK |
| Top-10 dominance | 9.6% | 주의 |
| Entropy | 6.54 / 6.93 (max) | OK |

## PSNR 추이

| Epoch | Val PSNR | Coarse PSNR | Recon Loss |
|------:|--------:|-----------:|---------:|
| 1 | 35.17 | 30.18 | 0.0129 |
| 5 | 42.29 | 31.94 | 0.0047 |
| 10 | 43.50 | 32.15 | 0.0043 |
| 15 | 44.23 | 32.30 | 0.0041 |
| 20 | 44.73 | 32.36 | 0.0040 |
| 25 | 45.24 | 32.40 | 0.0039 |
| 30 | 45.61 | 32.43 | 0.0039 |

## Baseline 대비 비교

| 지표 | Server Baseline | PC Experiment | 차이 |
|------|:---:|:---:|:---:|
| Best Val PSNR | 42.93 dB | **45.61 dB** | **+2.68 dB** |
| Codebook K | 512 | 1024 | 2x |
| Codebook D | 8 | 16 | 2x |
| HR Crop | 160 | 256 | 1.6x |
| Perplexity | 322.8 / 512 | 706.3 / 1024 | 더 높은 활용률 |
| 학습 시간 | 16.7h | 15.9h | -0.8h |

## 재현 명령어

```bash
python train_stage1.py --config configs/stage1_exp_large.yaml
```
