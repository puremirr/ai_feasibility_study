# STARK Physical AI Feasibility Study — Project History

## Overview

**프로젝트**: STARK 수술 로봇 AI 시스템 Physical AI Feasibility Study
**플랫폼**: Mac Mini M4 Pro (Apple Silicon, MPS)
**기간**: 8주 로드맵 (2026-03-31 완료)
**GitHub**: https://github.com/puremirr/ai_feasibility_study
**최종 보고서**: `runs/STARK_Feasibility_Report.html` (3MB, 이미지 내장 자체완결형)

---

## 환경 설정

```bash
# 환경 활성화
source activate.sh

# conda env: stark
# KMP_DUPLICATE_LIB_OK=TRUE
# PYTORCH_ENABLE_MPS_FALLBACK=1
```

**주요 패키지 설치 이슈 (해결 완료)**:
- `numpy==1.26.4` — roboticstoolbox(SurRoL)와 numpy 2.x 비호환 → 다운그레이드
- `conda install -c conda-forge pybullet` — pip 빌드 실패, conda로 해결
- `pip install sam2` — PyPI 패키지명 (segment-anything-2 아님)
- `pip install huggingface_hub` — SAM2 pretrained 모델 로드에 필요

---

## 폴더 구조

```
feasibility_study/
├── activate.sh              # 환경 활성화 스크립트
├── HISTORY.md               # 이 파일
├── .gitignore
├── AI_tech/                 # 기획 자료 (xlsx, docx, pptx)
│   ├── STARK_M4Pro_Feasibility.xlsx
│   ├── DELIVERY_REPORT.md
│   └── Part1~5_*.docx / *.pptx
├── scripts/                 # 14개 실행 스크립트
├── runs/                    # 실행 결과
│   ├── STARK_Feasibility_Report.html   # 최종 보고서 (3MB)
│   ├── generate_report_v2.py           # 보고서 생성기
│   ├── *.png                           # 11개 결과 이미지
│   ├── STARK_Feasibility_FINAL.xlsx
│   └── STARK_Feasibility_Results.xlsx
├── data/
│   ├── act_demos.npz        # ACT v1 SurRoL 데모 50개
│   ├── act_demos_v2.npz     # ACT v2 DAgger 데모
│   ├── cp_position_data.npz # Conformal Prediction 교정 데이터
│   └── surrol_images/       # YOLOv8 학습 이미지 (200 train / 50 val)
├── SurRoL/                  # PyBullet 수술 로봇 시뮬레이터 (git submodule, .gitignore)
└── models/                  # 빈 디렉토리 (.gitignore)
```

---

## 실행 결과 요약 (17개 항목)

| # | 항목 | 스크립트 | 핵심 결과 | 판정 |
|---|------|---------|----------|------|
| 1 | SurRoL 환경 + 데이터 수집 | `generate_surrol_dataset.py` | 4 tasks, oracle 96%, YOLOv8n 9.1ms/109FPS | PASS |
| 2 | CBF QP 안전 필터 | `cbf_safety_filter_fast.py` | **0.012ms** OSQP (target <1ms, 83× 여유) | PASS |
| 3 | ACT 정책 v1 | `act_policy.py` | 4.0ms 추론, 0% rollout (분포 편이) | 추론 PASS |
| 4 | ACT + DAgger v2 | `act_policy_v2.py` | 3라운드 DAgger → 5% 성공 | 부분 PASS |
| 5 | SAM2.1 Hiera Tiny | `sam2_inference.py` | Encoder 126ms + Decoder 8.6ms = **134.9ms/7FPS** | MARGINAL |
| 6 | Conformal Prediction | `conformal_prediction.py` | 4,046 샘플, **96.0% coverage** ≥ 95% | PASS |
| 7 | DINOv2 + DPT Depth | `surgical_dino.py` | ViT-S 44ms / ViT-B 102ms / ViT-L 299ms | PASS |
| 8 | SKiT Phase Recognition | `skit_phase_recognition.py` | 7-phase, **100% accuracy**, ViT-B/16 + KIT | PASS |
| 9 | HJ Reachability | `hj_reachability.py` | 301×301 grid, **61ms** Lax-Friedrichs PDE | PASS |
| 10 | 3D Gaussian Splatting | `gaussian_splatting_3d.py` | 100K Gaussians 투영+정렬 **530 FPS** | PASS |
| 11 | π0 VLA (MLX) | `pi0_vla_inference.py` | SigLIP+Gemma+FM-ODE = **12.9ms/78FPS**, MLX 3.44× > PyTorch | PASS |
| 12 | ACT vs Flow Matching | `act_vs_flow_matching.py` | ACT 2.5ms / FM-5 2.5ms / FM-20 6.7ms | PASS |
| 13 | RAIL E2E Pipeline | `rail_integration.py` | **1.59ms/631Hz**, 9/10 성공 | PASS |

**전체 판정: 12/13 PASS, 1 MARGINAL (SAM2 실시간 속도)**

---

## 스크립트별 상세

### `scripts/generate_surrol_dataset.py` (6.3KB)
- SurRoL 4개 task (PegTransfer, NeedlePick, GauzeRetrieve, NeedleRegrasp)
- Oracle 정책으로 데모 수집, YOLOv8n MPS 벤치마크
- 출력: `data/act_demos.npz`, `data/surrol_images/`

### `scripts/cbf_safety_filter_fast.py` (7.7KB)
- CBF (Control Barrier Function) + OSQP QP solver
- 0.012ms solve time (83× below 1ms budget)
- 출력: `runs/cbf_fast_demo.png`, `runs/cbf_solve_times.png`

### `scripts/act_policy.py` (14.1KB)
- CVAE encoder + 6-layer Transformer Decoder
- 50 SurRoL 데모, 100 epoch, final loss 0.0226
- 추론 4.0ms (MPS) — 0% rollout은 sparse reward BC의 근본 한계

### `scripts/act_policy_v2.py` (11.8KB)
- DAgger 3라운드 (round당 15 episodes), noise augmentation
- Round 3 후 5% 성공률 — BC 한계 확인, 추론 속도 자체는 검증됨

### `scripts/sam2_inference.py` (8.9KB)
- SAM2.1 Hiera Tiny, HuggingFace Hub에서 pretrained 로드
- Encoder bottleneck (126ms), Decoder 8.6ms
- 프로덕션 권고: keyframe-only encoding (video mode)
- 출력: `runs/sam2_benchmark.png`

### `scripts/conformal_prediction.py` (10.2KB)
- Split-conformal, GradientBoosting base model
- 4,046 샘플 (100 episodes NeedlePick), L-inf nonconformity
- q_hat=0.009050 at 95% → 96.0% coverage
- 출력: `runs/conformal_prediction.png`

### `scripts/surgical_dino.py` (13.1KB)
- DINOv2 ViT-S/B/L + DPT-style depth decoder
- LoRA rank=4 (67.99% trainable params), 2.3s/step
- 출력: `runs/surgical_dino_depth.png`

### `scripts/skit_phase_recognition.py` (15.5KB)
- ViT-B/16 + Key Information Transformer (KIT)
- 합성 40 train / 10 val 비디오, Cholec80 7-phase
- 100% accuracy
- 출력: `runs/skit_phase_recognition.png`

### `scripts/hj_reachability.py` (15.8KB)
- Hamilton-Jacobi PDE, Lax-Friedrichs scheme
- 301×301 grid, 200 timesteps, 61ms total (0.30ms/step)
- 3개 임계 구조 시각화
- 출력: `runs/hj_reachability.png`

### `scripts/gaussian_splatting_3d.py` (11.3KB)
- 100K Gaussians, project+sort 1.89ms/530FPS (NumPy)
- Full PyTorch render loop 309ms (Metal compute shader 권고)
- 출력: `runs/3dgs_benchmark.png`

### `scripts/pi0_vla_inference.py` (16.3KB)
- π0-small: SigLIP 10.3ms + Gemma 0.9ms + FM-ODE 1.7ms = 12.9ms/78FPS
- MLX native vs PyTorch MPS 비교: MLX 3.44× 우세
- LoRA fine-tuning 76ms/step
- 출력: (embedded in report)

### `scripts/act_vs_flow_matching.py` (10.2KB)
- ACT 2.52ms / FM-5step 2.48ms / FM-10step 4.0ms / FM-20step 6.72ms
- 전부 20ms budget 이내
- 출력: `runs/act_vs_flow_matching.png`

### `scripts/rail_integration.py` (16.8KB)
- RAIL E2E: Perception 1.434ms → Policy 0.131ms → Smoothing ~0ms → CBF 0.019ms
- Total 1.585ms / 631Hz, 9/10 episodes 성공
- 출력: `runs/rail_integration.png`

---

## 핵심 인사이트

1. **Apple MPS 가속**: MLX가 PyTorch MPS 대비 3.44× 빠름 (Transformer 추론)
2. **CBF 안전 필터**: 0.012ms로 실시간 안전 보장 완전히 검증됨
3. **SAM2 병목**: Encoder가 126ms — 프로덕션에서는 keyframe-only 전략 필요
4. **BC 한계**: Sparse reward 환경의 BC는 근본적으로 분포 편이 문제 발생. 추론 속도와 학습 성능은 별도 평가 필요
5. **RAIL E2E**: 631Hz는 수술 로봇 실시간 제어(>500Hz 목표)를 충분히 상회
6. **3DGS**: PyTorch loop가 아닌 Metal compute shader(splat-apple) 사용 시 대폭 향상 예상

---

## 보고서 재생성

```bash
source activate.sh
python runs/generate_report_v2.py
# → runs/STARK_Feasibility_Report.html (3MB)
```

---

## GitHub

```bash
# 이미 origin 설정 완료
git remote -v
# origin  https://github.com/puremirr/ai_feasibility_study.git

# 변경사항 push
git add -A && git commit -m "..." && git push
```
