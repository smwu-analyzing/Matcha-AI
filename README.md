# Matcha-AI

MATCHA 서비스의 공연 종료 시각 예측을 위한 AI/ML 프로젝트 저장소입니다

## Requirements

- Python 3.12
- uv
- pandas, NumPy, scikit-learn, matplotlib, Joblib

## Getting Started

```bash
git clone https://github.com/smwu-analyzing/Matcha-AI.git
cd Matcha-AI
uv sync --group dev
uv run jupyter lab
```

## Directories

```text
Matcha-AI/
├── configs/                 # 실험 설정
├── data/
│   ├── raw/                 # 원본 공연 데이터
│   └── processed/           # 정제 데이터
├── docs/                    # 데이터 사전, 모델/API 계약 문서
├── notebooks/               # EDA 및 실험 노트북
├── src/matcha_ai/
│   ├── data/                # 데이터 로딩 및 검증
│   ├── features/            # Feature 생성 및 전처리
│   ├── models/              # Baseline 및 ML 모델
│   └── evaluation/          # 검증 및 평가 지표
└── tests/                   # 테스트 코드
```