# MATCHA 공연 종료 시각 예측 모델

KSPO DOME 공연의 종료 시각을 P50(대표), P80, P90(보수적) 세 가지로 예측한다.

- 모델 버전: `matcha-weighted-hybrid-1.0.0`
- 시간 단위: 분(minute)
- 시간대: Asia/Seoul (`+09:00`)

## 1. 설치

Python 3.12에서 설치한다.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. 모델 로딩과 추론

패키지 폴더(이 README가 있는 폴더)를 `sys.path`에 추가하면 `matcha_ai`를 import할 수 있다. `predict.py`는 이를 자동으로 처리한다.

```python
import sys

sys.path.insert(0, "/path/to/backend_package")

from matcha_ai.inference import load_model, predict_end_times

model = load_model("/path/to/backend_package/matcha_model.joblib")  # 서버 시작 시 1회 로딩

results = predict_end_times(model, concerts, history)
```

명령줄 확인:

```bash
python predict.py example_input.json
```

**joblib은 pickle 기반이므로 이 패키지에 포함된 신뢰할 수 있는 파일만 로딩한다.** 외부에서 받은 joblib 파일은 로딩하지 않는다.

## 3. 입력 스키마

`concerts`: 예측할 공연 목록 (dict 하나 또는 list)

| 필드 | 타입 | 필수 | 설명 |
|---|---|---|---|
| `concert_id` | string | 선택 | 응답에 그대로 돌려준다 |
| `artist` | string | 필수 | 아티스트명 (학습 데이터와 같은 표기 권장, 예: `Stray Kids`) |
| `concert_type` | string | 필수 | `concert`, `fancon`, `fanmeeting` |
| `tour_name` | string | 필수 | 투어명. 같은 투어 이력을 찾는 기준 |
| `concert_date` | string | 필수 | `YYYY-MM-DD` |
| `scheduled_start` | string | 필수 | 예정 시작 시각 `HH:MM` (24시간) |
| `show_sequence` | int | 필수 | 해당 투어의 KSPO DOME 회차 (1부터) |
| `is_final_show` | bool | 필수 | 막콘 여부 |
| `official_runtime_min` | number | 선택 | 공식 러닝타임. 없으면 생략 |

실제 시작·종료 시각은 입력으로 받지 않는다.

## 4. 과거 공연 이력 (`history`, 선택)

같은 투어의 앞선 회차가 끝난 뒤 실제 경과시간을 알고 있으면 `history`로 넘긴다. 형식은 `concerts`와 같고 `elapsed_min`(실제 종료 − 예정 시작, 분)만 추가된다.

```json
{"artist": "Stray Kids", "concert_type": "concert", "tour_name": "RUN IT",
 "concert_date": "2026-07-26", "scheduled_start": "17:00",
 "show_sequence": 2, "is_final_show": false, "elapsed_min": 170}
```

- 모델에는 학습에 쓴 A·B등급 공연 39건의 이력 요약(아티스트, 투어, 날짜, 회차, 경과시간)이 들어 있다. 원본 학습 데이터 파일은 필요 없다.
- `history`로 받은 기록은 이 이력에 추가된다. 같은 아티스트·투어·날짜·회차 기록은 한 번만 반영한다.
- 예측할 공연보다 **이전 날짜**의 기록만 사용한다. 같은 날짜나 이후 날짜 기록은 무시한다.
- `history`에는 실제로 확인된 종료 기록만 넣는다.

## 5. 출력 스키마

| 필드 | 설명 |
|---|---|
| `concert_id` | 입력값 그대로 (없으면 `null`) |
| `p50_elapsed_min`, `p80_elapsed_min`, `p90_elapsed_min` | 예정 시작부터의 예상 경과시간(분) |
| `p50_end_time`, `p80_end_time`, `p90_end_time` | 예상 종료 시각 (ISO 8601, `+09:00`). P50은 분 단위 반올림, P80·P90은 올림. 자정을 넘기면 다음 날짜로 계산 |
| `model_version` | 모델 버전 |
| `prediction_method` | `baseline3_gbr_weighted`(같은 투어 이력 있음) 또는 `ridge_cold_start`(이력 없음) |
| `same_tour_history_exists` | 같은 투어 이전 공연 기록 존재 여부 |
| `ml_weight` | 예측에서 ML이 차지한 비중 (이력 있음 0.25, 없음 1.0) |

**사용 방법**

- 화면에 표시하는 종료 시각: `p50_end_time` 하나만 사용한다.
- 막차 탑승 가능 여부: `p90_end_time`으로 백엔드에서 판단한다. 예) `p90_end_time + 퇴장·역 이동 시간 ≤ 막차 출발 시각`이면 탑승 가능
- `p80_*` 값은 현재 서비스에서 사용하지 않아도 된다.

## 6. 예측 방식

- **같은 투어 이력 있음**: 통계 모델(같은 투어 이전 공연 중앙값 + 막콘 보정 21분) 75% + Gradient Boosting 25%
- **같은 투어 이력 없음** (첫 공연, 처음 보는 아티스트·투어 포함): Ridge 100%
- **P80·P90**: P50에 시간순 검증 잔차로 정한 보정값을 더한다 (P80 +9.1분, P90 +20.5분). 항상 P50 ≤ P80 ≤ P90
- 공식 러닝타임이 없어도 예측한다.

## 7. 오류 처리

- 필수 필드 누락, 날짜·시각 형식 오류, 회차가 1 미만인 경우, `is_final_show`가 bool이 아닌 경우: `ValueError`
- 모델이 유효하지 않은 값을 내면: `RuntimeError`
- 오류가 나면 예측값을 반환하지 않는다. 백엔드에서는 예외를 잡아 "예측 불가"로 처리한다.

## 8. 성능

| 평가 | 건수 | P50 MAE | P90 포함률 | 평균 P90−P50 |
|---|---|---|---|---|
| 시간순 교차검증 (OOF) | 27 (P90은 18) | 15.76분 | 88.9% (16/18) | 16.1분 |
| 독립 Test | 9 | 18.32분 | 88.9% (8/9) | 20.5분 |

평가 건수가 적어 P90이 실제로 90% 확률을 보장하지는 않는다. 자세한 내용은 `model_metadata.json` 참고.
