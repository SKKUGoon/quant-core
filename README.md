# quant-core

Python 3.12 이상에서 시점별 시장 데이터, 지표, 주문 시뮬레이션, Lot 원장과 성과 계산을 함께 사용하는 라이브러리다. 전략은 호출자가 제공한다.

## 설치와 검증

저장소 루트에서 다음 명령을 실행한다.

```sh
uv sync --frozen
uv run --frozen pytest -q
uv build --wheel
```

다른 프로젝트에서는 `uv add ../QuantCore`로 로컬 소스를 설치할 수 있다. 배포용 의존성에는 검증한 커밋과 잠금 파일을 사용한다. 기본 설치에는 NumPy, pandas, Pydantic이 필요하다. PostgreSQL과 Parquet 입력은 각각 `postgres`, `parquet` extra로 설치한다. 개발 환경은 두 로더의 테스트 의존성을 포함한다.

## 시작하기

```python
import pandas as pd
from quant_core.market import Bar, MarketData

start = pd.Timestamp("2026-01-05T14:30:00Z")
end = start + pd.Timedelta(minutes=1)
received = end + pd.Timedelta(seconds=3)
market = MarketData([Bar("SPY", start, end, received, 100.0)])
snapshot = market.snapshot_frame([received + pd.Timedelta(seconds=1)])
assert snapshot.value.iloc[0] == 100.0
```

| 패키지 | 역할 |
|---|---|
| `market` | 가용 시각별 스냅샷과 공급자 표 변환 |
| `features` | 발표·평가 시각 필터, 금리차, 주식 위험 프리미엄, macro_v1 |
| `accounting` | 부분 매도, FIFO, 분할, 배당, 수수료, 연간 세금 |
| `simulation` | Strategy 계약, 시계, 주문 큐, 모의 체결과 결과 기록 |
| `performance` | 외부 납입을 조정한 수익률, 위험 지표와 외부 납세 분석 |

[설계 및 전략 실행 예제](DESIGN.md) · [연구 자산 목록](https://github.com/SKKUGoon/quant-research/tree/main/registry)

## P3 이관 검증

[Airflow 기준 파일](https://github.com/SKKUGoon/quant-research/blob/27900bbf450c9168175571481a86c36ede3d106f/registry/files.tsv)에서 공통 계산을 추출했다. 전략의 `context.event`에는 DecisionEvent를 전달한다. `session`은 개장·폐장 시각과 통화만 노출한다. 종가 이력은 `known_closes`, 신호 가격 이력은 `known_signal_closes`에서 읽는다. 체결 모델은 전체 MarketEvent를 받는다.

기존 KAPPA는 외부 대조군으로만 사용했다. Python 3.12.9, NumPy 2.4.4, pandas 3.0.2, Pydantic 2.13.3에서 기존 구현과 설치된 wheel을 비교했다. 네 실행 각각 결과 필드 13개, 일별 성과, 지표, 최종 순자산, 총수익률과 별도 거시 출력 한 개가 일치했다. 표는 pandas의 정확 비교를 사용했다.

| 고정 입력 | 기존과 동일한 결과 |
|---|---|
| K1V4 합성 4국면, 304세션, 세금 적용·미적용 | 각각 주문 이력 1,250행, 체결·Lot 거래 각 120행, 최종 순자산 16,791.713447051436 |
| 분할·배당·외부 납입·연도 변경 | 세전 1,078.00, 납세 1.60, 세후 1,076.40 |
| macro_v1 합성 620세션 | 준비 기간 이후 115행 × 7열 |

이 검증 범위는 합성 입력과 고정 회귀 사례다. DB 저장, 운영 DAG, 전략 모델 학습과 과거 실험별 재실행은 소비자 저장소에서 관리한다.
