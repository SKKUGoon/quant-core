# P2 · quant-core 패키지와 인터페이스 설계안

**상태 — 검토용 설계.** Python 3.12, 배포 이름 `quant-core`, import 이름 `quant_core`. 한 개의 wheel로 버전을 고정한다. 아래 경로와 예시는 P3의 목표 API다.

## 1. 어떤 코드를 소유할까

같은 입력과 정책으로 같은 상태·주문·원장을 재현해야 하는 계산을 Core에 둔다. 새 기능은 두 소비자가 같은 의미로 쓰거나, 시간·회계처럼 여러 구현의 불일치가 결과를 바꾸는 경우에 편입한다. 그때 입력 단위, 가용 시각, 예외, 최소 재현 예제를 함께 고정한다.

| 소비자 | 소유한 결정 | Core와 주고받는 값 |
|---|---|---|
| airflow-dags | 수집, 세션 조회, 데이터 소스 선택, DB 저장·재시도, 실제 주문 전송 | 관측 이력 → 지표와 기준 시각 |
| quant-research | 가설과 라벨, KAPPA·IOTA 정책, GMM 학습·모델 저장, LLM 판독, 파라미터, 검증 절차와 보고서 | 시장 세션·전략·가정 → 주문·체결·원장·성과 |
| quant-core | 관측값의 시점 검사, 공통 지표, 시뮬레이션, 회계, 성과 계산 | 명시적 Python 입력과 결과. 외부 연결의 수명과 설정은 호출자가 소유 |

KAPPA 주문 정책과 모델은 우선 Research 소유로 제안한다. 퇴역 DAG의 기존 import는 P5에서 소비자를 확인하고 바꾼다. 운영 재개 시 승인된 정책의 패키징을 별도 결정한다. Airflow가 연구 저장소 전체를 설치하는 구조는 피한다.

## 2. 패키지 구조

```text
src/quant_core/
├── __init__.py
├── market/          # Bar, MarketData, SimulationInputsBuilder
│   └── converters/  # 이미 읽은 공급자별 표를 Bar로 변환
├── features/        # FeatureValue, Feature, FeatureSignal, 결합·거시 계산
├── accounting/      # Fill, Lot, 배당·분할, 원장, 연간 과세
├── simulation/      # 시계, 전략 계약, 주문, 체결, 시뮬레이터, 결과
└── performance/     # 일별 계좌 성과, 지표, 외부 납세 시나리오
```

각 하위 패키지의 `__init__.py`에서 지원하는 이름만 내보낸다. 루트 import 시 하위 패키지를 일괄 초기화하지 않는다. 내부 파일 간에는 정의 모듈에서 직접 import한다.

```mermaid
flowchart TD
    S[simulation] --> F[features]
    S --> A[accounting]
    P[performance] --> S
    P --> A
    C[market.converters] --> M[market data types]
```

화살표는 import 방향이다. `market`은 시간 구간별 자료를 만들고 호출자가 자산, 거래 달력, 시가·종가, 배당 처리 규칙을 정해 `MarketSession`을 구성한다. 순수 계산의 기본 의존성은 NumPy, pandas, Pydantic 2다. psycopg와 PyArrow는 기존 입력 메서드 호출 시에만 쓰는 선택 의존성으로 둔다. Airflow, dbt, 브로커 SDK, yfinance, matplotlib, scikit-learn은 해당 소비자가 설치한다.

## 3. 소스별 이관표

기준은 [P0 파일 해시](https://github.com/SKKUGoon/quant-research/blob/27900bbf450c9168175571481a86c36ede3d106f/registry/files.tsv)다. 아래 파일명에서 확장자 `.py`와 패키지 초기화 파일은 생략했다.

| 현재 모듈 | 목표 및 경계 |
|---|---|
| `feature/value`, `feature/base`, `feature/combine` | `features`. 기존 행 디코딩·신호 평가·검증 메서드를 보존한다. psycopg 타입은 TYPE_CHECKING으로, 드라이버는 메서드 내부로 옮긴다. |
| `feature/common/{yield_curve,equity_risk_premium}` | `features`. 상태 타입과 입력 타입도 함께 공개한다. `feature/momentum`은 현재 초기화 문서만 있다. |
| `feature/macro_store` | `calculate_macro_history`는 `features.macro`. 테이블별 `store_macro_score`, `from_sql`, vintage·저장 버전 관리는 Airflow가 맡는다. `job/mart/macro_scores`와 `tools/import_macro_replay`를 함께 전환한다. |
| `simulate/data/{types,market_data,inputs}` | `market`. 시점별 스냅샷과 최신 구간 선택을 보존한다. |
| `simulate/converters/{common,finra,fredmd,yfinance}` | `market.converters`. 표 변환만 포함한다. 다운로드·자격증명·재시도는 외부에서 처리한다. |
| `simulate/engine/fill`, `simulate/accounting/{lots,ledger,corporate_actions,tax}` | `accounting`. Fill을 원장과 같은 계층에 두어 원장이 engine 타입에 의존하는 경로를 없앤다. |
| `simulate/accounting/{tax_management,tax_policies,costs}` | 세금 납부와 시나리오 함수는 `accounting`. IBKR 비용 견적은 순수 계산으로 별도 모듈에 두고 자동으로 체결 수수료에 합산하지 않는다. |
| `simulate/engine/{clock,strategy,feature_strategy,order_queue,execution_model,event_records,portfolio_simulator}` | `simulation`. 전략 작성용 타입과 체결 확장 타입을 공개하고 큐 변경·기록 커밋은 내부에서 수행한다. |
| `simulate/engine/backtest_result` | `BacktestResult`는 `simulation`. 파일을 쓰는 `BacktestReportWriter`는 Research로 분리한다. |
| `simulate/reporting/backtest_metrics`, `simulate/accounting/external_tax` | `performance`. 외부 납세 분석이 결과와 지표를 읽으므로 accounting에서 상위 계층을 참조하는 역방향 의존을 해소한다. |
| `simulate/reporting/{market_charts,market_data,strategy_report,theme}` | Research. 벤치마크 구성, 보고서 문안·차트·파일 저장을 소유한다. |
| `kappa/`, `tools/income_portfolio_research`, `research/run/` | Research에서 Core를 호출한다. 전략 전용 손실 예외·수량 조정·세금 재원 규칙을 엔진 기본값에 넣지 않는다. |
| `job/`, `dbt/`, `tools/dateops`, 공급자·브로커 연동 | Airflow. 현재 CalendarOps는 Airflow 예외와 훅을 사용한다. Core에는 확정된 세션 시각을 전달한다. |

## 4. 공개 인터페이스

| import 경로 | 외부 호출자가 사용할 주요 이름 |
|---|---|
| `quant_core.market` | Bar, MarketData, SimulationInputsBuilder |
| `quant_core.features` | FeatureValue, Feature, FeatureSignal, TreasuryYield, CurveRegime, YieldCurveState, YieldCurveFeature, EquityBondReturns, EquityRiskPremiumFeature, combine_z_scores, calculate_macro_history |
| `quant_core.accounting` | Fill, PositionLot, LotSellability, PortfolioLedger, DividendEvent, CapitalGainsTaxPolicy, japan_npr_policy |
| `quant_core.simulation` | MarketSession, SimulationClock, MarketPhase, Strategy, StrategyContext, StrategyDecision, FeatureDecisionView, FeatureOrderStrategy, OrderRequest, OrderSide, PortfolioSimulator, BacktestResult |
| `quant_core.simulation` 체결 확장 | PriceExecutionModel, MarketEvent, QueuedOrder, AccountSnapshot, ExecutionEvent |
| `quant_core.performance` | daily_account_performance, performance_metrics, period_daily_performance, calculate_external_capital_gains_tax |

기존 `Feature.from_csv`, `from_parquet`, `from_sql`은 입력 편의 메서드로 유지한다. SQL 메서드는 호출자가 이미 연 연결과 바인딩 인자를 받아 행을 읽고 커서만 닫는다. Core에 특정 테이블 이름, 연결 ID, 트랜잭션 정책을 등록하지 않는다.

### 4.1 관측에서 신호까지

| 호출 | 계약 |
|---|---|
| `market.Bar(asset, start, end, known_time, value, group=None)` | 시간대가 있는 반개구간과 실제 가용 시각. 동일 자산·구간·가용 시각에서 상충하는 값은 오류다. |
| `features.FeatureValue(value, effective_at, reported_at, evaluated_at)` | 키워드 인자 사용. 경제적 기준, 발표, 논리적 평가 시각을 UTC로 정규화한다. |
| `Feature.from_rows(rows)` | Feature별로 행을 해석한다. 정렬·중복 제거와 수정치 선택은 각 Feature의 계약을 따른다. |
| `Feature.evaluate(history, as_of) → FeatureValue` | `reported_at < as_of` 및 `evaluated_at <= as_of`를 만족하는 관측만 계산에 넘긴다. 반환 상태의 평가 시각은 as_of다. |
| `Feature.signal(history, as_of) → FeatureSignal` | 상태, 유한한 비음수 중요도, 중요도가 이미 적용된 score. None은 준비 기간, 0은 중립이다. |
| `combine_z_scores(scores, window=252)` | 당일을 제외한 직전 정렬 구간의 평균·표준편차를 사용한다. |
| `calculate_macro_history(sessions, prices, rates) → DataFrame` | 기존 506세션 이상, 조정 종가와 DGS2·DGS10 입력, 기존 날짜 인덱스와 7개 결과 열을 보존한다. |

경제적 기준일이 미래인 사전 공지는 유효할 수 있다. 금리 곡선은 의사결정일까지의 최신 공통 관측일과 그 시점에 공개된 수정치만 쓴다. `Feature.validate`가 생성한 미래 수익률은 평가 자료로만 쓴다.

**수신 지연.** 뉴스는 `published_at`, `received_at`, `inference_finished_at`을 원본에 보관한다. 수신 재생에서는 호출자가 실제 수신과 추론을 마친 이력만 전달한다. 분봉으로 거래를 근사할 때 주문 제출 뒤의 첫 거래 가능 봉으로 정렬한다. 발행 10시, 저장 10시 03분, 추론 완료 10시 04분 10초라면 10시 04분 판단에서 제외하고 분봉 기준 가장 빠른 체결 후보는 10시 05분이다. 현재 일봉 엔진의 INTRADAY_EXECUTION은 OHLC 기반 스톱 처리용이므로 뉴스 분봉 연구는 Research에 둔다.

**거시 데이터.** 현재 macro_v1은 원천 관측일 23시 ET를 합성하고 09시 ET를 평가 기준으로 쓴다. DAG 예약은 08시 15분이다. 날짜 인덱스와 실제 공개·수집 시각을 구분한다. P3에서 기존 수치를 재현하고 실제 빈티지를 적용하는 변경은 새 계산 버전으로 비교한다.

### 4.2 전략에서 체결까지

- 간단한 정책은 `FeatureOrderStrategy(features, order_policy)`를 쓴다. features는 이름별 (Feature, 이력) 쌍이고 정책은 `(FeatureDecisionView, Mapping[str, FeatureSignal]) → StrategyDecision`이다. 장 시작 전 한 번 평가한다.
- 상태가 있는 정책은 `Strategy`의 `subscriptions() → frozenset[MarketPhase]`, `decide(context) → StrategyDecision`, `fresh() → Strategy`를 구현한다. 실행마다 상태를 새로 만들고 선택적으로 `required_execution_fee_rates()`를 지정한다.
- `StrategyDecision`은 주문 튜플, 취소할 ID, 사유, 메타데이터를 반환한다. `OrderRequest`는 자산·방향·수량·제출 시각·체결 가능 시각·phase를 요구하며 만료, 지정가, 스톱, lot_id를 선택한다. 주문 제출 시각은 결정 이벤트 시각과 일치해야 한다.
- `PortfolioSimulator(clock, strategies, initial_cash, *, execution_model, tax_policy, is_lot_sellable, initial_known_closes, initial_signal_closes)`의 키워드 옵션은 각각 기본값 None이다. 한 번의 run은 하나의 계좌와 주문 큐를 공유한다. 독립 전략 비교에는 별도 run을 쓴다.
- 체결 확장은 `PriceExecutionModel.execute(event, orders, account) → tuple[ExecutionEvent, ...]`를 사용한다. 성공 시 Fill, 거절 시 사유를 기록한다. 매도 우선, 같은 방향은 주문 ID 문자열 순서를 유지한다. 매도 거절분은 매수 재원이 될 수 없다. 체결·원장·주문 상태·기록은 동일한 커밋 단위다.
- `accounting`은 직접 원장을 쓰는 인컴 연구용으로 PortfolioLedger, Fill, DividendEvent, CalendarDaySaleRestriction, SaleContext, select_fifo_lots_for_sale, AnnualCapitalGainsTaxEngine, CapitalGainsTaxPolicy, japan_npr_policy도 제공한다.

**P3 안전성 변경 제안.** 지금은 StrategyContext.event.session에서 장 시작 전에 당일 OHLC를 읽을 수 있다. 전략용 DecisionEvent는 sequence·time·phase와 open_at·close_at·currency만 담은 session을 전달한다. 체결 모델은 원래 MarketEvent를 받는다. 기존 장 시각 접근은 유지한다. 가격을 참조하는 사용자 전략은 전환 전에 찾아 호출부를 수정한다. 이 변경은 경로 이동과 별도 커밋으로 검증한다.

### 4.3 결과와 분석

`PortfolioSimulator.run() → BacktestResult`는 decisions, orders, executions, balances, annual_taxes, tax_payments, cash_flows, dividends, open_lots, lot_transactions와 세금·초기 자본 정보를 제공한다. 각 표의 열 이름·순서·타입·결측·행 순서를 회귀 비교한다. `total_return`은 외부 납입을 조정하고 `after_tax_nav`는 미납 세액을 차감한다.

`performance.daily_account_performance(result)`로 일별 표를 만든 뒤 `performance_metrics(daily, benchmark_returns=None)`에 전달한다. 기존 연 252일과 무위험수익률 0 가정을 명시한다. 외부 납세 분석과 계좌 내 납부는 별도 시나리오로 유지한다. 세전·세후 비교는 동일 세션과 설정의 두 실행으로 검증한다.

## 5. 사용 예시

아래는 금리 곡선 상태를 읽고 하나의 합성 세션에서 SPY 한 주를 매수하는 인터페이스 예제다. 스프레드와 매수 조건은 예제 정책이 결정한다.

```python
from collections.abc import Mapping

import pandas as pd

from quant_core.features import FeatureSignal, YieldCurveFeature
from quant_core.simulation import (
    FeatureDecisionView, FeatureOrderStrategy, MarketPhase, MarketSession,
    OrderRequest, OrderSide, PortfolioSimulator, SimulationClock, StrategyDecision,
)


def buy_on_positive_spread(
    view: FeatureDecisionView, signals: Mapping[str, FeatureSignal]
) -> StrategyDecision:
    if signals["curve"].state.value.spread_bp <= 0:
        return StrategyDecision()
    order = OrderRequest(
        asset="SPY", side=OrderSide.BUY, quantity=1,
        submitted_at=pd.Timestamp(view.as_of), eligible_at=pd.Timestamp(view.as_of),
        execution_phase=MarketPhase.OPEN_EXECUTION,
    )
    return StrategyDecision(orders=(order,))


curve = YieldCurveFeature()
history = curve.from_rows([
    dict(series_id=series, value=rate, effective_at="2026-01-05T00:00:00Z",
         reported_at="2026-01-06T21:30:00Z", evaluated_at="2026-01-06T21:31:00Z")
    for series, rate in [("DGS2", 4.0), ("DGS10", 4.25)]
])
session = MarketSession(
    open_at=pd.Timestamp("2026-01-07T14:30:00Z"),
    close_at=pd.Timestamp("2026-01-07T21:00:00Z"),
    open_prices={"SPY": 100.0}, close_prices={"SPY": 102.0},
)
strategy = FeatureOrderStrategy({"curve": (curve, history)}, buy_on_positive_spread)
result = PortfolioSimulator(SimulationClock([session]), [strategy], 1_000.0).run()
assert result.after_tax_nav == 1_002.0
```

## 6. P3 이관 순서와 통과 조건

1. **기준 고정.** P0 해시와 현재 코드를 대조하고 기존 테스트 12건을 실행한다. 원본의 거시 출력, 세금 유무별 원장과 성과 표를 동결한다. 12건 중 KAPPA 정책·모델 경로 검증은 소비자 통합 테스트로 유지한다.
2. **시장·Feature.** 기본 wheel에서 DB·Airflow 없이 import한다. 발표 경계, 수정치 충돌, 준비 기간, SQL·CSV·Parquet 입력 동등성과 macro_v1 결과를 대조한다. 선택 패키지 누락 시 필요한 설치 항목을 오류에 표시한다.
3. **원장·시뮬레이션.** Fill과 Lot을 먼저 추출한다. 지정 Lot 부분 매도, FIFO 비용 배분, 매도 거절, 세금·분할·배당·입출금, 주문 ID 순서와 반복 run의 독립성을 검증한다. K1V4 고정 4국면 주문·원장과 대조한다.
4. **미래 정보 차단.** 같은 과거 자료에서 당일 OHLC만 바꿨을 때 장 시작 전 주문이 같아야 한다. 체결 결과는 가격에 따라 달라질 수 있다. 장 마감 후에는 완료된 종가만 추가한다.
5. **성과·배포.** 고정 예제와 결과 표를 설치된 wheel로 검증한다. 신호 방향·주문·Lot·시각·정수 수량은 정확히 비교하고 부동소수점 오차 허용치는 항목별로 사전에 기록한다. 소비자는 릴리스 또는 커밋과 uv.lock을 고정한다.
6. **전환.** P4에서 Research, P5에서 Airflow의 import를 전환한다. 마지막 소비자 전환과 함께 기존 구현을 제거한다. 재현용 과거 실행본은 원래 의존성으로 보존하며 릴리스 문제가 생기면 이전 잠금 파일과 배포 버전으로 되돌린다.

첫 버전에서 모델 학습, 거래소별 실시간 주문, 분봉 시뮬레이터, 보고서 렌더링은 소비자 영역에 둔다. 별도 factor·regime·risk 패키지는 두 번째 실제 사용처와 공통 계약을 확인한 뒤 추가한다.
