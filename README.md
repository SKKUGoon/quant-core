# quant-core

연구와 운영이 공유할 Python 계산 라이브러리의 저장소다. [P2 설계안](DESIGN.md)에 패키지 구조, 소스별 이관 대상, 공개 API, 사용 예제와 P3 검증 조건을 정리했다. 패키지 추출은 P3에서 진행한다.

## 추출 후보

| Airflow의 현재 위치 | 역할 | 분리 전에 확인할 사항 |
|---|---|---|
| `feature/base.py`, `feature/value.py`, `feature/combine.py` | 관측값과 결합 규칙 | 신호의 가용 시각과 결측 처리 |
| `feature/common/` | 금리 곡선과 주식 위험 프리미엄 | 입력 스냅샷별 회귀 테스트 |
| `feature/macro_store.py` | 거시 지표 계산과 영속화 | `calculate_macro_history`와 DB 입출력의 경계 |
| `simulate/engine/` | 시계, 주문과 체결 | Feature 의존성, 장 시각, 체결 우선순위 |
| `simulate/accounting/` | 현금, Lot, 세금 | 기준 거래 원장과의 대조 |
| `simulate/reporting/backtest_metrics.py` | 공통 성과 계산 | 연구별 출력 양식과 계산 책임 |

운영 측 호출자는 `job/mart/macro_scores.py`에 있다. 전략 소유권을 결정할 때 `kappa/backtest.py`의 엔진 의존성과 GMM 모델의 상대 경로도 확인한다.

[연구 자산 목록](https://github.com/SKKUGoon/quant-research/tree/main/registry) · [기준 Airflow 커밋](https://github.com/SKKUGoon/airflow-dags/commit/099733eec6d303b367a5f7d868a34686b666980b)

추출 후보에는 기준 커밋 이후의 미커밋 코드가 포함된다. 실제 기준 파일은 연구 저장소의 `registry/files.tsv`와 로컬 스냅샷에서 대조한다.
