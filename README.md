# 상승 초입 레이더 · 미국주식

S&P 500·나스닥 100 종목 중 바닥을 다진 뒤 20주 이동평균선을 막 넘어선, 아직 덜 오른 종목을 찾는 사이트.

- 데이터: 야후 파이낸스(yfinance) — 주간 주가, 10년물(^TNX)·3개월물(^IRX) 금리, 애널리스트 EPS 추정 변화
- 갱신: GitHub Actions 30분마다 (`.github/workflows/update.yml`), 외부 알람은 `repository_dispatch`(type `update`) 또는 `workflow_dispatch`
- 검증: 같은 규칙을 지난 12년 주간 데이터에 적용한 결과를 일주일마다 `data/backtest.json`에 자동 저장
- 화면: `index.html` (GitHub Pages, main 브랜치 루트)
