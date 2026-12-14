
name: PK BOT V9 SMART BACKTEST

on:
  workflow_dispatch:

permissions:
  contents: read

jobs:
  backtest:
    runs-on: ubuntu-latest
    timeout-minutes: 30

    steps:
      - name: Checkout Repository
        uses: actions/checkout@v4

      - name: Setup Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install Dependencies
        run: |
          python -m pip install --upgrade pip
          pip install pandas numpy yfinance

      - name: Validate Python Code
        run: |
          python -m py_compile pk_v9_backtest.py

      - name: Run Smart Backtest
        run: |
          python pk_v9_backtest.py

      - name: Upload Backtest Results
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: PK-V9-SMART-BACKTEST-RESULTS
          path: |
            pk_v9_backtest_trades.csv
            pk_v9_backtest_summary.csv
          if-no-files-found: warn
