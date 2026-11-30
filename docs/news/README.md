# News (ai_core.news)

Since the 2026-11 restructure the code lives in `ai_core/news` (forecasters in `ai_core/models/volcast`, the app in `ai_core/fusion/app.py`); data lives in `data/news/` (nlp.db, models, tessdata, reports, annotation csv); reference files in `config/`. Run the commands below from the repo root with `.venv/bin/python`; tests are in `tests/{news,models/volcast}`.

Financial-news NLP subsystem: news -> company -> target-specific passage -> sentiment -> point-in-time text features
for T+2/T+5 forecasting. Design/plan: `docs/`, spec of timestamps and features: `docs/temporal_spec.md`.
Usage rights of sources: `docs/source_terms.md` (not cleared for redistribution; research use, low rate, no sharing of article text).

```
.venv/bin/python -m pytest -q tests/news tests/models/volcast                              # tests
CLI="python -m ai_core.news.cli"
$CLI survey cafef 2026-07-01 2026-10-20 --out data/news/coverage_cafef.csv   # sitemap-only coverage
$CLI collect cafef 2026-10-01 2026-10-20 --symbols VCB FPT --limit 100  # polite fetch (1 req/s, robots.txt)
$CLI process --model lexicon                                       # link + passage + sentiment (placeholder model)
$CLI collect hose 2026-07-01 2026-10-26                            # issuer profit explanations (PDF, OCR'd)
$CLI annotate-sample --eval-after 2026-10-10 -n 100                # draw samples; stream by time
$CLI annotate-export data/news/pilot.csv --stream dev                   # label in a spreadsheet: column `label`
$CLI annotate-import data/news/pilot.csv --annotator me --guideline v0
$CLI train-baseline ; $CLI process --model baseline:data/news/models/baseline.joblib
$CLI train-baseline --val-frac 0.2 --version baseline-tfidf-lr-v1-cal --out data/news/models/baseline-cal.joblib
$CLI abstain --model baseline:data/news/models/baseline-cal.joblib --min-acc 0.85 --apply --apply-to baseline-tfidf-lr-v1
$CLI train-phobert --epochs 5 ; $CLI eval --model phobert:data/news/models/phobert-v1 --stream dev
$CLI snapshot --model baseline:... --mode backtest --symbols VCB FPT --start 2026-10-01 --end 2026-10-20
$CLI evidence VCB --model baseline:data/news/models/baseline.joblib      # per-article evidence JSON for the website
$CLI -v quotes --symbols VCB FPT   # SSI iBoard price next to live sentiment; stores a row in market_quote
jobs/live_update.sh             # collect today's news -> baseline + PhoBERT -> SSI quotes (Mon-Fri 9:00-15:15)
# cron, every 15 min:  */15 * * * * "<repo>/jobs/live_update.sh" >> "<repo>/logs/live.log" 2>&1
python -m ai_core.models.volcast.walk_forward                                 # 3-fold walk-forward: per-fold PhoBERT + forecaster (needs data/news/prices.csv)
python -m ai_core.models.volcast.fundamentals                                 # LNST % change parsed from the HOSE profit explanations
python -c "import pandas as pd, vnfinancialdata as vnf; pd.concat([vnf.load(e, s, start_year=2019) for e in ('HSX','HNX') for s in ('balance_sheet','cash_flow','income_statement')], ignore_index=True).to_parquet('data/news/bctc.parquet', index=False)"   # all BCTC 2019+ (2020 feeds 2021 growth; long format)
python -m ai_core.models.volcast.fundamentals --check                         # parsed full-year % vs audited BCTC (vnfinancialdata)
python -c "from ai_core.models.volcast.fundamentals import annual; print(annual(['VCB','FPT']))"   # yearly BCTC (vnfinancialdata, HF, public)
python -m ai_core.models.volcast.trial_forecast --fund ; python -m ai_core.models.volcast.walk_forward --skip-nlp --fund   # + earnings features
python -m ai_core.models.volcast.volcast train --test-end 2026-10-30 ; python -m ai_core.models.volcast.volcast predict   # T+2/T+5 volatility forecast (confidence-gated) -> tab "Dự báo biến động"
# --test-end 2026-10-30 keeps fold C frozen for the pre-registered comparisons (docs/model_report.md); without it fold C grows with new data
```

Model contract: any object with `.version` and `.predict(texts) -> [(p_pos, p_neu, p_neg)]`; swapping models changes
only `nlp_model_version`. Trial forecaster: `ai_core.news/forecast/trial_forecast.py` (needs an OHLCV CSV: date,symbol,close).
Word segmentation for PhoBERT uses the VnCoreNLP jar in `data/news/vncorenlp` (JRE only).
HOSE filings (`connectors/hose.py`): scanned PDFs are OCR'd with tesseract (`pdftoppm` + `tesseract`, Vietnamese
model in `data/news/tessdata/vie.traineddata`); only the explanation narrative is kept and scored for the title ticker.
Abstention: `abstain` picks the entropy threshold on dev validation (coverage vs accuracy); the production baseline is
trained on all dev labels, so calibrate a `--val-frac 0.2` twin and `--apply-to` the production version. Current
thresholds: baseline H > 0.888, PhoBERT H > 0.571, both ~73% coverage at 0.85 accuracy on kept.
Add `-v` / `-vv` to any command for fetch, link, passage and probability logs.
`quotes` logs one line per symbol - sentiment, abstain/weak share, matched price, move, move vs an equal-weight
market proxy - and is the monitoring view for sentiment against real prices. It measures CO-MOVEMENT, not accuracy:
the text features have no measured forecasting power (see `docs/news/model_report.md`). UI (retired, the cron no longer feeds it, see `docs/runtime.md`): `streamlit run ai_core/fusion/app.py`,
tabs "Theo mã CK", "Sentiment vs Giá SSI" and "Dự báo biến động".
Never tune on the `eval` stream.
