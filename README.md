# Shop App Recommendation System

Flask service that uses ART-1 clustering to recommend products from viewing history.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `USER_VIEWS_PATH` in `.env` to the local Spring export file, for example:

```text
USER_VIEWS_PATH=/path/to/shop_app/data/user_views.json
```

## Train and run

1. Start the Spring application and export user vectors through `POST /recommendation/export-user-vectors` as an administrator.
2. Train the model: `python learn.py`.
3. Start the local API: `python app.py`.

The API listens on `127.0.0.1:5000` by default. Retrain the model after the product catalog changes.
