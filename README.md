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

The API listens on `127.0.0.1:5000` by default.

## Project status and limitations

This is an educational, experimental service, not a production recommendation
engine. The Spring application, PostgreSQL and catalog data must be configured
separately. No real user history or pretrained model is published.

After changing the product catalog, stop the API, remove your local
`data/clusters.npy`, export fresh vectors, train again, and restart the API.
The catalog must stay identical between training and prediction; vector length
alone does not identify which products a model was trained on.

The service loads its model once at startup. Without training data it cannot
provide recommendations (the API returns 503). Training currently loads
existing clusters, so a clean rebuild requires removing the old model first.
Recommendation quality has not been evaluated on a separate test dataset.

Keep `.env`, virtual environments, generated models and user-history exports
private. Only load model files you created yourself: the legacy NumPy loader
uses pickle support. The Flask development server is for local use only.
