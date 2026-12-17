import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")

DATA_DIR = Path(os.getenv("RECOMMENDER_DATA_DIR", PROJECT_DIR / "data")).expanduser()
CLUSTERS_PATH = DATA_DIR / "clusters.npy"
HOST = os.getenv("RECOMMENDER_HOST", "127.0.0.1")
PORT = int(os.getenv("RECOMMENDER_PORT", "5000"))


def get_user_views_path() -> Path:
    value = os.getenv("USER_VIEWS_PATH")
    if not value:
        raise RuntimeError("Set USER_VIEWS_PATH in .env before training the model.")
    return Path(value).expanduser()
