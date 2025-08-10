import os
import zipfile
import io
import pandas as pd
import requests
from .schema import UciDiabetesSchema
from ..utils.paths import RAW_DIR

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/296/diabetes+130+us+hospitals+for+years+1999+2008.zip"


def download_uci_diabetes(force: bool = False) -> str:
    """Download UCI diabetes readmission dataset to RAW_DIR and return CSV path.
    The archive contains multiple CSV files; we use 'diabetic_data.csv'.
    """
    target_csv = os.path.join(RAW_DIR, "diabetic_data.csv")
    if os.path.exists(target_csv) and not force:
        return target_csv

    resp = requests.get(UCI_ZIP_URL, timeout=60)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        members = zf.namelist()
        candidates = [m for m in members if m.lower().endswith("diabetic_data.csv")]
        if not candidates:
            # fallback: extract all and find
            zf.extractall(RAW_DIR)
        else:
            zf.extract(candidates[0], RAW_DIR)

    # Some zips contain nested folder
    for root, _, files in os.walk(RAW_DIR):
        for fn in files:
            if fn.lower() == "diabetic_data.csv":
                src = os.path.join(root, fn)
                if src != target_csv:
                    os.replace(src, target_csv)
                return target_csv

    raise FileNotFoundError("diabetic_data.csv not found after extraction")