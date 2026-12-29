# Libraries
import pandas as pd
import requests
import numpy as np
from datetime import datetime
import ssl
import warnings
from bs4 import BeautifulSoup
from io import BytesIO
import logging
from urllib3.util.ssl_ import create_urllib3_context
import re
import os
import sys
import tempfile
from import_utils import ensure_datasets_dir, save_dataset
import concurrent.futures
from functools import lru_cache
import hashlib
from pathlib import Path
import time
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import zipfile

# Offline compatibility
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from offline_io import track_run, record_series  # noqa: E402
OFFLINE_ENABLED = True

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Suppress only the specific warning about unverified HTTPS requests
warnings.filterwarnings('ignore', message='Unverified HTTPS request')

# Suppress HTTPS verification warnings
requests.packages.urllib3.disable_warnings()

class TLSAdapter(HTTPAdapter):
    def init_poolmanager(self, *args, **kwargs):
        ctx = requests.packages.urllib3.util.ssl_.create_urllib3_context()
        ctx.check_hostname=True
        ctx.verify_mode = ssl.CERT_REQUIRED
        kwargs['ssl_context'] = ctx
        return super(TLSAdapter, self).init_poolmanager(*args, **kwargs)

def create_session():
    """Create a session with retry logic and connection pooling."""
    session = requests.Session()
    session.mount('https://', TLSAdapter())
    
    # Configure retry strategy
    retry_strategy = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[500, 502, 503, 504],
    )
    adapter = HTTPAdapter(max_retries=retry_strategy, pool_connections=10, pool_maxsize=10)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    
    return session

def download_and_extract_zip(url, temp_dir):
    """Download and extract zip file from URL."""
    try:
        session = create_session()
        response = session.get(url, verify=True)
        response.raise_for_status()
        
        # Save zip file
        zip_path = temp_dir / "fuel_production.zip"
        with open(zip_path, 'wb') as f:
            f.write(response.content)
        
        # Extract zip file
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(temp_dir)
        
        # Find the CSV file
        csv_files = list(temp_dir.glob('*.csv'))
        if not csv_files:
            raise FileNotFoundError("No CSV file found in zip archive")
        
        return csv_files[0]
    except Exception as e:
        logger.error(f"Error downloading or extracting zip file: {str(e)}")
        raise

def process_production_data(csv_path):
    """Process the production data from CSV file."""
    try:
        # Read CSV file
        production = pd.read_csv(csv_path, encoding='utf-8', decimal=',')
        logger.info(f"Columns in CSV: {production.columns.tolist()}")
        
        # Extract year and month from date column
        production['Year'] = production['Mês/Ano'].str[-4:]
        production['Month'] = production['Mês/Ano'].str[:2]
        production['Year'] = production['Year'].astype(int)
        production['Month'] = production['Month'].astype(int)
        production['Date'] = pd.to_datetime(dict(year=production.Year, month=production.Month, day=1))
        
        # Group by date and sum the processed volume
        production_by_date = production.groupby(['Date'])['Volume Processado  (m³/d)'].sum().reset_index()
        production_by_date.columns = ['Date', 'Total_Volume']
        
        return production_by_date
    except Exception as e:
        logger.error(f"Error processing production data: {str(e)}")
        raise

def run():
    """Entry point with Offline compatibility wrapper."""
    with track_run("br_fuel_production") as stats:
        # Create temporary directory
        temp_dir = Path(tempfile.mkdtemp())
        logger.info(f"Created temporary directory: {temp_dir}")

        try:
            url = 'https://www.gov.br/anp/pt-br/assuntos/producao-de-derivados-de-petroleo-e-processamento-de-gas-natural/pd/pb-derivados.zip'

            csv_path = download_and_extract_zip(url, temp_dir)
            logger.info(f"Downloaded and extracted data to: {csv_path}")

            production_data = process_production_data(csv_path)
            logger.info("Processed production data")

            datasets_dir = ensure_datasets_dir()
            output_path = datasets_dir / 'BR_BIOFUEL_PRODUCTION.csv'
            save_dataset(production_data, output_path, index=False)
            logger.info(f"Saved data to: {output_path}")

            # Compatibility conversion: (Date, Total_Volume) -> (date, value)
            df_db = (
                production_data.rename(columns={"Date": "date", "Total_Volume": "value"})
                .dropna(subset=["value"])
                [["date", "value"]]
            )
            df_db["date"] = pd.to_datetime(df_db["date"]).dt.date
            result = record_series(df_db, series_id="BR_BIOFUEL_PRODUCTION", run_id=stats["run_id"])
            stats["rows_written"] += result.rows_written
            stats["rows_added"]   += result.rows_added
            stats["rows_revised"] += result.rows_revised
            logger.info(
                f"BR_BIOFUEL_PRODUCTION compatibility hook: processed {result.rows_written}, "
                f"added {result.rows_added}, revised {result.rows_revised}"
            )
        finally:
            for f in temp_dir.glob('*'):
                try:
                    f.unlink()
                except Exception:
                    pass
            try:
                temp_dir.rmdir()
            except Exception:
                pass


def main():
    """Backwards-compatible alias for run()."""
    return run()


if __name__ == "__main__":
    run()
