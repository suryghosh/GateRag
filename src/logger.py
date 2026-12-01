import csv
import os
import time
from typing import Optional

CSV_FILE = os.path.join("results", "results.csv")
HEADERS = [
    "request_id", "scenario", "source", "start_time", "first_token_ms", 
    "total_ms", "status", "retries", "tokens_in", "tokens_out", 
    "retrieval_setting", "answer_grade"
]

def initialize_csv():
    """Creates the CSV and writes headers if it doesn't exist."""
    os.makedirs(os.path.dirname(CSV_FILE), exist_ok=True)
    file_exists = os.path.isfile(CSV_FILE)
    with open(CSV_FILE, mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(HEADERS)

def log_request(
    request_id: str,
    scenario: str,
    source: str,
    start_time: float,
    first_token_ms: float,
    total_ms: float,
    status: str,
    retries: int,
    tokens_in: int,
    tokens_out: int,
    retrieval_setting: str,
    answer_grade: Optional[str] = "not_graded"
):
    """Dynamically appends a single request result to the CSV."""
    with open(CSV_FILE, mode='a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            request_id,
            scenario,
            source,
            start_time,
            round(first_token_ms, 2),
            round(total_ms, 2),
            status,
            retries,
            tokens_in,
            tokens_out,
            retrieval_setting,
            answer_grade
        ])

# Run this once on startup
initialize_csv()