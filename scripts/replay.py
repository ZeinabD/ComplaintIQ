"""Send complaints to the running API, one request per row, for the monitoring demo.

Normal traffic (shuffled training rows of the champion's dataset version):
    python scripts/replay.py --dataset-version v1 --split train --shuffle --limit 500

Newer data (the chronological holdout, from 17 November 2020):
    python scripts/replay.py --dataset-version v1 --split holdout --rate 5

Synthetic stress test (cut every complaint to its first 8 words):
    python scripts/replay.py --dataset-version v1 --split train --truncate-words 8 --rate 5

Requests the API rejects (a missing field, status 422):
    python scripts/replay.py --dataset-version v1 --limit 20 --broken

Complaint text is only sent to the API, never printed.
"""

import argparse
import json
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from pathlib import Path

import pandas as pd

ID, TEXT = "Complaint ID", "Consumer complaint narrative"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--dataset-version", required=True, help="v1 or v2")
parser.add_argument("--split", default="train", choices=["train", "validation", "holdout"])
parser.add_argument("--url", default="http://localhost:8000/predict")
parser.add_argument("--rate", type=float, default=20, help="requests per second")
parser.add_argument("--limit", type=int, default=1000, help="number of rows to send")
parser.add_argument("--shuffle", action="store_true", help="send the rows in random order")
parser.add_argument("--truncate-words", type=int, default=0, help="keep only the first N words")
parser.add_argument("--broken", action="store_true", help="send a body without the text field")
parser.add_argument("--data-dir", default="data")
args = parser.parse_args()

data_dir = Path(args.data_dir)
ids = set(pd.read_csv(data_dir / "splits" / f"product_{args.split}_ids.csv")[ID])
frame = pd.read_csv(
    data_dir / "processed" / f"complaints_{args.dataset_version}.csv", usecols=[ID, TEXT]
)
frame = frame[frame[ID].isin(ids)].dropna(subset=[TEXT])
if args.shuffle:
    frame = frame.sample(frac=1)
frame = frame.head(args.limit)

statuses = Counter()
for text in frame[TEXT]:
    text = str(text)
    if args.truncate_words:
        text = " ".join(text.split()[: args.truncate_words])
    body = {"wrong": "field"} if args.broken else {"text": text[:10000]}
    request = urllib.request.Request(
        args.url,
        data=json.dumps(body).encode(),
        method="POST",
        headers={"Content-Type": "application/json", "X-Request-ID": uuid.uuid4().hex[:12]},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            statuses[response.status] += 1
    except urllib.error.HTTPError as error:
        statuses[error.code] += 1
    except urllib.error.URLError:
        statuses["unreachable"] += 1
    time.sleep(1 / args.rate)

print("Responses by status:", dict(statuses))
