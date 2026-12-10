"""Acquire and validate the official 2023 SHED public-use CSV."""

import csv
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

URL = (
    "https://www.federalreserve.gov/consumerscommunities/files/"
    "SHED_public_use_data_2023_(CSV).zip"
)
ROOT = Path(__file__).resolve().parents[1]
EXPECTED_ROWS = 11_400
EXPECTED_COLUMNS = 593
REQUIRED_COLUMNS = {"shedid", "weight", "BNPL1", "BNPL3"}


def validate(path):
    """Fail clearly if the local input is not the expected public release."""
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"Data file is empty: {path}")
        rows = sum(1 for _ in reader)
    missing = REQUIRED_COLUMNS.difference(header)
    if rows != EXPECTED_ROWS or len(header) != EXPECTED_COLUMNS or missing:
        raise ValueError(
            "Unexpected SHED file: "
            f"found {rows:,} rows and {len(header):,} columns; "
            f"missing required fields: {sorted(missing)}. "
            f"Expected the 2023 public-use release with {EXPECTED_ROWS:,} rows "
            f"and {EXPECTED_COLUMNS:,} columns."
        )
    print(
        f"Validated official 2023 SHED public-use data: "
        f"{rows:,} respondents, {len(header):,} variables."
    )
    return rows, len(header)


def download(root=ROOT):
    destination = root / "data/public2023.csv"
    if destination.exists():
        print(f"Using existing data: {destination}")
        validate(destination)
        return destination
    request = Request(
        URL,
        headers={"User-Agent": "ECON481-BNPL-replication/1.0 (public data download)"},
    )
    with urlopen(request, timeout=120) as response:
        payload = response.read()
    with ZipFile(BytesIO(payload)) as archive:
        matches = [
            p for p in archive.namelist() if Path(p).name.lower() == "public2023.csv"
        ]
        if len(matches) != 1:
            raise ValueError(
                "Official archive does not contain a unique public2023.csv"
            )
        csv_data = archive.read(matches[0])
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects an input added while the download was running.
    with destination.open("xb") as output:
        output.write(csv_data)
    print(f"Downloaded {destination}")
    validate(destination)
    return destination


if __name__ == "__main__":
    download()
