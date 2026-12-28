"""Archive raw opens for independent lot-size checks in two cohorts."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from functools import partial

from download_fundamental_inputs import (END, HOLDOUT_CODES, HOLDOUT_CONVERSION, LARGE_CODES, MID_CODES, ROOT,
                                         archive_holdout_quote, codes, manifest)


CACHE = ROOT / "data/raw/lot_quotes"
SAMPLES = {
    "large_2023": (LARGE_CODES, date(2023, 1, 1), date(2023, 12, 31)),
    "large_2024": (LARGE_CODES, date(2024, 1, 1), date(2024, 12, 31)),
    "large_2025": (LARGE_CODES, date(2025, 1, 1), date(2025, 12, 31)),
    "mid_2026": (MID_CODES, date(2026, 1, 1), END),
    "mid_2025": (MID_CODES, date(2025, 1, 1), date(2025, 12, 31)),
    "third_2025": (HOLDOUT_CODES, date(2025, 1, 1), date(2025, 12, 31)),
}


def download(sample):
    source, start, end = SAMPLES[sample]
    cache = CACHE / sample
    cache.mkdir(parents=True, exist_ok=True)
    members = codes(source)
    if source == HOLDOUT_CODES:
        members.remove(HOLDOUT_CONVERSION["from"])
        members.append(HOLDOUT_CONVERSION["to"])
    symbols = [("sh." if code.startswith("6") else "sz.") + code for code in members]
    tasks = [(symbol, "raw", start, end) for symbol in symbols]
    with ProcessPoolExecutor(max_workers=2) as executor:
        paths = list(executor.map(partial(archive_holdout_quote, cache=cache), tasks))
    manifest(cache, paths)
    print(f"{sample}: {len(paths)} validated raw files", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=SAMPLES)
    download(parser.parse_args().sample)
