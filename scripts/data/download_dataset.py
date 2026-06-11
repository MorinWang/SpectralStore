"""Download datasets used by SpectralStore experiments."""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path


DATASETS = {
    "bitcoin_otc": {
        "url": "https://snap.stanford.edu/data/soc-sign-bitcoinotc.csv.gz",
        "path": Path("data/raw/soc-sign-bitcoinotc.csv.gz"),
    },
    "bitcoin_alpha": {
        "url": "https://snap.stanford.edu/data/soc-sign-bitcoinalpha.csv.gz",
        "path": Path("data/raw/soc-sign-bitcoinalpha.csv.gz"),
    },
}

USER_AGENT = "SpectralStore/0.1 dataset downloader"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=sorted(DATASETS))
    args = parser.parse_args()

    spec = DATASETS[args.dataset]
    output_path = spec["path"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        print(f"Already downloaded: {output_path}")
        return

    print(f"Downloading {spec['url']} -> {output_path}")
    download_with_retries(spec["url"], output_path)
    print(f"Done: {output_path}")


def download_with_retries(url: str, output_path: Path, *, attempts: int = 3) -> None:
    partial = output_path.with_suffix(output_path.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=60) as response:
                with partial.open("wb") as handle:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
            partial.replace(output_path)
            return
        except Exception as exc:  # noqa: BLE001 - report final downloader failure.
            last_error = exc
            if partial.exists():
                partial.unlink()
            print(f"Attempt {attempt}/{attempts} failed: {type(exc).__name__}: {exc}")
    assert last_error is not None
    raise last_error


if __name__ == "__main__":
    main()
