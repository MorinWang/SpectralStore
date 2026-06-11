from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from email.utils import parsedate_to_datetime
from pathlib import Path


EMAIL_RE = re.compile(r"<([^<>]+)>|([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build data/raw/enron_temporal_edges.csv from Enron emails.csv. "
            "Output schema: source,target,timestamp,weight (timestamp=YYYY-MM)."
        )
    )
    parser.add_argument(
        "--input",
        default="data/raw/enron/emails.csv",
        help="Path to Enron emails.csv.",
    )
    parser.add_argument(
        "--output",
        default="data/raw/enron_temporal_edges.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="For debugging: stop after N rows (0 means no limit).",
    )
    return parser.parse_args()


def extract_sender_from_file_path(path: str) -> str | None:
    # Example: allen-p/_sent_mail/1.
    if not path:
        return None
    root = path.split("/", 1)[0].strip().lower()
    return root or None


def parse_headers(message_text: str) -> dict[str, str]:
    headers: dict[str, str] = {}
    current_key: str | None = None
    for raw_line in message_text.splitlines():
        line = raw_line.rstrip("\r")
        if line == "":
            break
        if line[:1].isspace() and current_key:
            headers[current_key] = headers[current_key] + " " + line.strip()
            continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip().lower()
        value = value.strip()
        headers[key] = value
        current_key = key
    return headers


def extract_recipients(*fields: str) -> list[str]:
    recipients: list[str] = []
    for field in fields:
        if not field:
            continue
        chunks = re.split(r"[;,]", field)
        for chunk in chunks:
            token = chunk.strip()
            if not token:
                continue
            matches = EMAIL_RE.findall(token)
            if not matches:
                # fallback for plain names
                cleaned = " ".join(token.split()).lower()
                if cleaned:
                    recipients.append(cleaned)
                continue
            for a, b in matches:
                addr = (a or b).strip().lower()
                if addr:
                    recipients.append(addr)
    # unique preserve order
    out: list[str] = []
    seen: set[str] = set()
    for r in recipients:
        if r in seen:
            continue
        seen.add(r)
        out.append(r)
    return out


def month_from_date(date_text: str) -> str | None:
    if not date_text:
        return None
    try:
        dt = parsedate_to_datetime(date_text)
    except Exception:
        return None
    return f"{dt.year:04d}-{dt.month:02d}"


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    if not input_path.exists():
        raise FileNotFoundError(f"input file not found: {input_path}")

    csv.field_size_limit(1024 * 1024 * 1024)
    aggregate: dict[tuple[str, str, str], float] = defaultdict(float)

    raw_rows = 0
    kept_rows = 0
    with input_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            raw_rows += 1
            if args.max_rows > 0 and raw_rows > args.max_rows:
                break
            file_path = (row.get("file") or "").strip()
            message = row.get("message") or ""

            source = extract_sender_from_file_path(file_path)
            if not source:
                continue

            headers = parse_headers(message)
            month = month_from_date(headers.get("date", ""))
            if not month:
                continue

            recipients = extract_recipients(
                headers.get("to", ""),
                headers.get("cc", ""),
                headers.get("bcc", ""),
            )
            if not recipients:
                continue

            kept_rows += 1
            for target in recipients:
                aggregate[(source, target, month)] += 1.0

            if kept_rows % 10000 == 0:
                print(
                    f"[enron-build] raw_rows={raw_rows} kept_messages={kept_rows} "
                    f"aggregated_edges={len(aggregate)}"
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source", "target", "timestamp", "weight"])
        for (source, target, month), weight in sorted(aggregate.items()):
            writer.writerow([source, target, month, f"{weight:.6f}"])

    print(f"[enron-build] input={input_path}")
    print(f"[enron-build] output={output_path}")
    print(f"[enron-build] raw_rows={raw_rows}")
    print(f"[enron-build] kept_messages={kept_rows}")
    print(f"[enron-build] aggregated_rows={len(aggregate)}")


if __name__ == "__main__":
    main()
