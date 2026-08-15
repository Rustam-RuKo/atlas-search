"""Build a reproducible English/Russian/Uzbek public Wikipedia search corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError

DATASET = "wikimedia/wikipedia"
SNAPSHOT = "20231101"
LANGUAGES = {"en": "English", "ru": "Russian", "uz": "Uzbek"}
ROWS_ENDPOINT = "https://datasets-server.huggingface.co/rows"


def fetch_batch(language: str, offset: int, length: int, retries: int = 5) -> list[dict]:
    parameters = urllib.parse.urlencode(
        {
            "dataset": DATASET,
            "config": f"{SNAPSHOT}.{language}",
            "split": "train",
            "offset": offset,
            "length": length,
        }
    )
    request = urllib.request.Request(
        f"{ROWS_ENDPOINT}?{parameters}",
        headers={"User-Agent": "AtlasSearch/2.0 public-corpus-builder"},
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                return json.load(response)["rows"]
        except HTTPError as error:
            if attempt + 1 == retries:
                raise
            retry_after = int(error.headers.get("Retry-After", "30"))
            time.sleep(retry_after if error.code == 429 else 2**attempt)
        except Exception:
            if attempt + 1 == retries:
                raise
            time.sleep(2**attempt)
    return []


def convert(language: str, item: dict, description_chars: int) -> dict:
    row = item["row"]
    language_number = tuple(LANGUAGES).index(language) + 1
    return {
        "id": language_number * 1_000_000_000 + int(item["row_idx"]),
        "university": "Wikipedia",
        "program": row["title"],
        "description": row["text"][:description_chars],
        "city": "Global",
        "language": LANGUAGES[language],
        "degree": "Reference",
        "tuition_usd": None,
        "scholarship_available": False,
        "university_type": "Public Knowledge",
        "source_url": row["url"],
        "source_id": row["id"],
    }


def build(output: Path, per_language: int, workers: int, description_chars: int) -> None:
    if per_language < 1:
        raise ValueError("per_language must be positive")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".part")
    batch_directory = output.with_suffix(".batches")
    batch_directory.mkdir(exist_ok=True)
    requests = [
        (language, offset, min(100, per_language - offset))
        for language in LANGUAGES
        for offset in range(0, per_language, 100)
    ]
    pending = [
        request
        for request in requests
        if not (batch_directory / f"{request[0]}-{request[1]:08}.json").exists()
    ]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(fetch_batch, language, offset, length): (language, offset)
            for language, offset, length in pending
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            key = futures.pop(future)
            language, _ = key
            documents = [
                convert(language, item, description_chars) for item in future.result()
            ]
            batch_path = batch_directory / f"{language}-{key[1]:08}.json"
            batch_path.write_text(
                json.dumps(documents, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
            if completed % 25 == 0 or completed == len(futures):
                total = len(requests) - len(pending) + completed
                print(f"downloaded {total}/{len(requests)} batches", flush=True)

    written = 0
    with temporary.open("w", encoding="utf-8") as file:
        for language in LANGUAGES:
            for offset in range(0, per_language, 100):
                batch_path = batch_directory / f"{language}-{offset:08}.json"
                for document in json.loads(batch_path.read_text(encoding="utf-8")):
                    if document["program"] and document["description"]:
                        file.write(json.dumps(document, ensure_ascii=False, separators=(",", ":")))
                        file.write("\n")
                        written += 1
    temporary.replace(output)
    shutil.rmtree(batch_directory)
    digest = hashlib.sha256()
    with output.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    manifest = {
        "dataset": DATASET,
        "snapshot": SNAPSHOT,
        "license": ["CC BY-SA 3.0", "GFDL"],
        "languages": list(LANGUAGES),
        "requested_per_language": per_language,
        "documents": written,
        "description_chars": description_chars,
        "output": output.name,
        "sha256": digest.hexdigest(),
    }
    output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {written:,} documents to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/public/wikipedia-60000.jsonl"))
    parser.add_argument("--per-language", type=int, default=20_000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--description-chars", type=int, default=2_000)
    arguments = parser.parse_args()
    build(arguments.output, arguments.per_language, arguments.workers, arguments.description_chars)
