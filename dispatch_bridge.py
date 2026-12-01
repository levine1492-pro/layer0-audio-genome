#!/usr/bin/env python3
"""Bridge universal signal-dispatcher repository_dispatch payload directly into run_pipeline.process_entry."""
import json
import os
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

from run_pipeline import process_entry

REPO_ROOT = Path(__file__).resolve().parent
DL_UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"


def download_staged(url: str, filename: str, dest_dir: Path) -> Path:
    safe_name = Path(filename or "staged_audio.bin").name
    dest = dest_dir / safe_name
    req = urllib.request.Request(url, headers={"User-Agent": DL_UA, "Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as f:
            shutil.copyfileobj(resp, f)
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        raise RuntimeError(f"Stage download HTTP {e.code}: {body or e.reason}") from e
    return dest


def main():
    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if not event_path or not Path(event_path).exists():
        print("No GITHUB_EVENT_PATH found.", file=sys.stderr, flush=True)
        sys.exit(1)

    event = json.loads(Path(event_path).read_text(encoding="utf-8"))
    payload = event.get("client_payload") or {}
    items = payload.get("items") or []
    params = payload.get("params") or {}

    if not items:
        print("Empty dispatch items[]. Nothing to run.", flush=True)
        return

    use_demucs = not bool(params.get("fast", False))
    force = bool(params.get("force", False))

    staged_keys = []
    succeeded = 0
    failed = 0
    tmp_dir = Path(tempfile.mkdtemp(prefix="dispatch_stage_"))

    try:
        for idx, item in enumerate(items):
            url = (item.get("source_url") or "").strip()
            if not url:
                continue
            if item.get("staged_key"):
                staged_keys.append(item["staged_key"])

            meta = item.get("meta") or {}
            orig_filename = item.get("filename") or ""
            default_title = Path(orig_filename).stem
            title = (meta.get("title") or default_title).strip()
            seed_id = (meta.get("seed_id") or "").strip()
            role = (meta.get("role") or "").strip()
            raw_tags = (meta.get("tags") or "").strip()

            tags_parts = [f"role:{role}"] if role and role != "standalone" else []
            if raw_tags:
                tags_parts.append(raw_tags)

            try:
                source_ref = url
                if item.get("kind") == "staged_file" or "/stage/uploads/" in url:
                    print(f">>> Downloading staged file: {orig_filename or url}", flush=True)
                    local_path = download_staged(url, orig_filename or f"track_{idx}.bin", tmp_dir)
                    source_ref = str(local_path)

                entry = {
                    "source": source_ref,
                    "title": title,
                    "seed_id": seed_id,
                    "tags": ", ".join(tags_parts),
                    "notes": (meta.get("notes") or "").strip(),
                }
                process_entry(entry, REPO_ROOT, use_demucs=use_demucs, force=force)
                succeeded += 1
            except Exception as exc:
                failed += 1
                print(f"[ERROR] Dispatched item failed ({orig_filename or url}): {exc}", file=sys.stderr, flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        cb_url = payload.get("callback_url")
        cb_token = os.environ.get("DISPATCHER_TOKEN")
        if cb_url and cb_token and staged_keys:
            try:
                req = urllib.request.Request(
                    cb_url,
                    data=json.dumps({"job_id": payload.get("job_id"), "staged_keys": staged_keys}).encode(),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {cb_token}",
                        "User-Agent": DL_UA,
                    },
                    method="POST",
                )
                urllib.request.urlopen(req, timeout=15)
                print(f"Purged {len(staged_keys)} staged R2 object(s) via callback.", flush=True)
            except Exception as exc:
                print(f"Callback purge skipped ({exc}); R2 24h lifecycle will clean up.", flush=True)

    print(f"Dispatch complete: {succeeded} succeeded, {failed} failed.", flush=True)
    if succeeded == 0 and failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
