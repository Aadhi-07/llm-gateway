"""Check whether an OpenAI-compatible provider returns stream usage chunks.

Usage:
    .venv/bin/python scripts/check_stream_usage.py
    .venv/bin/python scripts/check_stream_usage.py --model gemini-3.5-flash-lite
"""

import argparse
import json
from pathlib import Path
import sys

# Python puts scripts/ at sys.path[0], so add the repo root for `app` imports.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx

from app.config import settings


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify upstream stream_options.include_usage behavior"
    )
    parser.add_argument("--model", default=settings.default_model)
    parser.add_argument("--base-url", default=settings.gemini_base_url)
    args = parser.parse_args()

    url = f"{args.base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.gemini_api_key.get_secret_value()}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": "Say ok in one word."}],
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    chunk_count = 0
    saw_usage = None

    with httpx.Client(timeout=30.0) as client:
        with client.stream("POST", url, headers=headers, json=payload) as resp:
            if resp.status_code != 200:
                print(f"Upstream returned HTTP {resp.status_code}", file=sys.stderr)
                return 1
            for line in resp.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk_count += 1
                parsed = json.loads(data)
                if isinstance(parsed, dict) and parsed.get("usage"):
                    saw_usage = parsed["usage"]

    print(f"Received {chunk_count} SSE chunks from {url}")
    if saw_usage:
        print(f"Usage chunk arrived: {saw_usage}")
        return 0
    print("No usage chunk arrived; gateway will fall back to ceil(chars / 4) estimates.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
