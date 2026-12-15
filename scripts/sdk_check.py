"""Manual compatibility check using the official OpenAI Python SDK.

Usage:
    python scripts/sdk_check.py --model gemini-3.5-flash-lite
    MODEL=gemini-3.5-flash-lite python scripts/sdk_check.py
"""

import argparse
import os
from pathlib import Path
import sys

# Python puts scripts/ at sys.path[0], so add the repo root for `app` imports.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openai import OpenAI


def main() -> int:
    parser = argparse.ArgumentParser(description="Test gateway with OpenAI SDK")
    parser.add_argument(
        "--model",
        default=os.environ.get("MODEL")
        or os.environ.get("DEFAULT_MODEL")
        or "gemini-3.5-flash-lite",
        help="Model name to pass to the gateway",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("GATEWAY_BASE_URL", "http://127.0.0.1:8000/v1"),
        help="Gateway OpenAI-compatible base URL",
    )
    args = parser.parse_args()

    # The gateway handles real upstream credentials; the client only needs a dummy key.
    client = OpenAI(base_url=args.base_url, api_key="dummy-gateway-key")

    print(f"=== Non-streaming ({args.model}) ===")
    response = client.chat.completions.create(
        model=args.model,
        messages=[{"role": "user", "content": "Say hello in five words."}],
        stream=False,
    )
    print(response.choices[0].message.content)

    print(f"\n=== Streaming ({args.model}) ===")
    stream = client.chat.completions.create(
        model=args.model,
        messages=[{"role": "user", "content": "Count from 1 to 5 separated by spaces."}],
        stream=True,
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
