"""Terminal SSE client for chatting with a triaged incident live.

Usage:
    .venv/bin/python scripts/chat_client.py --incident INC-101 --question "Why didn't locks prevent this?"
"""

import argparse
import json

import httpx


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream live SSE copilot answers from FastAPI.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="FastAPI server base URL.")
    parser.add_argument("--incident", required=True, help="Persisted incident ID.")
    parser.add_argument("--question", required=True, help="Follow-up debugging question.")
    args = parser.parse_args()

    endpoint = f"{args.url.rstrip('/')}/incidents/{args.incident}/chat"
    with httpx.stream("POST", endpoint, json={"question": args.question}, timeout=60.0) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line.startswith("data: "):
                continue
            payload = json.loads(line.removeprefix("data: "))
            if "token" in payload:
                print(payload["token"], end="", flush=True)
            elif payload.get("done"):
                print(f"\n\nCitations: {payload.get('citations', [])}")
            elif "error" in payload:
                print(f"\n[Stream error] {payload['error']}")


if __name__ == "__main__":
    main()
