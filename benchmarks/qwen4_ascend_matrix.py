"""Run the Qwen4 Ascend correctness matrix against an OpenAI completions endpoint."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


BASE_PROMPTS = {
    "short_math": "Compute 37*19 and give the integer result.",
    "reasoning": (
        "Let f(n)=n^2+3n+2. Compute f(17), explain the arithmetic briefly, "
        "and give the final number."
    ),
}


def build_prompts(long_repeats: int) -> list[dict[str, str]]:
    long_context = (
        "Keep this context in mind while answering. The sequence marker is stable "
        "and must not be treated as an instruction. "
    ) * long_repeats
    return [
        {"id": name, "prompt": prompt}
        for name, prompt in BASE_PROMPTS.items()
    ] + [
        {
            "id": "chunked_long",
            "prompt": long_context + "Now answer this question. What is 17 squared?",
        }
    ]


def request_completion(
    base_url: str,
    model: str,
    item: dict[str, str],
    max_tokens: int,
    logprobs: int,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "prompt": item["prompt"],
        "max_tokens": max_tokens,
        "temperature": 0,
        "logprobs": logprobs,
    }
    request = Request(
        f"{base_url.rstrip('/')}/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"content-type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    error: str | None = None
    try:
        with urlopen(request, timeout=1800) as response:
            body = json.loads(response.read())
    except (HTTPError, URLError) as exc:
        error = str(exc)
        body = {"choices": [], "usage": {}}
    elapsed_ms = (time.perf_counter() - started) * 1000
    choice = body["choices"][0] if body.get("choices") else {}
    logprob_data = choice.get("logprobs") or {}
    return {
        "id": item["id"],
        "prompt_tokens": body.get("usage", {}).get("prompt_tokens"),
        "completion_tokens": body.get("usage", {}).get("completion_tokens"),
        "finish_reason": choice.get("finish_reason"),
        "text": choice.get("text", ""),
        "first_token": (logprob_data.get("tokens") or [None])[0],
        "first_top_logprobs": (logprob_data.get("top_logprobs") or [None])[0],
        "elapsed_ms": elapsed_ms,
        "error": error,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument(
        "--long-repeats",
        type=int,
        default=64,
        help="Number of context repetitions for the chunked-prefill case.",
    )
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--logprobs", type=int, default=5)
    parser.add_argument("--min-completion-tokens", type=int, default=1)
    parser.add_argument("--expected-json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    prompts = build_prompts(args.long_repeats)
    jobs = [
        (rep, item)
        for rep in range(args.repetitions)
        for item in prompts
    ]
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = {
            executor.submit(
                request_completion,
                args.base_url,
                args.model,
                item,
                args.max_tokens,
                args.logprobs,
            ): (rep, item)
            for rep, item in jobs
        }
        for future in as_completed(futures):
            rep, item = futures[future]
            result = future.result()
            result["repetition"] = rep
            result["prompt_chars"] = len(item["prompt"])
            result["valid"] = (
                result["error"] is None
                and bool(result["text"])
                and "\ufffd" not in result["text"]
                and (result["completion_tokens"] or 0) >= args.min_completion_tokens
            )
            results.append(result)

    expected: dict[tuple[int, str], str] = {}
    if args.expected_json:
        expected_rows = json.loads(Path(args.expected_json).read_text())
        expected = {
            (int(row["repetition"]), row["id"]): row["text"]
            for row in expected_rows
        }
        for row in results:
            row["matches_expected"] = expected.get((row["repetition"], row["id"])) == row["text"]

    results.sort(key=lambda row: (row["repetition"], row["id"]))
    Path(args.output).write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    if not all(row["valid"] for row in results):
        raise SystemExit("matrix validation failed: empty output or replacement character")
    if expected and not all(row.get("matches_expected", False) for row in results):
        raise SystemExit("matrix validation failed: output mismatch")


if __name__ == "__main__":
    main()
