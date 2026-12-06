from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
MAX_IMAGE_BYTES = 20 * 1024 * 1024

PROVIDER_DEFAULTS = {
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "api_key_env": "GEMINI_API_KEY",
    },
    "anthropic": {
        "base_url": "https://api.anthropic.com/v1",
        "api_key_env": "ANTHROPIC_API_KEY",
    },
}


def read_prompt(args: argparse.Namespace) -> str:
    if args.prompt and args.prompt_file:
        raise ValueError("--prompt and --prompt-file are mutually exclusive")
    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8-sig").strip()
    else:
        prompt = (args.prompt or "").strip()
    if not prompt:
        raise ValueError("a non-empty prompt is required")
    return prompt


def mime_type(path: Path) -> str:
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }[path.suffix.lower()]


def image_payload(path: Path) -> tuple[str, str]:
    size = path.stat().st_size
    if size <= 0:
        raise ValueError(f"empty image: {path}")
    if size > MAX_IMAGE_BYTES:
        raise ValueError(f"image exceeds 20 MB: {path}")
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return mime_type(path), data


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_api_key(provider: str) -> str:
    env_name = PROVIDER_DEFAULTS[provider]["api_key_env"]
    key = os.getenv(env_name, "").strip()
    if not key and provider == "gemini":
        key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not key:
        raise ValueError(f"missing API key environment variable: {env_name}")
    return key


def response_error(response: requests.Response) -> str:
    try:
        body = response.json()
        if isinstance(body, dict):
            error = body.get("error", body)
            if isinstance(error, dict) and error.get("message"):
                return str(error["message"])
            return json.dumps(body, ensure_ascii=False)[:4000]
    except Exception:
        pass
    return response.text[:4000]


def post_json(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    *,
    timeout: float,
    retries: int,
) -> dict[str, Any]:
    last_error = ""
    retry_statuses = {408, 409, 425, 429, 500, 502, 503, 504}
    for attempt in range(1, retries + 1):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if response.status_code in retry_statuses and attempt < retries:
                delay = min(30, 5 * 2 ** (attempt - 1))
                print(
                    f"HTTP {response.status_code}; retrying in {delay}s "
                    f"({attempt}/{retries})",
                    file=sys.stderr,
                )
                time.sleep(delay)
                continue
            if not response.ok:
                raise RuntimeError(
                    f"official API returned HTTP {response.status_code}: "
                    f"{response_error(response)}"
                )
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt >= retries:
                break
            delay = min(30, 5 * 2 ** (attempt - 1))
            print(
                f"{last_error}; retrying in {delay}s ({attempt}/{retries})",
                file=sys.stderr,
            )
            time.sleep(delay)
    raise RuntimeError(f"request failed after {retries} attempts: {last_error}")


def extract_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        return "\n".join(parts)
    return ""


def call_openai(
    model: str,
    image_path: Path,
    prompt: str,
    system: str,
    base_url: str,
    api_key: str,
    *,
    temperature: float,
    max_tokens: int,
    timeout: float,
    retries: int,
) -> str:
    mime, data = image_payload(image_path)
    messages: list[dict[str, Any]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{data}", "detail": "auto"},
                },
            ],
        }
    )
    result = post_json(
        f"{base_url.rstrip('/')}/chat/completions",
        {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
        timeout=timeout,
        retries=retries,
    )
    choices = result.get("choices") or []
    if not choices:
        raise RuntimeError(f"response has no choices: {result}")
    text = extract_text(choices[0].get("message", {}).get("content"))
    if not text.strip():
        raise RuntimeError(f"empty response text: {result}")
    return text.strip()


def call_gemini(
    model: str,
    image_path: Path,
    prompt: str,
    system: str,
    base_url: str,
    api_key: str,
    *,
    temperature: float,
    max_tokens: int,
    timeout: float,
    retries: int,
) -> str:
    mime, data = image_payload(image_path)
    payload: dict[str, Any] = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": prompt},
                    {"inlineData": {"mimeType": mime, "data": data}},
                ],
            }
        ],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        },
    }
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}
    result = post_json(
        f"{base_url.rstrip('/')}/models/{quote(model, safe='')}:generateContent",
        {"x-goog-api-key": api_key, "Content-Type": "application/json"},
        payload,
        timeout=timeout,
        retries=retries,
    )
    candidates = result.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"response has no candidates: {result}")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "\n".join(
        str(part.get("text", ""))
        for part in parts
        if isinstance(part, dict) and not part.get("thought")
    ).strip()
    if not text:
        raise RuntimeError(f"empty response text: {result}")
    return text


def call_anthropic(
    model: str,
    image_path: Path,
    prompt: str,
    system: str,
    base_url: str,
    api_key: str,
    *,
    temperature: float,
    max_tokens: int,
    timeout: float,
    retries: int,
) -> str:
    mime, data = image_payload(image_path)
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": mime,
                            "data": data,
                        },
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }
    if system:
        payload["system"] = system
    result = post_json(
        f"{base_url.rstrip('/')}/messages",
        {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        },
        payload,
        timeout=timeout,
        retries=retries,
    )
    text = extract_text(result.get("content"))
    if not text.strip():
        raise RuntimeError(f"empty response text: {result}")
    return text.strip()


CALLERS = {
    "openai": call_openai,
    "gemini": call_gemini,
    "anthropic": call_anthropic,
}


def completed_keys(output_path: Path) -> set[str]:
    completed: set[str] = set()
    if not output_path.is_file():
        return completed
    for line in output_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("image_sha256") and record.get("provider") and record.get("model"):
            completed.add(
                f"{record['provider']}|{record['model']}|"
                f"{record.get('image')}|{record['image_sha256']}"
            )
    return completed


def append_record(output_path: Path, record: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
        handle.write("\n")


def build_parser(default_provider: str | None = None, default_model: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Official multimodal API batch runner")
    parser.add_argument("--provider", choices=sorted(PROVIDER_DEFAULTS), default=default_provider)
    parser.add_argument("--model", default=default_model)
    parser.add_argument("--images-folder", required=True)
    parser.add_argument("--prompt")
    parser.add_argument("--prompt-file")
    parser.add_argument("--system", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--base-url", default="")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(
    argv: list[str] | None = None,
    *,
    default_provider: str | None = None,
    default_model: str | None = None,
) -> int:
    parser = build_parser(default_provider, default_model)
    args = parser.parse_args(argv)
    if not args.provider:
        parser.error("--provider is required")
    if not args.model:
        parser.error("--model is required")

    try:
        prompt = read_prompt(args)
    except Exception as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 1

    images_dir = Path(args.images_folder).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    images = sorted(
        (
            path
            for path in images_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.name.lower(),
    )
    if args.dry_run:
        print(f"provider={args.provider}")
        print(f"model={args.model}")
        print(f"images_folder_configured={images_dir.is_dir()}")
        print(f"image_count={len(images)}")
        print(f"first_image={images[0].name if images else ''}")
        print("dry-run completed; API was not called.")
        return 0
    if not images:
        print("No supported images were found in the configured directory.", file=sys.stderr)
        return 1

    defaults = PROVIDER_DEFAULTS[args.provider]
    base_url = args.base_url.strip() or defaults["base_url"]
    try:
        api_key = get_api_key(args.provider)
    except Exception as exc:
        print(f"API key error: {exc}", file=sys.stderr)
        return 1

    completed = completed_keys(output_path)
    failed = 0
    for index, image_path in enumerate(images, start=1):
        print(f"[{index}/{len(images)}] {image_path.name}")
        digest = sha256_file(image_path)
        key = f"{args.provider}|{args.model}|{image_path.name}|{digest}"
        if key in completed:
            print("  already completed; skipped")
            continue
        try:
            text = CALLERS[args.provider](
                args.model,
                image_path,
                prompt,
                args.system.strip(),
                base_url,
                api_key,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                retries=args.retries,
            )
            append_record(
                output_path,
                {
                    "timestamp": datetime.now(timezone.utc).astimezone().isoformat(),
                    "provider": args.provider,
                    "model": args.model,
                    "mode": "batch",
                    "stage": "single",
                    "image": image_path.name,
                    "image_sha256": digest,
                    "prompt": prompt,
                    "system": args.system,
                    "output": text,
                },
            )
            completed.add(key)
            print(f"  completed; {len(text)} characters")
        except Exception as exc:
            failed += 1
            print(f"  failed: {type(exc).__name__}: {exc}", file=sys.stderr)

    print(f"finished: {len(images) - failed} processed/skipped, {failed} failed")
    return 1 if failed else 0
