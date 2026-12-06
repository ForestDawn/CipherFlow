from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import qwen3_vl_plus


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    required = ("images_folder", "output_path")
    missing = [key for key in required if not config.get(key)]
    if missing:
        raise ValueError(f"Missing configuration fields: {', '.join(missing)}")
    if not config.get("prompt") and not config.get("prompt_file"):
        raise ValueError("The configuration must provide prompt or prompt_file.")
    if config.get("prompt_file"):
        prompt_path = Path(config["prompt_file"]).expanduser()
        if not prompt_path.is_absolute():
            prompt_path = path.parent / prompt_path
        prompt_path = prompt_path.resolve()
        if not prompt_path.is_file():
            raise ValueError("The prompt file does not exist.")
        prompt = prompt_path.read_text(encoding="utf-8-sig").strip()
        if not prompt:
            raise ValueError("The prompt file is empty.")
        config["prompt"] = prompt
        config["prompt_file"] = str(prompt_path)
    return config


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_completed(output_path: Path) -> set[str]:
    completed: set[str] = set()
    if not output_path.is_file():
        return completed
    with output_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                record.get("provider") == "qwen3vl"
                and record.get("stage") == "single"
                and record.get("image_sha256")
            ):
                completed.add(f"{record.get('image')}|{record['image_sha256']}")
    return completed


def append_output(output_path: Path, record: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
        handle.write("\n")


def dry_run(config: dict[str, Any], images: list[Path]) -> int:
    model = str(config.get("model") or qwen3_vl_plus.DEFAULT_MODEL)
    prompt = str(config["prompt"])
    print(f"model={model}")
    print(f"image_count={len(images)}")
    print(f"first_image={images[0].name if images else ''}")
    if images:
        qwen3_vl_plus.build_messages(prompt, [images[0]])
        print("image_validation=ok")
    print("dry-run completed; API was not called.")
    return 0


def ask_with_retry(
    client: Any,
    *,
    prompt: str,
    image: Path,
    model: str,
    temperature: float | None,
    max_tokens: int | None,
    attempts: int,
) -> tuple[str, int]:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            reply = qwen3_vl_plus.ask(
                prompt,
                [image],
                model=model,
                thinking=False,
                temperature=temperature,
                max_tokens=max_tokens,
                client=client,
            )
            text = (reply.text or "").strip()
            if not text:
                raise RuntimeError("The model returned empty text.")
            return text, attempt
        except Exception as exc:
            last_error = exc
            if attempt >= attempts:
                break
            delay = min(30, 5 * (2 ** (attempt - 1)))
            print(
                f"Request failed; retrying in {delay}s "
                f"({attempt}/{attempts}): {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
    assert last_error is not None
    raise last_error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Qwen3-VL-Plus single-image batch runner")
    parser.add_argument("--config", required=True, help="UTF-8 JSON configuration file.")
    parser.add_argument("--dry-run", action="store_true", help="Validate configuration and images without calling the API.")
    args = parser.parse_args(argv)

    config_path = Path(args.config).expanduser().resolve()
    try:
        config = load_config(config_path)
    except Exception as exc:
        print(f"Configuration error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    images_folder = Path(config["images_folder"]).expanduser().resolve()
    output_path = Path(config["output_path"]).expanduser().resolve()
    prompt = str(config["prompt"])
    model = str(config.get("model") or qwen3_vl_plus.DEFAULT_MODEL)
    base_url = str(config.get("base_url") or qwen3_vl_plus.DEFAULT_BASE_URL)
    temperature = config.get("temperature")
    max_tokens = config.get("max_tokens")
    attempts = int(config.get("attempts") or 3)

    if not images_folder.is_dir():
        print("The configured image directory does not exist.", file=sys.stderr)
        return 1
    images = sorted(
        (path for path in images_folder.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda path: path.name.lower(),
    )
    if args.dry_run:
        return dry_run(config, images)
    if not images:
        print("No supported images were found in the configured directory.", file=sys.stderr)
        return 1

    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        print("DASHSCOPE_API_KEY is not set.", file=sys.stderr)
        return 1

    client = qwen3_vl_plus.get_client(api_key=api_key, base_url=base_url)
    completed = load_completed(output_path)
    completed_count = 0
    skipped_count = 0
    failed: list[str] = []

    print(f"Starting Qwen3-VL-Plus batch processing: {len(images)} images")
    print(f"Model: {model}")

    for index, image in enumerate(images, start=1):
        print(f"[{index}/{len(images)}] {image.name}")
        image_hash = sha256_file(image)
        key = f"{image.name}|{image_hash}"
        if key in completed:
            print("Existing result found; skipping.")
            skipped_count += 1
            continue

        try:
            output, used_attempts = ask_with_retry(
                client,
                prompt=prompt,
                image=image,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                attempts=attempts,
            )
            record = {
                "timestamp": datetime.now(timezone.utc).astimezone().isoformat(),
                "provider": "qwen3vl",
                "model": model,
                "mode": "auto",
                "stage": "single",
                "image": image.name,
                "image_sha256": image_hash,
                "prompt": prompt,
                "output": output,
                "attempts": used_attempts,
            }
            append_output(output_path, record)
            completed.add(key)
            completed_count += 1
            print(f"Completed; output contains {len(output)} characters.")
        except Exception as exc:
            failed.append(image.name)
            print(f"Failed: {type(exc).__name__}: {exc}", file=sys.stderr)

    print(
        f"Finished: completed={completed_count}, skipped={skipped_count}, "
        f"failed={len(failed)}"
    )
    if failed:
        print("Failed images: " + ", ".join(failed), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
