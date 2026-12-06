from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "visual_pipeline"))
sys.path.insert(0, str(ROOT / "model_adapters" / "official"))

import cipher_image_pipeline
import official_vision


def resolve_path(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def generate_images(config: dict[str, Any], base: Path, dry_run: bool) -> int:
    section = config.get("generation") or {}
    required = ("input", "output_dir")
    missing = [key for key in required if not section.get(key)]
    if missing:
        raise ValueError(f"generation section is missing: {', '.join(missing)}")

    input_path = resolve_path(base, str(section["input"]))
    output_dir = resolve_path(base, str(section["output_dir"]))
    manifest = section.get("manifest")
    manifest_path = resolve_path(base, str(manifest)) if manifest else output_dir / "manifest.jsonl"

    if dry_run:
        records = cipher_image_pipeline.load_records(input_path)
        print("generation_input_configured=true")
        print(f"record_count={len(records)}")
        print("generation_output_configured=true")
        print("generation dry-run completed; no images were written.")
        return 0

    args = SimpleNamespace(
        input=str(input_path),
        output_dir=str(output_dir),
        manifest=str(manifest_path),
        font=str(section.get("font") or ""),
        uppercase_shift=int(section.get("uppercase_shift", 18)),
        lowercase_shift=int(section.get("lowercase_shift", 24)),
    )
    return cipher_image_pipeline.run(args)


def run_qa(config: dict[str, Any], base: Path, dry_run: bool) -> int:
    section = config.get("qa") or {}
    required = ("provider", "model", "images_folder", "output")
    missing = [key for key in required if not section.get(key)]
    if missing:
        raise ValueError(f"qa section is missing: {', '.join(missing)}")
    if not section.get("prompt") and not section.get("prompt_file"):
        raise ValueError("qa section requires prompt or prompt_file")

    images_folder = resolve_path(base, str(section["images_folder"]))
    output_path = resolve_path(base, str(section["output"]))
    if dry_run and not images_folder.is_dir():
        print("qa_images_folder_configured=false")
        print("qa dry-run completed; images are generated only in non-dry-run mode.")
        return 0

    argv = [
        "--provider",
        str(section["provider"]),
        "--model",
        str(section["model"]),
        "--images-folder",
        str(images_folder),
        "--output",
        str(output_path),
        "--temperature",
        str(section.get("temperature", 0.7)),
        "--max-tokens",
        str(section.get("max_tokens", 2048)),
        "--timeout",
        str(section.get("timeout", 180)),
        "--retries",
        str(section.get("retries", 3)),
    ]
    if section.get("prompt_file"):
        argv += ["--prompt-file", str(resolve_path(base, str(section["prompt_file"])))]
    elif section.get("prompt"):
        argv += ["--prompt", str(section["prompt"])]
    if section.get("system"):
        argv += ["--system", str(section["system"])]
    if section.get("base_url"):
        argv += ["--base-url", str(section["base_url"])]
    if dry_run:
        argv.append("--dry-run")
    return official_vision.main(argv)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate encrypted flowchart images and run batch visual QA."
    )
    parser.add_argument("--config", required=True, help="UTF-8 JSON pipeline configuration")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--generate-only", action="store_true")
    mode.add_argument("--qa-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    config_path = Path(args.config).expanduser().resolve()
    try:
        config = json.loads(config_path.read_text(encoding="utf-8-sig"))
        base = config_path.parent
        if not args.qa_only:
            status = generate_images(config, base, args.dry_run)
            if status:
                return status
        if not args.generate_only:
            status = run_qa(config, base, args.dry_run)
            if status:
                return status
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
