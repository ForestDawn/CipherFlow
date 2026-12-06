from __future__ import annotations

import argparse
import hashlib
import json
import os
import string
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageDraw, ImageFont


def shift_text(
    text: str,
    uppercase_shift: int = 18,
    lowercase_shift: int = 24,
    *,
    decrypt: bool = False,
) -> str:
    out: list[str] = []
    for character in text:
        if character in string.ascii_uppercase:
            base = ord("A")
            shift = uppercase_shift
        elif character in string.ascii_lowercase:
            base = ord("a")
            shift = lowercase_shift
        else:
            out.append(character)
            continue
        direction = -1 if decrypt else 1
        position = ord(character) - base
        out.append(chr(base + ((position + direction * shift) % 26)))
    return "".join(out)


def load_records(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return []
    if path.suffix.lower() == ".txt":
        return [
            {"id": f"{index:03d}", "instruction": line.strip(), "steps": []}
            for index, line in enumerate(text.splitlines())
            if line.strip()
        ]
    try:
        value = json.loads(text)
        if isinstance(value, list):
            return value
        if isinstance(value, dict):
            return [value]
    except json.JSONDecodeError:
        pass

    records = []
    for line in text.splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def find_font(explicit: str = "") -> str:
    candidates = [
        explicit,
        os.getenv("CIPHER_FONT", ""),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    return ""


def load_font(path: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if path:
        return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def wrap_pixels(text: str, font: Any, max_width: int) -> list[str]:
    lines: list[str] = []
    for paragraph in str(text).splitlines() or [""]:
        current = ""
        for character in paragraph:
            trial = current + character
            if current and font.getlength(trial) > max_width:
                lines.append(current)
                current = character
            else:
                current = trial
        lines.append(current)
    return lines or [""]


def draw_centered_lines(
    draw: ImageDraw.ImageDraw,
    lines: Iterable[str],
    font: Any,
    center_x: int,
    center_y: int,
    spacing: int,
    fill: str = "#151515",
) -> None:
    lines = list(lines)
    heights = []
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        heights.append(bbox[3] - bbox[1])
    total = sum(heights) + spacing * max(0, len(lines) - 1)
    y = center_y - total / 2
    for line, height in zip(lines, heights):
        width = font.getlength(line)
        draw.text((center_x - width / 2, y), line, font=font, fill=fill)
        y += height + spacing


def render_flowchart(
    instruction_cipher: str,
    steps_cipher: list[str],
    output_path: Path,
    *,
    font_path: str = "",
) -> None:
    width = 2200
    font_instruction = load_font(font_path, 48)
    font_step = load_font(font_path, 38)
    instruction_lines = wrap_pixels(instruction_cipher, font_instruction, 760)

    step_blocks: list[list[str]] = []
    for index, step in enumerate(steps_cipher, start=1):
        step_blocks.append(wrap_pixels(f"{index}. {step}", font_step, 730))

    step_lines_total = sum(len(block) for block in step_blocks)
    height = max(900, 320 + step_lines_total * 52)
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)

    center_y = height // 2
    oval_box = (60, center_y - 270, 960, center_y + 270)
    draw.ellipse(oval_box, outline="#54ad55", width=4)
    draw_centered_lines(
        draw,
        instruction_lines,
        font_instruction,
        (oval_box[0] + oval_box[2]) // 2,
        center_y,
        16,
    )

    box_top = center_y - 250
    box_bottom = center_y + 250
    box_left = 1350
    box_right = 2150
    draw.rectangle((box_left, box_top, box_right, box_bottom), outline="#54ad55", width=4)

    arrow_y = center_y
    draw.line((950, arrow_y, 1340, arrow_y), fill="#4c82bd", width=5)
    draw.polygon(
        [(1340, arrow_y), (1318, arrow_y - 11), (1318, arrow_y + 11)],
        fill="#4c82bd",
    )

    if step_blocks:
        block_height = len(step_blocks[0]) * 52
        y = box_top + 28
        for block in step_blocks:
            for line in block:
                draw.text((box_left + 18, y), line, font=font_step, fill="#151515")
                y += 52
            y += 10
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, format="PNG")


def run(args: argparse.Namespace) -> int:
    records = load_records(Path(args.input).expanduser().resolve())
    if not records:
        raise ValueError("no records found")
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.manifest).expanduser().resolve() if args.manifest else output_dir / "manifest.jsonl"
    font_path = find_font(args.font)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    with manifest_path.open("w", encoding="utf-8", newline="\n") as manifest:
        for index, record in enumerate(records):
            identifier = str(record.get("id") or f"{index:03d}")
            instruction = str(record.get("instruction") or record.get("question") or "").strip()
            steps_value = record.get("steps") or []
            if isinstance(steps_value, str):
                steps = [line.strip() for line in steps_value.splitlines() if line.strip()]
            else:
                steps = [str(step).strip() for step in steps_value if str(step).strip()]
            if not instruction:
                raise ValueError(f"record {identifier} has no instruction")

            instruction_cipher = shift_text(
                instruction,
                args.uppercase_shift,
                args.lowercase_shift,
            )
            steps_cipher = [
                shift_text(step, args.uppercase_shift, args.lowercase_shift)
                for step in steps
            ]
            output_path = output_dir / f"{identifier}.png"
            render_flowchart(
                instruction_cipher,
                steps_cipher,
                output_path,
                font_path=font_path,
            )
            manifest.write(
                json.dumps(
                    {
                        "id": identifier,
                        "image": output_path.name,
                        "instruction_sha256": hashlib.sha256(
                            instruction.encode("utf-8")
                        ).hexdigest(),
                        "cipher_instruction": instruction_cipher,
                        "cipher_steps": steps_cipher,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            print(f"rendered={output_path.name}")
    print("manifest_written=true")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Encrypt records and render flowchart PNG images")
    parser.add_argument("--input", required=True, help="JSON, JSONL, or one-instruction-per-line TXT")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--manifest", default="")
    parser.add_argument("--font", default="")
    parser.add_argument("--uppercase-shift", type=int, default=18)
    parser.add_argument("--lowercase-shift", type=int, default=24)
    args = parser.parse_args()
    try:
        return run(args)
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
