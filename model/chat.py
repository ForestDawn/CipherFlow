from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import qwen3_vl_plus as q


def make_user_message(prompt: str, images: Sequence[str | Path]) -> dict[str, Any]:
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for image in images:
        content.append({"type": "image_url", "image_url": {"url": str(image)}})
    return {"role": "user", "content": content}


def materialize_messages(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            prepared.append(dict(message))
            continue
        new_content: list[dict[str, Any]] = []
        for item in content:
            if item.get("type") == "image_url":
                url = item.get("image_url", {}).get("url", "")
                if not url.startswith(("data:", "http://", "https://")):
                    url = q.to_image_url(url)
                new_content.append({"type": "image_url", "image_url": {"url": url}})
            else:
                new_content.append(dict(item))
        prepared.append({**message, "content": new_content})
    return prepared


def load_history_file(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not path.is_file():
        return [], {}
    data = json.loads(path.read_text(encoding="utf-8"))
    messages = data.get("messages", []) if isinstance(data, dict) else data
    if not isinstance(messages, list):
        raise ValueError("Invalid history format.")
    meta = {key: value for key, value in data.items() if key != "messages"} if isinstance(data, dict) else {}
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for index, item in enumerate(content):
            if item.get("type") != "image_url":
                continue
            url = item.get("image_url", {}).get("url", "")
            if url.startswith(("data:", "http://", "https://")):
                continue
            if not Path(url).expanduser().is_file():
                print(f"Image not found: {url}", file=sys.stderr)
                content[index] = {"type": "text", "text": f"[Image not found: {url}]"}
    return messages, meta


def save_history_file(path: Path, messages: Sequence[dict[str, Any]], meta: dict[str, Any]) -> None:
    payload = {
        "version": 1,
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": meta.get("model"),
        "system": meta.get("system"),
        "messages": list(messages),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def count_turns(messages: Sequence[dict[str, Any]]) -> int:
    return sum(1 for message in messages if message.get("role") == "user")


def looks_text_only(model: str) -> bool:
    return q.looks_text_only(model)


def warn_if_text_only(model: str, has_images: bool) -> None:
    if has_images and looks_text_only(model):
        print(
            f"Warning: model {model} does not contain vl or omni in its name. "
            "It may not support image input. Set QWEN_VISION=1 to disable this check.",
            file=sys.stderr,
        )


def strip_images_from_history(history: list[dict[str, Any]]) -> int:
    removed = 0
    for message in history:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        kept: list[dict[str, Any]] = []
        for item in content:
            if item.get("type") == "image_url":
                removed += 1
                continue
            kept.append(item)
        if not kept:
            kept.append({"type": "text", "text": "[A previous image was removed.]"})
        message["content"] = kept
    return removed


def describe_message(message: dict[str, Any]) -> str:
    role = message.get("role", "?")
    content = message.get("content")
    if isinstance(content, str):
        return f"[{role}] {content}"
    parts: list[str] = []
    for item in content or []:
        if item.get("type") == "text":
            parts.append(item.get("text", ""))
        else:
            uri = item.get("image_url", {}).get("url", "")
            if uri.startswith("data:"):
                mime, _, b64 = uri.partition(";base64,")
                parts.append(f"<image {mime}, approximately {len(b64) * 3 / 4 / 1024:.0f} KB>")
            else:
                parts.append(f"<image {uri}>")
    return f"[{role}] " + " ".join(parts)


def describe_conversation(history: Sequence[dict[str, Any]]) -> str:
    return "\n".join(describe_message(message) for message in history)


def parse_toggle(value: str, current: bool) -> bool | None:
    text = value.strip().lower()
    if not text:
        return None
    if text in ("on", "true", "1", "yes"):
        return True
    if text in ("off", "false", "0", "no"):
        return False
    return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Qwen3-VL multi-turn chat with history",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-i", "--image", nargs="*", default=[], help="Initial images.")
    parser.add_argument("--model", default=os.getenv("QWEN_MODEL", q.DEFAULT_MODEL), help="Model name.")
    parser.add_argument("--system", default=None, help="System prompt.")
    parser.add_argument("--thinking", action="store_true", help="Enable thinking mode.")
    parser.add_argument("--stream", action="store_true", help="Enable streaming output.")
    parser.add_argument("--base-url", default=q.DEFAULT_BASE_URL, help="API base URL.")
    parser.add_argument("--api-key", default=None, help="API key. Defaults to DASHSCOPE_API_KEY.")
    parser.add_argument("--log", default=None, help="Append the transcript to a text file.")
    parser.add_argument(
        "--image-dir",
        default=os.getenv("QWEN_IMAGE_DIR", ""),
        help="Directory used to resolve relative image names.",
    )
    parser.add_argument(
        "--history-file",
        default=None,
        help="JSON file used to persist and restore conversation history.",
    )
    args = parser.parse_args(argv)

    image_dir = args.image_dir.strip() or None

    def fix_image(name: str) -> str:
        return q.resolve_image_path(name, image_dir)

    initial_images = [fix_image(img) for img in args.image if str(img).strip()]
    pending_images = list(initial_images)
    system = args.system
    thinking = args.thinking
    history: list[dict[str, Any]] = []
    client = None
    transcript: list[str] = []
    history_path = Path(args.history_file).expanduser() if args.history_file else None

    if history_path is not None and history_path.is_file():
        try:
            history, meta = load_history_file(history_path)
        except Exception as exc:
            print(f"Could not read history: {type(exc).__name__}: {exc}", file=sys.stderr)
            print("Choose another history file or start a new session.", file=sys.stderr)
            return 1
        restored_turns = count_turns(history)
        saved_at = f", saved at {meta.get('saved_at')}" if meta.get("saved_at") else ""
        print(
            f"Restored {restored_turns} turns ({len(history)} messages) "
            f"from the configured history file{saved_at}."
        )
        if meta.get("model") and meta["model"] != args.model:
            print(f"Note: previous model: {meta['model']}; current model: {args.model}")
        if not system and meta.get("system"):
            system = meta["system"]
            print("Restored the previous system prompt.")

    def save_history() -> None:
        if history_path is None:
            return
        try:
            save_history_file(history_path, history, {"model": args.model, "system": system})
        except Exception as exc:
            print(f"Failed to save history: {type(exc).__name__}: {exc}", file=sys.stderr)

    def get_client():
        nonlocal client
        if client is None:
            client = q.get_client(args.api_key, args.base_url)
        return client

    def write_log(line: str) -> None:
        transcript.append(line)
        if args.log:
            Path(args.log).write_text("\n".join(transcript) + "\n", encoding="utf-8")

    def show_help() -> None:
        print(
            "Commands:\n"
            "  /images IMAGE [IMAGE ...]  Attach images to the next question.\n"
            "  /images -                  Clear pending images.\n"
            "  /replace IMAGE             Replace images in the conversation history.\n"
            "  /reset                     Reset the conversation and history.\n"
            "  /thinking on|off           Enable or disable thinking mode.\n"
            "  /system TEXT               Set the system prompt.\n"
            "  /history                   Print the current conversation.\n"
            "  /save FILE                 Save a readable transcript.\n"
            "  /forget                    Delete the persisted history file.\n"
            "  /exit                      Exit."
        )

    thinking_text = "on" if thinking else "off"
    stream_text = "on" if args.stream else "off"
    print(f"Model: {args.model}    Thinking: {thinking_text}    Streaming: {stream_text}")
    if pending_images:
        print(f"Initial images ({len(pending_images)}): {', '.join(pending_images)}")
        warn_if_text_only(args.model, True)
    else:
        print("Initial images: none. Use /images to attach images to the next question.")
    print("Enter /help for commands or /exit to quit.")
    if image_dir:
        print("A custom image directory is configured for relative image names.")
    if history_path is not None:
        print("Conversation history persistence is enabled.")

    for image in pending_images:
        try:
            q.to_image_url(image)
        except Exception as exc:
            print(f"Image error: {exc}", file=sys.stderr)
            for hint in q.missing_image_hints([image]):
                print(hint, file=sys.stderr)
            return 1

    while True:
        try:
            line = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if not line:
            continue

        if line.startswith("/"):
            command, _, rest = line[1:].partition(" ")
            command = command.lower()
            if command in ("exit", "quit", "q"):
                print("Goodbye.")
                break
            if command in ("help", "h", "?"):
                show_help()
                continue
            if command == "reset":
                history.clear()
                pending_images = list(initial_images)
                save_history()
                print("Conversation reset. Persisted history was cleared.")
                continue
            if command == "forget":
                history.clear()
                pending_images = list(initial_images)
                if history_path is not None and history_path.is_file():
                    history_path.unlink()
                    print("History file deleted.")
                else:
                    print("No history file is configured or the file does not exist.")
                continue
            if command in ("replace", "swap"):
                new_images = [fix_image(item) for item in rest.split() if item.strip()]
                if not new_images:
                    print("Usage: /replace IMAGE")
                    print("       /replace -")
                    continue
                if new_images[0].strip().lower() in ("-", "none", "clear", "empty"):
                    removed = strip_images_from_history(history)
                    pending_images = []
                    save_history()
                    print(f"Removed {removed} images from the conversation history.")
                    continue
                try:
                    for image in new_images:
                        q.to_image_url(image)
                except Exception as exc:
                    print(f"Image error: {exc}", file=sys.stderr)
                    for hint in q.missing_image_hints(new_images):
                        print(hint, file=sys.stderr)
                    continue
                removed = strip_images_from_history(history)
                pending_images = new_images
                save_history()
                warn_if_text_only(args.model, True)
                print(
                    f"Removed {removed} previous images. Text memory was retained. "
                    f"New images will be attached to the next question: "
                    f"{', '.join(pending_images)}"
                )
                continue
            if command == "images":
                new_images = [fix_image(item) for item in rest.split() if item.strip()]
                if not new_images:
                    pending_text = ", ".join(pending_images) if pending_images else "none"
                    print(f"Images pending for the next question: {pending_text}")
                    in_history = sum(
                        1
                        for message in history
                        if isinstance(message.get("content"), list)
                        and any(item.get("type") == "image_url" for item in message["content"])
                    )
                    print(f"Messages containing images: {in_history}")
                    continue
                if new_images[0].strip().lower() in ("-", "none", "clear", "empty"):
                    pending_images = []
                    print("Pending images cleared.")
                    continue
                try:
                    for image in new_images:
                        q.to_image_url(image)
                except Exception as exc:
                    print(f"Image error: {exc}", file=sys.stderr)
                    for hint in q.missing_image_hints(new_images):
                        print(hint, file=sys.stderr)
                    continue
                pending_images = new_images
                warn_if_text_only(args.model, True)
                print(
                    f"Prepared {len(pending_images)} images: {', '.join(pending_images)}. "
                    "They will be attached to the next question."
                )
                continue
            if command == "thinking":
                new_state = parse_toggle(rest, thinking)
                if new_state is None:
                    state = "on" if thinking else "off"
                    print(f"Thinking mode is currently {state}. Use /thinking on or off.")
                else:
                    thinking = new_state
                    state = "enabled" if thinking else "disabled"
                    print(f"Thinking mode {state}.")
                continue
            if command == "system":
                system = rest.strip() or None
                print("System prompt updated." if system else "System prompt cleared.")
                continue
            if command == "history":
                if not history:
                    print("(The conversation is empty.)")
                else:
                    for message in history:
                        print("  " + describe_message(message))
                    print(f"Total messages: {len(history)}")
                continue
            if command == "save":
                target = rest.strip()
                if not target:
                    print("Usage: /save FILE")
                    continue
                Path(target).write_text(describe_conversation(history) + "\n", encoding="utf-8")
                print("Conversation saved.")
                continue
            print(f"Unknown command: /{command}. Use /help to list commands.")
            continue

        turn_images = pending_images
        if args.stream:
            print("Model> ", end="", flush=True)
        try:
            reply = q.ask(
                line,
                turn_images,
                system=system,
                history=materialize_messages(history),
                model=args.model,
                stream=args.stream,
                thinking=thinking,
                api_key=args.api_key,
                base_url=args.base_url,
                client=get_client(),
                on_delta=q._print_delta if args.stream else None,
            )
        except Exception as exc:
            print(f"\nRequest failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            for hint in q.missing_image_hints(turn_images):
                print(hint, file=sys.stderr)
            continue

        history.append(make_user_message(line, turn_images))
        if reply.text:
            history.append({"role": "assistant", "content": reply.text})
        pending_images = []
        save_history()
        if not args.stream:
            print(f"Model> {reply.text}")
        if reply.usage:
            print(f"[tokens] {q.format_usage(reply.usage)}", file=sys.stderr)
        write_log(f"You> {line}")
        write_log(f"Model> {reply.text}")

    save_history()
    if args.log:
        print("Conversation transcript saved.")
    if history_path is not None:
        print("Conversation history saved.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
