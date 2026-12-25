"""Command line entry point for puli-cli."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import __version__
from .loader import (
    AnswerExtractor,
    DEFAULT_DRAFT_DIR,
    DEFAULT_MODEL_DIR,
    DRAFT_REPO,
    LEGACY_MODEL_REPO,
    MODEL_REPO,
    PuliError,
    PuliRuntime,
    STRENGTHS,
)

SUBCOMMANDS = {"ask", "serve", "download"}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="puli",
        description="Run Loyal Puli 1.5 30B locally on Apple silicon (MLX) or serve an OpenAI-compatible API.",
    )
    parser.add_argument("--version", action="version", version=f"puli-cli {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- ask -------------------------------------------------------------
    p_ask = sub.add_parser("ask", help="ask one prompt and print the answer")
    p_ask.add_argument("prompt", nargs="?", help="the question / prompt")
    p_ask.add_argument("--file", type=Path, help="read the prompt from a file")
    p_ask.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help=f"model folder (default: ./{DEFAULT_MODEL_DIR})")
    p_ask.add_argument("--strength", choices=STRENGTHS, default="low", help="how hard Puli 1.5 thinks first (default: low)")
    p_ask.add_argument("--max-tokens", type=int, default=2048, help="max reply tokens (default: 2048)")
    p_ask.add_argument("--temperature", type=float, default=0.0, help="0 is greedy (default); 1.0 is the model's own sampling setting")
    p_ask.add_argument("--seed", type=int, help="random seed for sampling")
    p_ask.add_argument("--thinking", action="store_true", help="also print the reasoning channel to stderr")
    p_ask.add_argument("--raw", action="store_true", help="print the raw decoded output, reasoning and special tokens included")
    p_ask.add_argument("--json", action="store_true", help="print a JSON object with content, reasoning_content and usage")
    p_ask.add_argument("--draft", nargs="?", const=DRAFT_REPO, default=None, metavar="REPO_OR_FOLDER",
                       help=f"speed up with the DFlash 2 draft model (uses ./{DEFAULT_DRAFT_DIR} if present, "
                            f"otherwise downloads {DRAFT_REPO}; short prompts only; needs ~5.5 GB extra RAM when loaded)")
    p_ask.add_argument("--mirror", default=None, help="HF endpoint for an automatic draft download, e.g. https://hf-mirror.com")

    # ---- serve -----------------------------------------------------------
    p_serve = sub.add_parser("serve", help="serve an OpenAI-compatible HTTP API")
    p_serve.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help=f"model folder (default: ./{DEFAULT_MODEL_DIR})")
    p_serve.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8000, help="port (default: 8000)")
    p_serve.add_argument("--strength", choices=STRENGTHS, default="low", help="default reasoning strength (default: low)")
    p_serve.add_argument("--max-tokens", type=int, default=2048, help="default max reply tokens (default: 2048)")
    p_serve.add_argument("--draft", nargs="?", const=DRAFT_REPO, default=None, metavar="REPO_OR_FOLDER",
                         help=f"speed up with the DFlash 2 draft model (uses ./{DEFAULT_DRAFT_DIR} if present, "
                              f"otherwise downloads {DRAFT_REPO})")
    p_serve.add_argument("--mirror", default=None, help="HF endpoint for an automatic draft download, e.g. https://hf-mirror.com")
    p_serve.add_argument("--verbose", action="store_true", help="log every HTTP request")

    # ---- download --------------------------------------------------------
    p_dl = sub.add_parser("download", help="download the main model (and, for legacy Puli 30B, the DFlash 2 draft model)")
    p_dl.add_argument("--repo", default=MODEL_REPO, help=f"main model repo id (default: {MODEL_REPO})")
    p_dl.add_argument("--local-dir", default=DEFAULT_MODEL_DIR, help=f"main model folder (default: ./{DEFAULT_MODEL_DIR})")
    p_dl.add_argument("--legacy", action="store_true",
                      help=f"download the older {LEGACY_MODEL_REPO} (glimmer-ternary-v2) instead of Puli 1.5")
    p_dl.add_argument("--draft", action="store_true",
                      help="also download the DFlash 2 draft model")
    p_dl.add_argument("--draft-only", action="store_true",
                      help="download only the DFlash 2 draft model (skip the main model)")
    p_dl.add_argument("--draft-repo", default=DRAFT_REPO, help=f"DFlash 2 draft repo id (default: {DRAFT_REPO})")
    p_dl.add_argument("--draft-dir", default=DEFAULT_DRAFT_DIR,
                      help=f"DFlash 2 draft folder (default: ./{DEFAULT_DRAFT_DIR})")
    p_dl.add_argument("--mirror", default=None, help="HF endpoint, e.g. https://hf-mirror.com (sets HF_ENDPOINT)")
    return parser


def _configure_mirror(args) -> None:
    mirror = getattr(args, "mirror", None)
    if mirror and not os.environ.get("HF_ENDPOINT"):
        os.environ["HF_ENDPOINT"] = mirror


def _make_runtime(args) -> PuliRuntime:
    _configure_mirror(args)
    runtime = PuliRuntime(args.model_dir, draft=getattr(args, "draft", None))
    print(
        f"loaded Puli from {runtime.model_dir} "
        f"(max context {runtime.max_context} tokens)"
        + (" + DFlash 2 draft" if runtime.drafter is not None else ""),
        file=sys.stderr,
        flush=True,
    )
    return runtime


def cmd_download(args) -> int:
    _configure_mirror(args)
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover
        print("huggingface_hub is not installed; run: pip install huggingface_hub", file=sys.stderr)
        return 1

    repo = LEGACY_MODEL_REPO if args.legacy else args.repo
    if (args.draft or args.draft_only) and not args.legacy and repo == MODEL_REPO:
        if not args.draft_only or args.repo != MODEL_REPO:
            print(
                f"error: the DFlash 2 draft model only works with {LEGACY_MODEL_REPO}; "
                f"{MODEL_REPO} ships without a drafter.\n"
                f"  main model only:   puli download --local-dir {args.local_dir}\n"
                f"  legacy + draft:    puli download --legacy --draft",
                file=sys.stderr,
            )
            return 2
    jobs = []
    if not args.draft_only:
        jobs.append((repo, args.local_dir, None, "main model"))
    if args.draft or args.draft_only:
        jobs.append((args.draft_repo, args.draft_dir, ["*.safetensors", "*.json"], "DFlash 2 draft"))

    for repo, local_dir, allow, label in jobs:
        local_dir = str(Path(local_dir).expanduser())
        print(f"downloading {label}: {repo} -> {local_dir}"
              + (f" via {args.mirror}" if args.mirror else ""), flush=True)
        path = snapshot_download(repo_id=repo, local_dir=local_dir, allow_patterns=allow)
        print(f"done: {path}")
        if label.startswith("DFlash"):
            print(f'enable it with: --draft "{path}"')
    return 0


def cmd_ask(args) -> int:
    if (args.prompt is None) == (args.file is None):
        print("error: give a prompt or --file", file=sys.stderr)
        return 2
    prompt = args.prompt if args.prompt is not None else args.file.expanduser().read_text(encoding="utf-8")
    if not prompt.strip():
        print("error: empty prompt", file=sys.stderr)
        return 2

    runtime = _make_runtime(args)
    mx = runtime.module.mx
    if args.seed is not None:
        mx.random.seed(args.seed)

    messages = [{"role": "user", "content": prompt}]
    ids = runtime.encode(messages, strength=args.strength)
    print(f"Thinking strength: {args.strength} | prompt tokens: {len(ids)}", file=sys.stderr, flush=True)

    out_tokens: list[int] = []
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    raw_shown = 0
    answer_shown = 0
    thinking_shown = 0
    t0 = time.perf_counter()
    t1: float | None = None
    extractor = AnswerExtractor()

    try:
        for new in runtime.stream(ids, max_tokens=args.max_tokens, temperature=args.temperature):
            if t1 is None:
                t1 = time.perf_counter()
            out_tokens.extend(new)
            if not args.raw and not args.json:
                text = runtime.decode(out_tokens)
                for channel, delta in extractor.feed(text):
                    if channel == "content":
                        sys.stdout.write(delta)
                        sys.stdout.flush()
                        answer_shown += len(delta)
                    elif args.thinking:
                        sys.stderr.write(delta)
                        sys.stderr.flush()
                        thinking_shown += len(delta)
    except KeyboardInterrupt:
        pass

    t_end = time.perf_counter()
    text = runtime.decode(out_tokens)

    if args.raw:
        raw = runtime.decode(out_tokens)
        sys.stdout.write(raw)
        sys.stdout.flush()
        answer_shown = len(raw)
    elif args.json:
        for channel, delta in extractor.feed(text):
            (reasoning_parts if channel == "reasoning" else content_parts).append(delta)
        for channel, delta in extractor.finish(text):
            (reasoning_parts if channel == "reasoning" else content_parts).append(delta)
        payload = {
            "content": "".join(content_parts),
            "reasoning_content": "".join(reasoning_parts),
            "usage": {
                "prompt_tokens": len(ids),
                "completion_tokens": len(out_tokens),
                "total_tokens": len(ids) + len(out_tokens),
            },
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for channel, delta in extractor.finish(text):
            if channel == "content":
                sys.stdout.write(delta)
                sys.stdout.flush()
                answer_shown += len(delta)
            elif args.thinking and not args.raw:
                sys.stderr.write(delta)
                sys.stderr.flush()
                thinking_shown += len(delta)
        if answer_shown == 0 and thinking_shown == 0 and not args.raw:
            print("[no answer within the token limit]", file=sys.stderr)
        if answer_shown or args.thinking:
            sys.stdout.write("\n")
            sys.stdout.flush()

    if t1 is None:
        t1 = t_end
    gen_seconds = max(t_end - t1, 1e-9)
    rate = (len(out_tokens) - 1) / gen_seconds if len(out_tokens) > 1 else 0.0
    try:
        peak_gb = mx.get_peak_memory() / 1e9
    except Exception:  # noqa: BLE001
        peak_gb = 0.0
    print(
        f"{len(ids)} tokens in, {len(out_tokens)} out. "
        f"First token {t1 - t0:.1f} s, then {rate:.0f} tokens a second. "
        f"Peak memory {peak_gb:.1f} GB.",
        file=sys.stderr,
    )
    return 0


def cmd_serve(args) -> int:
    runtime = _make_runtime(args)
    from .server import serve as run_server

    run_server(
        runtime,
        host=args.host,
        port=args.port,
        strength=args.strength,
        max_tokens=args.max_tokens,
        verbose=args.verbose,
    )
    return 0


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Convenience: `puli "question"` works like `puli ask "question"`.
    if argv and argv[0] not in SUBCOMMANDS and not argv[0].startswith("-"):
        argv.insert(0, "ask")
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "ask":
            code = cmd_ask(args)
        elif args.command == "serve":
            code = cmd_serve(args)
        elif args.command == "download":
            code = cmd_download(args)
        else:  # pragma: no cover
            parser.print_help()
            code = 2
    except PuliError as exc:
        print(f"error: {exc}", file=sys.stderr)
        code = 1
    except KeyboardInterrupt:
        code = 130
    raise SystemExit(code)


if __name__ == "__main__":
    main()
