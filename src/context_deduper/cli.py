"""Command line: dedupe the demo chunks or a JSON file of chunks."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .dedupe import MODES, dedupe
from .demo import demo_chunks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="context-deduper",
        description="Drop near-duplicate context chunks before prompting.",
    )
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--mode", choices=MODES, default="jaccard")
    parser.add_argument("--keep", choices=["first", "longest"], default="first")
    parser.add_argument("--shingle-size", type=int, default=5)

    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="run on the built-in synthetic chunks")
    demo.add_argument("--json", action="store_true")
    demo.add_argument("--show-kept", action="store_true", help="print kept chunk indices")

    run = sub.add_parser("run", help="run on a JSON file holding a list of strings")
    run.add_argument("path")
    run.add_argument("--json", action="store_true")
    run.add_argument("--show-kept", action="store_true", help="print kept chunk indices")
    return parser


def _load_chunks(path: str) -> List[str]:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list) or not all(isinstance(item, str) for item in data):
        raise ValueError("file must hold a JSON list of strings")
    return data


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "demo":
        chunks = demo_chunks()
    else:
        try:
            chunks = _load_chunks(args.path)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 2

    try:
        result = dedupe(
            chunks,
            threshold=args.threshold,
            mode=args.mode,
            keep=args.keep,
            shingle_size=args.shingle_size,
        )
    except (ValueError, TypeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    report = result.report()
    if args.json:
        print(
            json.dumps(
                {
                    "report": report,
                    "kept_indices": result.kept_indices,
                    "dropped": [item.to_dict() for item in result.dropped],
                },
                indent=2,
            )
        )
        return 0

    print(f"chunks in: {report['chunks_in']}  out: {report['chunks_out']}  "
          f"dropped: {report['dropped']}")
    print(f"words in: {report['words_in']}  out: {report['words_out']}  "
          f"saved: {report['words_saved']} ({100 * report['saved_fraction']:.1f}%)")
    print(f"mode: {report['mode']}  threshold: {report['threshold']}  "
          f"keep: {report['keep']}")
    for item in result.dropped:
        print(f"  dropped chunk {item.index}: {item.reason} (score {item.score:.2f})")
    if getattr(args, "show_kept", False):
        print("kept indices: " + ", ".join(str(i) for i in result.kept_indices))
    return 0


if __name__ == "__main__":
    sys.exit(main())
