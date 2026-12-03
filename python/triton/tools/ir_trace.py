"""Generate a self-contained HTML report from Triton MLIR pass snapshots."""

import argparse
import difflib
import json
import os
import tempfile
from pathlib import Path


def _read_stage(directory: Path, texts: list[str], text_indices: dict[str, int]) -> dict:
    manifest = directory / "snapshots.jsonl"
    snapshots = []
    with manifest.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                record = json.loads(line)
                if not isinstance(record, dict) or not all(
                        isinstance(record.get(key), str) for key in ("pass", "scope", "file", "status")):
                    raise ValueError("expected string fields pass, scope, file and status")
                status = record["status"]
                if status not in ("input", "after", "failed") or (status == "input") != (line_number == 1):
                    raise ValueError("expected an input snapshot followed by after or failed snapshots")
                path = (directory / record["file"]).resolve()
                if not path.is_relative_to(directory) or not path.is_file():
                    raise ValueError(f"missing or out-of-directory snapshot {record['file']!r}")
                text = path.read_text(encoding="utf-8")
            except (ValueError, OSError) as exc:
                raise ValueError(f"{manifest}:{line_number}: {exc}") from exc

            index = text_indices.get(text)
            if index is None:
                index = len(texts)
                text_indices[text] = index
                texts.append(text)
            previous = snapshots[-1]["text"] if snapshots else None
            diff = ""
            if previous is not None and previous != index:
                lines = difflib.unified_diff(texts[previous].splitlines(keepends=True), text.splitlines(keepends=True),
                                             lineterm="")
                next(lines, None)  # The navigation already identifies both snapshots.
                next(lines, None)
                diff = "\n".join(item.removesuffix("\n") for item in lines)
            snapshots.append({
                "pass": record["pass"],
                "scope": record["scope"],
                "status": status,
                "file": record["file"],
                "text": index,
                "diff": diff,
            })
    if not snapshots:
        raise ValueError(f"{manifest}: no snapshots")
    return {"name": directory.name, "snapshots": snapshots}


def render_trace(directory: Path, output: Path) -> None:
    """Render a run or a single stage. Each stage starts from its own input IR."""
    directory = directory.resolve()
    if (directory / "snapshots.jsonl").is_file():
        manifests = [directory / "snapshots.jsonl"]
    else:
        manifests = sorted(directory.glob("*/snapshots.jsonl"))
    if not manifests:
        raise ValueError(f"no snapshots.jsonl in {directory} or its stage directories")

    texts = []
    text_indices = {}
    stages = [_read_stage(manifest.parent, texts, text_indices) for manifest in manifests]
    data = json.dumps({"stages": stages, "texts": texts}, ensure_ascii=False, separators=(",", ":"))
    # Script elements are raw text, even with type="application/json". An MLIR
    # string attribute or pass name containing </script> must remain data.
    data = data.replace("<", "\\u003c")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    html = template.replace("__TRITON_IR_TRACE_DATA__", data)
    output = Path(output)
    report = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False)
    try:
        with report:
            report.write(html)
        os.replace(report.name, output)
    finally:
        Path(report.name).unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="trace run directory or stage containing snapshots.jsonl")
    parser.add_argument("-o", "--output", type=Path, default=Path("ir_trace.html"), help="output HTML file")
    args = parser.parse_args(argv)
    try:
        render_trace(args.directory, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(args.output)


if __name__ == "__main__":
    main()
