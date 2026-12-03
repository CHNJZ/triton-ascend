import json
from html.parser import HTMLParser

import pytest

from triton.tools.ir_trace import main, render_trace


class TraceData(HTMLParser):

    def __init__(self):
        super().__init__()
        self.in_data = False
        self.data = ""

    def handle_starttag(self, tag, attrs):
        if tag == "script" and dict(attrs).get("id") == "trace-data":
            self.in_data = True

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_data = False

    def handle_data(self, text):
        if self.in_data:
            self.data += text


def write_stage(directory, records):
    directory.mkdir()
    with (directory / "snapshots.jsonl").open("w", encoding="utf-8") as manifest:
        for i, (status, name, ir) in enumerate(records):
            filename = f"{i:04d}.mlir"
            (directory / filename).write_text(ir, encoding="utf-8")
            manifest.write(json.dumps({"file": filename, "pass": name, "scope": "builtin.module",
                                       "status": status}) + "\n")


def test_render_multiple_stages(tmp_path):
    initial = 'module attributes {test = "</script><img src=x>"} {}\n'
    changed = "module {}\n"
    write_stage(tmp_path / "02-adapter", [("input", "", changed), ("failed", "lower", changed)])
    write_stage(tmp_path / "01-ttir", [("input", "", initial), ("after", "canonicalize", changed),
                                      ("after", "canonicalize", changed)])
    path = tmp_path / "trace.html"
    main([str(tmp_path), "-o", str(path)])
    html = path.read_text(encoding="utf-8")
    assert "</script><img" not in html
    parser = TraceData()
    parser.feed(html)
    trace = json.loads(parser.data)
    assert trace["texts"] == [initial, changed]
    assert [stage["name"] for stage in trace["stages"]] == ["01-ttir", "02-adapter"]
    first = trace["stages"][0]["snapshots"]
    assert "-module attributes" in first[1]["diff"] and "+module {}" in first[1]["diff"]
    assert first[1]["pass"] == first[2]["pass"] and first[2]["diff"] == ""
    second = trace["stages"][1]["snapshots"]
    assert second[0]["status"] == "input" and second[0]["diff"] == ""
    assert second[1]["status"] == "failed" and second[1]["diff"] == ""


def test_invalid_manifest_reports_location(tmp_path):
    stage = tmp_path / "01-ttir"
    write_stage(stage, [("input", "", "module {}")])
    with (stage / "snapshots.jsonl").open("a", encoding="utf-8") as manifest:
        manifest.write(json.dumps({"file": "missing.mlir", "pass": "fold", "scope": "tt.func", "status": "after"}))
    output = tmp_path / "trace.html"
    output.write_text("existing report", encoding="utf-8")
    with pytest.raises(ValueError, match=r"snapshots\.jsonl:2: .*missing\.mlir"):
        render_trace(stage, output)
    assert output.read_text(encoding="utf-8") == "existing report"
