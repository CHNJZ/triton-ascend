import json

import pytest

from triton._C.libtriton import ir, passes

pytestmark = pytest.mark.backend("native")


@pytest.fixture(scope="session", autouse=True)
def assign_npu():
    # The parent fixture allocates devices; these tests run only MLIR passes.
    yield


@pytest.fixture
def pipeline(tmp_path):
    context = ir.context()
    ir.load_dialects(context)
    source = tmp_path / "input.ttir"
    source.write_text("""
module {
  tt.func @entry(%arg: i32) -> i32 {
    %a = arith.addi %arg, %arg : i32
    %b = arith.addi %arg, %arg : i32
    %sum = arith.addi %a, %b : i32
    tt.return %sum : i32
  }
}
""")
    module = ir.parse_mlir_module(str(source), context)
    pm = ir.pass_manager(context)
    stage = tmp_path / "stage"
    stage.mkdir()
    pm.enable_ir_trace(str(stage))
    yield pm, module, stage


def manifest(stage):
    return [json.loads(line) for line in (stage / "snapshots.jsonl").read_text().splitlines()]


def test_snapshots_include_changed_and_unchanged_passes(pipeline):
    pm, module, stage = pipeline
    passes.common.add_cse(pm)
    passes.common.add_cse(pm)
    pm.run(module, "ttir")
    events = manifest(stage)
    assert [(e["status"], e["pass"]) for e in events] == [("input", ""), ("after", "cse"), ("after", "cse")]
    assert [e["file"] for e in events] == ["000000_input.mlir", "000001_after_cse.mlir", "000002_after_cse.mlir"]
    assert all(e["scope"] == "builtin.module" for e in events)
    before, optimized, unchanged = [(stage / e["file"]).read_text() for e in events]
    assert before.count("arith.addi") == 3
    assert optimized.count("arith.addi") == 2
    assert optimized == unchanged


def test_failed_pass_snapshot_survives_exception(pipeline):
    pm, module, stage = pipeline
    passes.common.add_cse(pm)
    # An empty target makes this pass signal failure before conversion starts.
    passes.ttir.add_convert_to_ttgpuir(pm, "", 4, 32, 1)
    passes.common.add_cse(pm)
    with pytest.raises(RuntimeError, match="PassManager::run failed"):
        pm.run(module, "ttir")
    events = manifest(stage)
    assert [(e["status"], e["pass"]) for e in events] == [
        ("input", ""), ("after", "cse"), ("failed", "convert-triton-to-tritongpu")
    ]
    assert '"builtin.module"' in (stage / events[-1]["file"]).read_text()


def test_snapshot_write_error_is_reported(pipeline):
    pm, module, stage = pipeline
    passes.common.add_cse(pm)
    occupied = stage / "000001_after_cse.mlir"
    occupied.write_text("existing file")
    with pytest.raises(RuntimeError, match="000001_after_cse.mlir"):
        pm.run(module, "ttir")
    assert occupied.read_text() == "existing file"
    assert [e["status"] for e in manifest(stage)] == ["input"]


def test_reused_pass_manager_traces_only_requested_runs(pipeline, tmp_path):
    pm, module, first = pipeline
    passes.common.add_cse(pm)
    pm.run(module, "first")
    first_events = manifest(first)
    pm.run(module, "without-trace")
    second = tmp_path / "second"
    second.mkdir()
    pm.enable_ir_trace(str(second))
    pm.run(module, "second")
    assert manifest(first) == first_events == manifest(second)
    assert [e["status"] for e in first_events] == ["input", "after"]
    first_input = (first / first_events[0]["file"]).read_text()
    second_input = (second / first_events[0]["file"]).read_text()
    assert first_input.count("arith.addi") == 3
    assert second_input.count("arith.addi") == 2
