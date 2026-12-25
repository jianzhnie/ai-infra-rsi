"""Exercise offline diagnosis with synthetic logs, without torch or a model."""

import subprocess
import sys
from pathlib import Path

import pytest

from autoresearch import numerics as compare

ROOT = Path(__file__).resolve().parents[1]


def log(key="layers.0/op_0_mul", *, mean="0.0", phase="forward", output_hash="4.0"):
    return (
        "Excluded ops dispatched: aten.empty, aten.detach\n"
        f"[{key}]\n"
        "  Shape: torch.Size([2, 4]), Dtype: torch.float32\n"
        "  L2 norm: 2.0\n"
        "  Min: -1.0\n"
        "  Max: 1.0\n"
        f"  Mean: {mean}\n"
        f"  Output hash: {output_hash}\n"
        "  Location: model.py:10\n"
        f"  Phase: {phase}\n"
    )


def entries(tmp_path, left, right):
    a, b = tmp_path / "a.log", tmp_path / "b.log"
    a.write_text(left)
    b.write_text(right)
    return compare.parse_log(a)[0], compare.parse_log(b)[0]


def test_parses_stats_phases_and_excluded_ops(tmp_path) -> None:
    path = tmp_path / "run.log"
    path.write_text(log(phase="backward"))
    captured, excluded = compare.parse_log(path)
    assert excluded == {"aten.empty", "aten.detach"}
    assert captured[0].phase == "backward"
    assert captured[0].stats["Mean"] == "0.0"
    assert captured[0].location == "model.py:10"


@pytest.mark.parametrize("output_hash", ["4.0", ""])
def test_stat_drift_is_not_hidden_by_equal_or_missing_hash(
    tmp_path, output_hash
) -> None:
    a, b = entries(
        tmp_path, log(output_hash=output_hash), log(mean="0.5", output_hash=output_hash)
    )
    result = compare.match_entries(a, b)
    assert result[0][2] == "diff"
    assert result[0][3]["Mean"] > 0


def test_does_not_pair_forward_with_backward(tmp_path) -> None:
    a, b = entries(tmp_path, log(), log(phase="backward"))
    assert [row[2] for row in compare.match_entries(a, b)] == [
        "eager_only",
        "traced_only",
    ]


@pytest.mark.parametrize(
    ("other_key", "strategy"),
    [("layers.0/op_3_mul", "fuzzy"), ("another/op_2_mul", "stats")],
)
def test_heuristic_matching_records_strategy(tmp_path, other_key, strategy) -> None:
    a, b = entries(tmp_path, log(), log(key=other_key))
    result = compare.match_entries(a, b)
    assert result[0][2] == "match"
    assert result[0][4] == strategy


def test_manual_matching_consumes_pair_once_and_keeps_unmatched(tmp_path) -> None:
    a, b = entries(
        tmp_path,
        log(key="a/op_0_mul") + log(key="b/op_0_mul"),
        log(key="other/op_0_add"),
    )
    result = compare.match_entries(
        a, b, overrides={"a/op_0_mul": "other/op_0_add", "b/op_0_mul": "other/op_0_add"}
    )
    assert result[0][4] == "override"
    assert result[1][2] == "eager_only"


@pytest.mark.parametrize(
    ("left", "right"), [("inf", "0"), ("inf", "-inf"), ("nan", "0")]
)
def test_nonfinite_stats_render_without_crashing(tmp_path, left, right) -> None:
    a, b = entries(tmp_path, log(mean=left), log(mean=right))
    result = compare.match_entries(a, b)
    assert result[0][2] == "diff"
    report = compare.generate_html(result, "a", "b")
    assert "has-diff" in report


def test_report_escapes_log_fields_and_explains_limits(tmp_path) -> None:
    payload = '<img src=x onerror="alert(1)">'
    a, b = entries(tmp_path, log(key=payload), log(key=payload))
    a[0].location = payload
    a[0].stats["Shape"] = payload
    report = compare.generate_html(compare.match_entries(a, b), "a", "b", name1=payload)
    assert payload not in report
    assert "&lt;img" in report
    assert "do not prove tensor equality" in report


def run(*args):
    return subprocess.run(
        [sys.executable, "-S", "-m", "autoresearch.numerics", *map(str, args)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
    )


def test_cli_creates_report_with_differences_without_claiming_parity(tmp_path) -> None:
    a, b = tmp_path / "基准 日志.log", tmp_path / "candidate.log"
    a.write_text(log())
    b.write_text(log(mean="0.5"))
    output = tmp_path / "comparison.html"
    result = run(a, b, "-o", output)
    assert result.returncode == 0, result.stderr
    assert "1 diffs" in output.read_text()
    assert "not parity" in output.read_text()
    output.write_text("existing report")
    assert run(a, b, "-o", output).returncode != 0
    assert output.read_text() == "existing report"
    assert run(a, b, "-o", output, "--overwrite").returncode == 0


@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink"])
def test_cli_never_overwrites_input(tmp_path, alias) -> None:
    a, b = tmp_path / "a.log", tmp_path / "b.log"
    a.write_text(log())
    b.write_text(log())
    output = a
    if alias != "same":
        output = tmp_path / "alias.html"
        if alias == "symlink":
            output.symlink_to(a)
        else:
            output.hardlink_to(a)
    original = a.read_bytes()
    assert run(a, b, "-o", output, "--overwrite").returncode != 0
    assert a.read_bytes() == original


@pytest.mark.parametrize(
    "bad", ["", "not an activation log", "[op]\n", log(phase="unknown")]
)
def test_cli_rejects_unusable_logs_without_report(tmp_path, bad) -> None:
    a, b, output = tmp_path / "a.log", tmp_path / "b.log", tmp_path / "out.html"
    a.write_text(log())
    b.write_text(bad)
    result = run(a, b, "-o", output)
    assert result.returncode != 0
    assert not output.exists()


def test_opposite_extremes_have_bounded_symmetric_error(tmp_path) -> None:
    left, right = entries(tmp_path, log(mean="1e308"), log(mean="-1e308"))
    assert compare.match_entries(left, right)[0][3]["Mean"] == 2.0


def test_missing_stat_has_visible_difference(tmp_path) -> None:
    left, right = entries(tmp_path, log(), log().replace("  Mean: 0.0\n", ""))
    row = compare.match_entries(left, right)[0]
    assert row[2] == "diff"
    assert row[3]["Mean"] == 1.0


def test_legacy_l1_difference_is_rendered(tmp_path) -> None:
    left, right = entries(tmp_path, log() + "  L1 norm: 123.5\n", log())
    report = compare.generate_html(compare.match_entries(left, right), "a", "b")
    assert "123.5" in report
    assert "Logged L1 norm" in report


def test_empty_hash_is_not_parsed_as_a_field_name(tmp_path) -> None:
    left, _ = entries(tmp_path, log(output_hash=""), log())
    assert left[0].output_hash == ""


def test_repeated_keys_pair_in_dispatch_order(tmp_path) -> None:
    left, right = entries(
        tmp_path, log() + log(mean="1"), log() + log(mean="1") + log()
    )
    rows = compare.match_entries(left, right)
    assert [row[1] for row in rows] == right
    assert [row[2] for row in rows] == ["match", "match", "traced_only"]


def test_hash_diffs_are_shared_by_classification_and_report(tmp_path) -> None:
    left, right = entries(tmp_path, log(output_hash="4, 2"), log(output_hash="4, 1"))
    rows = compare.match_entries(left, right)
    assert rows[0][2:4] == ("diff", {"Output hash": 0.5})
    report = compare.generate_html(rows, "a", "b")
    assert report.count("color: rgb(248,80,80)") == 2


@pytest.mark.parametrize(
    "text",
    [
        log(mean="nan"),
        log(mean="-inf"),
        log(output_hash="4,nan"),
        log(output_hash="inf"),
        "[empty]\n",
        "[shape]\n Shape: (1,)\n",
    ],
)
def test_missing_or_nonfinite_pair_does_not_count_as_a_match(tmp_path, text):
    a, b = entries(tmp_path, log("other") + text, log("other") + text)
    rows = compare.match_entries(a, b)
    assert [row[2] for row in rows] == ["match", "unverified"]
    html = compare.generate_html(rows, "a", "b")
    assert "1 unverified" in html and "Show unverified" in html


def test_stats_pass_needs_a_real_signature(tmp_path):
    a, b = entries(
        tmp_path, log("a/op_0_mul", output_hash=""), log("b/op_0_mul", output_hash="")
    )
    assert [r[2] for r in compare.match_entries(a, b)] == ["eager_only", "traced_only"]


@pytest.mark.parametrize("bad", ["Mean: 0.0", "Phase: forward", "Output hash: 4.0"])
def test_repeated_field_does_not_erase_difference(tmp_path, bad):
    a, b, out = tmp_path / "a", tmp_path / "b", tmp_path / "r.html"
    a.write_text(log())
    b.write_text(log(mean="1.0") + "  " + bad + "\n")
    out.write_text("old report")
    result = run(a, b, "-o", out, "--overwrite")
    assert result.returncode != 0 and f"{b}:11" in result.stderr
    assert "Traceback" not in result.stderr
    assert out.read_text() == "old report"


@pytest.mark.parametrize("override", ["garbled", ",b", "a,b,c", "a,b\na,c", "a, "])
def test_invalid_manual_mapping_is_not_silently_ignored(tmp_path, override):
    a, b, pairs = tmp_path / "a", tmp_path / "b", tmp_path / "map.csv"
    entries(tmp_path, log("a"), log("b"))
    pairs.write_text("# forced matches\n" + override)
    output = tmp_path / "diff.html"
    result = run(
        a.with_suffix(".log"), b.with_suffix(".log"), "--override", pairs, "-o", output
    )
    assert result.returncode != 0 and str(pairs) in result.stderr
    assert "Traceback" not in result.stderr and not output.exists()


def test_cli_and_string_api_render_identical_reports_with_quoted_keys(tmp_path):
    left, right = entries(tmp_path, log("op,a"), log("op,b", phase="backward"))
    pairs = tmp_path / "map.csv"
    pairs.write_text('"op,a", "op,b"\n')
    output = tmp_path / "diff.html"
    result = run(
        tmp_path / "a.log", tmp_path / "b.log", "--override", pairs, "-o", output
    )
    assert result.returncode == 0, result.stderr
    excluded = {"aten.empty", "aten.detach"}
    rows = compare.match_entries(left, right, overrides={"op,a": "op,b"})
    assert output.read_text() == compare.generate_html(
        rows, "a", "b", skipped1=excluded, skipped2=excluded
    )
    assert "manual override" in output.read_text()


def test_no_traceback_on_missing_numerics_input(tmp_path):
    result = run(tmp_path / "missing", tmp_path / "missing2", "-o", tmp_path / "r.html")
    assert result.returncode != 0 and "missing" in result.stderr
    assert "Traceback" not in result.stderr
