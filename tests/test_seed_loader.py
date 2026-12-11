"""Offline tests for external seed loading and normalization."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from scripts import generate_data as gd
from scripts import seed_loader as sl


def test_a_malformed_jsonl_line_names_the_file_and_line(tmp_path):
    path = tmp_path / "seeds.jsonl"
    path.write_text('{"prompt": "ok"}\n{not json\n', encoding="utf-8")

    with pytest.raises(ValueError, match="seeds.jsonl:2"):
        sl.read_local(path)


def test_non_object_jsonl_rows_are_skipped(tmp_path):
    path = tmp_path / "seeds.jsonl"
    path.write_text('{"prompt": "ok"}\n[1, 2]\n7\n', encoding="utf-8")

    assert sl.read_local(path) == [{"prompt": "ok"}]


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_reads_jsonl_json_and_csv(tmp_path):
    jsonl = write(
        tmp_path / "a.jsonl",
        json.dumps({"prompt": "one"}) + "\n" + json.dumps({"prompt": "two"}) + "\n",
    )
    payload = write(tmp_path / "b.json", json.dumps({"data": [{"prompt": "three"}]}))
    table = write(tmp_path / "c.csv", "prompt\nfour\n")

    assert sl.read_local(jsonl) == [{"prompt": "one"}, {"prompt": "two"}]
    assert sl.read_local(payload) == [{"prompt": "three"}]
    assert sl.read_local(table) == [{"prompt": "four"}]


def test_unsupported_suffix_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="unsupported seed source"):
        sl.read_local(write(tmp_path / "a.txt", "x"))


def test_parquet_needs_pyarrow(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "module_available", lambda name: False)

    with pytest.raises(ValueError, match="pyarrow"):
        sl.read_local(tmp_path / "a.parquet")


def test_extract_prompt_field_priority_and_alpaca_input():
    assert sl.extract_prompt({"prompt": "p", "instruction": "i"}) == "p"
    assert sl.extract_prompt({"instruction": "do it", "input": "ctx"}) == "do it\nctx"
    assert sl.extract_prompt({"question": "why?"}) == "why?"
    assert sl.extract_prompt({"input": "only input"}) == "only input"
    assert sl.extract_prompt({"nope": 1}) is None


def test_source_adapters_cover_task_datasets():
    assert sl.adapter_for("westenfelder/NL2SH-ALFA") == {
        "prompt": "nl",
        "response": "bash",
    }
    assert sl.adapter_for("AnishJoshi/nl2bash-custom") == {
        "prompt": "nl_command",
        "response": "bash_code",
    }
    assert sl.adapter_for("argilla/Synth-APIGen-v0.1") == {
        "prompt": "query",
        "response": "answers",
    }
    assert sl.adapter_for("ise-uiuc/Magicoder-OSS-Instruct-75K") == {
        "prompt": "problem",
        "response": "solution",
    }
    assert sl.adapter_for("ise-uiuc/Magicoder-Evol-Instruct-110K") == {
        "prompt": "instruction",
        "response": "response",
    }
    assert sl.adapter_for("glaiveai/glaive-code-assistant-v2") == {
        "prompt": "question",
        "response": "answer",
    }
    assert sl.adapter_for("aelhalili/bash-commands-dataset") == {
        "prompt": "prompt",
        "response": "response",
    }
    assert sl.adapter_for("unknown/dataset") == {}
    assert sl.adapter_for(None) == {}


def test_normalize_records_uses_field_overrides():
    rows, skipped = sl.normalize_records(
        [{"nl": "list files", "bash": "ls"}, {"nl": "", "bash": "pwd"}],
        task="cli_helper",
        source="fixture",
        prompt_field="nl",
        response_field="bash",
    )

    assert rows == [
        {
            "prompt": "list files",
            "task": "cli_helper",
            "source": "fixture",
            "response": "ls",
        }
    ]
    assert skipped == 1


def test_extract_prompt_reads_conversations():
    record = {
        "conversations": [
            {"from": "system", "value": "be brief"},
            {"from": "human", "value": "List open ports"},
            {"from": "gpt", "value": "ss -ltn"},
        ]
    }

    assert sl.extract_prompt(record) == "List open ports"
    assert sl.extract_prompt({"messages": [{"role": "user", "content": "hi"}]}) == "hi"


def test_normalize_records_maps_task_provenance_and_dedupes():
    records = [
        {"instruction": "List files"},
        {"prompt": "List files"},
        {"text": "Show ports"},
        {"empty": ""},
        "not a dict",
    ]

    rows, skipped = sl.normalize_records(
        records, task="cli_helper", source="fixture", license="CC0-1.0"
    )

    assert [row["prompt"] for row in rows] == ["List files", "Show ports"]
    assert rows[0] == {
        "prompt": "List files",
        "task": "cli_helper",
        "source": "fixture",
        "license": "CC0-1.0",
    }
    assert skipped == 3


def test_normalize_records_honors_limit():
    rows, _ = sl.normalize_records(
        [{"prompt": str(n)} for n in range(5)],
        task="json_formatter",
        source="s",
        limit=2,
    )

    assert len(rows) == 2


def test_normalize_records_rejects_unknown_task():
    with pytest.raises(ValueError, match="unknown task"):
        sl.normalize_records([], task="nope", source="s")


def test_hf_dataset_loads_with_injected_module(monkeypatch, tmp_path):
    calls: dict = {}

    def load_dataset(name, config, split, cache_dir):
        calls.update(
            {"name": name, "config": config, "split": split, "cache_dir": cache_dir}
        )
        return [{"prompt": "hf row"}]

    monkeypatch.setattr(sl, "module_available", lambda name: True)
    monkeypatch.setitem(
        sys.modules,
        "datasets",
        type("FakeDatasets", (), {"load_dataset": staticmethod(load_dataset)}),
    )

    rows = sl.fetch_hf_dataset("owner/name", "train", None, tmp_path)

    assert rows == [{"prompt": "hf row"}]
    assert calls["cache_dir"] == str(tmp_path)


def test_hf_dataset_without_datasets_module(monkeypatch):
    monkeypatch.setattr(sl, "module_available", lambda name: False)

    with pytest.raises(ValueError, match="datasets"):
        sl.fetch_hf_dataset("owner/name")


def test_load_seed_rows_keeps_provenance(tmp_path):
    path = write(
        tmp_path / "seeds.jsonl",
        json.dumps(
            {
                "prompt": "p",
                "task": "cli_helper",
                "source": "s",
                "license": "MIT",
                "junk": 1,
            }
        )
        + "\n",
    )

    assert sl.load_seed_rows([path]) == [
        {"prompt": "p", "task": "cli_helper", "source": "s", "license": "MIT"}
    ]


def test_cli_writes_normalized_rows(tmp_path, capsys):
    source = write(
        tmp_path / "src.json",
        json.dumps([{"instruction": "one"}, {"instruction": "two"}, {"instruction": "one"}]),
    )
    out = tmp_path / "seeds.jsonl"

    code = sl.main(
        ["--source", str(source), "--task", "regex_builder", "--license", "MIT",
         "--out", str(out)]
    )

    assert code == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [row["prompt"] for row in rows] == ["one", "two"]
    assert all(row["task"] == "regex_builder" and row["license"] == "MIT" for row in rows)
    assert "normalized=2" in capsys.readouterr().out


def test_external_only_seeds_skip_task_defaults(tmp_path):
    from weightless.task_schema import load_task_config

    out = tmp_path / "raw.jsonl"
    summary = gd.generate_dataset(
        load_task_config(),
        out_path=out,
        count=1,
        seed=42,
        endpoint="http://localhost:11434",
        model="teacher",
        mock=True,
        include_config_seeds=False,
        extra_seed_rows=[{"prompt": "Only this prompt", "source": "fixture"}],
    )

    assert summary.generated == 1
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [row["prompt"] for row in rows] == ["Only this prompt"]


def test_parse_source_spec_selects_task():
    assert sl.parse_source_spec("cli_helper=seeds.jsonl", "regex_builder") == (
        "cli_helper",
        "seeds.jsonl",
    )
    assert sl.parse_source_spec(r"D:\data\seeds.jsonl", "regex_builder") == (
        "regex_builder",
        r"D:\data\seeds.jsonl",
    )


def test_multi_source_merge_dedupes_across_sources(tmp_path):
    one = write(
        tmp_path / "one.jsonl",
        json.dumps({"prompt": "shared"}) + "\n" + json.dumps({"prompt": "only one"}) + "\n",
    )
    two = write(
        tmp_path / "two.jsonl",
        json.dumps({"prompt": "shared"}) + "\n" + json.dumps({"prompt": "only two"}) + "\n",
    )
    out = tmp_path / "seeds.jsonl"

    code = sl.main(
        [
            "--source",
            f"cli_helper={one}",
            "--source",
            f"json_formatter={two}",
            "--out",
            str(out),
        ]
    )

    assert code == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [row["prompt"] for row in rows] == ["shared", "only one", "only two"]
    assert rows[0]["task"] == "cli_helper"
    assert rows[2]["task"] == "json_formatter"


def test_balance_interleaves_tasks():
    rows = [
        {"task": "cli_helper", "prompt": "a1"},
        {"task": "cli_helper", "prompt": "a2"},
        {"task": "json_formatter", "prompt": "b1"},
    ]

    assert [row["prompt"] for row in sl.balance_rows(rows)] == ["a1", "b1", "a2"]


def test_eval_split_is_disjoint_and_deterministic():
    rows = [{"task": "cli_helper", "prompt": str(n)} for n in range(10)]

    train_a, eval_a = sl.split_train_eval(rows, 0.2, 42)
    train_b, eval_b = sl.split_train_eval(rows, 0.2, 42)

    assert [row["prompt"] for row in eval_a] == [row["prompt"] for row in eval_b]
    assert [row["prompt"] for row in train_a] == [row["prompt"] for row in train_b]
    assert len(eval_a) == 2 and len(train_a) == 8
    assert not {row["prompt"] for row in train_a} & {row["prompt"] for row in eval_a}


def test_cli_writes_eval_split(tmp_path):
    source = write(
        tmp_path / "s.jsonl",
        "\n".join(json.dumps({"prompt": f"p{n}"}) for n in range(5)) + "\n",
    )
    train, held = tmp_path / "train.jsonl", tmp_path / "eval.jsonl"

    code = sl.main(
        ["--source", str(source), "--out", str(train), "--eval-ratio", "0.2",
         "--eval-out", str(held)]
    )

    assert code == 0
    assert len(train.read_text(encoding="utf-8").splitlines()) == 4
    assert len(held.read_text(encoding="utf-8").splitlines()) == 1


def test_eval_ratio_requires_eval_out(tmp_path):
    source = write(tmp_path / "s.jsonl", json.dumps({"prompt": "p"}) + "\n")

    with pytest.raises(SystemExit):
        sl.main(
            ["--source", str(source), "--out", str(tmp_path / "o.jsonl"),
             "--eval-ratio", "0.2"]
        )


def test_generation_carries_seed_metadata(tmp_path):
    from weightless.task_schema import load_task_config

    config = load_task_config()
    small = config.model_copy(update={"seed_prompts": ["list files"]})
    out = tmp_path / "raw.jsonl"

    summary = gd.generate_dataset(
        small,
        out_path=out,
        count=2,
        seed=42,
        endpoint="http://localhost:11434",
        model="teacher",
        mock=True,
        extra_seed_rows=[
            {"prompt": "Show listening ports", "source": "fixture", "license": "CC0-1.0"}
        ],
    )

    assert summary.generated == 2
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    extra = [row for row in rows if row["prompt"] == "Show listening ports"]
    assert extra and extra[0]["source"] == "fixture"
    assert extra[0]["license"] == "CC0-1.0"
    assert all("source" not in row for row in rows if row["prompt"] == "list files")
