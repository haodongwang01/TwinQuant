"""Cross-runtime scoring IPC contracts using the SGLang scoring client."""
import io
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
import pytest

pytest.importorskip("lm_eval")


def test_rpc_preserves_group_continuations_and_request_order():
    from twinquant.evaluation.sglang import ScoringClient

    client = object.__new__(ScoringClient)
    client.process = NS(stdin=io.StringIO())
    client.receive = lambda: dict(
        server_info={"worker": "same"},
        results=[
            dict(scores=[[-3.0, False], [-2.0, True]], scored_tokens=3),
            dict(scores=[[-7.0, False]], scored_tokens=1),
        ],
    )
    groups = [
        ([1, 2, 3], [(0, ("a", [1], [2, 3])), (1, ("b", [1, 2], [4]))]),
        ([9, 8], [(2, ("c", [9], [7]))]),
    ]
    assert client.score(groups) == [(-3.0, False), (-2.0, True), (-7.0, False)]
    payload = json.loads(client.process.stdin.getvalue())["groups"]
    assert payload == [
        dict(input_ids=[1, 2, 3], positions=[1, 2, 2], targets=[2, 3, 4], sizes=[2, 1]),
        dict(input_ids=[9, 8], positions=[1], targets=[7], sizes=[1]),
    ]
    client.receive = lambda: dict(server_info={}, results=[])
    with pytest.raises(ValueError, match="Missing scoring response"):
        client.score(groups)


@pytest.mark.parametrize("profile", ["eager", "service", "adaptive"])
def test_worker_keeps_venv_symlink_and_reserves_real_sglang_input_capacity(tmp_path, monkeypatch, profile):
    from twinquant.evaluation import sglang

    python = tmp_path / "venv_python"
    python.symlink_to(sys.executable)
    args = NS(
        sglang_python=str(python),
        model_path=tmp_path / "model",
        output_path=tmp_path / "eval.json",
        attention_backend="fa3",
        prefill_attention_backend=None,
        decode_attention_backend=None,
        max_length=4096,
        device="cuda:0",
        dtype="bfloat16",
        sglang_execution_profile=profile,
        sglang_development=(profile == "service"),
        sglang_chunk_size=2048,
    )
    calls = []

    def launch(command, **kwargs):
        calls.append((command, json.loads(Path(command[command.index("--config") + 1]).read_text())))
        return NS(stdin=io.StringIO(), poll=lambda: 0)

    monkeypatch.setattr(sglang.subprocess, "Popen", launch)
    monkeypatch.setattr(
        sglang.ScoringClient,
        "receive",
        lambda self: dict(
            max_req_input_len=4098,
            server_info=dict(
                model_path=str(args.model_path.resolve()),
                dtype=args.dtype,
                internal_states=[
                    dict(
                        twinquant=dict(
                            execution_contract="sglang_e2e_v2",
                            execution_profile=profile,
                            r1_fusion=dict(requested="auto", effective="none", qualified=False),
                            attention_backends=dict(prefill="fa3", decode="fa3"),
                        )
                    )
                ],
            ),
        ),
    )
    client = sglang.ScoringClient(args)
    try:
        assert calls[0][0][0] == str(python)
        assert calls[0][0][0] != str(python.resolve())
        assert calls[0][1]["context_length"] - 6 > args.max_length
        assert calls[0][1].get("execution_profile", "eager") == profile
        if profile == "service":
            assert calls[0][1]["chunked_prefill_size"] == 2048
        if profile == "adaptive":
            assert calls[0][1]["disable_radix_cache"] is True
    finally:
        client.close()
        client.close()
    assert not client.directory.exists() and client.reader.closed


def test_shutdown_handles_worker_exit_between_timeout_and_signal(tmp_path, monkeypatch):
    from twinquant.evaluation import sglang

    client = object.__new__(sglang.ScoringClient)
    calls = []

    def wait(timeout):
        calls.append(timeout)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired("worker", timeout)
        return 0

    client.process = NS(pid=123, stdin=io.StringIO(), poll=lambda: None, wait=wait)
    client.reader = io.StringIO()
    client.log = io.StringIO()
    cleaned = []
    client.temporary = NS(cleanup=lambda: cleaned.append(True))

    def gone(*args):
        raise ProcessLookupError()

    monkeypatch.setattr(sglang.os, "killpg", gone)
    client.close()
    client.close()
    assert cleaned == [True] and client.reader.closed and client.log.closed and client.process.stdin.closed
