"""Private IPC worker: SGLang and its CUDA libraries stay in their own env."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback
import uuid


def prepare_score_batch(directory, groups):
    """Freeze a logical scoring batch before submitting any request."""
    if not groups:
        raise ValueError("Empty scoring batch")
    key = "batch_" + uuid.uuid4().hex
    rids = ["score_" + uuid.uuid4().hex for _ in groups]
    for index, (rid, group) in enumerate(zip(rids, groups, strict=True)):
        with (directory / (rid + ".input.json")).open("x") as stream:
            json.dump(dict(group, score_batch=key, group_index=index), stream)
    with (directory / (key + ".json")).open("x") as stream:
        json.dump({"request_ids": rids, "head_batching": "logical_batch_256_rotation_v2"}, stream)
    return key, rids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--response-fd", type=int, required=True)
    args = parser.parse_args()
    response = os.fdopen(args.response_fd, "w", buffering=1)

    def send(value):
        response.write(json.dumps(value, allow_nan=False) + "\n")

    settings = json.loads(Path(args.config).read_text())
    directory = Path(settings.pop("directory"))
    from .engine import create_engine
    engine = None
    try:
        engine = create_engine(**settings, scoring={"directory": str(directory)})
        send({
            "ready": True,
            "max_req_input_len": engine.tokenizer_manager.max_req_input_len,
            "server_info": engine.get_server_info(),
        })
        for line in sys.stdin:
            command = json.loads(line)
            if command["op"] == "close":
                break
            if command["op"] != "score":
                raise ValueError("Unknown scoring operation")
            key, rids = prepare_score_batch(directory, command["groups"])
            inputs = [group["input_ids"] for group in command["groups"]]
            generated = engine.generate(
                input_ids=inputs,
                rid=rids,
                sampling_params={"temperature": 0, "max_new_tokens": 1, "ignore_eos": True},
            )
            if len(generated) != len(rids):
                raise ValueError("Incomplete scoring batch")
            records = [json.loads((directory / (rid + ".output.json")).read_text()) for rid in rids]
            send({"results": records, "server_info": engine.get_server_info()})
            for rid in rids:
                for suffix in (".input.json", ".output.json"):
                    (directory / (rid + suffix)).unlink()
            (directory / (key + ".json")).unlink()
    except BaseException as error:
        send({"error": str(error), "traceback": traceback.format_exc()})
        raise
    finally:
        if engine is not None:
            engine.shutdown()
        response.close()


if __name__ == "__main__":
    main()
