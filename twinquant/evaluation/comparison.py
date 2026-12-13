"""Compare full evaluation coverage, provenance and per-task accuracy."""

TASKS = ("wikitext", "arc_easy", "arc_challenge", "hellaswag", "piqa", "lambada_openai", "winogrande")
METRICS = {name: "acc_norm,none" if name in TASKS[1:4] else "acc,none" for name in TASKS[1:]}
TARGET_MACRO = 0.6989994052233037


def quality_gate(candidate, metadata, reference, reference_meta, *, accuracy=False):
    from twinquant.evaluation.shards import require_full_coverage

    require_full_coverage(candidate, metadata, set(TASKS))
    require_full_coverage(reference, reference_meta, set(TASKS))
    fields = ("max_length", "num_fewshot", "apply_chat_template", "random_seeds", "dtype", "tokenizer_identity",
              "deterministic_algorithms", "allow_tf32", "numeric_contract")
    settings_match = all(metadata.get(k) == reference_meta.get(k) for k in fields)
    coverage = {}
    for task in TASKS:
        a, b = candidate["samples"][task], reference["samples"][task]
        actual_meta = metadata.get("task_metadata", {}).get(task, metadata)
        expected_meta = reference_meta.get("task_metadata", {}).get(task, reference_meta)
        settings_match = settings_match and all(actual_meta.get(k) == expected_meta.get(k) for k in fields)
        def signatures(rows):
            fields = ("doc_id", "filter", "doc_hash", "prompt_hash", "target_hash")
            return sorted(tuple(row[k] for k in fields) for row in rows)
        count = reference["n-samples"][task]["original"]
        coverage[task] = (candidate["n-samples"][task] == reference["n-samples"][task]
                          and len(a) == len(b) == count
                          and len({r["doc_id"] for r in a}) == count
                          and signatures(a) == signatures(b))
    tasks = {task: {"reference": reference["results"][task][metric],
                    "candidate": candidate["results"][task][metric]}
             for task, metric in METRICS.items()}
    for row in tasks.values():
        row["delta_pp"] = 100 * (row["candidate"] - row["reference"])
    ppl = candidate["results"]["wikitext"]["word_perplexity,none"]
    ppl_reference = reference["results"]["wikitext"]["word_perplexity,none"]
    macro = sum(row["candidate"] for row in tasks.values()) / len(tasks)
    gates = {"coverage": all(coverage.values()), "settings": settings_match,
             "versions": candidate["versions"] == reference["versions"],
             "ppl": ppl <= ppl_reference,
             "each_zero_shot_task": all(row["candidate"] >= row["reference"] for row in tasks.values()),
             "macro_target": macro >= TARGET_MACRO if accuracy else True}
    return {"passed": all(gates.values()), "gates": gates, "coverage": coverage,
            "tasks": tasks, "ppl": ppl, "reference_ppl": ppl_reference, "macro": macro}


def paired_accuracy(candidate, reference, *, seed=0, bootstrap=10000):
    """Paired document bootstrap using the exact three-valued delta histogram."""
    import numpy as np

    rng = np.random.default_rng(seed)
    result = {}
    for task, metric in METRICS.items():
        key = metric.split(",")[0]
        actual = {row["doc_id"]: row for row in candidate["samples"][task]}
        expected = {row["doc_id"]: row for row in reference["samples"][task]}
        if actual.keys() != expected.keys():
            raise ValueError("Paired accuracy requires identical document coverage")
        delta = np.array([actual[i][key] - expected[i][key] for i in sorted(actual)], dtype=float)
        if not np.isin(delta, [-1, 0, 1]).all():
            raise ValueError("Paired accuracy expects binary per-document task metrics")
        counts = np.array([(delta == value).sum() for value in (-1, 0, 1)])
        samples = rng.multinomial(len(delta), counts / len(delta), size=bootstrap)
        interval = np.quantile((samples[:, 2] - samples[:, 0]) / len(delta), [.025, .975]) * 100
        result[task] = {"documents": len(delta), "lost": int(counts[0]), "gained": int(counts[2]),
                        "delta_pp": float(delta.mean() * 100), "paired_95_percent_ci_pp": interval.tolist(),
                        "bootstrap_samples": bootstrap}
    return result


def paired_macro_accuracy(candidate, reference, *, seed=0, bootstrap=10000):
    """Equal-task macro with paired documents resampled within each task."""
    import numpy as np

    tasks = paired_accuracy(candidate, reference, seed=seed, bootstrap=bootstrap)
    rng = np.random.default_rng(seed)
    draws = np.zeros(bootstrap)
    for row in tasks.values():
        n, lost, gained = row["documents"], row["lost"], row["gained"]
        counts = rng.multinomial(n, np.array([lost, n - lost - gained, gained]) / n,
                                 size=bootstrap)
        draws += (counts[:, 2] - counts[:, 0]) / n * 100 / len(tasks)
    return {
        "delta_pp": sum(row["delta_pp"] for row in tasks.values()) / len(tasks),
        "paired_95_percent_ci_pp": np.quantile(draws, [.025, .975]).tolist(),
        "bootstrap_samples": bootstrap,
        "tasks": tasks,
    }
