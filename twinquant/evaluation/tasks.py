"""Index only the upstream task directories used by the standard suite."""

from pathlib import Path

TASK_DIRECTORIES = {
    "wikitext": "wikitext",
    "arc_easy": "arc",
    "arc_challenge": "arc",
    "hellaswag": "hellaswag",
    "piqa": "piqa",
    "lambada_openai": "lambada",
    "winogrande": "winogrande",
}


def task_index_options(names=(), include_path=None):
    """Keep custom tasks, groups and overrides on the ordinary discovery path."""
    import lm_eval.tasks

    if names and set(names).issubset(TASK_DIRECTORIES) and not include_path:
        root = Path(lm_eval.tasks.__file__).parent
        paths = [root / name for name in sorted(set(TASK_DIRECTORIES.values()))]
        if all(path.is_dir() for path in paths):
            return {"include_defaults": False, "include_path": [str(path) for path in paths]}
    return {"include_path": include_path or None}


def task_manager(names=(), include_path=None):
    from lm_eval.tasks import TaskManager

    return TaskManager(**task_index_options(names, include_path))
