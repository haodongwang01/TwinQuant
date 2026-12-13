"""Preserve benchmark definitions and custom discovery while narrowing scans."""

from types import SimpleNamespace

import pytest

from twinquant.evaluation.tasks import TASK_DIRECTORIES, task_index_options


def test_standard_suite_scans_only_its_original_directories():
    from pathlib import Path
    import lm_eval.tasks

    options = task_index_options(["arc_easy"])
    root = Path(lm_eval.tasks.__file__).parent
    assert options["include_defaults"] is False
    assert set(options["include_path"]) == {
        str(root / name) for name in TASK_DIRECTORIES.values()
    }
    assert str(root) not in options["include_path"]
    assert task_index_options(["wikitext"]) == options


@pytest.mark.parametrize("names,path", [
    ([], None), (["mmlu*"], None), (["arc_easy", "custom"], None),
    (["arc_easy"], "/custom/tasks"),
])
def test_custom_names_groups_and_overrides_keep_full_discovery(names, path):
    assert task_index_options(names, path) == {"include_path": path}


def test_upstream_layout_change_falls_back_to_normal_discovery(tmp_path, monkeypatch):
    import lm_eval.tasks

    monkeypatch.setattr(lm_eval.tasks, "__file__", str(tmp_path / "__init__.py"))
    assert task_index_options(["wikitext"]) == {"include_path": None}


def test_session_reuses_suite_index_and_invalidates_custom_task_cache(monkeypatch):
    import lm_eval.tasks
    from twinquant.evaluation.session import EvaluationSession

    managers, loaded = [], []

    def manager(**options):
        value = SimpleNamespace(options=options)
        managers.append(value)
        return value

    def load(names, **kwargs):
        result = {name: SimpleNamespace(_instances=["old"]) for name in names}
        loaded.append(result)
        return result

    monkeypatch.setattr(lm_eval.tasks, "TaskManager", manager)
    monkeypatch.setattr(lm_eval.tasks, "get_task_dict", load)
    with EvaluationSession() as session:
        old = session.task_objects(["arc_easy"])["arc_easy"]
        session.task_objects(["wikitext"])
        assert session.task_objects(["arc_easy"])["arc_easy"] is old
        assert len(managers) == 1 and len(loaded) == 2
        session.document_hashes["arc_easy"] = ("old",)
        new = session.task_objects(["arc_easy"], "/custom/tasks")["arc_easy"]
        assert new is not old and new._instances is None
        assert len(managers) == 2 and not session.document_hashes
        assert managers[-1].options == {"include_path": "/custom/tasks"}
