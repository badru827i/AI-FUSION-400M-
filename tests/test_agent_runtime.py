import pytest
from src.aifusion.agent_runtime import AgentCoordinator, AGENTS


def test_starts_paused_and_persists_offline_task(tmp_path):
    path = tmp_path / "state.json"
    coordinator = AgentCoordinator(path)
    task_id = coordinator.add_task("Implement tests", "testing")
    assert coordinator.claim_next() is None
    restored = AgentCoordinator(path)
    assert restored.snapshot()["tasks"][0]["id"] == task_id
    assert restored.snapshot()["tasks"][0]["status"] == "paused"


def test_online_resumes_queued_work(tmp_path):
    coordinator = AgentCoordinator(tmp_path / "state.json")
    task_id = coordinator.add_task("Review code", "quality")
    coordinator.set_chatgpt_online(True)
    claimed = coordinator.claim_next("quality")
    assert claimed["id"] == task_id
    assert claimed["status"] == "running"


def test_disconnect_preserves_checkpoint(tmp_path):
    coordinator = AgentCoordinator(tmp_path / "state.json")
    coordinator.set_chatgpt_online(True)
    task_id = coordinator.add_task("Build feature", "coding")
    coordinator.claim_next()
    coordinator.checkpoint(task_id, {"step": "module A"})
    coordinator.set_chatgpt_online(False)
    task = coordinator.snapshot()["tasks"][0]
    assert task["status"] == "paused"
    assert task["checkpoint"] == {"step": "module A"}
    assert coordinator.claim_next() is None
    coordinator.set_chatgpt_online(True)
    assert coordinator.claim_next()["id"] == task_id


def test_validates_agent_and_title(tmp_path):
    coordinator = AgentCoordinator(tmp_path / "state.json")
    assert len(AGENTS) == 10
    with pytest.raises(ValueError):
        coordinator.add_task("bad agent", "unknown")
    with pytest.raises(ValueError):
        coordinator.add_task(" ", "research")


def test_only_running_task_can_complete(tmp_path):
    coordinator = AgentCoordinator(tmp_path / "state.json")
    task_id = coordinator.add_task("Task", "coding")
    with pytest.raises(ValueError):
        coordinator.complete(task_id)
    coordinator.set_chatgpt_online(True)
    coordinator.claim_next()
    coordinator.complete(task_id, {"ok": True})
    assert coordinator.snapshot()["tasks"][0]["status"] == "completed"
