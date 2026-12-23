"""Persistent local task coordinator for AI-FUSION PAUSE mode."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from uuid import uuid4

AGENTS = {
    "research": "Research and source collection",
    "planning": "Task decomposition and sequencing",
    "coding": "Code implementation",
    "analysis": "Technical analysis",
    "testing": "Test design and execution",
    "security": "Permission and security review",
    "knowledge": "Project context management",
    "cad3d": "CAD and structured 3D tasks",
    "optimization": "Performance optimization",
    "quality": "Final quality control",
}


class AgentCoordinator:
    """Manage task lifecycle only; workers and ChatGPT bridge live elsewhere.

    One coordinator process per state file is assumed. Add an application-level
    lock before allowing multiple processes to write the same file.
    """

    def __init__(self, state_path):
        self.state_path = Path(state_path)
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        if self.state_path.exists():
            self.state = self._read()
        else:
            self.state = {
                "schema_version": 1, "mode": "pause",
                "chatgpt_online": False, "paused": True, "tasks": [],
            }
            self._save()

    def _read(self):
        with self.state_path.open("r", encoding="utf-8") as handle:
            state = json.load(handle)
        if state.get("schema_version") != 1 or state.get("mode") != "pause":
            raise ValueError("Unsupported coordinator state")
        if not isinstance(state.get("tasks"), list):
            raise ValueError("Coordinator tasks must be a list")
        return state

    def _save(self):
        fd, temporary = tempfile.mkstemp(
            prefix=self.state_path.name + ".", suffix=".tmp",
            dir=str(self.state_path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(self.state, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.state_path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat()

    def add_task(self, title, agent, payload=None):
        if agent not in AGENTS:
            raise ValueError(f"Unknown agent: {agent}")
        if not isinstance(title, str) or not title.strip():
            raise ValueError("Task title must not be empty")
        task_id = str(uuid4())
        status = "queued" if self.state["chatgpt_online"] else "paused"
        now = self._now()
        self.state["tasks"].append({
            "id": task_id, "title": title.strip(), "agent": agent,
            "payload": payload or {}, "status": status, "checkpoint": {},
            "created_at": now, "updated_at": now,
        })
        self._save()
        return task_id

    def set_chatgpt_online(self, online):
        if not isinstance(online, bool):
            raise TypeError("online must be a bool")
        self.state["chatgpt_online"] = online
        self.state["paused"] = not online
        for task in self.state["tasks"]:
            if not online and task["status"] == "running":
                task["status"] = "paused"
                task["updated_at"] = self._now()
            elif online and task["status"] == "paused":
                task["status"] = "queued"
                task["updated_at"] = self._now()
        self._save()

    def claim_next(self, agent=None):
        if self.state["paused"] or not self.state["chatgpt_online"]:
            return None
        for task in self.state["tasks"]:
            if task["status"] == "queued" and (agent is None or task["agent"] == agent):
                task["status"] = "running"
                task["updated_at"] = self._now()
                self._save()
                return dict(task)
        return None

    def checkpoint(self, task_id, progress):
        task = self._find(task_id)
        if task["status"] != "running":
            raise ValueError("Only a running task can be checkpointed")
        task["checkpoint"] = progress
        task["updated_at"] = self._now()
        self._save()

    def complete(self, task_id, result=None):
        task = self._find(task_id)
        if task["status"] != "running":
            raise ValueError("Only a running task can be completed")
        task["status"] = "completed"
        task["result"] = result or {}
        task["updated_at"] = self._now()
        self._save()

    def _find(self, task_id):
        for task in self.state["tasks"]:
            if task["id"] == task_id:
                return task
        raise KeyError(task_id)

    def snapshot(self):
        return json.loads(json.dumps(self.state))
