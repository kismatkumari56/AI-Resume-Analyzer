"""Store roadmap snapshots and progress server-side."""

import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from secrets import token_urlsafe

from analyzer.roadmap_generator import calculate_roadmap_progress


class RoadmapStore:
    def __init__(self, database_path):
        self.database_path = Path(database_path)

    @contextmanager
    def _connect(self):
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.database_path)) as connection:
            with connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS roadmaps (
                        id TEXT PRIMARY KEY,
                        owner TEXT NOT NULL,
                        payload TEXT NOT NULL
                    )
                    """
                )
                yield connection

    @staticmethod
    def _serialize(roadmap):
        # Phases contain the canonical tasks. Rebuild both indexes on read.
        return json.dumps({
            key: value for key, value in roadmap.items()
            if key not in ("all_tasks", "tasks_by_priority")
        })

    def create(self, owner, roadmap):
        roadmap_id = token_urlsafe(24)
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO roadmaps (id, owner, payload) VALUES (?, ?, ?)",
                (roadmap_id, owner, self._serialize(roadmap)),
            )
        return roadmap_id

    def _load(self, connection, owner, roadmap_id):
        row = connection.execute(
            "SELECT payload FROM roadmaps WHERE id = ? AND owner = ?",
            (roadmap_id, owner),
        ).fetchone()
        if row is None:
            return None
        roadmap = json.loads(row[0])
        roadmap["all_tasks"] = [
            task for phase in roadmap["phases"] for task in phase["tasks"]
        ]
        roadmap["tasks_by_priority"] = {
            phase["priority"]: phase["tasks"] for phase in roadmap["phases"]
        }
        return roadmap

    def get(self, owner, roadmap_id):
        with self._connect() as connection:
            return self._load(connection, owner, roadmap_id)

    def set_completed(self, owner, roadmap_id, task_id, completed):
        with self._connect() as connection:
            # Lock before reading so concurrent updates preserve both changes.
            connection.execute("BEGIN IMMEDIATE")
            roadmap = self._load(connection, owner, roadmap_id)
            if roadmap is None:
                return None

            tasks = {task["id"]: task for task in roadmap["all_tasks"]}
            if task_id not in tasks:
                raise KeyError(task_id)

            completed_ids = {
                key for key, task in tasks.items() if task["completed"]
            }
            if completed:
                completed_ids.add(task_id)
            else:
                completed_ids.discard(task_id)

            calculate_roadmap_progress(roadmap, completed_ids)
            connection.execute(
                "UPDATE roadmaps SET payload = ? WHERE id = ? AND owner = ?",
                (self._serialize(roadmap), roadmap_id, owner),
            )

        return roadmap
