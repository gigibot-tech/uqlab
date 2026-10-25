"""Preference-pair run tracking (MLflow attach) — Strategy, not data-port logic.

PrefSum §1 “Register …jsonl” → ``PreferenceRunTracker.register_preference_pairs``.
Default implementation shells into the annotated-news ``.venv`` (mlflow +
``features.run_tracking``). Subclass or swap ``DEFAULT_PREFERENCE_TRACKER`` to
use another backend (no-op, remote MLflow, in-process, …).
"""

from __future__ import annotations

import os
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path


class PreferenceRunTracker(ABC):
    """Strategy: attach a preference-set jsonl to a trained checkpoint run."""

    @abstractmethod
    def register_preference_pairs(
        self,
        news_root: Path,
        *,
        checkpoint: str,
        set_name: str,
        pairs_path: Path,
    ) -> str:
        """Register ``pairs_path`` on ``checkpoint`` / ``set_name``.

        Returns a run id or status string for the UI.
        """


class AnnotatedNewsMlflowTracker(PreferenceRunTracker):
    """News-project MLflow (``outputs/mlflow.db``) via ``features.run_tracking``."""

    def register_preference_pairs(
        self,
        news_root: Path,
        *,
        checkpoint: str,
        set_name: str,
        pairs_path: Path,
    ) -> str:
        python = news_root / ".venv" / "bin" / "python"
        if not python.is_file():
            raise FileNotFoundError(f"No project Python at {python}")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(news_root)
        env["MLFLOW_DISABLE_AGENT_HINT"] = "1"
        completed = subprocess.run(
            [
                str(python),
                "-c",
                "import sys\n"
                "from pathlib import Path\n"
                "from features.run_tracking import register_preference_dataset\n"
                "print(register_preference_dataset("
                "Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])))\n",
                str(news_root),
                checkpoint,
                set_name,
                str(pairs_path),
            ],
            cwd=str(news_root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()
            raise RuntimeError(detail or f"register failed ({completed.returncode})")
        return completed.stdout.strip()


class NoOpPreferenceTracker(PreferenceRunTracker):
    """Tests / offline: pretend registration succeeded."""

    def register_preference_pairs(
        self,
        news_root: Path,
        *,
        checkpoint: str,
        set_name: str,
        pairs_path: Path,
    ) -> str:
        return f"noop · {checkpoint} · {set_name} · {pairs_path}"


DEFAULT_PREFERENCE_TRACKER: PreferenceRunTracker = AnnotatedNewsMlflowTracker()


def set_preference_run_tracker(tracker: PreferenceRunTracker) -> PreferenceRunTracker:
    """Swap the process-wide default (composition root / tests)."""
    global DEFAULT_PREFERENCE_TRACKER
    DEFAULT_PREFERENCE_TRACKER = tracker
    return tracker
