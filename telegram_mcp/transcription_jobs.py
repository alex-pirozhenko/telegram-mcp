"""Background batch transcription.

Transcribing a long chat's backlog takes minutes, which is far longer than an
MCP client will wait on a single tool call. So the batch tool starts a job and
returns immediately with an id; the caller polls ``get_transcription_job``.

Jobs run as asyncio tasks on the server's own event loop rather than in worker
threads: the transcription path is network-bound (an HTTPS call to Gemini) and
fully async, so threads would buy nothing and reintroduce the SQLite
thread-affinity problems the cache is written to avoid.

Job state is intentionally in-memory only — a restart loses the *progress
report*, not the work, because every finished transcript is written to the
SQLite cache as it completes.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

# Gemini is happy with parallel requests, but an unbounded fan-out over a
# thousand-message backlog would burn quota in one burst and make failures hard
# to attribute. Small and steady is the right shape for a background job.
MAX_CONCURRENCY = 3

_JOBS: Dict[str, Dict[str, Any]] = {}
_TASKS: Dict[str, "asyncio.Task[None]"] = {}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_job(chat_id: Any, total: int) -> Dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    job = {
        "job_id": job_id,
        "chat_id": str(chat_id),
        "status": "running",
        "total": total,
        "completed": 0,
        "failed": 0,
        "errors": [],
        "started_at": _now(),
        "finished_at": None,
    }
    _JOBS[job_id] = job
    return job


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    return _JOBS.get(job_id)


def list_jobs() -> List[Dict[str, Any]]:
    return list(_JOBS.values())


def reset_for_tests() -> None:
    _JOBS.clear()
    _TASKS.clear()


async def _run(job: Dict[str, Any], work: List[Callable[[], Awaitable[None]]]) -> None:
    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)

    async def _one(fn: Callable[[], Awaitable[None]]) -> None:
        async with semaphore:
            try:
                await fn()
                job["completed"] += 1
            except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
                job["failed"] += 1
                # Bounded: a job over a long backlog could otherwise accumulate
                # hundreds of identical quota errors and bloat the poll result.
                if len(job["errors"]) < 10:
                    job["errors"].append(str(exc)[:300])
                logger.warning("Transcription job %s item failed: %s", job["job_id"], exc)

    try:
        await asyncio.gather(*(_one(fn) for fn in work))
        job["status"] = "completed"
    except asyncio.CancelledError:
        job["status"] = "cancelled"
        raise
    except Exception as exc:  # noqa: BLE001 - job-level failure
        job["status"] = "failed"
        job["errors"].append(str(exc)[:300])
    finally:
        job["finished_at"] = _now()


def start(chat_id: Any, work: List[Callable[[], Awaitable[None]]]) -> Dict[str, Any]:
    """Create a job and schedule its work. Returns the job record immediately."""
    job = create_job(chat_id, total=len(work))
    if not work:
        job["status"] = "completed"
        job["finished_at"] = _now()
        return job

    task = asyncio.create_task(_run(job, work))
    _TASKS[job["job_id"]] = task
    # Keep a reference until completion so the task is not garbage collected
    # mid-flight, which asyncio explicitly permits for un-awaited tasks.
    task.add_done_callback(lambda _t, jid=job["job_id"]: _TASKS.pop(jid, None))
    return job
