"""Background ingestion for the API. One run at a time, because arXiv allows one request."""

import logging
import queue
import threading
import uuid
from dataclasses import dataclass, field

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.errors import ArxivScaledError, NotFoundError
from arxiv_scaled.core.models import IngestReport, IngestRequest

logger = logging.getLogger(__name__)

_MAX_WAITING = 10
_MAX_KEPT = 100


class QueueFullError(ArxivScaledError):
    pass


@dataclass
class Job:
    job_id: str
    request: IngestRequest
    status: str = "queued"
    report: IngestReport | None = None
    error: str | None = None
    stop: threading.Event = field(default_factory=threading.Event)

    def view(self) -> dict[str, object]:
        report = self.report.model_dump(mode="json") if self.report else None
        return {"job_id": self.job_id, "status": self.status, "report": report, "error": self.error}


class JobManager:
    def __init__(self, container: Container) -> None:
        self._container = container
        self._jobs: dict[str, Job] = {}
        self._queue: queue.Queue[Job | None] = queue.Queue()
        self._lock = threading.Lock()
        self._worker: threading.Thread | None = None

    def submit(self, request: IngestRequest) -> Job:
        with self._lock:
            if sum(j.status == "queued" for j in self._jobs.values()) >= _MAX_WAITING:
                raise QueueFullError("The ingestion queue is full.", "Try again later.")
            job = Job(uuid.uuid4().hex, request)
            self._jobs[job.job_id] = job
            done = [k for k, j in self._jobs.items() if j.status not in ("queued", "running")]
            for key in done[: max(0, len(self._jobs) - _MAX_KEPT)]:
                del self._jobs[key]
            if self._worker is None:
                self._worker = threading.Thread(target=self._work, name="ingest-jobs", daemon=True)
                self._worker.start()
        self._queue.put(job)
        return job

    def get(self, job_id: str) -> Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise NotFoundError(f"There is no job {job_id}.", "List the jobs with GET /ingest.")
        return job

    def list(self) -> list[Job]:
        with self._lock:
            return list(reversed(self._jobs.values()))

    def cancel(self, job_id: str) -> Job:
        job = self.get(job_id)
        with self._lock:
            job.stop.set()
            if job.status == "queued":
                job.status = "cancelled"
        return job

    def _work(self) -> None:
        while (job := self._queue.get()) is not None:
            with self._lock:
                if job.stop.is_set():
                    continue
                job.status = "running"
            try:
                job.report = self._container.pipeline().run(job.request, job.stop)
                job.status = "cancelled" if job.stop.is_set() else "done"
            except ArxivScaledError as error:
                job.error, job.status = str(error), "failed"
            except Exception as error:
                # The worker must survive. The log holds the traceback.
                logger.exception("Ingestion job %s failed.", job.job_id)
                job.error, job.status = f"Internal error ({type(error).__name__}).", "failed"

    def close(self) -> None:
        with self._lock:
            worker = self._worker
            for job in self._jobs.values():
                job.stop.set()
        if worker:
            self._queue.put(None)
            worker.join(timeout=10)
