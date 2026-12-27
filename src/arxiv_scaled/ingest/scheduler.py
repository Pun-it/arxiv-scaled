import logging
from datetime import datetime, timedelta
from threading import Event
from typing import TYPE_CHECKING

from arxiv_scaled.core.errors import ArxivScaledError
from arxiv_scaled.core.models import IngestReport, IngestRequest

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container

logger = logging.getLogger(__name__)

# A short wait lets the loop see a clock jump, for example after laptop sleep.
_MAX_WAIT = 60.0


class DailyScheduler:
    def __init__(self, container: "Container") -> None:
        self.container = container
        self._last_started: datetime | None = None

    def run_once(self, stop: Event | None = None) -> IngestReport:
        settings = self.container.settings.ingest
        pipeline = self.container.pipeline()
        now = self.container.clock().now()
        self._last_started = now
        if settings.source == "local":
            return pipeline.run(IngestRequest(), stop)
        state = self.container.state()
        keys = [f"ingest:{category}" for category in settings.categories]
        marks = {key: state.get_watermark(key) for key in keys}
        overlap = timedelta(days=settings.lookback_days)
        since = min((mark or now) - overlap for mark in marks.values())
        report = pipeline.run(IngestRequest(since=since), stop)
        reached: datetime | None = report.started_at
        if report.truncated:
            # The next window starts at the newest paper that this run reached.
            reached = report.newest_published and min(
                report.newest_published + overlap, report.started_at
            )
            logger.warning(
                "The run did not reach the end of the window. The next run continues. "
                "Raise ARXIV_SCALED_INGEST__MAX_PAPERS if this message repeats."
            )
        if reached is not None:
            for key, mark in marks.items():
                state.set_watermark(key, max(reached, mark or reached))
        return report

    def next_run(self) -> datetime:
        settings = self.container.settings.schedule
        now = self.container.clock().now()
        if settings.interval_hours is not None:
            if self._last_started is None:
                return now
            return self._last_started + timedelta(hours=settings.interval_hours)
        # run_at is a UTC time.
        hour, minute = map(int, settings.run_at.split(":"))
        target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        return target if target > now else target + timedelta(days=1)

    def run_forever(self, stop: Event) -> None:
        clock = self.container.clock()
        while not stop.is_set():
            target = self.next_run()
            logger.info("The next ingestion run starts at %s.", target.isoformat())
            while (remaining := (target - clock.now()).total_seconds()) > 0:
                if stop.wait(min(remaining, _MAX_WAIT)):
                    return
            if stop.is_set():
                return
            try:
                self.run_once(stop)
            except ArxivScaledError as error:
                logger.error("The scheduled run failed: %s", error)
                self._last_started = clock.now()


def build_scheduler(container: "Container") -> DailyScheduler:
    return DailyScheduler(container)
