import asyncio
import threading

from component.message import msg
from component.scripts import shots

PROGRESS_SECONDS = 2


async def run_granules(task, tasks, workers):
    """Run shots.run `tasks` off the event loop, showing progress and the first failure on the notification `task`.
    Cancelling the step stops it once the granules already being read are done. Returns the results and failures."""
    progress = {'done': 0, 'failed': {}}
    reported = None
    stop = threading.Event()

    def on_progress(done, total, failed):
        progress.update(done=done, failed=dict(failed))

    job = asyncio.ensure_future(asyncio.to_thread(shots.run, tasks, workers, on_progress, stop))
    try:
        while not job.done():
            await asyncio.wait({job}, timeout=PROGRESS_SECONDS)
            done, failures = progress['done'], progress['failed']
            if tasks and (done, len(failures)) != reported:
                reported = done, len(failures)
                task.set_progress(done / len(tasks))
                task.step(progress_message(done, len(tasks), failures))
        return job.result()
    except asyncio.CancelledError:
        stop.set()
        raise


def progress_message(done, total, failures):
    if not failures:
        return msg('granules.progress', done=done, total=total)
    granule, error = next(iter(failures.items()))
    return msg('granules.progress_failing', done=done, total=total, failed=len(failures), granule=granule, error=error)
