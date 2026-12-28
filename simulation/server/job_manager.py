"""Job lifecycle management (MODEL.md Section 16.2)."""
from __future__ import annotations

import json
import os
import select
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class JobManager:
    def __init__(self, jobs_dir: str = None):
        # Where job output lives. Explicit argument > $LIGHTSAIL_JOBS_DIR > PROJECT_ROOT/jobs.
        #
        # The env var exists so output can be kept OFF the user's home directory, e.g. on a
        # cluster where the home is a small, quota-limited network volume while a large local
        # scratch volume is available. Writing job output to such a home fills the quota in a
        # handful of runs, and the failure mode is nasty: a job dies mid-write with OSError
        # [Errno 122], leaving a truncated output.h5 that itself keeps the quota full, so every
        # subsequent job fails the same way (MODEL.md Section 16.2). Local disk is also far
        # faster than a network file system.
        #
        # Set it in the environment of the process that launches uvicorn.
        self.jobs_dir = Path(jobs_dir or os.environ.get("LIGHTSAIL_JOBS_DIR")
                             or PROJECT_ROOT / "jobs")
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._procs: dict[str, subprocess.Popen] = {}
        self._lock = threading.Lock()

    def _job_dir(self, job_id: str) -> Path:
        d = self.jobs_dir / job_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _write_status(self, job_id: str, **updates):
        """Read-modify-write, then swap in the new file atomically via os.replace.

        Two writers can race on one job's status.json (e.g. a DELETE /cancel/{id} call against
        the job's own subprocess-exit handler writing "done"/"failed"); with plain `write_text`
        calls the shorter write may not fully overwrite the longer one's tail, leaving a valid
        JSON object followed by trailing garbage. Writing to a temp file in the same directory
        (so os.replace is same-filesystem and therefore atomic on both POSIX and Windows) and
        renaming over the target means any reader always sees either the complete old content
        or the complete new content, never a half-written mix."""
        job_dir = self._job_dir(job_id)
        status_path = job_dir / "status.json"
        status = {}
        if status_path.exists():
            try:
                status = json.loads(status_path.read_text())
            except json.JSONDecodeError:
                pass  # a pre-existing corrupt file -- start fresh rather than propagating
                       # the error into this write too
        status.update(updates)
        tmp_path = job_dir / f".status.json.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp_path.write_text(json.dumps(status))
        os.replace(tmp_path, status_path)

    def get_status(self, job_id: str) -> dict:
        """Defensive against a corrupted status.json (see _write_status's note): reports this
        one job as "unknown" with the parse error attached, rather than raising and taking down
        callers that loop over every job (list_jobs/list_jobs_with_sizes) with just one bad
        file."""
        status_path = self._job_dir(job_id) / "status.json"
        if not status_path.exists():
            return {"status": "unknown"}
        try:
            return json.loads(status_path.read_text())
        except json.JSONDecodeError as e:
            return {"status": "unknown", "error": f"corrupt status.json: {e}"}

    def list_jobs(self) -> list[dict]:
        jobs = []
        for d in sorted(self.jobs_dir.iterdir()):
            if d.is_dir():
                status = self.get_status(d.name)
                jobs.append({"job_id": d.name, **status})
        return jobs

    def get_job_size(self, job_id: str) -> int:
        """Total bytes on disk for this job's directory (output.h5 + progress.jsonl +
        status.json) -- shows which jobs are actually worth deleting when cleaning up, since
        job outputs (particularly a long run's output.h5) are the main thing that fills up a
        quota-limited directory on a shared server."""
        job_dir = self._job_dir(job_id)
        return sum(f.stat().st_size for f in job_dir.rglob("*") if f.is_file())

    def list_jobs_with_sizes(self) -> list[dict]:
        """Like list_jobs(), plus a "size_bytes" key per job. Deliberately a separate method
        (not folded into list_jobs() itself) since walking every job's directory tree is not
        free and list_jobs()/`GET /jobs` is polled frequently while jobs are running -- only
        a cleanup needs sizes."""
        jobs = self.list_jobs()
        for job in jobs:
            job["size_bytes"] = self.get_job_size(job["job_id"])
        return jobs

    def delete_job(self, job_id: str, force: bool = False) -> None:
        """Permanently removes a job's directory and everything in it. Refuses (raises
        ValueError) to delete a job whose OWN recorded status is "running" unless force=True --
        deliberately trusting status.json here, not JobManager._procs (which only tracks
        subprocesses started by THIS JobManager instance and is empty again after any server
        restart, so it can't tell a genuinely-active job from one that just predates the
        current process). force=True exists specifically for the stale-status case: a job left
        marked "running" by a server that was restarted while the job was in progress, with no
        live process left to finish it. A client should ask for an explicit confirmation before
        passing force=True, so that force-deleting a truly still-running job takes a deliberate
        decision."""
        status = self.get_status(job_id)
        if status.get("status") == "running" and not force:
            raise ValueError(
                f"job {job_id} is marked as running -- cancel it first, or pass force=True if "
                "you're sure it's stale (e.g. left over from a server restart)"
            )
        job_dir = self._job_dir(job_id)
        if job_dir.exists():
            shutil.rmtree(job_dir)
        with self._lock:
            self._procs.pop(job_id, None)

    def submit(self, config_dict: dict, name: str = "", env: dict = None,
               kind: str = "simulation", params: dict = None, submitted_by: str = "") -> str:
        """env: optional extra environment variables merged into the subprocess's environment
        (on top of the current process's own environment, which it inherits by default). Used
        to cap each job's BLAS thread count (OMP_NUM_THREADS and friends) so that running
        several jobs concurrently on one machine doesn't oversubscribe its cores -- NumPy's
        linear algebra otherwise defaults to using every core for EACH job independently.

        kind: "simulation" (default, runs simulator.py, writes output.h5) or one of the
        diagnostics job kinds listed below (runs diagnostics_runner.py, writes a result.json
        instead; MODEL.md Section 18), so that diagnostics dispatch their CDA solves through
        this SAME job-lifecycle machinery and run on the machine that hosts the job manager.
        `params`: kind-specific parameters (e.g. {"x_offset_um": 0.0, "with_stiffness": false}
        for "disk_response_point"), ignored for "simulation".

        submitted_by: the local OS username of whoever submitted this job (connection.py's
        ServerConnection/LocalConnection fill this in automatically via getpass.getuser()).
        The SSH tunnel only authenticates the remote account (MODEL.md Section 16.9), not which
        person is on the other end of it, so if that account is used by more than one person,
        this is what tells one submitter's jobs from another's. It is stored in the job's
        status.json.
        """
        job_id = uuid.uuid4().hex[:12]
        job_dir = self._job_dir(job_id)
        self._write_status(job_id, status="running", start_time=time.time(), end_time=None,
                            error=None, name=name, kind=kind, submitted_by=submitted_by)

        if kind == "simulation":
            output_path = str(job_dir / "output.h5")
            cmd = [
                sys.executable, str(PROJECT_ROOT / "simulator.py"),
                "--output", output_path,
                "--job-dir", str(job_dir),
                "--config-json", json.dumps(config_dict),
                "--name", name,
            ]
        elif kind in ("force_field", "stability_streamline", "reduced_jacobian", "spacing_point",
                      "stiffness_point", "disk_response_point",
                      "hypothesis_c_point", "stability_map_column",
                      "critical_bisection", "dipole_tilt_scan", "direction_split_point",
                      "phase_response_point", "tilt_response_point", "order_scan",
                      "neighbour_share_point", "tilt_force_scan", "lpa_tilt_force_scan"):
            output_path = str(job_dir / "result.json")
            cmd = [
                sys.executable, str(PROJECT_ROOT / "diagnostics_runner.py"),
                "--kind", kind,
                "--output", output_path,
                "--job-dir", str(job_dir),
                "--config-json", json.dumps(config_dict),
                "--params-json", json.dumps(params or {}),
                "--name", name,
            ]
        else:
            raise ValueError(f"Unknown job kind: {kind!r}")

        proc_env = {**os.environ, **env} if env else None
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=str(PROJECT_ROOT),
            env=proc_env,
        )
        with self._lock:
            self._procs[job_id] = proc

        thread = threading.Thread(target=self._pump_output, args=(job_id, proc, job_dir), daemon=True)
        thread.start()
        return job_id

    def _pump_output(self, job_id: str, proc: subprocess.Popen, job_dir: Path):
        """Reads the job's stdout progress lines into progress.jsonl, then, once the tracked
        process itself has exited, stops waiting for more -- even if its pipes haven't hit real
        EOF yet.

        A plain `for line in proc.stdout` only returns once the OS reports EOF on the pipe --
        true only once EVERY process holding that pipe's write end has exited, not just the
        direct child we spawned. If a killed/cancelled job's process had itself spawned
        something (a library forking a worker, say) that inherited the fd and outlived it, this
        thread -- and the two pipe file descriptors it was blocked reading -- would never close.
        Over thousands of submitted/cancelled jobs that per-job leak exhausts this process's
        open-file limit, and a later, otherwise ordinary `/submit` call fails with `OSError:
        [Errno 24] Too many open files` raised from `subprocess.Popen` itself. Polling with
        `select` and bailing once `proc.poll() is not None` (the process we're actually tracking
        has exited) bounds this thread's lifetime regardless of what any lingering grandchild
        does with the pipe; explicitly closing both pipe fds afterward guarantees THIS process's
        fd table is freed even if a grandchild elsewhere still holds its own copy open.

        POSIX only (`select.select` on a pipe raises on Windows, where it works only on
        sockets) -- this module also runs locally on Windows via LocalConnection (MODEL.md
        Section 16.6), where the plain blocking read is used. The leak is specific to a
        long-running server process accumulating thousands of jobs; a local, interactively
        used process doesn't operate at that scale."""
        progress_path = job_dir / "progress.jsonl"
        use_select = hasattr(select, "select") and os.name == "posix"
        with open(progress_path, "a") as pf:
            if use_select:
                while True:
                    ready, _, _ = select.select([proc.stdout], [], [], 1.0)
                    if not ready:
                        if proc.poll() is not None:
                            break
                        continue
                    line = proc.stdout.readline()
                    if not line:
                        break  # real EOF: every holder of the write end has closed it
                    pf.write(line)
                    pf.flush()
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if event.get("status") == "done":
                        self._write_status(
                            job_id, status="done", end_time=time.time(),
                            output_path=event.get("output_path"),
                        )
            else:
                for line in proc.stdout:
                    pf.write(line)
                    pf.flush()
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if event.get("status") == "done":
                        self._write_status(
                            job_id, status="done", end_time=time.time(),
                            output_path=event.get("output_path"),
                        )
        proc.stdout.close()

        stderr_text = ""
        if proc.stderr:
            if use_select:
                while True:
                    ready, _, _ = select.select([proc.stderr], [], [], 1.0)
                    if not ready:
                        if proc.poll() is not None:
                            break
                        continue
                    chunk = proc.stderr.readline()
                    if not chunk:
                        break
                    stderr_text += chunk
            else:
                stderr_text = proc.stderr.read()
            proc.stderr.close()

        proc.wait()
        current = self.get_status(job_id)
        if current.get("status") == "running":
            # Process exited without a "done" event -- either cancelled or crashed.
            self._write_status(
                job_id, status="failed" if proc.returncode not in (0, None) else "done",
                end_time=time.time(), error=stderr_text[-4000:] if stderr_text else None,
            )

    def finish_early(self, job_id: str) -> None:
        (self._job_dir(job_id) / "stop_requested.flag").touch()

    def cancel(self, job_id: str) -> None:
        with self._lock:
            proc = self._procs.get(job_id)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        self._write_status(job_id, status="cancelled", end_time=time.time())

    def read_new_progress_lines(self, job_id: str, offset: int) -> tuple[list[str], int]:
        """Returns (new_lines, new_offset) of progress.jsonl content past `offset` bytes."""
        path = self._job_dir(job_id) / "progress.jsonl"
        if not path.exists():
            return [], offset
        with open(path, "r") as f:
            f.seek(offset)
            data = f.read()
            new_offset = f.tell()
        lines = [line for line in data.splitlines() if line.strip()]
        return lines, new_offset

    def output_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "output.h5"

    def diagnostic_result_path(self, job_id: str) -> Path:
        """Where a diagnostics job (see submit's `kind`) writes its JSON result --
        diagnostics_runner.py's own counterpart to output_path() above."""
        return self._job_dir(job_id) / "result.json"
