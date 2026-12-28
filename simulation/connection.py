"""SSH tunnel + HTTP client (ServerConnection) and local-subprocess fallback (LocalConnection),
MODEL.md Section 16.3 / 16.6. Both expose the same interface; callers never need to know which
one they're using.

Headless: only the standard library and `requests` are needed, so any script -- including one
running on a machine without a display -- can use it directly.
"""
from __future__ import annotations

import getpass
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent

_SUBMITTED_BY = getpass.getuser()  # tags every job this process submits with the local OS
                                     # username: the SSH tunnel only authenticates the remote
                                     # account (MODEL.md Section 16.9), not which person is
                                     # behind it, so this is what lets the jobs of different
                                     # submitters be told apart if that account is shared.


class ServerConnection:
    def __init__(self, host: str, user: str, port: int = 8765, key_path: str = None,
                  remote_port: int = None):
        self.host = host
        self.user = user
        self.port = port
        self.remote_port = remote_port or port
        self.key_path = key_path
        self.base_url = f"http://localhost:{port}"
        self._tunnel_proc = None

    def connect(self, timeout: float = 8.0) -> bool:
        cmd = [
            # LOCAL port -> REMOTE port. These are deliberately allowed to differ: every
            # server listens on 8765, but each must get its OWN local port, or two tunnels
            # collide. `ssh -L` cannot bind a port another tunnel already holds; it says so on
            # stderr and keeps running, and the client's requests then travel down the OTHER
            # tunnel to the WRONG MACHINE while everything still appears to work
            # (_verify_host below turns that into an explicit error).
            "ssh", "-N", "-L", f"{self.port}:localhost:{self.remote_port}",
            "-o", "ServerAliveInterval=30", "-o", "StrictHostKeyChecking=accept-new",
        ]
        if self.key_path:
            # IdentitiesOnly=yes: use ONLY this key, never fall back to trying the user's other
            # default keys first (which may be passphrase-protected and would hang waiting for
            # interactive input this background subprocess can never provide).
            cmd += ["-i", self.key_path, "-o", "IdentitiesOnly=yes"]
        cmd += [f"{self.user}@{self.host}"]
        self._tunnel_proc = subprocess.Popen(cmd)

        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                r = requests.get(f"{self.base_url}/status", timeout=1)
                if r.status_code == 200:
                    self._verify_host(r)
                    return True
            except requests.RequestException:
                pass
            time.sleep(0.5)
        return False

    def _verify_host(self, status_response) -> None:
        """Raise if the server answering on the tunnel is not the host we asked for.

        `ssh -N -L <port>:...` fails to bind when anything else already holds that local port
        -- another script's leftover tunnel, for instance -- and ssh reports it on stderr and
        keeps running. Requests then go down the OTHER tunnel, to whatever machine it points
        at, and everything appears to work: jobs are submitted, progress streams, results come
        back. Only the speed gives it away. Comparing hostnames turns that into an immediate,
        explicit failure.

        A server that does not report its hostname (an older copy of server/api.py) can't be
        checked, so it is allowed through with a warning rather than blocked."""
        try:
            reported = str(status_response.json().get("hostname") or "")
        except ValueError:                      # not JSON; nothing to compare against
            reported = ""
        if not reported:
            print(f"  warning: server on port {self.port} did not report a hostname, so it "
                  f"could not be confirmed as {self.host!r}; redeploy it to enable this check.")
            return
        # Compare the first label only: the config may say "node1" while the host calls
        # itself "node1.example.org".
        want = self.host.split(".")[0].strip().lower()
        got = reported.split(".")[0].strip().lower()
        if want != got:
            raise RuntimeError(
                f"Tunnel on local port {self.port} reaches {reported!r}, not {self.host!r}.\n"
                f"  Another SSH tunnel already holds port {self.port} (a running GUI, or a "
                f"leftover from an earlier script), so this connection's own `ssh -L` could not "
                f"bind and its requests are going to that tunnel's host instead.\n"
                f"  Find and close it, then retry:\n"
                f"    netstat -ano | Select-String \":{self.port}.*LISTENING\"   (Windows)\n"
                f"    lsof -nP -iTCP:{self.port} -sTCP:LISTEN                  (macOS/Linux)")

    def prepare(self, config_dict: dict) -> dict:
        r = requests.post(f"{self.base_url}/prepare", json=config_dict, timeout=30)
        r.raise_for_status()
        return r.json()

    def submit(self, config_dict: dict, name: str = "", env: dict = None) -> str:
        body = {"config": config_dict, "name": name, "submitted_by": _SUBMITTED_BY}
        if env:
            body["env"] = env
        r = requests.post(f"{self.base_url}/submit", json=body, timeout=30)
        r.raise_for_status()
        return r.json()["job_id"]

    def submit_diagnostic(self, kind: str, config_dict: dict, params: dict = None,
                           env: dict = None) -> str:
        """Dispatches a diagnostics job (diagnostics_runner.py, MODEL.md Section 18) through
        the SAME job-lifecycle endpoint as a time-domain simulation, so its CDA solve(s) run on
        whichever machine this connection actually points at. `kind`: one of the job kinds of
        diagnostics_runner.py, e.g. "stiffness_point", "disk_response_point",
        "critical_bisection", "tilt_force_scan". `params`: kind-specific (e.g. {"axis":
        "spacing", "lo": 2.09, "hi": 2.11, "steps": 7} for "critical_bisection"). `env`: extra
        environment variables for the job's process, e.g. OMP_NUM_THREADS to cap its BLAS
        threads when several jobs run concurrently on the same machine (Section 16.11)."""
        body = {"config": config_dict, "name": "", "kind": kind, "params": params or {},
                "submitted_by": _SUBMITTED_BY}
        if env:
            body["env"] = env
        r = requests.post(f"{self.base_url}/submit", json=body, timeout=30)
        r.raise_for_status()
        return r.json()["job_id"]

    def get_diagnostic_result(self, job_id: str) -> dict:
        r = requests.get(f"{self.base_url}/diagnostic_result/{job_id}", timeout=30)
        r.raise_for_status()
        return r.json()

    def stream_progress(self, job_id: str, callback) -> None:
        """Calls callback(event_dict) for every progress event of the job, and always ends with
        a terminal event ({"status": "done" | "failed" | "cancelled", ...}).

        A job that crashes (or is cancelled) closes its stdout without printing a final
        progress line. `/progress/{job_id}` (server/api.py) yields a synthesized final event in
        that case; this loop also synthesizes one itself (querying /status once) if the stream
        ends without one, so a caller can always tell "the job finished" apart from "the
        connection stopped because something went wrong".
        """
        saw_terminal_event = False
        with requests.get(f"{self.base_url}/progress/{job_id}", stream=True, timeout=None) as r:
            for line in r.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                try:
                    event = json.loads(line[len("data:"):].strip())
                except json.JSONDecodeError:
                    continue
                callback(event)
                if event.get("status") in ("done", "failed", "cancelled"):
                    saw_terminal_event = True
                    return
        if not saw_terminal_event:
            try:
                r = requests.get(f"{self.base_url}/status/{job_id}", timeout=10)
                status = r.json() if r.ok else {}
            except requests.RequestException:
                status = {}
            callback({"status": status.get("status", "failed"), "error": status.get("error")})

    def download(self, job_id: str, local_path: str, progress_callback=None) -> None:
        """Raises (and removes any partial local_path) if the transfer is short, even when the
        underlying connection drop looks "clean" to requests: killing the server process
        mid-transfer can close the socket in a way that ends r.iter_content()'s loop WITHOUT
        raising, so a silent truncated-but-no-exception download is a real failure mode. Left
        unchecked, this leaves a file that looks like a normal completed download (right name,
        plausible size) until something tries to open it later and hits an HDF5 "bad object
        header"/"truncated file" error, by then disconnected from whatever actually caused it.
        """
        try:
            with requests.get(f"{self.base_url}/download/{job_id}", stream=True, timeout=None) as r:
                r.raise_for_status()
                total = int(r.headers.get("Content-Length", 0))
                done = 0
                with open(local_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 16):
                        f.write(chunk)
                        done += len(chunk)
                        if progress_callback:
                            progress_callback(done, total)
                if total and done != total:
                    raise IOError(f"download incomplete: got {done}/{total} bytes for job {job_id}")
        except Exception:
            if os.path.exists(local_path):
                os.remove(local_path)
            raise

    def cancel(self, job_id: str) -> None:
        requests.delete(f"{self.base_url}/cancel/{job_id}", timeout=10)

    def finish_early(self, job_id: str) -> None:
        requests.post(f"{self.base_url}/finish_early/{job_id}", timeout=10)

    def get_job_status(self, job_id: str) -> dict:
        """One job's status.json, via GET /status/{job_id}. Unlike list_jobs() this is O(1) in
        the number of accumulated jobs, so it is the right call for re-attaching to a job whose
        progress STREAM dropped: the stream breaking says nothing about the job, which is very
        often still running happily on the server."""
        r = requests.get(f"{self.base_url}/status/{job_id}", timeout=30)
        r.raise_for_status()
        return r.json()

    def list_jobs(self) -> list:
        """timeout=60: /jobs reads every job's status.json in a plain Python loop
        (JobManager.list_jobs), so its cost scales with the total number of jobs ever
        submitted, not just currently-running ones (tens of seconds for several thousand
        accumulated jobs). Deleting old done/failed/cancelled jobs (delete_job) keeps this call
        fast, quite apart from the disk space it frees (MODEL.md Section 16.2)."""
        r = requests.get(f"{self.base_url}/jobs", timeout=60)
        r.raise_for_status()
        return r.json()

    def list_jobs_with_sizes(self) -> list:
        """Like list_jobs(), plus each job's on-disk size in bytes -- for deciding which jobs
        to delete when cleaning up server disk space. Slower than list_jobs() (walks every
        job's directory tree server-side), so not meant for the normal progress-polling path.
        timeout=90: this does MORE per-job work than list_jobs (a full directory-tree walk, not
        just one status.json read), so it scales at least as badly with the number of
        accumulated jobs."""
        r = requests.get(f"{self.base_url}/jobs_with_sizes", timeout=90)
        r.raise_for_status()
        return r.json()

    def delete_job(self, job_id: str, force: bool = False) -> None:
        """Permanently deletes a job's output from the server to free disk space. Raises if the
        job is marked "running" unless force=True (see JobManager.delete_job)."""
        r = requests.delete(f"{self.base_url}/jobs/{job_id}", params={"force": force}, timeout=15)
        if r.status_code == 409:
            raise ValueError(r.json().get("detail", "job is running"))
        r.raise_for_status()

    def close(self):
        if self._tunnel_proc is not None:
            self._tunnel_proc.terminate()
            self._tunnel_proc = None


class LocalConnection:
    """Same interface as ServerConnection but runs the simulation as a local subprocess
    (MODEL.md Section 16.6). Wraps server.job_manager.JobManager directly, since local mode
    means the caller and the "server" logic are on the same machine anyway.
    """

    def __init__(self, jobs_dir: str = None):
        sys.path.insert(0, str(PROJECT_ROOT))
        from server.job_manager import JobManager
        self._manager = JobManager(jobs_dir=jobs_dir)

    def connect(self, timeout: float = 0.0) -> bool:
        return True

    def prepare(self, config_dict: dict) -> dict:
        from config import SimulationConfig
        from particles import init_particles
        d = dict(config_dict)
        d.pop("omega", None)
        d.pop("num_particles", None)
        config = SimulationConfig().with_updates(**d)
        particles = init_particles(config)
        return {
            "n_particles": int(particles["pos_body"].shape[0]),
            "positions_body": particles["pos_body"].tolist(),
            "n_e": particles["n_e"].tolist(),
            "n_m": particles["n_m"].tolist(),
            "f_hat": particles["f_hat"].tolist(),
            "beam_waist": config.beam_waist,
            "sail_radius": config.sail_radius,
            "initial_position": list(config.initial_position),
            "initial_quat": list(config.initial_orientation_quat),
            "initial_angular_velocity": list(config.initial_angular_velocity),
            "polarizability_model": config.polarizability_model,
        }

    def submit(self, config_dict: dict, name: str = "", env: dict = None) -> str:
        return self._manager.submit(config_dict, name=name, env=env, submitted_by=_SUBMITTED_BY)

    def submit_diagnostic(self, kind: str, config_dict: dict, params: dict = None,
                           env: dict = None) -> str:
        """See ServerConnection.submit_diagnostic -- identical contract, running the same
        diagnostics_runner.py as a local subprocess (LocalConnection's whole point, Section
        16.6) rather than over SSH, but through the exact same JobManager.submit(kind=...)."""
        return self._manager.submit(config_dict, name="", kind=kind, params=params or {}, env=env,
                                     submitted_by=_SUBMITTED_BY)

    def get_diagnostic_result(self, job_id: str) -> dict:
        path = self._manager.diagnostic_result_path(job_id)
        with open(path) as f:
            return json.load(f)

    def stream_progress(self, job_id: str, callback) -> None:
        """Same contract as ServerConnection.stream_progress. A crashed subprocess (e.g. an
        unhandled exception on the very first timestep) exits without printing a final
        progress line; this loop then calls back with a synthesized terminal event built from
        status.json, so a run that crashes looks different from one that's still in
        progress."""
        offset = 0
        while True:
            lines, offset = self._manager.read_new_progress_lines(job_id, offset)
            for line in lines:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                callback(event)
                if event.get("status") == "done":
                    return
            status = self._manager.get_status(job_id)
            if status.get("status") in ("done", "cancelled", "failed"):
                callback({"status": status.get("status"), "error": status.get("error")})
                return
            time.sleep(0.5)

    def download(self, job_id: str, local_path: str, progress_callback=None) -> None:
        src = self._manager.output_path(job_id)
        shutil.copy(src, local_path)
        if progress_callback:
            size = os.path.getsize(local_path)
            progress_callback(size, size)

    def cancel(self, job_id: str) -> None:
        self._manager.cancel(job_id)

    def finish_early(self, job_id: str) -> None:
        self._manager.finish_early(job_id)

    def get_job_status(self, job_id: str) -> dict:
        """Same contract as ServerConnection.get_job_status: one job's status, cheaply."""
        return self._manager.get_status(job_id)

    def list_jobs(self) -> list:
        return self._manager.list_jobs()

    def list_jobs_with_sizes(self) -> list:
        return self._manager.list_jobs_with_sizes()

    def delete_job(self, job_id: str, force: bool = False) -> None:
        self._manager.delete_job(job_id, force=force)

    def close(self):
        pass
