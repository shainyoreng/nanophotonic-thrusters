"""FastAPI server (MODEL.md Section 16.1-16.2). Run with:
    uvicorn server.api:app --host 0.0.0.0 --port 8765
"""
from __future__ import annotations

import asyncio
import json
import socket
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import SimulationConfig
from particles import init_particles
from server.job_manager import JobManager

app = FastAPI(title="Light Sail Simulation Server")
manager = JobManager()


def _config_from_dict(config_dict: dict) -> SimulationConfig:
    d = dict(config_dict)
    d.pop("omega", None)
    d.pop("num_particles", None)
    return SimulationConfig().with_updates(**d)


@app.get("/status")
def status():
    # "hostname" lets a client confirm it is talking to the machine it meant to. The SSH tunnel
    # is a fixed local port, so if any other tunnel already holds that port -- a leftover from
    # another script, say -- a new ssh -L silently fails to bind and every request travels
    # down the EXISTING tunnel instead, to whatever host that one points at. See
    # ServerConnection.connect, which rejects that rather than running the job on the wrong
    # machine.
    return {"status": "ok", "hostname": socket.gethostname()}


@app.post("/prepare")
def prepare(config_dict: dict):
    config = _config_from_dict(config_dict)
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


@app.post("/submit")
def submit(body: dict):
    config_dict = body.get("config", body)
    name = body.get("name", "")
    env = body.get("env") or None  # optional per-job env vars, e.g. OMP_NUM_THREADS
    kind = body.get("kind", "simulation")  # "simulation" | a diagnostics_runner.py job kind
    params = body.get("params") or None    # kind-specific params, see JobManager.submit
    submitted_by = body.get("submitted_by", "")  # local username of the submitter, see
                                                   # JobManager.submit
    job_id = manager.submit(config_dict, name=name, env=env, kind=kind, params=params,
                             submitted_by=submitted_by)
    return {"job_id": job_id, "queued": False, "estimated_start": None}


@app.get("/status/{job_id}")
def job_status(job_id: str):
    return manager.get_status(job_id)


@app.get("/jobs")
def jobs():
    return manager.list_jobs()


@app.get("/jobs_with_sizes")
def jobs_with_sizes():
    """Like /jobs, plus each job's on-disk size in bytes -- meant for cleaning up server disk
    space, not the normal run/progress flow, since walking every job's directory tree on every
    call is too expensive to fold into the frequently-polled /jobs endpoint."""
    return manager.list_jobs_with_sizes()


@app.get("/progress/{job_id}")
async def progress(job_id: str):
    async def event_stream():
        """Streams the job's progress lines as Server-Sent Events. A crashed subprocess (e.g.
        an unhandled exception on the very first timestep) exits without ever printing a final
        "done" progress line; in that case (status.json says "failed"/"cancelled"/"done" and no
        new lines are left) one synthesized terminal event is yielded, so the client
        (connection.py's ServerConnection.stream_progress) can distinguish a failure from a
        completion it merely missed."""
        offset = 0
        while True:
            lines, offset = manager.read_new_progress_lines(job_id, offset)
            for line in lines:
                yield f"data: {line}\n\n"
                try:
                    if json.loads(line).get("status") == "done":
                        return
                except json.JSONDecodeError:
                    pass
            status = manager.get_status(job_id)
            if status.get("status") in ("done", "cancelled", "failed") and not lines:
                yield f"data: {json.dumps({'status': status.get('status'), 'error': status.get('error')})}\n\n"
                return
            await asyncio.sleep(0.5)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/download/{job_id}")
def download(job_id: str):
    path = manager.output_path(job_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="output not found")
    return FileResponse(str(path), media_type="application/octet-stream", filename="output.h5")


@app.get("/diagnostic_result/{job_id}")
def diagnostic_result(job_id: str):
    """Fetches a diagnostics job's JSON result (see JobManager.submit's `kind`) --
    diagnostics_runner.py's counterpart to /download for a simulation's output.h5. A plain
    JSON response, not FileResponse: the result holds forces, torques, stiffnesses or small
    grids, never the dense (6N)x(6N) matrix, which does not leave the job's process."""
    path = manager.diagnostic_result_path(job_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="result not found")
    return json.loads(path.read_text())


@app.post("/finish_early/{job_id}")
def finish_early(job_id: str):
    manager.finish_early(job_id)
    return {"ok": True}


@app.delete("/cancel/{job_id}")
def cancel(job_id: str):
    manager.cancel(job_id)
    return {"ok": True}


@app.delete("/jobs/{job_id}")
def delete_job(job_id: str, force: bool = False):
    """Permanently deletes a job's directory (output.h5 + progress.jsonl + status.json) to
    free server disk space -- see JobManager.delete_job for the force=True / stale-"running"-
    status story."""
    try:
        manager.delete_job(job_id, force=force)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"ok": True}
