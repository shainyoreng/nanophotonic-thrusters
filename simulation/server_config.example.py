"""Template for the job-server settings (MODEL.md Section 16.5).

Copy this file to `server_config.py` (same folder) and fill in your own machines.
`server_config.py` is specific to your installation -- host names, account, key path -- and
should not be committed.

Only scripts that send jobs to a remote job server import `server_config`; they read
`CPU_SERVER` (and, where a second machine is used, `GPU_SERVER`). The physics modules,
simulator.py, diagnostics_runner.py, connection.py and every plotting script that works from
the data files shipped with the repository do not need it.

Usage:

    import server_config
    from connection import ServerConnection
    s = server_config.CPU_SERVER
    conn = ServerConnection(s.host, s.user, port=s.local_port, remote_port=s.remote_port,
                            key_path=s.ssh_key)
    if not conn.connect(timeout=30):
        raise RuntimeError(f"cannot reach {s.host}")
"""
import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class ServerConfig:
    host: str                          # host name or address of the machine running the job server
    user: str                          # SSH account on that machine
    ssh_key: Optional[str] = None      # path to a private key without passphrase, or None to
                                       # use ssh-agent / the default keys
    local_port: int = 8765             # local end of the SSH tunnel; must be free, and must be
                                       # DIFFERENT for every server used at the same time
    remote_port: int = 8765            # port the job server (uvicorn) listens on at the server
    jobs_dir: Optional[str] = None     # directory on the SERVER for job output; None = the
                                       # folder `jobs/` next to the simulation modules. Pass it
                                       # to the server process as $LIGHTSAIL_JOBS_DIR.
    cores: Optional[int] = None        # physical CPU cores of the server, used to choose the
                                       # number of BLAS threads per job when several jobs run
                                       # at once (cores // number of concurrent jobs)


# Placeholders: replace every value below.
CPU_SERVER = ServerConfig(
    host="cpu-server.example.org",
    user="your_user_name",
    ssh_key=os.path.expanduser("~/.ssh/your_private_key"),
    local_port=8765,
    cores=64,
    jobs_dir=None,
)

GPU_SERVER = ServerConfig(
    host="gpu-server.example.org",
    user="your_user_name",
    ssh_key=os.path.expanduser("~/.ssh/your_private_key"),
    local_port=8766,
    cores=32,
    jobs_dir=None,
)
