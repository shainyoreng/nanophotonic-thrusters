"""HDF5 read/write (MODEL.md Section 11).

Datasets are resizable (maxshape=(None, ...)) so a run that ends early (a stop request or
auto_stop_sail_when_escaping, Sections 10.2 and 16.2) still produces a fully valid file with
T = saved steps actually completed (see MODEL.md Section 15, pitfall 13 -- never assume T
from config alone).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np


def _growable(group: h5py.Group, name: str, per_step_shape: tuple, dtype, compress: bool = False):
    shape = (0,) + per_step_shape
    maxshape = (None,) + per_step_shape
    chunks = (1,) + per_step_shape if per_step_shape else (1,)
    kwargs = {}
    if compress:
        kwargs["compression"] = "gzip"
        kwargs["compression_opts"] = 4
    return group.create_dataset(name, shape=shape, maxshape=maxshape, dtype=dtype, chunks=chunks, **kwargs)


def _append(ds: h5py.Dataset, value) -> None:
    n = ds.shape[0]
    ds.resize(n + 1, axis=0)
    ds[n] = value


class SimulationWriter:
    """Incrementally writes one simulation run to an HDF5 file, one saved step at a time."""

    def __init__(self, path: str, config, particles: dict, dt_sim: float, dt_save: float,
                 simulation_name: str = ""):
        self.f = h5py.File(path, "w")
        n = particles["pos_body"].shape[0]

        meta = self.f.create_group("metadata")
        meta.create_dataset("config_json", data=json.dumps(config.to_json_dict()))
        meta.create_dataset("dt_sim", data=dt_sim)
        meta.create_dataset("dt_save", data=dt_save)
        meta.create_dataset("n_particles", data=n)
        meta.create_dataset("creation_timestamp", data=datetime.now(timezone.utc).isoformat())
        meta.create_dataset("simulation_name", data=simulation_name)

        # Standalone, human-readable copy of the fully-resolved config (every value already
        # computed to a plain number -- e.g. `omega`'s actual rad/s, not "2*pi*C0/wavelength"; a
        # real (3,3) moment_of_inertia matrix, not the expression that built it) next to the .h5
        # output. Lets the run's exact config be inspected with a text editor or diffed against
        # another run's config.json without needing h5py to open metadata/config_json above.
        config_dict = config.to_json_dict()
        config_dict["num_particles"] = n
        Path(path).with_suffix(".config.json").write_text(json.dumps(config_dict, indent=2))

        pgrp = self.f.create_group("particles")
        pgrp.create_dataset("pos_body", data=particles["pos_body"])
        pgrp.create_dataset("n_e", data=particles["n_e"])
        pgrp.create_dataset("n_m", data=particles["n_m"])

        self.t_ds = _growable(self.f.create_group("time"), "t", (), np.float64)

        sail = self.f.create_group("sail_state")
        self.r_com_ds = _growable(sail, "r_com", (3,), np.float64)
        self.v_com_ds = _growable(sail, "v_com", (3,), np.float64)
        self.q_ds = _growable(sail, "q", (4,), np.float64)
        self.omega_body_ds = _growable(sail, "omega_body", (3,), np.float64)

        forces = self.f.create_group("forces")
        self.F_total_ds = _growable(forces, "F_total", (3,), np.float64)
        self.tau_total_ds = _growable(forces, "tau_total", (3,), np.float64)
        self.F_particle_ds = _growable(forces, "F_particle", (n, 3), np.float64, compress=True)
        self.energy_ds = _growable(forces, "energy_kinetic", (), np.float64)

        dipoles = self.f.create_group("dipoles")
        self.p_real_ds = _growable(dipoles, "p_real", (n, 3), np.float64, compress=True)
        self.p_imag_ds = _growable(dipoles, "p_imag", (n, 3), np.float64, compress=True)
        self.m_real_ds = _growable(dipoles, "m_real", (n, 3), np.float64, compress=True)
        self.m_imag_ds = _growable(dipoles, "m_imag", (n, 3), np.float64, compress=True)

        field = self.f.create_group("field")
        self.ext_ds = _growable(field, "extinction_cross_section", (), np.float64)

    def append_step(self, t, r_com, v_com, q, omega_body, F_total, tau_total,
                     F_particle, p, m, energy_kinetic, extinction_cross_section):
        _append(self.t_ds, t)
        _append(self.r_com_ds, r_com)
        _append(self.v_com_ds, v_com)
        _append(self.q_ds, q)
        _append(self.omega_body_ds, omega_body)
        _append(self.F_total_ds, F_total)
        _append(self.tau_total_ds, tau_total)
        _append(self.F_particle_ds, F_particle)
        _append(self.p_real_ds, p.real)
        _append(self.p_imag_ds, p.imag)
        _append(self.m_real_ds, m.real)
        _append(self.m_imag_ds, m.imag)
        _append(self.ext_ds, extinction_cross_section)

    def close(self):
        self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def load_simulation(path: str) -> dict:
    """Reads a simulation output file back into a plain dict of numpy arrays / scalars.
    T is read from the actual dataset shape, never assumed from config (pitfall #13)."""
    with h5py.File(path, "r") as f:
        out = {
            "config_json": f["metadata/config_json"][()],
            "dt_sim": f["metadata/dt_sim"][()],
            "dt_save": f["metadata/dt_save"][()],
            "n_particles": int(f["metadata/n_particles"][()]),
            "simulation_name": (f["metadata/simulation_name"][()].decode()
                                 if isinstance(f["metadata/simulation_name"][()], bytes)
                                 else f["metadata/simulation_name"][()]),
            "t": f["time/t"][()],
            "r_com": f["sail_state/r_com"][()],
            "v_com": f["sail_state/v_com"][()],
            "q": f["sail_state/q"][()],
            "omega_body": f["sail_state/omega_body"][()],
            "F_total": f["forces/F_total"][()],
            "tau_total": f["forces/tau_total"][()],
            "F_particle": f["forces/F_particle"][()],
            "energy_kinetic": f["forces/energy_kinetic"][()],
            "p": f["dipoles/p_real"][()] + 1j * f["dipoles/p_imag"][()],
            "m": f["dipoles/m_real"][()] + 1j * f["dipoles/m_imag"][()],
            "pos_body": f["particles/pos_body"][()],
            "n_e": f["particles/n_e"][()],
            "n_m": f["particles/n_m"][()],
            "extinction_cross_section": f["field/extinction_cross_section"][()],
        }
    return out
