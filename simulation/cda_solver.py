"""6N x 6N Coupled Dipole Approximation solver (MODEL.md Section 6).

Works entirely in B-convention (never H). The Green's-function prefactors were derived in SI
and cross-checked against Sersic et al. (arXiv:1012.3671) -- see MODEL.md Sections 6.2/6.3.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla

from constants import C0, EPS0, MU0
from polarizability import get_dynamic_alpha_blocks
from quaternion import quat_rotate, quat_rotate_inverse, quat_to_rotmat


def compute_green_functions(pos_lab: np.ndarray, omega: float, field_regime: str = "full",
                             pos_obs: np.ndarray = None):
    """G_EE, G_cross: shape (N_obs, N_src, 3, 3) each.

    field_regime: "full" | "near_field_only" | "far_field_only" (MODEL.md Section 10.1 item 9).

    pos_obs: observation (field) points, shape (N_obs,3). Defaults to None, meaning "self-
    pairing" -- observation points ARE the source points (pos_lab), i.e. every particle's field
    at every OTHER particle's position, which is what the CDA solve (Section 6.1) and
    total_fields (Section 7.3) need; in that case the self-term (i==j) is zeroed (Section 6.4),
    since that self-interaction is already accounted for in alpha_dynamic, not in this tensor.
    When pos_obs is given explicitly (observation points distinct from the source/particle
    positions -- e.g. the points of a far-field radiation-pattern sphere), there is no
    self-term to zero (no observation point coincides with a source), and the result is
    generally rectangular (N_obs != N_src).
    """
    self_pairing = pos_obs is None
    if self_pairing:
        pos_obs = pos_lab
    n_src = pos_lab.shape[0]
    k = omega / C0

    diff = pos_obs[:, None, :] - pos_lab[None, :, :]      # (N_obs,N_src,3), r_obs - r_src
    R = np.linalg.norm(diff, axis=-1)                      # (N_obs,N_src)
    R_safe = np.where(R == 0.0, 1.0, R)                    # avoid div-by-zero on the diagonal
    r_hat = diff / R_safe[..., None]

    I3 = np.eye(3)
    rr = np.einsum("ijk,ijl->ijkl", r_hat, r_hat)          # (N_obs,N_src,3,3)
    phase = np.exp(1j * k * R_safe) / (4 * np.pi * R_safe)  # (N_obs,N_src)

    far_term = (k ** 2) * (I3[None, None, :, :] - rr)
    near_term = (1j * k / R_safe - 1.0 / R_safe ** 2)[..., None, None] * (I3[None, None, :, :] - 3 * rr)
    if field_regime == "near_field_only":
        far_term = np.zeros_like(far_term)
    elif field_regime == "far_field_only":
        near_term = np.zeros_like(near_term)
    G_EE = phase[..., None, None] * (far_term + near_term)

    # Build [r_hat x] as an explicit (N_obs,N_src,3,3) matrix: (M @ v) = r_hat x v.
    cross_matrix = np.zeros(diff.shape[:2] + (3, 3))
    cross_matrix[..., 0, 1] = -r_hat[..., 2]
    cross_matrix[..., 0, 2] = r_hat[..., 1]
    cross_matrix[..., 1, 0] = r_hat[..., 2]
    cross_matrix[..., 1, 2] = -r_hat[..., 0]
    cross_matrix[..., 2, 0] = -r_hat[..., 1]
    cross_matrix[..., 2, 1] = r_hat[..., 0]

    far_cross = (k ** 2) * phase
    near_cross = (1j * k / R_safe) * phase
    if field_regime == "near_field_only":
        far_cross = np.zeros_like(far_cross)
    elif field_regime == "far_field_only":
        near_cross = np.zeros_like(near_cross)
    G_cross = (far_cross + near_cross)[..., None, None] * cross_matrix

    if self_pairing:
        diag = np.arange(n_src)
        G_EE[diag, diag] = 0.0
        G_cross[diag, diag] = 0.0
    return G_EE, G_cross


def _assemble_g6(G_EE: np.ndarray, G_cross: np.ndarray) -> np.ndarray:
    """Combine G_EE, G_cross (N_obs,N_src,3,3) into the (N_obs,N_src,6,6) dyadic mapping
    [p_j;m_j] -> [E_i;B_i] (MODEL.md Section 6.3's E_from_p/E_from_m/B_from_p/B_from_m,
    verified formulas). N_obs and N_src need not be equal (see compute_green_functions)."""
    n_obs, n_src = G_EE.shape[0], G_EE.shape[1]
    g6 = np.zeros((n_obs, n_src, 6, 6), dtype=complex)
    g6[:, :, 0:3, 0:3] = (1.0 / EPS0) * G_EE
    g6[:, :, 0:3, 3:6] = -MU0 * C0 * G_cross
    g6[:, :, 3:6, 0:3] = MU0 * C0 * G_cross
    g6[:, :, 3:6, 3:6] = MU0 * G_EE
    return g6


def green_gradient_flat(pos: np.ndarray, omega: float, field_regime: str = "full",
                        h: float = 2e-10, chunk: int = 256) -> np.ndarray:
    """The three (6N,6N) operators D[b], b = x, y, z, with (D[b] @ d)[6i+c] the derivative along
    b of component c of the rescattered [E;B] at particle i -- the field of every OTHER
    particle's dipoles d (6N, particle-major, as in M_body), particle i's own excluded.

    Built by central differences of compute_green_functions in the OBSERVATION point,
    r_i -> r_i +- h e_b, with the sources fixed, so it is the gradient of exactly the field
    total_fields adds (same Green's tensors, same prefactors, same field_regime). With h = 0.2 nm
    the truncation error is ~(kh)^2/6 ~ 2e-7 relative in the radiative zone (less near a source
    microns away) and the round-off ~eps kR/(kh) ~ 1e-10 even at R = 100 um; checked against the
    analytic gradient of the dipole fields. Rows are built `chunk` particles at a time, so the
    only large arrays are the three operators themselves (3 x (6N)^2 complex: 5.6 GB at
    N = 1800).
    Positions in whatever frame the result should be in (body frame for a CDAMatrixCache)."""
    pos = np.asarray(pos, dtype=float)
    n = pos.shape[0]
    D = np.zeros((3, 6 * n, 6 * n), dtype=complex)
    for i0 in range(0, n, chunk):
        i1 = min(n, i0 + chunk)
        rows = np.arange(i1 - i0)
        for b in range(3):
            step = np.zeros(3)
            step[b] = h
            acc = None
            for sgn in (1.0, -1.0):
                G_EE, G_cross = compute_green_functions(pos, omega, field_regime,
                                                        pos_obs=pos[i0:i1] + sgn * step)
                G_EE[rows, i0 + rows] = 0.0            # a particle's own field is not rescattered
                G_cross[rows, i0 + rows] = 0.0
                g6 = _assemble_g6(G_EE, G_cross)       # (chunk, N, 6, 6)
                acc = sgn * g6 if acc is None else acc + sgn * g6
            D[b, 6 * i0:6 * i1, :] = (acc / (2.0 * h)).transpose(0, 2, 1, 3).reshape(6 * (i1 - i0), 6 * n)
    return D


def flatten_g6(g6: np.ndarray) -> np.ndarray:
    """(N,N,6,6) Green's tensor -> the plain (6N,6N) matrix that applies it, so a scattered-field
    sum is one BLAS call instead of an einsum over a 4-D tensor. g6[i,j,k,l] maps particle j's
    component l to particle i's component k, so the transpose to (i,k,j,l) is what puts reshape's
    row and column on (particle*6 + component) -- the same convention as M_body."""
    n = g6.shape[0]
    return np.ascontiguousarray(g6.transpose(0, 2, 1, 3).reshape(6 * n, 6 * n))


class CDAMatrixCache:
    """Precomputed body-frame CDA operator (MODEL.md Section 6.5's matrix-precomputation
    optimization, config.enable_cda_matrix_precomputation).

    The full 6N x 6N matrix M(q) at orientation q satisfies M(q) = Rot(q) @ M_body @ Rot(q)^T,
    where Rot(q) is the block-diagonal operator applying the SAME 3x3 rotation R(q) to both the
    p- and m-halves of every particle's 6-vector. This holds because every ingredient of M is
    built purely from outer/cross products of vectors that themselves rotate rigidly with the
    body (the per-particle polarizability from n_e/n_m, the Green's tensors from r_hat) -- so
    M's value at any orientation is just a similarity transform, by that same rotation, of its
    value at the body frame's identity orientation. Consequences, since Rot(q) is orthogonal
    (Rot(q)^-1 = Rot(q)^T):

        M(q) @ d = b   <=>   M_body @ (Rot(q)^T d) = Rot(q)^T b

    so the O((6N)^3) factorization of M_body is paid ONCE; every later solve needs only two
    O(N) per-particle rotations (_rotate6/_rotate6_inverse) and one O((6N)^2) back-substitution
    (solve_cda's cached path) in place of a fresh O((6N)^3) linear solve. The same trick lets
    total_fields() reuse g6_flat instead of rebuilding the Green's-function tensors every step.

    **This cache stores an LU factorization and never forms M_body^-1.** Measured at
    N=640 (6N=3840): lu_factor 0.73 s vs np.linalg.inv 1.50 s to build, and applying the
    factorization costs the same O((6N)^2) per right-hand side as a matrix-vector product
    with an explicit inverse would -- so the inverse is strictly worse on both counts, since
    the number of right-hand sides per factorization is small (2-4 in the diagnostics sweeps,
    1 per RK4 stage in a run). The factorization is also the more accurate of the two: against
    an uncached np.linalg.solve of the same system at N=640, the LU cache agrees to 1.4e-8 in
    F_total where an explicit inverse manages 8.8e-8.

    On the accuracy of EITHER route at large N: this system is severely ill-conditioned at
    sub-wavelength spacing (measured cond(M) = 1.9e18 at N=240, a = 2.3 um -- see MODEL.md
    Section 15, pitfall 8, strong near-field coupling), so the cached and uncached solutions
    can differ in
    the 6th significant figure even though both are backward-stable (measured relative residual
    ||Md-b||/||b||: 2.8e-14 cached vs 2.6e-14 direct at N=640). Neither is "the" right answer
    to more digits than that; the difference is the conditioning of the physics, not a defect
    of the shortcut. Worth knowing before reading much into the last digits of anything derived
    from these dipoles.

    Only valid when every particle's polarizability is a FIXED function of its body-frame
    orientation -- i.e. config.enable_doppler_shifted_polarizability=False. Doppler shifting
    makes alpha_i depend on the particle's instantaneous lab-frame velocity, which does not
    simply rotate with q, breaking the covariance above. _particle_pipeline (integrator.py)
    enforces this override unconditionally, regardless of what a caller passes in here.
    """

    __slots__ = ("lu_piv", "g6_flat", "grad_flat")

    def __init__(self, g6_flat: np.ndarray = None, lu_piv=None, g6_body: np.ndarray = None,
                 grad_flat: np.ndarray = None):
        if lu_piv is None:
            raise ValueError("CDAMatrixCache needs an LU factorization (lu_piv)")
        self.lu_piv = lu_piv
        self.g6_flat = flatten_g6(g6_body) if g6_flat is None else g6_flat
        # (3, 6N, 6N) body-frame gradient operators (green_gradient_flat), or None when the
        # config does not ask for the rescattered field's gradient.
        self.grad_flat = grad_flat

    def solve(self, b: np.ndarray) -> np.ndarray:
        """Solve M_body @ d = b, for b of shape (6N,) or (6N, K) -- one O((6N)^2) back-
        substitution per column against the factorization built once."""
        return sla.lu_solve(self.lu_piv, b)

    @property
    def g6_body(self) -> np.ndarray:
        """The (N,N,6,6) tensor form, as a free view of g6_flat (both reshape and transpose are
        views here) -- kept for callers that want to index single (i,j) blocks."""
        n = self.g6_flat.shape[0] // 6
        return self.g6_flat.reshape(n, 6, n, 6).transpose(0, 2, 1, 3)


def build_cda_matrix_cache(particles: dict, config, progress_callback=None,
                            g6_flat: np.ndarray = None, grad_flat: np.ndarray = None) -> "CDAMatrixCache":
    """Build a CDAMatrixCache once per run from the particles' fixed body-frame geometry
    (particles["pos_body"], particles["n_e"], particles["n_m"]) and the nominal (non-Doppler)
    drive frequency omega=config.omega -- the assumption that makes the cache valid (see
    CDAMatrixCache's docstring).

    progress_callback: optional callable(stage: str), invoked before each of this function's
    stages -- this is the ONE-TIME O(N^3) inversion the whole cache exists to avoid paying
    every timestep (Section 6.5), but that up-front cost is still real and grows fast with N,
    so simulator.py wires this into the same progress-reporting mechanism used for the main
    time-stepping loop (Section 16.2) rather than leaving a client with no progress
    information for however long this takes.
    """
    def _report(stage):
        if progress_callback:
            progress_callback(stage)

    pos_body = particles["pos_body"]
    n_e_body = particles["n_e"]
    n_m_body = particles["n_m"]
    f_hat_body = particles["f_hat"]
    n = pos_body.shape[0]

    omega_nominal = config.omega
    k_nominal = omega_nominal / C0
    _report("computing polarizabilities")
    alpha_blocks = get_dynamic_alpha_blocks(
        config, n_e_body, n_m_body, f_hat_body, omega_nominal, k_nominal)
    alpha6 = np.zeros((n, 6, 6), dtype=complex)
    alpha6[:, 0:3, 0:3] = alpha_blocks["alpha_ee"]
    alpha6[:, 0:3, 3:6] = alpha_blocks["alpha_em"]
    alpha6[:, 3:6, 0:3] = alpha_blocks["alpha_me"]
    alpha6[:, 3:6, 3:6] = alpha_blocks["alpha_mm"]

    # g6_flat depends only on the body-frame POSITIONS and omega -- not on n_e/n_m/f_hat, and so
    # not on config.theta. A caller sweeping orientation at fixed geometry (e.g.
    # diagnostics_runner.run_stability_map_column, one cache per tilt angle) can therefore build
    # it once and pass it in here for every cache in the sweep.
    if g6_flat is None:
        _report("computing Green's functions")
        G_EE, G_cross = compute_green_functions(pos_body, omega_nominal, config.cda_field_regime)
        g6_flat = flatten_g6(_assemble_g6(G_EE, G_cross))

    _report("assembling matrix")
    # M_body[6i+a, 6j+c] = -(alpha_i @ g6[i,j])[a,c] off the diagonal, I6 on it. Written as one
    # batched (N,6,6) @ (N,6,6N) matmul rather than an N^2 Python loop over 6x6 blocks -- the
    # same matrix, but such a loop costs ~0.65 s at N=640 purely in per-block numpy-call
    # overhead, which matters once a cache is built per orientation rather than once per run.
    # g6_flat viewed as (N,6,6N) is already in M_body's own row/col convention, so the product
    # reshapes straight into M_body with no further transpose of a 236 MB array.
    M_body = -np.matmul(alpha6, g6_flat.reshape(n, 6, 6 * n))
    M_body = M_body.reshape(6 * n, 6 * n)
    block = (np.arange(n) * 6)[:, None] + np.arange(6)
    M_body[block[:, :, None], block[:, None, :]] = np.eye(6, dtype=complex)

    # An LU factorization, never an explicit inverse: cheaper to build, more accurate, and the
    # same cost per right-hand side afterwards (see CDAMatrixCache's docstring for the numbers).
    # The rescattered field's gradient operators depend, like g6_flat, only on the body-frame
    # positions and omega, so a caller sweeping orientation can pass one set in for every cache.
    if grad_flat is None and getattr(config, "include_scattered_field_gradient", False):
        _report("computing Green's-function gradients")
        grad_flat = green_gradient_flat(pos_body, omega_nominal, config.cda_field_regime)

    _report("factorizing matrix (dominant cost, scales as N^3)")
    return CDAMatrixCache(g6_flat=g6_flat, lu_piv=sla.lu_factor(M_body), grad_flat=grad_flat)


def _rotate6(q: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Apply the per-particle block-diagonal rotation diag(R(q), R(q)) to x, shape (N,6)."""
    out = np.empty_like(x)
    out[:, 0:3] = quat_rotate(q, x[:, 0:3])
    out[:, 3:6] = quat_rotate(q, x[:, 3:6])
    return out


def _rotate6_inverse(q: np.ndarray, x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    out[:, 0:3] = quat_rotate_inverse(q, x[:, 0:3])
    out[:, 3:6] = quat_rotate_inverse(q, x[:, 3:6])
    return out


def solve_cda(pos_lab: np.ndarray, E_inc: np.ndarray, B_inc: np.ndarray, alpha_blocks: dict, config,
              matrix_cache: "CDAMatrixCache" = None, q: np.ndarray = None):
    """Solve the coupled-dipole system for p, m at each of N particles.

    alpha_blocks: dict with keys alpha_ee, alpha_em, alpha_me, alpha_mm, each (N,3,3) complex
    (already the radiation-reaction-corrected "dynamic" polarizability).
    E_inc, B_inc: (N,3) complex, already in whatever frame the caller wants solved (Section 6.6
    boosts these into the sail rest frame before calling this function).
    matrix_cache, q: if matrix_cache is given (a CDAMatrixCache from build_cda_matrix_cache),
    solves via the rotation-covariance shortcut (CDAMatrixCache docstring) using the current
    orientation quaternion q, instead of rebuilding and solving the full 6N x 6N system.

    Returns p, m: (N,3) complex.
    """
    n = pos_lab.shape[0]
    alpha6 = np.zeros((n, 6, 6), dtype=complex)
    alpha6[:, 0:3, 0:3] = alpha_blocks["alpha_ee"]
    alpha6[:, 0:3, 3:6] = alpha_blocks["alpha_em"]
    alpha6[:, 3:6, 0:3] = alpha_blocks["alpha_me"]
    alpha6[:, 3:6, 3:6] = alpha_blocks["alpha_mm"]

    inc6 = np.concatenate([E_inc, B_inc], axis=1)  # (N,6)

    if not config.enable_particle_coupling:
        d = np.einsum("nij,nj->ni", alpha6, inc6)
        return d[:, 0:3], d[:, 3:6]

    b = np.einsum("nij,nj->ni", alpha6, inc6)  # (N,6), lab-frame RHS (same in both paths below)

    if matrix_cache is not None:
        if q is None:
            raise ValueError("solve_cda: q is required when matrix_cache is given")
        b_body = _rotate6_inverse(q, b).reshape(-1)
        w = matrix_cache.solve(b_body)
        d = _rotate6(q, w.reshape(n, 6))
        return d[:, 0:3], d[:, 3:6]

    G_EE, G_cross = compute_green_functions(pos_lab, config.omega, config.cda_field_regime)
    g6 = _assemble_g6(G_EE, G_cross)  # (N,N,6,6)

    # M[i,j] = -alpha_i @ G_ij (i != j), I6 on the diagonal (Section 6.1), assembled in one
    # vectorized einsum rather than an N^2 Python loop over 6x6 blocks -- the same matrix, but
    # such a loop would dominate the cost of every uncached solve.
    # g6's self-term (i == j) is already zero (compute_green_functions), so the diagonal
    # blocks come out 0 and are then set to I6.
    blocks = -np.einsum("iab,ijbc->ijac", alpha6, g6)             # (N,N,6,6)
    idx = np.arange(n)
    blocks[idx, idx] = np.eye(6, dtype=complex)
    M = blocks.transpose(0, 2, 1, 3).reshape(6 * n, 6 * n)         # row 6i+a, column 6j+c
    b_full = b.reshape(6 * n)

    d = np.linalg.solve(M, b_full)
    d = d.reshape(n, 6)
    return d[:, 0:3], d[:, 3:6]


def _scattered_from_dipoles(d: np.ndarray, inc6: np.ndarray, alpha_blocks: dict,
                            max_cond: float = 1e8):
    """The scattered field at each particle read off its own SOLVED dipoles, (N,6), or None.

    The CDA equations (Section 6.1) say d_i = alpha_i (inc_i + scat_i), so scat_i =
    alpha_i^-1 d_i - inc_i: one 3x3 solve per block per particle, O(N), in place of the
    O((6N)^2) Green's-operator product -- which at N ~ 1800 means not streaming a 1.9 GB
    matrix through memory on every RK4 stage. It is the same field to within the linear
    solve's own residual.

    None (caller falls back to the Green's product) when that inversion is not safe: any
    magneto-electric coupling (alpha_em/alpha_me != 0, so the 6x6 does not split into two 3x3
    blocks), or an electric or magnetic block with condition number above max_cond -- the
    SRR's rank-deficient tensors, the Si Huygens disk's zero axial magnetic component. The
    blocks are tested separately because their units differ by ~1e17, which alone would make
    the 6x6 condition number meaningless."""
    if np.any(alpha_blocks["alpha_em"]) or np.any(alpha_blocks["alpha_me"]):
        return None
    ee, mm = alpha_blocks["alpha_ee"], alpha_blocks["alpha_mm"]
    if np.max(np.linalg.cond(ee)) > max_cond or np.max(np.linalg.cond(mm)) > max_cond:
        return None
    E_scat = np.linalg.solve(ee, d[:, 0:3, None])[..., 0] - inc6[:, 0:3]
    B_scat = np.linalg.solve(mm, d[:, 3:6, None])[..., 0] - inc6[:, 3:6]
    return np.concatenate([E_scat, B_scat], axis=1)


def total_fields(pos_lab: np.ndarray, p: np.ndarray, m: np.ndarray,
                  E_inc: np.ndarray, B_inc: np.ndarray,
                  grad_E_inc: np.ndarray, grad_B_inc: np.ndarray, config,
                  matrix_cache: "CDAMatrixCache" = None, q: np.ndarray = None,
                  alpha_blocks: dict = None):
    """Total (incident + scattered) field and gradient at each particle (MODEL.md Section 7.3).

    By default the gradient of the total field is the incident-field gradient only (the
    approximation of Section 7.3, acceptable when inter-particle coupling is weak). With
    config.include_scattered_field_gradient the gradient of the rescattered field
    (scattered_field_gradient) is added, giving the gradient of the full local field.

    matrix_cache, q: as in solve_cda -- reuses the cached body-frame Green's tensor via the
    same rotation-covariance shortcut instead of rebuilding it.
    alpha_blocks: the polarizabilities p, m were solved with (solve_cda's). When given, the
    scattered field comes from the dipoles themselves (_scattered_from_dipoles) whenever that
    is safe, and the Green's operator is not touched at all; E_inc, B_inc must then be the
    same fields solve_cda was given.
    """
    if not config.enable_particle_coupling:
        return E_inc, B_inc, grad_E_inc, grad_B_inc

    d = np.concatenate([p, m], axis=1)  # (N,6)

    scat6 = None
    if alpha_blocks is not None:
        scat6 = _scattered_from_dipoles(d, np.concatenate([E_inc, B_inc], axis=1), alpha_blocks)
    if scat6 is None and matrix_cache is not None:
        if q is None:
            raise ValueError("total_fields: q is required when matrix_cache is given")
        d_body = _rotate6_inverse(q, d)
        scat6_body = (matrix_cache.g6_flat @ d_body.reshape(-1)).reshape(-1, 6)
        scat6 = _rotate6(q, scat6_body)
    elif scat6 is None:
        G_EE, G_cross = compute_green_functions(pos_lab, config.omega, config.cda_field_regime)
        g6 = _assemble_g6(G_EE, G_cross)
        scat6 = np.einsum("ijkl,jl->ik", g6, d)

    E_total = E_inc + scat6[:, 0:3]
    B_total = B_inc + scat6[:, 3:6]
    if not getattr(config, "include_scattered_field_gradient", False):
        return E_total, B_total, grad_E_inc, grad_B_inc
    gE_s, gB_s = scattered_field_gradient(pos_lab, d, config, matrix_cache=matrix_cache, q=q)
    return E_total, B_total, grad_E_inc + gE_s, grad_B_inc + gB_s


def _gradients_from_operator_products(g: np.ndarray):
    """(3, N, 6) [direction b, particle, field component] -> grad_E, grad_B (N,3,3) with
    grad[n, c, b] = d(field_c)/d(x_b), the layout of fields.gaussian_beam_fields."""
    g = np.moveaxis(g, 0, -1)                     # (N, 6, 3): [particle, component, direction]
    return g[:, 0:3, :], g[:, 3:6, :]


def scattered_field_gradient(pos_lab: np.ndarray, d: np.ndarray, config,
                             matrix_cache: "CDAMatrixCache" = None, q: np.ndarray = None):
    """Gradient of the rescattered field at each particle, from the solved dipoles d (N,6):
    grad_E, grad_B (N,3,3), grad[n, c, b] = d(E_c or B_c)/d(x_b) in the lab frame, each
    particle's own field excluded (green_gradient_flat).

    With a matrix_cache that holds body-frame gradient operators, the dipoles are rotated into
    the body frame, differentiated there, and the result -- a tensor with one field index and
    one direction index -- rotated back, grad_lab = R grad_body R^T. Otherwise the operators are
    built from the lab-frame positions on the spot (O(N^2) memory and time per call)."""
    n = d.shape[0]
    if matrix_cache is not None and getattr(matrix_cache, "grad_flat", None) is not None:
        if q is None:
            raise ValueError("scattered_field_gradient: q is required with a matrix_cache")
        d_body = _rotate6_inverse(q, d).reshape(-1)
        g = np.stack([(matrix_cache.grad_flat[b] @ d_body).reshape(n, 6) for b in range(3)])
        gE, gB = _gradients_from_operator_products(g)
        R = quat_to_rotmat(q)
        return R @ gE @ R.T, R @ gB @ R.T
    D = green_gradient_flat(pos_lab, config.omega, config.cda_field_regime)
    g = np.stack([(D[b] @ d.reshape(-1)).reshape(n, 6) for b in range(3)])
    return _gradients_from_operator_products(g)
