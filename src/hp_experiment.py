"""
hp_experiment.py  (v2 — multi-decoder)
=======================================
Hayden–Preskill Experiment with Advanced Decoding

System layout  (n_total = 8 by default):
  A  qubits [0,1]    : Alice's message (2 qubits)
  B  qubits [2,3,4]  : BH interior    (3 qubits)
  C  qubits [5,6,7]  : Bob's reference(3 qubits, entangled with B initially)

All density matrices ≤ 256×256.  Full run < 5 seconds.

Three decoders run at each emission step:
  1. Petz          — optimal quantum recovery channel
  2. ScrambleInv   — apply U_HP† to reconstruct message register
  3. SVDCorr       — classical signal reconstruction from radiation modes
"""

import numpy as np
import time as wallclock
from dataclasses import dataclass, field
from typing import List, Optional, Dict

from hp_core import (
    random_unitary, random_pure_state, bell_pair_ket, tensor_kets,
    brickwork_scramble_psi, apply_unitary_to_qubits,
    partial_trace_psi, von_neumann_entropy, mutual_information_psi,
    state_fidelity,
)
from decoder import PetzDecoder, ScrambleInverseDecoder, SVDCorrelationDecoder
from reconstruction import RadiationSignalReconstructor


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class HPConfig:
    n_msg          : int   = 2
    n_interior     : int   = 3
    n_bob_ref      : int   = 3
    n_pre_scramble : int   = 4
    n_hp_scramble  : int   = 6
    rng_seed       : int   = 42
    verbose        : bool  = True

    def __post_init__(self):
        assert self.n_interior == self.n_bob_ref, \
            "n_interior must equal n_bob_ref (Bell-pair setup)"
        self.n_total = self.n_msg + self.n_interior + self.n_bob_ref

    @property
    def qA(self): return list(range(self.n_msg))
    @property
    def qB(self): return list(range(self.n_msg, self.n_msg + self.n_interior))
    @property
    def qC(self):
        s = self.n_msg + self.n_interior
        return list(range(s, s + self.n_bob_ref))


# ---------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------

@dataclass
class HPSnapshot:
    emit_step         : int
    n_bob_qubits      : int
    S_message         : float
    S_interior        : float
    S_bob             : float
    MI_msg_bob        : float
    fidelity_petz     : float
    fidelity_inv      : float
    fidelity_svd      : float
    fidelity_best     : float
    best_decoder      : str
    success           : bool = False
    THRESHOLD         : float = 0.75


# ---------------------------------------------------------------------------
# HPResult
# ---------------------------------------------------------------------------

@dataclass
class HPResult:
    cfg              : HPConfig
    msg_ket          : np.ndarray
    snapshots        : List[HPSnapshot]
    recon_history    : list
    U_HP             : np.ndarray
    elapsed_s        : float

    @property
    def recovery_step(self):
        s = next((x for x in self.snapshots if x.success), None)
        return s.emit_step if s else None

    @property
    def best_decoder_name(self):
        s = next((x for x in self.snapshots if x.success), None)
        return s.best_decoder if s else 'none'

    def max_fidelity(self, decoder='petz'):
        key = f'fidelity_{decoder}'
        return max((getattr(s, key) for s in self.snapshots), default=0.0)

    def summary(self):
        print(f"\n{'='*58}")
        print(f"  HAYDEN–PRESKILL MULTI-DECODER RESULTS")
        print(f"{'='*58}")
        print(f"  n_total = {self.cfg.n_total}  dim = {2**self.cfg.n_total}")
        print(f"  {'Decoder':<22} {'Max F':>8}  {'Step':>6}")
        print(f"  {'-'*40}")
        for d in ['petz', 'inv', 'svd']:
            mf   = self.max_fidelity(d)
            step = next((s.emit_step for s in self.snapshots
                         if getattr(s, f'fidelity_{d}') >= 0.75), None)
            print(f"  {d:<22} {mf:>8.4f}  {str(step):>6}")
        print(f"  {'-'*40}")
        print(f"  Recovery step     : {self.recovery_step}")
        print(f"  Best decoder      : {self.best_decoder_name}")
        print(f"  HP prediction     : ~{self.cfg.n_msg} new qubits")
        print(f"  Elapsed           : {self.elapsed_s:.2f}s")
        print(f"{'='*58}")


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------

class HaydenPreskillExperiment:

    THRESHOLD = 0.75

    def __init__(self, cfg: HPConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.rng_seed)

    def run(self) -> HPResult:
        cfg = self.cfg
        t0  = wallclock.time()

        if cfg.verbose:
            print(f"\n{'='*58}")
            print(f"  HAYDEN–PRESKILL THOUGHT EXPERIMENT")
            print(f"  Black Holes as Mirrors — HP 2007")
            print(f"{'='*58}")
            print(f"  n_msg={cfg.n_msg}  n_int={cfg.n_interior}  "
                  f"n_ref={cfg.n_bob_ref}  n_total={cfg.n_total}")
            print(f"  Hilbert dim = {2**cfg.n_total}")
            print()

        # ------------------------------------------------------------------
        # 1. Build initial state |ψ_msg⟩_A ⊗ |Φ+⟩^⊗n_int_{B,C}
        # ------------------------------------------------------------------
        psi, msg_ket = self._build_initial_state()

        # ------------------------------------------------------------------
        # 2. Pre-scramble interior B  (old BH)
        # ------------------------------------------------------------------
        psi = brickwork_scramble_psi(
            psi, cfg.qB, cfg.n_total, self.rng, n_layers=cfg.n_pre_scramble)

        # ------------------------------------------------------------------
        # 3. HP scrambling: random unitary on A+B + brickwork
        # ------------------------------------------------------------------
        qAB  = cfg.qA + cfg.qB
        n_AB = cfg.n_msg + cfg.n_interior
        # Full Haar-random unitary on A+B (stored for inversion)
        U_HP = random_unitary(n_AB, self.rng)
        psi  = apply_unitary_to_qubits(psi, U_HP, qAB, cfg.n_total)
        # Extra brickwork layers
        psi = brickwork_scramble_psi(
            psi, qAB, cfg.n_total, self.rng, n_layers=cfg.n_hp_scramble)

        if cfg.verbose:
            rho_A0 = partial_trace_psi(psi, cfg.qA, cfg.n_total)
            S_A0   = von_neumann_entropy(rho_A0)
            print(f"  [✓] S(message after scramble) = {S_A0:.4f} bits  "
                  f"(expected ≈ {cfg.n_msg})")

        # ------------------------------------------------------------------
        # 4. Instantiate decoders
        # ------------------------------------------------------------------
        petz_dec = PetzDecoder()
        inv_dec  = ScrambleInverseDecoder(U_HP, cfg.qA, cfg.qB)
        svd_dec  = SVDCorrelationDecoder()
        recon    = RadiationSignalReconstructor(cfg.n_msg, cfg.n_bob_ref)

        if cfg.verbose:
            print(f"\n  {'emit':>5}  {'|Bob|':>6}  "
                  f"{'F_petz':>8}  {'F_inv':>8}  {'F_svd':>7}  "
                  f"{'MI':>6}  {'best':>5}")
            print(f"  {'-'*60}")

        # ------------------------------------------------------------------
        # 5. Emission loop
        # ------------------------------------------------------------------
        snapshots: List[HPSnapshot] = []

        for j in range(cfg.n_interior + 1):   # 0 .. n_interior
            q_D    = cfg.qB[:j]               # B qubits now with Bob
            q_Bob  = cfg.qC + q_D             # full Bob system
            q_Brem = cfg.qB[j:]               # remaining interior

            # Subsystem entropies
            rho_A   = partial_trace_psi(psi, cfg.qA, cfg.n_total)
            rho_Br  = partial_trace_psi(psi, q_Brem, cfg.n_total) \
                      if q_Brem else np.array([[1.0+0j]])
            rho_Bob = partial_trace_psi(psi, q_Bob, cfg.n_total) \
                      if q_Bob else np.array([[1.0+0j]])
            S_A    = von_neumann_entropy(rho_A)
            S_Brem = von_neumann_entropy(rho_Br)
            S_Bob  = von_neumann_entropy(rho_Bob)

            MI = mutual_information_psi(psi, cfg.qA, q_Bob, cfg.n_total) \
                 if q_Bob else 0.0

            # ---- Decoder 1: Petz ----
            _, F_petz = petz_dec.decode(psi, cfg.qA, q_Bob, msg_ket, cfg.n_total)

            # ---- Decoder 2: Scramble-Inverse (partial) ----
            _, F_inv  = inv_dec.decode_partial(psi, q_D, msg_ket, cfg.n_total)

            # ---- Decoder 3: SVD Correlation ----
            _, F_svd  = svd_dec.decode(psi, cfg.qA, q_Bob, msg_ket, cfg.n_total)

            # ---- Signal reconstruction ----
            recon.analyse(psi, cfg.qA, q_Bob, cfg.n_total, j)

            # Best decoder
            F_vals   = {'petz': F_petz, 'inv': F_inv, 'svd': F_svd}
            best_dec = max(F_vals, key=F_vals.get)
            F_best   = F_vals[best_dec]

            success  = F_best >= self.THRESHOLD

            snap = HPSnapshot(
                emit_step     = j,
                n_bob_qubits  = len(q_Bob),
                S_message     = S_A,
                S_interior    = S_Brem,
                S_bob         = S_Bob,
                MI_msg_bob    = MI,
                fidelity_petz = F_petz,
                fidelity_inv  = F_inv,
                fidelity_svd  = F_svd,
                fidelity_best = F_best,
                best_decoder  = best_dec,
                success       = success,
            )
            snapshots.append(snap)

            if cfg.verbose:
                flag = '★ RECOVERED' if success else ''
                print(f"  {j:>5}  {len(q_Bob):>6}  "
                      f"{F_petz:>8.4f}  {F_inv:>8.4f}  {F_svd:>7.4f}  "
                      f"{MI:>6.3f}  {best_dec:>5}  {flag}")

        elapsed = wallclock.time() - t0

        result = HPResult(
            cfg           = cfg,
            msg_ket       = msg_ket,
            snapshots     = snapshots,
            recon_history = recon.history,
            U_HP          = U_HP,
            elapsed_s     = elapsed,
        )
        if cfg.verbose:
            result.summary()
        return result

    # ------------------------------------------------------------------
    # State builder
    # ------------------------------------------------------------------

    def _build_initial_state(self):
        cfg     = self.cfg
        msg_ket = random_pure_state(cfg.n_msg, self.rng)

        # Build n Bell pairs for B↔C, interleaved ordering → permute
        n = cfg.n_interior
        bc_pair = bell_pair_ket()
        bc_int  = bc_pair
        for _ in range(n - 1):
            bc_int = np.kron(bc_int, bc_pair)

        # Permute from (B0,C0,B1,C1,...) to (B0,B1,...,C0,C1,...)
        bc_t   = bc_int.reshape([2] * (2 * n))
        even   = list(range(0, 2*n, 2))
        odd    = list(range(1, 2*n, 2))
        bc_t   = np.transpose(bc_t, even + odd)
        psi_BC = bc_t.reshape(4**n)

        psi = np.kron(msg_ket, psi_BC)
        return psi, msg_ket
