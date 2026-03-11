"""
hp_core.py
==========
State Vector Engine for the Hayden–Preskill Thought Experiment

Hayden & Preskill (2007) — "Black holes as mirrors:
quantum information in random subsystems", JHEP 09, 120.

Key insight
-----------
An "old" black hole (past Page time) acts as a *mirror*: if Alice throws
a k-qubit message into the BH, Bob—who holds all previously emitted
radiation—only needs to collect ~k NEW radiation qubits to decode the
entire message.  This requires the BH to be a fast scrambler.

This module provides the low-level quantum primitives:

  - Pure state vector |Ψ⟩ on n ≤ 14 qubits (max 16384 amplitudes — tiny)
  - apply_unitary_to_qubits   : embed a small unitary into full Hilbert space
  - random_unitary             : Haar-random k-qubit unitary (QR method)
  - brickwork_layer            : fast O(n) scrambling via random 2-qubit gates
  - partial_trace_psi          : compute reduced density matrix from pure state
  - von_neumann_entropy_dm     : entropy from any density matrix
  - mutual_information_psi     : I(A:B) from a pure state

All density matrices stay small (≤ 4×4 or ≤ 16×16) because we trace out
everything except the subsystem of interest.

Units: G = c = ℏ = k_B = 1
"""

import numpy as np
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Random unitaries  (always fast — QR on at most 8×8 matrix for 3 qubits)
# ---------------------------------------------------------------------------

def random_unitary(n_qubits: int, rng: np.random.Generator) -> np.ndarray:
    """
    Haar-random unitary on n_qubits qubits via QR decomposition.
    Shape: (2^n, 2^n).  For n≤3 this is at most 8×8 — always fast.
    """
    dim = 2 ** n_qubits
    G   = (rng.standard_normal((dim, dim)) +
           1j * rng.standard_normal((dim, dim))) / np.sqrt(2)
    Q, R = np.linalg.qr(G)
    phases = np.diag(R) / np.abs(np.diag(R))
    return Q * phases[np.newaxis, :]


def random_2qubit_unitary(rng: np.random.Generator) -> np.ndarray:
    """Haar-random 2-qubit (4×4) unitary. Fastest building block."""
    return random_unitary(2, rng)


# ---------------------------------------------------------------------------
# Apply a k-qubit unitary to a subset of qubits in the full state vector
# ---------------------------------------------------------------------------

def apply_unitary_to_qubits(psi: np.ndarray,
                             U: np.ndarray,
                             target_qubits: List[int],
                             n_total: int) -> np.ndarray:
    """
    Apply a k-qubit unitary U to the qubits in `target_qubits` of |Ψ⟩.

    Algorithm (tensor contraction):
      1. Reshape |Ψ⟩ into (2,)*n tensor.
      2. Contract U_{a_0,...,a_{k-1}, b_0,...,b_{k-1}} with
         Ψ_{...,b_0,...,b_{k-1},...} over the target qubit indices.
      3. Move new output axes back to the target positions.
      4. Reshape to (2^n,).

    Parameters
    ----------
    psi           : State vector of shape (2^n_total,).
    U             : Unitary of shape (2^k, 2^k) where k = len(target_qubits).
    target_qubits : List of qubit indices (0-indexed). Must be sorted.
    n_total       : Total number of qubits in psi.

    Returns
    -------
    New state vector of shape (2^n_total,).
    """
    k    = len(target_qubits)
    dim  = 2 ** n_total
    # Reshape U into rank-2k tensor
    U_t  = U.reshape([2] * (2 * k))
    # Reshape psi into rank-n tensor
    psi_t = psi.reshape([2] * n_total)
    # Contract U over last k indices with target qubit axes of psi_t
    psi_t = np.tensordot(U_t, psi_t, axes=[list(range(k, 2*k)), target_qubits])
    # tensordot puts new (output) axes at positions 0..k-1
    # Move them back to target_qubits positions
    dest  = list(range(k))
    src   = sorted(range(n_total - k + k),
                   key=lambda x: target_qubits[x] if x < k else x)
    # Simpler: np.moveaxis
    # After tensordot: axes [0..k-1] are the new output, rest are original
    # non-target axes in their original relative order.
    # We need the non-target axes to sit at their original positions.
    # Reconstruct the correct axis order:
    original_order = list(range(k, n_total))  # non-target axes (shifted)
    target_sorted  = sorted(enumerate(target_qubits), key=lambda x: x[1])
    final_order    = [None] * n_total
    for new_pos, (orig_pos, qubit_idx) in enumerate(target_sorted):
        final_order[qubit_idx] = new_pos
    non_target = sorted(set(range(n_total)) - set(target_qubits))
    for i, nt in enumerate(non_target):
        final_order[nt] = k + i
    psi_t = np.transpose(psi_t, final_order)
    return psi_t.reshape(dim)


# ---------------------------------------------------------------------------
# Brickwork scrambling circuit  (O(n) cost — always fast)
# ---------------------------------------------------------------------------

def brickwork_scramble_psi(psi: np.ndarray,
                            qubits: List[int],
                            n_total: int,
                            rng: np.random.Generator,
                            n_layers: int = 2) -> np.ndarray:
    """
    Apply n_layers of brickwork random 2-qubit gates to `qubits` in |Ψ⟩.

    Layer 0 (even): pairs (q0,q1), (q2,q3), ...
    Layer 1 (odd) : pairs (q1,q2), (q3,q4), ...

    Each gate is independently Haar-random on U(4).
    Cost: O(n * n_layers) applications of 4×4 matrices — extremely fast.

    After O(n log n) layers this achieves approximate k-design scrambling.
    Reference: Brandão et al. (2016), CMP 346, 397.
    """
    n = len(qubits)
    for layer in range(n_layers):
        offset = layer % 2
        for i in range(offset, n - 1, 2):
            U = random_2qubit_unitary(rng)
            psi = apply_unitary_to_qubits(psi, U, [qubits[i], qubits[i+1]],
                                          n_total)
    return psi


# ---------------------------------------------------------------------------
# Partial trace from pure state vector
# ---------------------------------------------------------------------------

def partial_trace_psi(psi: np.ndarray,
                      keep: List[int],
                      n_total: int) -> np.ndarray:
    """
    Compute the reduced density matrix ρ_keep = Tr_{rest}(|Ψ⟩⟨Ψ|).

    This is the most efficient method for pure states:
      1. Reshape |Ψ⟩ into (2^k, 2^(n-k)) matrix M,
         where the first axis spans `keep` qubits and
         the second axis spans the traced-out qubits.
      2. ρ_keep = M @ M†

    Parameters
    ----------
    psi    : Pure state vector, shape (2^n_total,).
    keep   : Qubit indices to KEEP (0-indexed).
    n_total: Total qubits.

    Returns
    -------
    Density matrix of shape (2^len(keep), 2^len(keep)).
    """
    trace_out  = sorted(set(range(n_total)) - set(keep))
    # Permute axes so keep-qubits come first
    perm = sorted(keep) + sorted(trace_out)
    psi_t = psi.reshape([2] * n_total)
    psi_t = np.transpose(psi_t, perm)
    dim_k  = 2 ** len(keep)
    dim_r  = 2 ** len(trace_out)
    M = psi_t.reshape(dim_k, dim_r)
    return M @ M.conj().T    # ρ = M M†


# ---------------------------------------------------------------------------
# Entropy and information measures
# ---------------------------------------------------------------------------

def von_neumann_entropy(rho: np.ndarray, eps: float = 1e-12) -> float:
    """S(ρ) = -Tr(ρ log₂ ρ)  via eigenvalue decomposition."""
    rho  = 0.5 * (rho + rho.conj().T)
    eigs = np.linalg.eigvalsh(rho)
    eigs = eigs[eigs > eps]
    return float(-np.sum(eigs * np.log2(eigs)))


def mutual_information_psi(psi: np.ndarray,
                            qA: List[int],
                            qB: List[int],
                            n_total: int) -> float:
    """
    Quantum mutual information I(A:B) = S(A) + S(B) - S(AB)
    computed directly from the pure state |Ψ⟩.

    For a PURE total state:  S(AB) = S(complement_of_AB)
    which allows us to compute everything from small partial traces.
    """
    rho_A  = partial_trace_psi(psi, qA,    n_total)
    rho_B  = partial_trace_psi(psi, qB,    n_total)
    rho_AB = partial_trace_psi(psi, qA+qB, n_total)
    S_A  = von_neumann_entropy(rho_A)
    S_B  = von_neumann_entropy(rho_B)
    S_AB = von_neumann_entropy(rho_AB)
    return max(0.0, S_A + S_B - S_AB)


def state_fidelity(rho: np.ndarray, ket: np.ndarray) -> float:
    """
    Fidelity F = ⟨ψ|ρ|ψ⟩  between density matrix ρ and pure state |ψ⟩.

    For pure target state this is simply the expectation of ρ in the
    direction of |ψ⟩ — equivalent to the probability of measuring |ψ⟩.

    Parameters
    ----------
    rho : Density matrix (2^k × 2^k).
    ket : Pure state vector (2^k,).

    Returns
    -------
    Fidelity in [0, 1].
    """
    ket = ket / np.linalg.norm(ket)
    return float(np.real(ket.conj() @ rho @ ket))


# ---------------------------------------------------------------------------
# Bell state constructors (state vectors, not density matrices)
# ---------------------------------------------------------------------------

def bell_pair_ket() -> np.ndarray:
    """
    |Φ+⟩ = (|00⟩ + |11⟩) / √2  as a length-4 state vector.
    Qubit 0 = left (interior), Qubit 1 = right (radiation).
    """
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1.0 / np.sqrt(2)   # |00⟩
    psi[3] = 1.0 / np.sqrt(2)   # |11⟩
    return psi


def tensor_kets(*kets: np.ndarray) -> np.ndarray:
    """Tensor product of multiple state vectors: |ψ1⟩ ⊗ |ψ2⟩ ⊗ ..."""
    result = kets[0]
    for k in kets[1:]:
        result = np.kron(result, k)
    return result


def random_pure_state(n_qubits: int,
                      rng: np.random.Generator) -> np.ndarray:
    """
    Haar-random pure state on n_qubits qubits.
    Uniformly distributed on the unit sphere of the Hilbert space.
    """
    dim = 2 ** n_qubits
    psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    return psi / np.linalg.norm(psi)
