"""
reconstruction.py
=================
Radiation Signal Reconstruction — SVD/PCA Analysis of Hawking Correlations

Treats the radiation density matrix as a "noisy channel output"
and extracts message information via classical signal processing.

Computes:
  - Radiation correlation matrix R_{ij} = Tr[ρ_Bob σ_i ⊗ σ_j]
    (generalised Pauli correlators between radiation qubit pairs)
  - SVD decomposition to find dominant signal modes
  - Reconstruction of message amplitudes from correlation eigenvectors
  - Correlation heatmap data for visualisation
"""

import numpy as np
from typing import List, Tuple, Dict
from hp_core import partial_trace_psi, von_neumann_entropy


# Pauli matrices
_I  = np.eye(2, dtype=complex)
_X  = np.array([[0,1],[1,0]], dtype=complex)
_Y  = np.array([[0,-1j],[1j,0]], dtype=complex)
_Z  = np.array([[1,0],[0,-1]], dtype=complex)
PAULIS = [_I, _X, _Y, _Z]
PAULI_LABELS = ['I', 'X', 'Y', 'Z']


def compute_pauli_correlators(rho: np.ndarray, n_qubits: int) -> np.ndarray:
    """
    Compute the single-qubit Pauli expectation values for each qubit.

    Returns a (n_qubits, 4) array:  C[i, p] = Tr[ρ (I^⊗ ... σ_p ... I^⊗)]
    where σ_p acts on qubit i.
    """
    C = np.zeros((n_qubits, 4))
    d = 2 ** n_qubits
    for i in range(n_qubits):
        for p, P in enumerate(PAULIS):
            # Build operator I⊗...⊗P_i⊗...⊗I
            op = np.array([[1.0+0j]])
            for j in range(n_qubits):
                op = np.kron(op, P if j == i else _I)
            C[i, p] = np.real(np.trace(rho @ op))
    return C


def compute_2qubit_correlation_matrix(rho: np.ndarray,
                                       n_qubits: int) -> np.ndarray:
    """
    Build the n_qubits × n_qubits correlation matrix:
      corr[i, j] = Tr[ρ Z_i Z_j]   (Z-Z correlator between qubits i,j)

    Used for the radiation correlation heatmap visualisation.
    """
    d = 2 ** n_qubits
    C = np.zeros((n_qubits, n_qubits))
    for i in range(n_qubits):
        for j in range(n_qubits):
            op = np.array([[1.0+0j]])
            for k in range(n_qubits):
                P = _Z if k in (i, j) else _I
                op = np.kron(op, P)
            C[i, j] = np.real(np.trace(rho @ op))
    return C


def svd_signal_modes(rho_AB: np.ndarray,
                     d_A: int, d_Bob: int) -> Dict:
    """
    SVD analysis of the A–Bob transmission matrix.

    The transmission matrix M encodes how "signal" (A) maps to "output" (Bob).

    M[ia,jb] = √(ρ_AB)[ia, jb]   (amplitude-level correlation)

    SVD: M = U S V†
      - S[0] (largest singular value) = dominant signal strength
      - U[:,0] = principal message mode (direction in A-space Bob sees best)
      - V[:,0] = principal Bob measurement mode

    Returns
    -------
    Dict with keys: singular_values, signal_strength, principal_A_mode,
                    principal_Bob_mode, mode_fidelities.
    """
    # Amplitude matrix: element-wise sqrt of absolute values of ρ_AB
    # (physically: square root of the "transmission probability amplitudes")
    M = np.sqrt(np.abs(rho_AB) + 1e-15) * np.exp(1j * np.angle(rho_AB))
    # rho_AB has shape (d_A*d_Bob, d_A*d_Bob)
    # Build transmission matrix T[ia,ja] = Tr_Bob[rho_AB restricted to (ia,ja) blocks]
    T_mat = np.array([
        [np.trace(rho_AB[ia*d_Bob:(ia+1)*d_Bob, ja*d_Bob:(ja+1)*d_Bob])
         for ja in range(d_A)]
        for ia in range(d_A)
    ], dtype=complex)   # shape (d_A, d_A)

    U, S, Vh = np.linalg.svd(T_mat, full_matrices=False)
    S_norm = S / (np.sum(S) + 1e-15)

    return {
        'singular_values'   : S.tolist(),
        'signal_strength'   : float(S[0] / (S[1] + 1e-15)),
        'principal_A_mode'  : U[:, 0],
        'principal_Bob_mode': Vh[0, :],
        'mode_weights'      : S_norm.tolist(),
        'rank_effective'    : int(np.sum(S > 0.01 * S[0])),
    }


class RadiationSignalReconstructor:
    """
    Full pipeline for radiation signal reconstruction at each emission step.

    Records Pauli correlators, correlation matrix, and SVD modes across
    all emission steps for plotting.
    """

    def __init__(self, n_msg: int, n_bob_ref: int):
        self.n_msg     = n_msg
        self.n_bob_ref = n_bob_ref
        self.history: List[Dict] = []

    def analyse(self,
                psi: np.ndarray,
                q_A: List[int],
                q_Bob: List[int],
                n_total: int,
                emit_step: int) -> Dict:
        """Run full signal analysis and return results dict."""
        d_A   = 2 ** len(q_A)
        d_Bob = 2 ** len(q_Bob) if q_Bob else 1

        if not q_Bob:
            result = {
                'emit_step'       : emit_step,
                'n_bob'           : 0,
                'signal_strength' : 0.0,
                'rank_effective'  : 0,
                'singular_values' : [],
                'corr_matrix'     : np.zeros((1,1)),
                'pauli_correlators': np.zeros((1,4)),
            }
            self.history.append(result)
            return result

        rho_Bob = None
        rho_AB  = partial_trace_psi(psi, q_A + q_Bob, n_total)
        rho_Bob = partial_trace_psi(psi, q_Bob, n_total)

        # SVD analysis
        modes   = svd_signal_modes(rho_AB, d_A, d_Bob)

        # 2-qubit Z-Z correlation matrix on Bob's qubits
        n_bob   = len(q_Bob)
        corr_M  = compute_2qubit_correlation_matrix(rho_Bob, n_bob)

        # Single-qubit Pauli correlators on Bob's qubits
        paulis  = compute_pauli_correlators(rho_Bob, n_bob)

        result = {
            'emit_step'        : emit_step,
            'n_bob'            : n_bob,
            'signal_strength'  : modes['signal_strength'],
            'rank_effective'   : modes['rank_effective'],
            'singular_values'  : modes['singular_values'],
            'corr_matrix'      : corr_M,
            'pauli_correlators': paulis,
            'principal_A_mode' : modes['principal_A_mode'],
        }
        self.history.append(result)
        return result
