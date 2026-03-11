# Hayden-Preskill Black Hole Decoder

A quantum simulation of the Hayden-Preskill thought experiment — one of the most important results in the black hole information paradox. The experiment asks: if you throw a secret message into a black hole, can someone outside ever recover it from the Hawking radiation? This simulation answers that question with three competing decoders and real fidelity measurements.

---

## Overview

In 2007, Patrick Hayden and John Preskill showed that a black hole that has already radiated more than half its information (past the Page time) behaves like a mirror. If Alice throws a 2-qubit message into it, Bob — who has been collecting Hawking radiation all along — only needs to capture 2 new radiation qubits to fully decode Alice's message. The black hole does the encoding automatically through quantum scrambling.

This simulation runs that exact experiment, tests three different decoding strategies, and measures which one actually recovers the message — and how well.

---

## Simulation Results

All plots below are generated from a single run (`python main.py`) with default parameters: 2 message qubits, 3 interior qubits, 3 reference qubits, 4 pre-scramble layers + 6 HP scramble layers.

### Page Curve

Shows how radiation entropy evolves as new Hawking photons are emitted step by step. The interior entropy drops toward zero as all information leaks out into radiation.

![Page Curve](https://raw.githubusercontent.com/rahumanrahuu/hayden-preskill-decoder/main/results/images/hayden_preskill_page_curve.png)

### Decoder Fidelity Over Time

Tracks how well each of the three decoders recovers the original message as more radiation qubits become available. The Petz decoder reaches perfect fidelity (F = 1.0) at step 3 — exactly when the HP theorem predicts.

![Decoder Fidelity](https://raw.githubusercontent.com/rahumanrahuu/hayden-preskill-decoder/main/results/images/decoder_fidelity.png)

### Entropy Balance

Interior entropy goes from 2.83 bits down to 0 bits as the scrambling redistributes all information into radiation. Bob's entropy builds from 3.0 to 1.98 bits — exactly matching the message entropy (1.98 bits), confirming the transfer is complete.

![Entropy Balance](https://raw.githubusercontent.com/rahumanrahuu/hayden-preskill-decoder/main/results/images/entropy_balance.png)

### Radiation Information

Mutual information between the message register and Bob's radiation grows monotonically from 2.15 bits at step 0 to 3.96 bits at step 3 — approaching the theoretical maximum of 2 * n_msg = 4 bits.

![Radiation Information](https://raw.githubusercontent.com/rahumanrahuu/hayden-preskill-decoder/main/results/images/radiation_information.png)

### Information Flow

Step-by-step illustration of how the quantum information moves from Alice's message register, through the black hole interior, and into Bob's collected radiation.

![Information Flow](https://raw.githubusercontent.com/rahumanrahuu/hayden-preskill-decoder/main/results/images/information_flow.png)

### Radiation Correlation Matrix

The quantum correlation structure across all radiation qubits. Strong off-diagonal correlations confirm that individual Hawking photons are not independent — the information is encoded in the joint state of all of them together.

![Radiation Correlation](https://raw.githubusercontent.com/rahumanrahuu/hayden-preskill-decoder/main/results/images/radiation_correlation_matrix.png)

---

## Key Results (Default Run)

| Quantity | Value |
|---|---|
| Message qubits (Alice) | 2 |
| Interior qubits | 3 |
| Bob reference qubits | 3 |
| Total system qubits | 8 |
| Hilbert space dimension | 256 |
| HP theorem prediction (new qubits needed) | 2 |
| Actual recovery step | 3 |
| HP theorem verified | Yes |
| Petz decoder max fidelity | 1.0 (perfect) |
| Petz recovery step | 3 |
| Scramble-inverse max fidelity | 0.265 |
| SVD decoder max fidelity | 0.589 |
| Best decoder | Petz |
| Mutual information (final) | 3.96 bits |
| Interior entropy (final) | 0.0 bits |
| Run time | 0.038 seconds |

---

## What We Found

Here is the story of what happened in the simulation, told simply.

**The setup:** Alice has a 2-qubit secret message — think of it as a quantum coin that can be heads, tails, or any superposition of both. She throws it into a black hole that already has 3 qubits of old information in its interior. Bob, sitting far away, has been collecting Hawking radiation for a long time and holds a reference of 3 qubits.

**What the black hole does:** The moment Alice's message crosses the horizon, the black hole scrambles everything together — Alice's 2 qubits get mixed with the 3 interior qubits in 6 layers of random quantum operations. After this, no single qubit "is" Alice's message anymore. The information is spread everywhere.

**Bob starts collecting new radiation:** After the scrambling, the black hole emits new Hawking photons one by one. At each step, Bob collects another qubit and tries to decode the message using three different strategies.

**What each decoder found:**
- The Petz decoder (the theoretically optimal one) went from fidelity 0.36 at step 0, to 0.43, to 0.62, and then to exactly 1.0 at step 3. Perfect recovery.
- The scramble-inverse decoder never got above 0.27 — it tried to undo the scrambling directly but didn't have enough access to Bob's reference.
- The SVD decoder sat flat at 0.59 throughout — it extracted a signal but couldn't improve as more radiation arrived.

**The key moment:** At step 3, Bob had collected exactly 2 new qubits of radiation (matching the size of Alice's message). That is exactly what Hayden and Preskill predicted would be sufficient. The mutual information between the message and Bob's total radiation had grown from 2.15 to 3.96 bits — practically the full 4-bit maximum. The interior entropy had dropped from 2.83 all the way to 0 — nothing remained inside.

**The bottom line:** Alice's message was not destroyed. With just 2 extra Hawking photons on top of his reference, Bob fully reconstructed Alice's quantum state at fidelity 1.0. The black hole treated the message like a perfect quantum mirror — scrambled it inside, then reflected it back out through the radiation.

---

## Project Structure

```
hayden_preskill/
├── main.py                    Entry point — runs experiment, saves plots and JSON
├── requirements.txt           Python dependencies
├── .gitignore
├── LICENSE
│
├── src/                       Core simulation modules
│   ├── hp_core.py             State vectors, unitaries, partial trace, entropy
│   ├── hp_experiment.py       Full HP experiment loop (HPConfig, snapshots)
│   ├── decoder.py             Three decoders: Petz, ScrambleInverse, SVD
│   ├── reconstruction.py      Message reconstruction and fidelity utilities
│   └── hp_visualization.py    Six-panel matplotlib plot generation
│
└── results/
    ├── hayden_preskill_results.json   Full numerical output
    └── images/
        ├── hayden_preskill_page_curve.png
        ├── decoder_fidelity.png
        ├── entropy_balance.png
        ├── radiation_information.png
        ├── information_flow.png
        └── radiation_correlation_matrix.png
```

---

## Installation

```bash
git clone https://github.com/rahumanrahuu/hayden-preskill-decoder.git
cd hayden-preskill-decoder
pip install -r requirements.txt
```

Python 3.10 or later recommended. No quantum computing libraries required — all state vectors, density matrices, partial traces, and unitary operations are implemented in NumPy.

---

## Running the Simulation

```bash
# Default run
python main.py

# Custom parameters
python main.py --msg 3 --int 4 --hp-scramble 8

# Headless (no plot window)
python main.py --no-show

# All options
python main.py --help
```

### CLI Parameters

| Flag | Default | Description |
|---|---|---|
| `--msg` | 2 | Number of message qubits Alice throws in |
| `--int` | 3 | Number of interior (existing BH) qubits |
| `--pre-scramble` | 4 | Scramble layers applied before HP experiment |
| `--hp-scramble` | 6 | Scramble layers for the HP encoding step |
| `--seed` | 42 | Random seed |
| `--no-show` | off | Skip interactive plot window |

---

## The Three Decoders

**Petz decoder** — The theoretically optimal recovery channel. It uses the quantum conditional state of the message given Bob's radiation, and extracts the maximum possible fidelity. It succeeded completely at step 3, reaching F = 1.0.

**Scramble-inverse decoder** — Attempts to run the scrambling circuit in reverse. Works perfectly if you have access to the full interior, but degrades when you only have partial access through emitted qubits. Stayed below F = 0.27 throughout.

**SVD decoder** — Treats the radiation as a noisy signal and uses singular value decomposition to extract the dominant information mode. A good baseline but does not improve with more radiation — topped out at F = 0.59.

---

## References

- Hayden, P., and Preskill, J. (2007). Black holes as mirrors: quantum information in random subsystems. *JHEP*, 09, 120. [arXiv:0708.4025](https://arxiv.org/abs/0708.4025)
- Page, D.N. (1993). Average entropy of a subsystem. *Physical Review Letters*, 71, 1291.
- Petz, D. (1986). Sufficient subalgebras and the relative entropy of states. *Communications in Mathematical Physics*, 105, 123-131.
- Yoshida, B., and Kitaev, A. (2017). Efficient decoding for the Hayden-Preskill protocol. [arXiv:1710.03363](https://arxiv.org/abs/1710.03363)

---

## License

MIT License. See `LICENSE` for details.
