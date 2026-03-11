"""
main.py  —  Hayden–Preskill Multi-Decoder Experiment
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))
from hp_experiment import HaydenPreskillExperiment, HPConfig
from hp_visualization import plot_all

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
IMAGES_DIR  = os.path.join(RESULTS_DIR, 'images')


def parse_args():
    p = argparse.ArgumentParser(
        description='Hayden-Preskill Multi-Decoder Experiment',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--msg',          type=int,   default=2)
    p.add_argument('--int',          type=int,   default=3, dest='n_interior')
    p.add_argument('--pre-scramble', type=int,   default=4)
    p.add_argument('--hp-scramble',  type=int,   default=6)
    p.add_argument('--seed',         type=int,   default=42)
    p.add_argument('--no-show',      action='store_true')
    return p.parse_args()


def build_json(result, cfg) -> dict:
    snaps   = result.snapshots
    F_petz  = [s.fidelity_petz for s in snaps]
    F_inv   = [s.fidelity_inv  for s in snaps]
    F_svd   = [s.fidelity_svd  for s in snaps]
    F_best  = [s.fidelity_best for s in snaps]

    def best_step(series):
        vals = np.array(series)
        idx  = next((i for i,v in enumerate(vals) if v >= 0.75), None)
        return idx

    best_dec  = result.best_decoder_name
    rec_step  = result.recovery_step

    return {
        "experiment":  "Hayden–Preskill Thought Experiment (Multi-Decoder)",
        "reference":   "Hayden & Preskill (2007), JHEP 09, 120. arXiv:0708.4025",
        "parameters":  {
            "n_msg":             cfg.n_msg,
            "n_interior":        cfg.n_interior,
            "n_bob_ref":         cfg.n_bob_ref,
            "n_total":           cfg.n_total,
            "hilbert_dim":       2**cfg.n_total,
            "pre_scramble_layers": cfg.n_pre_scramble,
            "hp_scramble_layers":  cfg.n_hp_scramble,
            "seed":              cfg.rng_seed,
        },
        "decoding_results": {
            "petz_fidelity_max":               float(max(F_petz)),
            "scramble_inverse_fidelity_max":   float(max(F_inv)),
            "signal_reconstruction_fidelity_max": float(max(F_svd)),
            "best_decoder":                    best_dec,
            "recovery_step":                   rec_step,
            "recovery_fidelity":               float(F_best[rec_step])
                                               if rec_step is not None else None,
            "success":                         rec_step is not None,
            "petz_recovery_step":              best_step(F_petz),
            "inv_recovery_step":               best_step(F_inv),
            "svd_recovery_step":               best_step(F_svd),
        },
        "hp_theorem": {
            "predicted_new_qubits": cfg.n_msg,
            "actual_recovery_step": rec_step,
            "verified":             (rec_step is not None
                                     and rec_step <= cfg.n_msg + 1),
        },
        "entropy_series": {
            "emit_steps":   [s.emit_step    for s in snaps],
            "S_message":    [round(s.S_message,  4) for s in snaps],
            "S_interior":   [round(s.S_interior, 4) for s in snaps],
            "S_bob":        [round(s.S_bob,       4) for s in snaps],
            "MI_msg_bob":   [round(s.MI_msg_bob,  4) for s in snaps],
            "fidelity_petz":[round(f, 4) for f in F_petz],
            "fidelity_inv": [round(f, 4) for f in F_inv],
            "fidelity_svd": [round(f, 4) for f in F_svd],
            "fidelity_best":[round(f, 4) for f in F_best],
        },
        "output_files": {
            "page_curve":              "results/images/hayden_preskill_page_curve.png",
            "decoder_fidelity":        "results/images/decoder_fidelity.png",
            "entropy_balance":         "results/images/entropy_balance.png",
            "radiation_information":   "results/images/radiation_information.png",
            "information_flow":        "results/images/information_flow.png",
            "radiation_correlation":   "results/images/radiation_correlation_matrix.png",
            "results_json":            "results/hayden_preskill_results.json",
        },
        "elapsed_seconds": round(result.elapsed_s, 3),
    }


def main():
    args = parse_args()
    os.makedirs(IMAGES_DIR, exist_ok=True)

    cfg = HPConfig(
        n_msg          = args.msg,
        n_interior     = args.n_interior,
        n_bob_ref      = args.n_interior,   # must match
        n_pre_scramble = args.pre_scramble,
        n_hp_scramble  = args.hp_scramble,
        rng_seed       = args.seed,
    )

    result = HaydenPreskillExperiment(cfg).run()
    plot_all(result, save=True, show=not args.no_show)

    findings  = build_json(result, cfg)
    json_path = os.path.join(RESULTS_DIR, 'hayden_preskill_results.json')
    with open(json_path, 'w') as f:
        json.dump(findings, f, indent=2, default=str)
    print(f"\n  JSON saved: {json_path}")

    dr = findings['decoding_results']
    print(f"\n  {'─'*50}")
    print(f"  Petz max F          : {dr['petz_fidelity_max']:.4f}  "
          f"(step {dr['petz_recovery_step']})")
    print(f"  Scramble-inv max F  : {dr['scramble_inverse_fidelity_max']:.4f}  "
          f"(step {dr['inv_recovery_step']})")
    print(f"  SVD max F           : {dr['signal_reconstruction_fidelity_max']:.4f}  "
          f"(step {dr['svd_recovery_step']})")
    print(f"  Best decoder        : {dr['best_decoder']}")
    print(f"  Recovery step       : {dr['recovery_step']}  "
          f"(HP prediction: ≈ {cfg.n_msg})")
    print(f"  Success (F>0.75)    : {'✓ YES' if dr['success'] else '✗ NO'}")
    print(f"  {'─'*50}")
    print(f"\n  Done.  Results: {RESULTS_DIR}/")


if __name__ == '__main__':
    main()
