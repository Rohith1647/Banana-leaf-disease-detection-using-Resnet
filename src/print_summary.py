import json

with open(r"r:\TARP\outputs\results\experiment_results.json", "r", encoding="utf-8") as f:
    res = json.load(f)

print("Best model mode:", res["best_model_mode"])
print("\n=== DOMAIN ALIGNMENT & CALIBRATION (FARM B) ===")
for m, v in res["models"].items():
    da = v["domain_alignment"]
    cal = v["calibration_farm_b"]
    print(
        f"{m:14s} | CORAL={da['coral_distance']:.6f} MMD={da['mmd_rbf_distance']:.6f} | "
        f"T={cal['temperature']:.3f} ECE:{cal['before']['ece']:.4f}->{cal['after']['ece']:.4f} "
        f"NLL:{cal['before']['nll']:.4f}->{cal['after']['nll']:.4f} | "
        f"Ent K={cal['known_mean_entropy']:.4f} U={cal['unknown_mean_entropy']:.4f}"
    )

print("\n=== LODO ABLATION (FARM B) ===")
for unk, d in res["lodo_ablation_farm_b"].items():
    for m, om in d.items():
        print(
            f"Unk={unk:14s} | {m:10s} | "
            f"OpenMax AUROC={om['OpenMax']['auroc']:.4f} OSAcc={om['OpenMax']['open_set_accuracy']:.4f} | "
            f"Proto AUROC={om['Prototype']['auroc']:.4f} OSAcc={om['Prototype']['open_set_accuracy']:.4f} | "
            f"Energy AUROC={om['Energy']['auroc']:.4f} | MSP AUROC={om['MSP']['auroc']:.4f} | "
            f"Maha AUROC={om['Mahalanobis']['auroc']:.4f}"
        )

