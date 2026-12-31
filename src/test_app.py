import json
from fastapi.testclient import TestClient
from app.main import app

with TestClient(app) as client:
    h = client.get("/api/health").json()
    print("Health:", h)
    assert h["status"] == "ready"

    samples = client.get("/api/samples").json()["samples"]
    print(f"Samples count: {len(samples)}")
    assert len(samples) >= 6

    metrics = client.get("/api/metrics").json()
    assert "models" in metrics

    # Test prediction across Farm B samples (including Cordana Unknown)
    farm_b_samples = [s for s in samples if s["domain"] == "Farm_B"]
    for s in farm_b_samples:
        for method in ["OpenMax", "Prototype"]:
            resp = client.post(
                "/api/predict",
                data={"osr_method": method, "sample_path": s["path"]},
            )
            assert resp.status_code == 200, resp.text
            d = resp.json()
            print(
                f"True={s['true_class']:14s} | Method={method:9s} | "
                f"Pred={d['disease_name']:15s} ({d['known_or_unknown']}) | "
                f"Conf={d['confidence_score']:.3f} Ent={d['predictive_entropy']:.3f} "
                f"OM_UnkP={d['openmax_unknown_prob']:.3f} | "
                f"Loc={d['disease_location']} | {d['inference_time_ms']} ms"
            )
            assert d["original_image_b64"].startswith("data:image/png;base64,")
            assert d["gradcam_overlay_b64"].startswith("data:image/png;base64,")

    hist = client.get("/api/history").json()["history"]
    print(f"History entries recorded: {len(hist)}")
    assert len(hist) >= len(farm_b_samples) * 2
    print("ALL WEB APP FUNCTIONAL TESTS PASSED!")

