"""
hs_model.py - shared helpers for the HidupSihat KSOM model.

Used by:
  * hidupsihat_clustering.py  (builds and saves the model, Tasks 1-4)
  * the Streamlit GUI (Task 5)  -> only needs numpy + this file + model/ksom_model.json

Typical GUI use:
    from hs_model import load_model, predict
    model = load_model("model/ksom_model.json")
    result = predict(model, {"Age": 28, "BMI": 34.1, "Workout_Freq": 7, ...})
    result["cluster_label"], result["programmes"], result["personal_notes"]
"""
import json
from pathlib import Path

import numpy as np

FEATURES = [
    "Age", "BMI", "Workout_Freq", "Avg_Steps",
    "Monthly_Spend", "Stress_Level", "Sleep_Hours", "Diet_Quality",
]

# Short descriptions (used in Task 1a tables and the GUI input form).
FEATURE_INFO = {
    "Age":           ("years", "Member age (20-59 in the data)"),
    "BMI":           ("kg/m^2", "Body Mass Index"),
    "Workout_Freq":  ("days/week", "Days per week exercising (0-6 in the data)"),
    "Avg_Steps":     ("steps/day", "Average daily steps"),
    "Monthly_Spend": ("RM/month", "RM spent on fitness services"),
    "Stress_Level":  ("1-10", "Self-reported stress"),
    "Sleep_Hours":   ("hours/night", "Average sleep per night"),
    "Diet_Quality":  ("1-10", "Nutrition score (higher = better diet)"),
}

# --------------------------------------------------------------------------
# Programme rules (from the guidance table in the brief, Task 3c).
# Applied to a cluster's centroid expressed as z-scores (SD from the average member).
#   * pair rule  : both conditions lean the right way (> 0) and their mean >= MIN_SCORE
#   * key feature: one strong signal (>= KEY_Z) on a key feature is enough on its own,
#                  scored as KEY_WEIGHT * z  (e.g. a very high-stress cluster gets the
#                  stress programme even if its sleep is average)
# Top MAX_PROGRAMMES rules are recommended; if none fires -> Balanced programme.
# --------------------------------------------------------------------------
PROGRAMMES = {
    #  key        programme name                                         pair conditions                          key features
    "beginner":  ("Beginner Fitness and Physical Activity Programme", [("Workout_Freq", -1), ("Avg_Steps", -1)], ["Workout_Freq", "Avg_Steps"]),
    "weight":    ("Weight Management and Guided Exercise Programme",  [("BMI", +1), ("Workout_Freq", -1)],          ["BMI"]),
    "stress":    ("Stress Management and Sleep Improvement Programme", [("Stress_Level", +1), ("Sleep_Hours", -1)], ["Stress_Level", "Sleep_Hours"]),
    "premium":   ("Premium Personal Training Programme",               [("Monthly_Spend", +1), ("Workout_Freq", +1)], []),
    "nutrition": ("Nutrition and Healthy Eating Programme",            [("Diet_Quality", -1), ("BMI", +1)],         ["Diet_Quality"]),
}
BALANCED = "Balanced Lifestyle and Wellness Programme"
MIN_SCORE = 0.35    # mean lean (SD) needed for a pair rule
KEY_Z = 0.60        # strong single signal on a key feature
KEY_WEIGHT = 0.8    # single-feature evidence counts a bit less than a matching pair
MAX_PROGRAMMES = 2


def rule_scores(z):
    """z: dict feature -> z-score. Returns {rule_key: score, or None if the rule does not fire}."""
    out = {}
    for key, (_, conds, keys) in PROGRAMMES.items():
        signed = {f: sign * z[f] for f, sign in conds}
        parts = list(signed.values())
        cands = []
        if all(p > 0 for p in parts) and np.mean(parts) >= MIN_SCORE:
            cands.append(float(np.mean(parts)))
        cands += [KEY_WEIGHT * signed[f] for f in keys if signed[f] >= KEY_Z]
        out[key] = max(cands) if cands else None
    return out


def programmes_for(z):
    """Ranked programme names for a centroid given as z-scores."""
    fired = {k: s for k, s in rule_scores(z).items() if s is not None}
    if not fired:
        return [BALANCED]
    ranked = sorted(fired, key=fired.get, reverse=True)[:MAX_PROGRAMMES]
    return [PROGRAMMES[k][0] for k in ranked]


# Personal checks: absolute thresholds on the person's own values.
# Shown next to the cluster programme because two members of the same
# cluster do not have identical needs (see Task 6c).
PERSONAL_CHECKS = [
    (lambda r: r["BMI"] >= 30, "BMI is in the obese range (>= 30): weight management support is advised."),
    (lambda r: r["BMI"] < 18.5, "BMI is underweight (< 18.5): consider a nutrition review."),
    (lambda r: r["Sleep_Hours"] < 6, "Sleeps under 6 hours a night: sleep improvement support is advised."),
    (lambda r: r["Stress_Level"] >= 8, "Stress level is high (>= 8): stress management support is advised."),
    (lambda r: r["Diet_Quality"] <= 3, "Diet quality is low (<= 3): nutrition coaching is advised."),
    (lambda r: r["Workout_Freq"] <= 1 and r["Avg_Steps"] < 5000, "Very low activity: start with the beginner programme."),
    (lambda r: r["Workout_Freq"] >= 5 and r["Avg_Steps"] >= 9000, "Already very active: focus on performance goals or personal training."),
    (lambda r: r["Workout_Freq"] > 7, "Workout_Freq above 7 days/week is not possible: please check this input."),
]


# --------------------------------------------------------------------------
# Model loading / prediction (numpy only, no MiniSom needed at inference)
# --------------------------------------------------------------------------
def load_model(path="model/ksom_model.json"):
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    m["_weights"] = np.asarray(m["som_weights"], dtype=float)          # (rows, cols, 8)
    m["_neuron_cluster"] = np.asarray(m["neuron_to_cluster"], dtype=int)  # (rows, cols)
    m["_mean"] = np.asarray(m["scaler_mean"], dtype=float)
    m["_scale"] = np.asarray(m["scaler_scale"], dtype=float)
    return m


def predict(model, customer):
    """customer: dict with the 8 FEATURES (original units)."""
    x = np.array([float(customer[f]) for f in FEATURES])
    z = (x - model["_mean"]) / model["_scale"]
    w = model["_weights"]
    d = np.linalg.norm(w - z, axis=2)
    bmu = np.unravel_index(np.argmin(d), d.shape)
    cid = int(model["_neuron_cluster"][bmu])
    info = model["clusters"][str(cid)]
    ranges = model.get("feature_ranges", {})
    out_of_range = [f for f in FEATURES
                    if f in ranges and not (ranges[f][0] <= customer[f] <= ranges[f][1])]
    notes = [msg for test, msg in PERSONAL_CHECKS if test(customer)]
    p95 = model.get("bmu_distance_p95")
    unusual = bool(p95 is not None and d[bmu] > p95)
    return {
        "bmu": (int(bmu[0]), int(bmu[1])),
        "bmu_distance": float(d[bmu]),
        "cluster_id": cid,
        "cluster_name": info["name"],
        "cluster_label": info["label"],
        "description": info.get("description", ""),
        "programmes": info["programmes"],
        "personal_notes": notes,
        "out_of_range": out_of_range,
        "unusual_profile": unusual,   # farther from its neuron than 95% of training members
        "z_scores": dict(zip(FEATURES, np.round(z, 2).tolist())),
    }
