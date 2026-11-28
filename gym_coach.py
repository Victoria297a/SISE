"""
Gym Coach - SISE take-home (Unit 9: the intelligence layer)

Use case: after I log my last set of an exercise, the app tells me if I should
put MORE weight on the bar next time (+2.5 kg) or keep the same weight.

What this script does:
  1. makes up some fake training data (I don't have real data yet)
  2. the dumb baseline rule  (all reps done and RPE <= 8  -> increase)
  3. the intelligence component: a decision tree
  4. the system around it: confidence threshold, fallback to the baseline,
     asking the user when unsure
  5. a monitoring dashboard with 4 measures + alarm lines, week by week

Run:  python gym_coach.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, export_text

rng = np.random.default_rng(42)

FEATURES = ["weight_kg", "reps_done", "target_reps", "rpe", "sleep_hours", "days_since_last"]

# ------------------------------------------------------------------
# 1. Fake data
# ------------------------------------------------------------------
def make_sets(n, sleep_mean=7.5, missing_rpe=0.15, hidden_stress=0.0):
    """Make n logged sets. label = 1 if adding 2.5 kg next time WORKED
    (I could still do all the reps), 0 if it failed."""
    weight = rng.uniform(20, 60, n).round(1)
    target = rng.choice([6, 8, 10], n)
    reps = np.clip(target - rng.poisson(0.8, n) + rng.integers(0, 2, n), 0, 15)
    rpe = np.clip(rng.normal(7.5, 1.2, n), 4, 10).round(0)
    sleep = np.clip(rng.normal(sleep_mean, 1.0, n), 3, 10).round(1)
    days = rng.integers(1, 8, n)

    # made-up "truth": you can add weight if you hit your reps, it didn't feel
    # too hard, you slept ok and you didn't take a long break
    # hidden_stress = something the app can't see (e.g. exam stress)
    score = (1.5 * (reps - target) - 1.0 * (rpe - 7.5) + 1.2 * (sleep - 7)
             - 0.3 * (days - 3) - hidden_stress + rng.normal(0, 0.4, n))
    label = (score > 0).astype(int)

    df = pd.DataFrame({"weight_kg": weight, "reps_done": reps, "target_reps": target,
                       "rpe": rpe, "sleep_hours": sleep, "days_since_last": days,
                       "worked": label})
    # people often skip the "how hard was it" (RPE) field
    df.loc[rng.random(n) < missing_rpe, "rpe"] = np.nan
    return df


# ------------------------------------------------------------------
# 2. The dumb baseline (also the safety net)
# ------------------------------------------------------------------
def baseline_rule(row):
    """+2.5 kg only if all reps were done and it was not too hard."""
    rpe_ok = np.isnan(row["rpe"]) or row["rpe"] <= 8
    return int(row["reps_done"] >= row["target_reps"] and rpe_ok)


# ------------------------------------------------------------------
# 3. The intelligence component: a decision tree
#    (sklearn >= 1.3 can handle the missing RPE values by itself)
# ------------------------------------------------------------------
def train_tree(df):
    tree = DecisionTreeClassifier(max_depth=5, min_samples_leaf=15, random_state=0)
    tree.fit(df[FEATURES], df["worked"])
    return tree


# ------------------------------------------------------------------
# 4. The system around the model
# ------------------------------------------------------------------
CONFIDENCE_LINE = 0.70     # below this the app does not decide alone


def suggest(tree, row, model_is_up=True):
    """Returns (suggestion, who_decided, confidence)."""
    if not model_is_up:
        # model down / too slow -> fall back to the simple rule
        return baseline_rule(row), "baseline (model down)", None
    proba = tree.predict_proba(pd.DataFrame([row[FEATURES]]))[0][1]
    conf = max(proba, 1 - proba)
    if conf < CONFIDENCE_LINE:
        # not sure -> don't push me, use the safe rule and ask me
        return baseline_rule(row), "asked user + baseline", conf
    return int(proba >= 0.5), "model", conf


def message(s, who):
    text = "Add 2.5 kg next time" if s == 1 else "Keep the same weight"
    if who.startswith("asked"):
        text += "  (not sure, how did it feel? you decide)"
    if who.startswith("baseline"):
        text += "  (simple mode)"
    return text


# ------------------------------------------------------------------
# 5. Monitoring: 4 measures
# ------------------------------------------------------------------
def false_positive_rate(y, pred):
    fp = ((pred == 1) & (y == 0)).sum()
    tn = ((pred == 0) & (y == 0)).sum()
    return fp / max(fp + tn, 1)


def ece(y, proba, bins=5):
    """Expected calibration error: average gap between how sure it was and
    how often it was right."""
    conf = np.maximum(proba, 1 - proba)
    pred = (proba >= 0.5).astype(int)
    edges = np.linspace(0.5, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf < hi) if hi < 1 else (conf >= lo)
        if m.sum():
            total += m.sum() / len(y) * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return total


def psi(base, now, bins=5):
    """Population stability index for one input (here: sleep hours)."""
    edges = np.quantile(base, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    b = np.histogram(base, edges)[0] / len(base) + 1e-6
    n = np.histogram(now, edges)[0] / len(now) + 1e-6
    return float(np.sum((n - b) * np.log(n / b)))


ALARMS = {"False positive rate": 0.22, "ECE": 0.08, "Escalation rate": 0.45, "PSI (sleep)": 0.25}


def run_weeks(tree, train_df, weeks=16, sets_per_week=400):
    rows = []
    for w in range(1, weeks + 1):
        # made-up drift: from week 9 it is exam period -> less sleep + stress
        # the app cannot see
        drift = max(0, w - 8)
        week = make_sets(sets_per_week, sleep_mean=7.5 - 0.12 * drift,
                         hidden_stress=0.45 * drift)
        proba = tree.predict_proba(week[FEATURES])[:, 1]
        pred = (proba >= 0.5).astype(int)
        conf = np.maximum(proba, 1 - proba)
        rows.append({
            "week": w,
            # FPR only on the sets where the app decided ALONE (the risky ones)
            "False positive rate": false_positive_rate(week["worked"].values[conf >= CONFIDENCE_LINE],
                                                       pred[conf >= CONFIDENCE_LINE]),
            "ECE": ece(week["worked"].values, proba),
            "Escalation rate": (conf < CONFIDENCE_LINE).mean(),
            "PSI (sleep)": psi(train_df["sleep_hours"].values, week["sleep_hours"].values),
        })
    return pd.DataFrame(rows)


def plot_dashboard(dash, path="dashboard.png"):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (name, line) in zip(axes.ravel(), ALARMS.items()):
        ax.plot(dash["week"], dash[name], marker="o", color="#2b6cb0", label=name)
        ax.axhline(line, color="#d9534f", linestyle="--", label=f"alarm line ({line})")
        over = dash[dash[name] >= line]
        if len(over):
            ax.scatter(over["week"], over[name], color="#d9534f", zorder=5)
        ax.set_title(name)
        ax.set_xlabel("week")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("Gym Coach - monitoring dashboard (made-up data)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print("saved", path)


# ------------------------------------------------------------------
if __name__ == "__main__":
    train = make_sets(1500)
    test = make_sets(400)
    tree = train_tree(train)

    print("== The tree can explain itself ==")
    print(export_text(tree, feature_names=FEATURES, max_depth=2))

    base_pred = test.apply(baseline_rule, axis=1).values
    tree_pred = tree.predict(test[FEATURES])
    print("== System vs baseline on the same 400 sets ==")
    print(f"baseline accuracy {np.mean(base_pred == test['worked']):.2f} | "
          f"false positive rate {false_positive_rate(test['worked'].values, base_pred):.2f}")
    print(f"tree     accuracy {np.mean(tree_pred == test['worked']):.2f} | "
          f"false positive rate {false_positive_rate(test['worked'].values, tree_pred):.2f}")

    print("\n== Some example suggestions ==")
    for i, row in test.head(6).iterrows():
        s, who, conf = suggest(tree, row)
        c = f"{conf:.0%}" if conf else "-"
        print(f"set {i}: reps {row.reps_done}/{row.target_reps}, rpe {row.rpe}, sleep {row.sleep_hours}"
              f" -> {message(s, who)}  [{who}, conf {c}]")
    s, who, _ = suggest(tree, test.iloc[0], model_is_up=False)
    print("model down ->", message(s, who))

    dash = run_weeks(tree, train)
    print("\n== Dashboard ==")
    print(dash.round(3).to_string(index=False))
    for name, line in ALARMS.items():
        hit = dash[dash[name] >= line]
        if len(hit):
            print(f"ALARM: {name} crossed {line} in week {int(hit.week.iloc[0])} "
                  f"-> tell the developer, switch the app to the baseline rule")
    plot_dashboard(dash)
