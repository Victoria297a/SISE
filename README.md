# Gym Coach – SISE take-home (the system around an AI model)

After I log the last set of an exercise, the app suggests:
**add 2.5 kg next time** or **keep the same weight**.

The model (a decision tree) is only one part. Most of the code is the system around it:

- `baseline_rule()` – the dumb rule (all reps done and RPE <= 8 → add weight). Also the safety net.
- `train_tree()` – the intelligence component (decision tree, handles missing RPE).
- `suggest()` – confidence check: below 70 % → ask the user and use the baseline. Model down → baseline.
- `run_weeks()` + `plot_dashboard()` – weekly monitoring of 4 measures with alarm lines.

All data is **made up** (`make_sets()`), with an "exam period" drift from week 9.

## Run

```
pip install -r requirements.txt
python gym_coach.py
```

It prints the tree rules, baseline vs tree, example suggestions and the weekly dashboard,
and saves `dashboard.png`.
