"""Training entrypoint: baseline LR + Optuna-tuned XGBoost, tracked in MLflow.

Protocol (leak-free, three disjoint splits):
  train -> fit the ranking model
  val   -> select and fit the calibrator, and choose the operating threshold
  test  -> report every headline number, touched exactly once

Probabilities are calibrated because a default score is consumed as a
probability (expected-loss pricing, portfolio provisioning), not just as a
ranking. Class imbalance is handled at the decision threshold (cost-weighted)
rather than by reweighting the loss, which would distort those probabilities.

Run:  python -m creditlens.train  (add --quick for a fast smoke run)
"""

from __future__ import annotations

import argparse
import json
import logging

import joblib
import mlflow
import optuna
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from creditlens import config, schema
from creditlens.calibration import select_calibrator
from creditlens.data import load_clean_splits
from creditlens.drift import build_reference
from creditlens.evaluate import (
    calibration_curve_points,
    classification_report_at,
    discrimination_metrics,
    pick_threshold,
)
from creditlens.explain import global_importance
from creditlens.fairness import subgroup_report
from creditlens.features import build_preprocessor

log = logging.getLogger("creditlens.train")

FEATURES = config.FEATURES


def make_xgb(params: dict) -> Pipeline:
    return Pipeline(
        [
            ("pre", build_preprocessor(scale_numeric=False)),
            (
                "model",
                xgb.XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="aucpr",
                    tree_method="hist",
                    random_state=config.RANDOM_STATE,
                    n_jobs=-1,
                    **params,
                ),
            ),
        ]
    )


def tune(train, val, n_trials: int) -> dict:
    """Maximize PR-AUC on validation — the right target under class imbalance."""
    y_tr, y_val = train[config.TARGET], val[config.TARGET]

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 700),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20.0, log=True),
        }
        pipe = make_xgb(params)
        pipe.fit(train[FEATURES], y_tr)
        prob = pipe.predict_proba(val[FEATURES])[:, 1]
        return discrimination_metrics(y_val, prob)["pr_auc"]

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=config.RANDOM_STATE)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    log.info("best val PR-AUC=%.4f params=%s", study.best_value, study.best_params)
    return study.best_params


def main(quick: bool = False) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config.ARTIFACT_DIR.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    mlflow.set_experiment("creditlens-default-risk")

    train, val, test = load_clean_splits()
    for name, part in (("train", train), ("val", val), ("test", test)):
        schema.validate(part)
        log.info("%s: %d rows, %.1f%% positive", name, len(part), 100 * part[config.TARGET].mean())

    y_tr, y_val, y_te = (p[config.TARGET] for p in (train, val, test))

    with mlflow.start_run(run_name="baseline-logreg"):
        baseline = Pipeline(
            [
                ("pre", build_preprocessor(scale_numeric=True)),
                ("model", LogisticRegression(max_iter=2000, C=0.1)),
            ]
        )
        baseline.fit(train[FEATURES], y_tr)
        base_metrics = discrimination_metrics(y_te, baseline.predict_proba(test[FEATURES])[:, 1])
        mlflow.log_metrics(base_metrics)
        log.info("baseline test: %s", base_metrics)

    best_params = tune(train, val, 3 if quick else 30)

    with mlflow.start_run(run_name="xgboost-calibrated"):
        mlflow.log_params(best_params)
        pipe = make_xgb(best_params)
        pipe.fit(train[FEATURES], y_tr)

        # Calibration is selected, not assumed: isotonic / Platt / identity are
        # compared by out-of-fold Brier on validation and the winner is kept.
        raw_val = pipe.predict_proba(val[FEATURES])[:, 1]
        calibrator, oof_val, cal_selection = select_calibrator(raw_val, y_val)
        log.info("calibration selection: %s", cal_selection)

        # Threshold is chosen on out-of-fold probabilities so it is not tuned
        # against rows the calibrator has already seen.
        operating = pick_threshold(y_val, oof_val)

        raw_test = pipe.predict_proba(test[FEATURES])[:, 1]
        cal_test = calibrator.predict(raw_test)

        uncalibrated = discrimination_metrics(y_te, raw_test)
        metrics = discrimination_metrics(y_te, cal_test)
        report = classification_report_at(y_te, cal_test, operating["threshold"])
        calibration = calibration_curve_points(y_te, cal_test)
        mlflow.log_metrics({**metrics, "threshold": operating["threshold"]})
        log.info("uncalibrated test: %s", uncalibrated)
        log.info("calibrated   test: %s", metrics)
        log.info("operating point: %s", report)

        fairness = subgroup_report(test, cal_test, operating["threshold"])
        importance = global_importance(pipe, test[FEATURES])

        joblib.dump(pipe, config.MODEL_PATH)
        joblib.dump(calibrator, config.CALIBRATOR_PATH)
        joblib.dump(baseline, config.BASELINE_PATH)
        config.METRICS_PATH.write_text(
            json.dumps(
                {
                    "baseline_logreg": base_metrics,
                    "xgboost_uncalibrated": uncalibrated,
                    "xgboost_calibrated": metrics,
                    "calibration_selection": cal_selection,
                    "operating_point": {**operating, **report},
                    "calibration": calibration,
                    "global_importance": importance,
                    "best_params": best_params,
                    "n_train": len(train),
                    "n_val": len(val),
                    "n_test": len(test),
                },
                indent=2,
            )
        )
        config.FAIRNESS_PATH.write_text(json.dumps(fairness, indent=2))
        config.DRIFT_REF_PATH.write_text(json.dumps(build_reference(train[FEATURES])))

        # Real test rows for the demo UI (features only; label withheld).
        sample = test.sample(24, random_state=7)
        probs = calibrator.predict(pipe.predict_proba(sample[FEATURES])[:, 1])
        records = sample[FEATURES].to_dict(orient="records")
        for r, p in zip(records, probs, strict=True):
            r["_risk"] = round(float(p), 4)
        config.SAMPLE_APPLICANTS_PATH.write_text(json.dumps(records, indent=2, default=str))

        mlflow.log_artifact(str(config.METRICS_PATH))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="3 Optuna trials (smoke run)")
    main(**vars(parser.parse_args()))
