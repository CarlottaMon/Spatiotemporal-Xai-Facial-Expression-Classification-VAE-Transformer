#!/usr/bin/env python3


"""
Collect model evaluation runs and perform repeated-measures ANOVA analyses

Workflow:
- Scan one or more experiment directories for model configurations and
  corresponding test metrics
- Extract model, training, and evaluation metadata for each run
- Resolve duplicate model-seed combinations by retaining the higher-priority
  run based on validation and test Macro-F1
- Evaluate a predefined set of model comparisons
- Run each comparison for:
  - test Macro-F1
  - best validation Macro-F1
- Treat seeds as repeated-measures subjects
- Retain only seeds with complete data for all conditions of a comparison
- Perform repeated-measures ANOVA and, where applicable, Holm-corrected
  pairwise post-hoc tests
- Save descriptive statistics, ANOVA results, post-hoc tests, seed checks,
  retained and dropped runs, and possible errors to one Excel workbook
"""


from pathlib import Path
import argparse
import json
import yaml
import pandas as pd
import pingouin as pg
import warnings


SELECTED_MODELS = [
    "model2_frozen",
    "model2_part_unfr",
    "model3_part_unfr",
    "model7_part_unfr",
    "model11_part_unfr",
    "model13c_part_unfr",
    "model13a_part_unfr",
    "model14_part_unfr",
    "model21_part_unfr",
    "model26_part_unfr",
    "model34_part_unfr",
    "model37_part_unfr",
    "model38_part_unfr",
    "model39_part_unfr",
    "model40_part_unfr",
    "model43_part_unfr",
    "model44_part_unfr",
]


DV_ANALYSES = [
    ("test", "test_f1"),
    ("val", "best_val_f1"),
]


ANALYSES = [
    {
        "name": "model_comparison_selected",
        "type": "model",
        "within": "model",
        "filters": {"model": SELECTED_MODELS},
    },
    {
        "name": "core_model_comparison",
        "type": "model",
        "within": "model",
        "filters": {
            "model": [
                "model2_part_unfr",
                "model2_frozen",
                "model34_part_unfr",
                "model26_part_unfr",
                "model21_part_unfr",
                "model13c_part_unfr",
                "model13a_part_unfr",
                "model37_part_unfr",
                "model38_part_unfr",
                "model39_part_unfr",
                "model40_part_unfr",
                "model43_part_unfr",
                "model44_part_unfr",
            ]
        },
    },
    {
        "name": "frozen_vs_part_unfr",
        "type": "factor",
        "within": "model",
        "filters": {"model": ["model2_frozen", "model2_part_unfr"]},
    },
    {
        "name": "feature_representation_fc_vs_mu_old",
        "type": "factor",
        "within": "model",
        "filters": {"model": ["model13c_part_unfr", "model21_part_unfr"]},
    },
    {
        "name": "frames_40_vs_250_old",
        "type": "factor",
        "within": "model",
        "filters": {"model": ["model14_part_unfr", "model26_part_unfr"]},
    },
    {
        "name": "pooling_attention_vs_mean_old",
        "type": "factor",
        "within": "model",
        "filters": {"model": ["model3_part_unfr", "model13c_part_unfr"]},
    },
    {
        "name": "unfreezing_depth",
        "type": "factor",
        "within": "model",
        "filters": {"model": ["model3_part_unfr", "model11_part_unfr", "model7_part_unfr"]},
    },
    {
        "name": "old_vs_new_baseline",
        "type": "factor",
        "within": "model",
        "filters": {"model": ["model13c_part_unfr", "model13a_part_unfr"]},
    },
    {
        "name": "lr_effect_new",
        "type": "factor",
        "within": "model",
        "filters": {"model": ["model13a_part_unfr", "model44_part_unfr"]},
    },
    {
        "name": "heads_effect_new",
        "type": "factor",
        "within": "model",
        "filters": {"model": ["model13a_part_unfr", "model40_part_unfr"]},
    },
    {
        "name": "pooling_effect_new",
        "type": "factor",
        "within": "model",
        "filters": {"model": ["model13a_part_unfr", "model38_part_unfr"]},
    },
    {
        "name": "layers_effect_new",
        "type": "factor",
        "within": "model",
        "filters": {"model": ["model13a_part_unfr", "model39_part_unfr"]},
    },
    {
        "name": "feature_effect_new",
        "type": "factor",
        "within": "model",
        "filters": {"model": ["model13a_part_unfr", "model37_part_unfr"]},
    },
    {
        "name": "frames_effect_new",
        "type": "factor",
        "within": "model",
        "filters": {"model": ["model13a_part_unfr", "model43_part_unfr"]},
    },
]


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_cfg_base(cfg):
    if isinstance(cfg, dict) and "config" in cfg and isinstance(cfg["config"], dict):
        return cfg["config"]
    return cfg


def normalize_model_name(logging_cfg, experiment_cfg):
    model_number = logging_cfg.get("model_number", None)
    encoder_state = experiment_cfg.get("encoder_state", None)

    if model_number is None or encoder_state is None:
        return None

    model_number = str(model_number).strip()
    encoder_state = str(encoder_state).strip()

    return f"model{model_number}_{encoder_state}"


def get_run_name(cfg_path):
    checkpoint_candidates = sorted(cfg_path.parent.glob("*_best_model.pt"))

    if len(checkpoint_candidates) == 1:
        return checkpoint_candidates[0].stem.replace("_best_model", "")

    return cfg_path.parent.name


def should_skip_config(cfg_path, cfg):
    path_str = str(cfg_path)

    if "archive_old_wrong_lr" in path_str:
        return True

    cfg_base = get_cfg_base(cfg)

    if not isinstance(cfg_base, dict):
        return True

    logging_cfg = cfg_base.get("logging", {})
    model_number = str(logging_cfg.get("model_number", ""))

    run_name = get_run_name(cfg_path)

    if "longE" in model_number:
        return True
    if "longE" in run_name:
        return True
    if ":" in model_number:
        return True

    return False


def collect_runs(root_dir):
    rows = []
    all_cfg_paths = set(Path(root_dir).rglob("*_config.yaml")) | set(Path(root_dir).rglob("config.yaml"))

    for cfg_path in sorted(all_cfg_paths):
        cfg = load_yaml(cfg_path)

        if not isinstance(cfg, dict):
            continue
        if "config" not in cfg:
            continue
        if should_skip_config(cfg_path, cfg):
            continue

        cfg_base = get_cfg_base(cfg)
        run_info = cfg.get("run_info", {})
        metrics_path = cfg_path.parent / "evaluation" / "test_metrics.json"

        if not metrics_path.exists():
            continue

        metrics = load_json(metrics_path)

        training = cfg_base.get("training", {})
        logging_cfg = cfg_base.get("logging", {})
        model_cfg = cfg_base.get("model", {})
        experiment_cfg = cfg_base.get("experiment", {})
        data_cfg = cfg_base.get("data", {})
        vae_cfg = cfg_base.get("vae", {})

        model_name = normalize_model_name(logging_cfg, experiment_cfg)

        if model_name is None:
            continue

        run_name = get_run_name(cfg_path)

        row = {
            "model": model_name,
            "model_id": model_name,
            "run_name": run_name,
            "seed": training.get("seed"),
            "test_f1": metrics.get("f1_macro"),
            "best_val_f1": run_info.get("best_val_f1", None),
            "accuracy": metrics.get("accuracy"),
            "loss": metrics.get("loss"),
            "vae_base": vae_cfg.get("model_name", None),
            "feature_type": model_cfg.get("feature_type", "mu"),
            "frames_per_video": data_cfg.get("frames_per_video", None),
            "mu_root": data_cfg.get("mu_root", None),
            "encoder_state": experiment_cfg.get("encoder_state", None),
            "unfrozen_layers": experiment_cfg.get("unfrozen_layers", None),
            "pooling": model_cfg.get("pooling", None),
            "head_layers": model_cfg.get("head_layers", None),
            "num_classes": model_cfg.get("num_classes", 1),
            "best_epoch": run_info.get("best_epoch", None),
            "stopped_epoch": run_info.get("stopped_epoch", None),
            "model_number": logging_cfg.get("model_number", None),
            "config_path": str(cfg_path),
            "metrics_path": str(metrics_path),
            "run_dir": str(cfg_path.parent),
        }

        rows.append(row)

    df = pd.DataFrame(rows)

    if df.empty:
        return df

    df["seed"] = df["seed"].astype(str)
    df["model"] = df["model"].astype(str)
    df["model_id"] = df["model_id"].astype(str)
    df["model_number"] = df["model_number"].astype(str)

    for col in ["test_f1", "best_val_f1", "accuracy", "loss"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def resolve_duplicates(df):
    if df.empty:
        return df.copy(), pd.DataFrame()

    work = df.copy()
    work["best_val_f1_sort"] = pd.to_numeric(work["best_val_f1"], errors="coerce").fillna(-1e18)
    work["test_f1_sort"] = pd.to_numeric(work["test_f1"], errors="coerce").fillna(-1e18)

    work = work.sort_values(
        by=["model", "seed", "best_val_f1_sort", "test_f1_sort", "config_path"],
        ascending=[True, True, False, False, True],
    )

    kept = work.drop_duplicates(subset=["model", "seed"], keep="first").copy()
    dropped = work[work.duplicated(subset=["model", "seed"], keep="first")].copy()

    for col in ["best_val_f1_sort", "test_f1_sort"]:
        if col in kept.columns:
            kept = kept.drop(columns=[col])
        if col in dropped.columns:
            dropped = dropped.drop(columns=[col])

    if not dropped.empty:
        dropped = dropped.copy()
        dropped.insert(0, "dropped_reason", "duplicate_model_seed_lower_priority")

    return kept, dropped


def apply_filters(df, filters):
    out = df.copy()

    if not filters:
        return out

    for col, values in filters.items():
        if col not in out.columns:
            raise ValueError(f"Filter column '{col}' not in dataframe columns.")
        out = out[out[col].isin(values)]

    return out


def ensure_no_missing_core(df, cols):
    missing = [c for c in cols if c not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def keep_complete_subjects_oneway(df, subject_col, within_col):
    n_conditions = df[within_col].nunique()
    counts = df.groupby(subject_col)[within_col].nunique()
    valid_subjects = counts[counts == n_conditions].index
    return df[df[subject_col].isin(valid_subjects)].copy()


def keep_complete_subjects_twoway(df, subject_col, within_cols):
    combos = df[within_cols].drop_duplicates()
    n_needed = len(combos)
    counts = df.groupby(subject_col)[within_cols].apply(lambda x: len(x.drop_duplicates()))
    valid_subjects = counts[counts == n_needed].index
    return df[df[subject_col].isin(valid_subjects)].copy()


def build_seed_check_oneway(df, subject_col, within_col, dv):
    return df.pivot_table(index=subject_col, columns=within_col, values=dv, aggfunc="mean")


def build_seed_check_twoway(df, subject_col, within_cols, dv):
    tmp = df.copy()
    tmp["condition"] = tmp[within_cols].astype(str).agg(" | ".join, axis=1)
    return tmp.pivot_table(index=subject_col, columns="condition", values=dv, aggfunc="mean")


def summarize_by_conditions(df, condition_cols, dv):
    return (
        df.groupby(condition_cols)[dv]
        .agg(mean="mean", std="std", min="min", max="max", n="count", median="median")
        .reset_index()
        .sort_values(condition_cols)
    )


def extract_main_anova_result(aov):
    empty = {
        "F": None,
        "p_unc": None,
        "p_GG_corr": None,
        "ng2": None,
        "eps": None,
        "sphericity": None,
        "p_spher": None,
    }

    if aov.empty:
        return empty

    effect_row = aov[aov["Source"] != "Error"].copy()

    if effect_row.empty:
        return empty

    row = effect_row.iloc[0]

    return {
        "F": row.get("F"),
        "p_unc": row.get("p-unc") if "p-unc" in row else row.get("p_unc"),
        "p_GG_corr": row.get("p-GG-corr") if "p-GG-corr" in row else row.get("p_GG_corr"),
        "ng2": row.get("ng2"),
        "eps": row.get("eps"),
        "sphericity": row.get("sphericity"),
        "p_spher": row.get("p-spher") if "p-spher" in row else row.get("p_spher"),
    }


def run_oneway_rm_anova(df, dv, within, subject="seed"):
    n_conditions = df[within].nunique()

    if n_conditions <= 2:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            aov = pg.rm_anova(
                data=df,
                dv=dv,
                within=within,
                subject=subject,
                detailed=True,
                correction=False,
            )
    else:
        aov = pg.rm_anova(
            data=df,
            dv=dv,
            within=within,
            subject=subject,
            detailed=True,
        )

    posthoc = pg.pairwise_tests(
        data=df,
        dv=dv,
        within=within,
        subject=subject,
        padjust="holm",
    )

    return aov, posthoc


def run_twoway_rm_anova(df, dv, within, subject="seed"):
    return pg.rm_anova(
        data=df,
        dv=dv,
        within=within,
        subject=subject,
        detailed=True,
    )


def make_skipped_result(name, status, within, filters, dv, error_message=None, n_seeds=0):
    return {
        "name": name,
        "status": status,
        "summary": pd.DataFrame(),
        "anova": pd.DataFrame(),
        "posthoc": pd.DataFrame(),
        "seed_check": pd.DataFrame(),
        "debug_rows": pd.DataFrame(),
        "error": pd.DataFrame(
            [
                {
                    "analysis": name,
                    "status": status,
                    "dv": dv,
                    "error_message": error_message,
                }
            ]
        )
        if error_message
        else pd.DataFrame(),
        "overview": pd.DataFrame(
            [
                {
                    "analysis": name,
                    "status": status,
                    "dv": dv,
                    "n_seeds": n_seeds,
                    "used_seeds": "",
                    "within": str(within),
                    "filter_models": ", ".join(filters.get("model", [])) if "model" in filters else "",
                    "best_condition": None,
                    "best_mean": None,
                    "F": None,
                    "p_unc": None,
                    "p_GG_corr": None,
                    "ng2": None,
                    "significant_unc_0_05": None,
                    "significant_GG_0_05": None,
                    "error_message": error_message,
                }
            ]
        ),
    }


def analyze_spec(df_all, spec):
    name = spec["name"]
    dv = spec["dv"]
    within = spec["within"]
    filters = spec.get("filters", {})

    df_sub = apply_filters(df_all, filters)

    if df_sub.empty:
        return make_skipped_result(
            name,
            "SKIPPED_EMPTY",
            within,
            filters,
            dv,
            error_message="No rows after filtering.",
            n_seeds=0,
        )

    try:
        if isinstance(within, str):
            ensure_no_missing_core(df_sub, ["seed", within, dv])
            df_sub = df_sub.dropna(subset=["seed", within, dv]).copy()
            df_sub = keep_complete_subjects_oneway(df_sub, subject_col="seed", within_col=within)
            seed_check = build_seed_check_oneway(df_sub, subject_col="seed", within_col=within, dv=dv)
            summary = summarize_by_conditions(df_sub, [within], dv)

            if df_sub.empty:
                return make_skipped_result(
                    name,
                    "SKIPPED_INCOMPLETE",
                    within,
                    filters,
                    dv,
                    error_message="No complete subjects left after completeness filtering.",
                    n_seeds=0,
                )

            aov, posthoc = run_oneway_rm_anova(df_sub, dv=dv, within=within, subject="seed")

        else:
            ensure_no_missing_core(df_sub, ["seed", *within, dv])
            df_sub = df_sub.dropna(subset=["seed", *within, dv]).copy()
            df_sub = keep_complete_subjects_twoway(df_sub, subject_col="seed", within_cols=within)
            seed_check = build_seed_check_twoway(df_sub, subject_col="seed", within_cols=within, dv=dv)
            summary = summarize_by_conditions(df_sub, within, dv)

            if df_sub.empty:
                return make_skipped_result(
                    name,
                    "SKIPPED_INCOMPLETE",
                    within,
                    filters,
                    dv,
                    error_message="No complete subjects left after completeness filtering.",
                    n_seeds=0,
                )

            aov = run_twoway_rm_anova(df_sub, dv=dv, within=within, subject="seed")
            posthoc = pd.DataFrame()

        main_res = extract_main_anova_result(aov)
        used_seeds = sorted(df_sub["seed"].dropna().unique().tolist())

        best_condition = None
        best_mean = None

        if not summary.empty:
            summary_sorted = summary.sort_values("mean", ascending=False).reset_index(drop=True)
            best_row = summary_sorted.iloc[0]

            if isinstance(within, str):
                best_condition = best_row[within]
            else:
                best_condition = " | ".join(str(best_row[col]) for col in within)

            best_mean = best_row["mean"]

        overview = pd.DataFrame(
            [
                {
                    "analysis": name,
                    "status": "OK",
                    "dv": dv,
                    "n_seeds": df_sub["seed"].nunique(),
                    "used_seeds": ", ".join(map(str, used_seeds)),
                    "within": str(within),
                    "filter_models": ", ".join(filters.get("model", [])) if "model" in filters else "",
                    "best_condition": best_condition,
                    "best_mean": best_mean,
                    "F": main_res["F"],
                    "p_unc": main_res["p_unc"],
                    "p_GG_corr": main_res["p_GG_corr"],
                    "ng2": main_res["ng2"],
                    "significant_unc_0_05": bool(main_res["p_unc"] < 0.05)
                    if pd.notna(main_res["p_unc"])
                    else None,
                    "significant_GG_0_05": bool(main_res["p_GG_corr"] < 0.05)
                    if pd.notna(main_res["p_GG_corr"])
                    else None,
                    "error_message": None,
                }
            ]
        )

        return {
            "name": name,
            "status": "OK",
            "summary": summary,
            "anova": aov,
            "posthoc": posthoc,
            "seed_check": seed_check,
            "error": pd.DataFrame(),
            "debug_rows": pd.DataFrame(),
            "overview": overview,
        }

    except Exception as e:
        error_message = f"{type(e).__name__}: {e}"

        debug_rows = df_sub.copy()

        if not debug_rows.empty:
            sort_cols = ["seed", within] if isinstance(within, str) else ["seed"] + within
            sort_cols = [c for c in sort_cols if c in debug_rows.columns]
            debug_rows = debug_rows.sort_values(sort_cols)

        seed_check = pd.DataFrame()

        try:
            if isinstance(within, str):
                seed_check = build_seed_check_oneway(df_sub, subject_col="seed", within_col=within, dv=dv)
            else:
                seed_check = build_seed_check_twoway(df_sub, subject_col="seed", within_cols=within, dv=dv)
        except Exception:
            pass

        res = make_skipped_result(
            name,
            "FAILED_NUMERICAL",
            within,
            filters,
            dv,
            error_message=error_message,
            n_seeds=df_sub["seed"].nunique() if "seed" in df_sub.columns else 0,
        )

        res["debug_rows"] = debug_rows
        res["seed_check"] = seed_check

        return res


def build_dv_specs():
    specs = []

    for dv_label, dv_col in DV_ANALYSES:
        for spec in ANALYSES:
            spec_dv = spec.copy()
            spec_dv["dv"] = dv_col
            spec_dv["dv_label"] = dv_label
            spec_dv["analysis_base"] = spec["name"]
            spec_dv["name"] = f"{spec['name']}_{dv_label}"
            specs.append(spec_dv)

    return specs


def combine_result_tables(results):
    all_summaries = []
    all_anovas = []
    all_posthocs = []
    all_seed_checks = []
    all_errors = []
    all_debug_rows = []

    for res in results:
        name = res["name"]

        if not res["summary"].empty:
            tmp = res["summary"].copy()
            tmp.insert(0, "analysis", name)
            tmp["analysis_base"] = tmp["analysis"].str.replace("_test$", "", regex=True)
            tmp["analysis_base"] = tmp["analysis_base"].str.replace("_val$", "", regex=True)
            tmp["dv_label"] = tmp["analysis"].apply(
                lambda x: "test" if x.endswith("_test") else "val" if x.endswith("_val") else None
            )
            all_summaries.append(tmp)

        if not res["anova"].empty:
            tmp = res["anova"].copy()
            tmp.insert(0, "analysis", name)
            tmp["analysis_base"] = tmp["analysis"].str.replace("_test$", "", regex=True)
            tmp["analysis_base"] = tmp["analysis_base"].str.replace("_val$", "", regex=True)
            tmp["dv_label"] = tmp["analysis"].apply(
                lambda x: "test" if x.endswith("_test") else "val" if x.endswith("_val") else None
            )
            all_anovas.append(tmp)

        if not res["posthoc"].empty:
            tmp = res["posthoc"].copy()
            tmp.insert(0, "analysis", name)
            tmp["analysis_base"] = tmp["analysis"].str.replace("_test$", "", regex=True)
            tmp["analysis_base"] = tmp["analysis_base"].str.replace("_val$", "", regex=True)
            tmp["dv_label"] = tmp["analysis"].apply(
                lambda x: "test" if x.endswith("_test") else "val" if x.endswith("_val") else None
            )
            all_posthocs.append(tmp)

        if not res["seed_check"].empty:
            tmp = res["seed_check"].copy().reset_index()
            tmp.insert(0, "analysis", name)
            tmp["analysis_base"] = tmp["analysis"].str.replace("_test$", "", regex=True)
            tmp["analysis_base"] = tmp["analysis_base"].str.replace("_val$", "", regex=True)
            tmp["dv_label"] = tmp["analysis"].apply(
                lambda x: "test" if x.endswith("_test") else "val" if x.endswith("_val") else None
            )
            all_seed_checks.append(tmp)

        if "error" in res and not res["error"].empty:
            tmp = res["error"].copy()
            tmp["analysis_base"] = tmp["analysis"].str.replace("_test$", "", regex=True)
            tmp["analysis_base"] = tmp["analysis_base"].str.replace("_val$", "", regex=True)
            tmp["dv_label"] = tmp["analysis"].apply(
                lambda x: "test" if x.endswith("_test") else "val" if x.endswith("_val") else None
            )
            all_errors.append(tmp)

        if "debug_rows" in res and not res["debug_rows"].empty:
            tmp = res["debug_rows"].copy()
            tmp.insert(0, "analysis", name)
            tmp["analysis_base"] = tmp["analysis"].str.replace("_test$", "", regex=True)
            tmp["analysis_base"] = tmp["analysis_base"].str.replace("_val$", "", regex=True)
            tmp["dv_label"] = tmp["analysis"].apply(
                lambda x: "test" if x.endswith("_test") else "val" if x.endswith("_val") else None
            )
            all_debug_rows.append(tmp)

    return {
        "summary_combined": pd.concat(all_summaries, ignore_index=True) if all_summaries else pd.DataFrame(),
        "anova_combined": pd.concat(all_anovas, ignore_index=True) if all_anovas else pd.DataFrame(),
        "posthoc_combined": pd.concat(all_posthocs, ignore_index=True) if all_posthocs else pd.DataFrame(),
        "seed_checks_combined": pd.concat(all_seed_checks, ignore_index=True) if all_seed_checks else pd.DataFrame(),
        "errors_combined": pd.concat(all_errors, ignore_index=True) if all_errors else pd.DataFrame(),
        "debug_rows_combined": pd.concat(all_debug_rows, ignore_index=True) if all_debug_rows else pd.DataFrame(),
    }


def make_overview_clean(overview):
    overview_clean = overview.copy()

    overview_clean["analysis_base"] = overview_clean["analysis"].str.replace("_test$", "", regex=True)
    overview_clean["analysis_base"] = overview_clean["analysis_base"].str.replace("_val$", "", regex=True)
    overview_clean["dv_label"] = overview_clean["analysis"].apply(
        lambda x: "test" if x.endswith("_test") else "val" if x.endswith("_val") else None
    )

    preferred_cols = [
        "analysis_base",
        "dv_label",
        "dv",
        "status",
        "n_seeds",
        "used_seeds",
        "within",
        "filter_models",
        "best_condition",
        "best_mean",
        "F",
        "p_unc",
        "p_GG_corr",
        "ng2",
        "significant_unc_0_05",
        "significant_GG_0_05",
        "error_message",
        "analysis",
    ]

    existing_cols = [c for c in preferred_cols if c in overview_clean.columns]
    remaining_cols = [c for c in overview_clean.columns if c not in existing_cols]

    return overview_clean[existing_cols + remaining_cols]


def save_results_compact(output_path, overview, df_raw, df_kept, df_dropped_duplicates, results):
    combined = combine_result_tables(results)
    overview_clean = make_overview_clean(overview)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        overview_clean.to_excel(writer, sheet_name="1_overview_combined", index=False)
        combined["summary_combined"].to_excel(writer, sheet_name="2_model_means", index=False)
        combined["anova_combined"].to_excel(writer, sheet_name="3_anova", index=False)
        combined["posthoc_combined"].to_excel(writer, sheet_name="4_posthoc", index=False)
        combined["seed_checks_combined"].to_excel(writer, sheet_name="5_seed_matrix", index=False)
        df_kept.to_excel(writer, sheet_name="6_all_runs_kept", index=False)
        df_raw.to_excel(writer, sheet_name="7_all_runs_raw", index=False)

        if not df_dropped_duplicates.empty:
            df_dropped_duplicates.to_excel(writer, sheet_name="8_duplicates_dropped", index=False)

        if not combined["errors_combined"].empty:
            combined["errors_combined"].to_excel(writer, sheet_name="9_errors", index=False)

        if not combined["debug_rows_combined"].empty:
            combined["debug_rows_combined"].to_excel(writer, sheet_name="10_debug_rows", index=False)


def main(root_dirs, output_file="data/anova_results.xlsx"):
    dfs = [collect_runs(d) for d in root_dirs]
    dfs = [df for df in dfs if df is not None and not df.empty]

    if not dfs:
        raise RuntimeError(f"No valid runs found in {root_dirs}")

    df_raw = pd.concat(dfs, ignore_index=True)

    if df_raw.empty:
        raise RuntimeError(f"No valid runs found in {root_dirs}")

    df_raw = df_raw.dropna(subset=["seed", "model", "test_f1"]).copy()
    df_kept, df_dropped_duplicates = resolve_duplicates(df_raw)

    results = []
    overview_rows = []

    for spec in build_dv_specs():
        res = analyze_spec(df_kept, spec)
        results.append(res)
        overview_rows.append(res["overview"])

        print(f"\n=== {res['name']} ===")
        print(res["overview"])

        if res["status"] != "OK":
            error_df = res.get("error", pd.DataFrame())

            if not error_df.empty:
                print("\nERROR")
                print(error_df)

            if "debug_rows" in res and not res["debug_rows"].empty:
                print("\nDEBUG ROWS")
                cols = [c for c in ["model", "seed", spec["dv"]] if c in res["debug_rows"].columns]
                print(res["debug_rows"][cols].sort_values(["model", "seed"]))

            if not res["seed_check"].empty:
                print("\nSEED CHECK")
                print(res["seed_check"])

        if not res["summary"].empty:
            print("\nSUMMARY")
            print(res["summary"])

        if not res["anova"].empty:
            print("\nANOVA")
            print(res["anova"])

        if not res["posthoc"].empty:
            print("\nPOSTHOC")
            print(res["posthoc"].head())

    overview = pd.concat(overview_rows, ignore_index=True)

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    save_results_compact(
        output_path=output_path,
        overview=overview,
        df_raw=df_raw,
        df_kept=df_kept,
        df_dropped_duplicates=df_dropped_duplicates,
        results=results,
    )

    print(f"\nSaved results to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", nargs="+", required=True)
    parser.add_argument("--out", default="data/anova_results.xlsx")
    args = parser.parse_args()
    main(args.root_dir, args.out)
