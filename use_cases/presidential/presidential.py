"""Presidential SSI use case helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import torch

    from botorch.fit import fit_gpytorch_mll
    from botorch.models.pairwise_gp import (
        PairwiseGP,
        PairwiseLaplaceMarginalLogLikelihood,
    )
    from botorch.models.transforms.input import Normalize

    _GP_IMPORT_ERROR = None
except ModuleNotFoundError as exc:
    torch = None
    fit_gpytorch_mll = None
    PairwiseGP = None
    PairwiseLaplaceMarginalLogLikelihood = None
    Normalize = None
    _GP_IMPORT_ERROR = exc


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PC_BDT import BayesianPairwiseTree  # noqa: E402


DATA_FILE = Path(__file__).with_name("data-SSI.csv")


def _require_gp_dependencies():
    """Return torch or raise a helpful optional-deps error for GP fitting."""

    if torch is None:
        raise ModuleNotFoundError(
            "Gaussian-process preference fitting is unavailable because an "
            "optional dependency could not be imported. Install torch, "
            "botorch, and gpytorch to use presidential GP comparisons."
        ) from _GP_IMPORT_ERROR
    return torch

PROFILE_FEATURE_COLUMNS = [
    "Gender",
    "Largest.campaign.contributor",
    "Prior.elected.office",
    "Profession",
    "Favorite.music",
    "Favorite.professional.sport",
    "State.of.residence",
    "Marital.status",
    "Annual.income",
    "Car",
    "Religion",
    "Race.Ethnicity",
    "Position.on.abortion",
    "Religious.activity",
    "Position.on.gay.marriage",
    "Military.service",
    "Position.on.health.care",
    "Age",
    "Party.affiliation",
    "Highest.education",
]

NUMERIC_FEATURE_COLUMNS = ["Annual.income", "Age"]
CATEGORICAL_FEATURE_COLUMNS = [
    col for col in PROFILE_FEATURE_COLUMNS if col not in NUMERIC_FEATURE_COLUMNS
]
CATEGORICAL_FEATURE_INDICES = [
    PROFILE_FEATURE_COLUMNS.index(col) for col in CATEGORICAL_FEATURE_COLUMNS
]

BINARY_FEATURE_COLUMNS = [
    "Gender",
    "Position.on.gay.marriage",
    "Military.service",
    "Position.on.health.care",
    "Party.affiliation",
    "Highest.education",
]
BINARY_FEATURE_INDICES = {
    PROFILE_FEATURE_COLUMNS.index(col) for col in BINARY_FEATURE_COLUMNS
}

PRESIDENTIAL_PLOT_LABEL_OVERRIDES = {
    "graduated from high school": "high school",
    "graduated from college": "college",
}

PRESIDENTIAL_BRANCH_LABEL_OVERRIDES = {
    "government should do more": "government should do\nmore",
    "government should do less": "government should do\nless",
}


def _parse_income(value: object) -> float:
    """Convert the survey's income string to a numeric dollar amount."""

    if pd.isna(value):
        raise ValueError("Annual.income contains missing values, which are unsupported.")

    text = str(value).strip().lower().replace("$", "").replace(",", "")
    multiplier = 1.0
    if text.endswith("m"):
        multiplier = 1_000_000.0
        text = text[:-1]
    elif text.endswith("k"):
        multiplier = 1_000.0
        text = text[:-1]
    return float(text) * multiplier


def _normalize_profile_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and coerce ordered fields into numeric form."""

    normalized = df.copy()
    for col in CATEGORICAL_FEATURE_COLUMNS:
        normalized[col] = normalized[col].astype("string").str.strip()
    normalized["Age"] = pd.to_numeric(normalized["Age"], errors="raise").astype(float)
    normalized["Annual.income"] = normalized["Annual.income"].map(_parse_income).astype(float)
    return normalized


def _format_income_thousands(value: float) -> str:
    """Render dollar amounts compactly for plot labels."""

    numeric_value = float(value)
    if abs(numeric_value) >= 1_000_000:
        value_in_m = numeric_value / 1_000_000.0
        if value_in_m.is_integer():
            return f"{int(value_in_m)}m"
        return f"{value_in_m:.1f}m"

    value_in_k = numeric_value / 1_000.0
    if value_in_k.is_integer():
        return f"{int(value_in_k)}k"
    return f"{value_in_k:.1f}k"


def _format_presidential_branch_label(label: str) -> str:
    """Wrap long branch labels without changing split-card labels."""

    return PRESIDENTIAL_BRANCH_LABEL_OVERRIDES.get(label, label)


def _build_category_maps(df: pd.DataFrame) -> dict[str, dict[object, float]]:
    """Build stable numeric encodings for categorical profile attributes."""

    mappings: dict[str, dict[object, float]] = {}
    for col in CATEGORICAL_FEATURE_COLUMNS:
        values = sorted(df[col].dropna().unique().tolist())
        mappings[col] = {value: float(idx) for idx, value in enumerate(values)}
    return mappings


def _encode_profile_frame(
    df: pd.DataFrame,
    category_maps: dict[str, dict[object, float]],
) -> np.ndarray:
    """Encode normalized presidential profiles as a numeric matrix."""

    encoded = np.empty((len(df), len(PROFILE_FEATURE_COLUMNS)), dtype=float)
    for feature_idx, col in enumerate(PROFILE_FEATURE_COLUMNS):
        if col in category_maps:
            encoded[:, feature_idx] = df[col].map(category_maps[col]).to_numpy(dtype=float)
        else:
            encoded[:, feature_idx] = df[col].to_numpy(dtype=float)
    return encoded


def _feature_bounds_from_profiles(encoded_profiles: np.ndarray) -> list[tuple[float, float]]:
    """Infer tree bounds directly from the encoded presidential profiles."""

    return [
        (float(np.nanmin(encoded_profiles[:, j])), float(np.nanmax(encoded_profiles[:, j])))
        for j in range(encoded_profiles.shape[1])
    ]


def load_presidential_trials(file_path: str | Path = DATA_FILE) -> dict[str, object]:
    """Load SSI presidential choice tasks into encoded pairwise trials.

    Returns a dict with:
    - ``trials``: one record per (respondent, task)
    - ``all_profiles``: encoded profile matrix for all rows in the file
    - ``bounds``: feature-wise bounds for the tree
    - ``category_maps``: categorical encodings used for the profiles
    """

    file_path = Path(file_path)
    usecols = ["respondent", "task", "profile", "selected", *PROFILE_FEATURE_COLUMNS]
    raw_df = pd.read_csv(file_path, usecols=usecols)
    df = _normalize_profile_frame(raw_df).reset_index(drop=True)
    category_maps = _build_category_maps(df)
    encoded_profiles = _encode_profile_frame(df[PROFILE_FEATURE_COLUMNS], category_maps)
    bounds = _feature_bounds_from_profiles(encoded_profiles)

    trials = []
    grouped = df.groupby(["respondent", "task"], sort=False).indices
    for (respondent, task), row_indices in grouped.items():
        row_indices = list(row_indices)
        if len(row_indices) != 2:
            continue

        ordered_indices = sorted(row_indices, key=lambda idx: df.at[idx, "profile"])
        a_idx, b_idx = ordered_indices
        a_selected = int(df.at[a_idx, "selected"])
        b_selected = int(df.at[b_idx, "selected"])
        if a_selected + b_selected != 1:
            continue

        outcome = "A" if a_selected == 1 else "B"
        winner_idx, loser_idx = (a_idx, b_idx) if outcome == "A" else (b_idx, a_idx)
        trials.append(
            {
                "respondent": respondent,
                "task": int(task),
                "xA": encoded_profiles[a_idx].copy(),
                "xB": encoded_profiles[b_idx].copy(),
                "outcome": outcome,
                "winner": encoded_profiles[winner_idx].copy(),
                "loser": encoded_profiles[loser_idx].copy(),
            }
        )

    return {
        "trials": trials,
        "all_profiles": encoded_profiles,
        "bounds": bounds,
        "category_maps": category_maps,
    }


def trials_to_comparison_history(trials) -> np.ndarray:
    """Convert presidential trials to the ``(winner, loser)`` history array."""

    rows = [(trial["winner"], trial["loser"]) for trial in trials]
    return np.asarray(rows, dtype=float)


def _group_trials_by_respondent(trials) -> dict[str, list]:
    """Group presidential trials by respondent in a stable sorted order."""

    trials_by_respondent: dict[str, list] = {}
    for trial in trials:
        trials_by_respondent.setdefault(str(trial["respondent"]), []).append(trial)
    return dict(sorted(trials_by_respondent.items()))


def fit_presidential_tree(
    trials,
    bounds,
    max_depth=15,
    min_samples_split=1,
    verbose=False,
):
    """Fit a BayesianPairwiseTree on presidential pairwise choices."""

    comparisons = trials_to_comparison_history(trials)
    tree = BayesianPairwiseTree(
        min_samples_split=min_samples_split,
        max_depth=max_depth,
        min_split_score=1,
        bounds=bounds,
        categorical_feature_indices=CATEGORICAL_FEATURE_INDICES,
    )
    tree.fit(comparisons, verbose=verbose)
    return tree, comparisons


def _pairwise_summary(tree, comparison_pairs) -> tuple[float, int, int, int]:
    """Return accuracy plus counts of correct, tied, and wrong comparisons."""

    correct = 0
    tied = 0
    for w_row, l_row in comparison_pairs:
        u_w, _ = tree.predict_utility(w_row)
        u_l, _ = tree.predict_utility(l_row)
        if u_w > u_l:
            correct += 1
        elif u_w == u_l:
            tied += 1
    wrong = len(comparison_pairs) - correct - tied
    accuracy = (correct + 0.5 * tied) / len(comparison_pairs)
    return accuracy, correct, tied, wrong


def fit_presidential_gp_preference_model_laplace(all_item_features, train_comp, bounds):
    """Fit a presidential PairwiseGP using the same Laplace setup as sushi."""

    input_transform = Normalize(d=all_item_features.shape[-1], bounds=bounds)
    model = PairwiseGP(all_item_features, train_comp, input_transform=input_transform)
    mll = PairwiseLaplaceMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)
    return model


def _presidential_pair_indices(trials) -> tuple[np.ndarray, np.ndarray]:
    """Map presidential winner/loser trials to unique item features and indices."""

    item_index: dict[tuple[float, ...], int] = {}
    item_features: list[np.ndarray] = []
    pair_indices: list[tuple[int, int]] = []

    for trial in trials:
        pair = []
        for key in ("winner", "loser"):
            item = np.asarray(trial[key], dtype=float)
            item_key = tuple(item.tolist())
            idx = item_index.get(item_key)
            if idx is None:
                idx = len(item_features)
                item_index[item_key] = idx
                item_features.append(item)
            pair.append(idx)
        pair_indices.append((pair[0], pair[1]))

    return np.asarray(item_features, dtype=float), np.asarray(pair_indices, dtype=int)


def _gp_pairwise_summary(model, item_features, comparison_pairs) -> tuple[float, int, int, int]:
    """Return GP pairwise accuracy plus correct, tied, and wrong counts."""

    if len(comparison_pairs) == 0:
        raise ValueError("comparison_pairs must be non-empty.")

    with torch.no_grad():
        posterior = model.posterior(item_features.unsqueeze(1))
        utilities = posterior.mean.reshape(-1)

    winners = comparison_pairs[:, 0]
    losers = comparison_pairs[:, 1]
    winner_utils = utilities[winners]
    loser_utils = utilities[losers]
    tied_mask = torch.isclose(winner_utils, loser_utils, atol=1e-12, rtol=0.0)
    correct_mask = winner_utils > loser_utils

    correct = int(correct_mask.sum().item())
    tied = int(tied_mask.sum().item())
    wrong = int(len(comparison_pairs) - correct - tied)
    accuracy = (correct + 0.5 * tied) / len(comparison_pairs)
    return accuracy, correct, tied, wrong


def presidential_tree_per_user(
    file_path: str | Path = DATA_FILE,
    num_users=50,
    test_frac=0.1,
    max_depth=15,
    min_samples_split=1,
    verbose=True,
):
    """Fit one presidential tree per respondent and report train/test accuracy.

    The first ``round(test_frac * n_comparisons)`` comparisons for each
    respondent are used as the fixed test split. The remaining comparisons are
    used to fit a single tree for that respondent.

    Returns a list of per-respondent result dicts with the fitted tree and
    train/test accuracy summaries.
    """

    dataset = load_presidential_trials(file_path)
    trials_by_respondent = _group_trials_by_respondent(dataset["trials"])
    bounds = dataset["bounds"]

    per_user_results = []

    for user_idx, (respondent, user_trials) in enumerate(trials_by_respondent.items()):
        if user_idx >= num_users:
            break

        comparisons = trials_to_comparison_history(user_trials)
        if len(comparisons) < 2:
            if verbose:
                print(f"Skipping respondent {respondent}: fewer than 2 comparisons.")
            continue

        n_test = max(1, int(round(test_frac * len(comparisons))))
        if len(comparisons) <= n_test:
            if verbose:
                print(
                    f"Skipping respondent {respondent}: not enough comparisons for "
                    f"test_frac={test_frac}."
                )
            continue

        test_pairs = [(comparisons[i][0], comparisons[i][1]) for i in range(n_test)]
        train_pairs = comparisons[n_test:]

        tree = BayesianPairwiseTree(
            min_samples_split=min_samples_split,
            max_depth=max_depth,
            min_split_score=1,
            bounds=bounds,
            categorical_feature_indices=CATEGORICAL_FEATURE_INDICES,
        )
        tree.fit(train_pairs, verbose=False)

        train_acc, train_correct, train_tied, train_wrong = _pairwise_summary(
            tree, train_pairs
        )
        test_acc, test_correct, test_tied, test_wrong = _pairwise_summary(tree, test_pairs)

        result = {
            "respondent": respondent,
            "tree": tree,
            "n_train": len(train_pairs),
            "n_test": len(test_pairs),
            "train_accuracy": train_acc,
            "test_accuracy": test_acc,
            "train_counts": {
                "correct": train_correct,
                "tied": train_tied,
                "wrong": train_wrong,
            },
            "test_counts": {
                "correct": test_correct,
                "tied": test_tied,
                "wrong": test_wrong,
            },
        }
        per_user_results.append(result)

        if verbose:
            print(
                f"Respondent {respondent}: "
                f"train_acc={train_acc:.2%} ({train_correct}/{len(train_pairs)} + {train_tied} ties), "
                f"test_acc={test_acc:.2%} ({test_correct}/{len(test_pairs)} + {test_tied} ties)"
            )

    if verbose and per_user_results:
        train_accs = [result["train_accuracy"] for result in per_user_results]
        test_accs = [result["test_accuracy"] for result in per_user_results]
        print(f"Users processed: {len(per_user_results)}")
        print(
            f"Mean train accuracy: {np.mean(train_accs):.2%} "
            f"(std: {np.std(train_accs):.2%})"
        )
        print(
            f"Mean test accuracy: {np.mean(test_accs):.2%} "
            f"(std: {np.std(test_accs):.2%})"
        )

    return per_user_results


def presidential_gp_per_user(
    file_path: str | Path = DATA_FILE,
    num_users=50,
    test_frac=0.1,
    verbose=True,
    dtype=None,
):
    """Fit one presidential GP per respondent and report train/test accuracy."""

    torch_module = _require_gp_dependencies()
    if dtype is None:
        dtype = torch_module.double

    dataset = load_presidential_trials(file_path)
    trials_by_respondent = _group_trials_by_respondent(dataset["trials"])
    bounds_torch = torch_module.tensor(dataset["bounds"], dtype=dtype).T

    per_user_results = []

    for user_idx, (respondent, user_trials) in enumerate(trials_by_respondent.items()):
        if user_idx >= num_users:
            break

        if len(user_trials) < 2:
            if verbose:
                print(f"Skipping respondent {respondent}: fewer than 2 comparisons.")
            continue

        item_features, pair_indices = _presidential_pair_indices(user_trials)
        n_test = max(1, int(round(test_frac * len(pair_indices))))
        if len(pair_indices) <= n_test:
            if verbose:
                print(
                    f"Skipping respondent {respondent}: not enough comparisons for "
                    f"test_frac={test_frac}."
                )
            continue

        train_pairs = pair_indices[n_test:]
        test_pairs = pair_indices[:n_test]

        item_features_torch = torch_module.tensor(item_features, dtype=dtype)
        train_comp = torch_module.tensor(train_pairs, dtype=torch_module.long)
        test_comp = torch_module.tensor(test_pairs, dtype=torch_module.long)

        try:
            model = fit_presidential_gp_preference_model_laplace(
                item_features_torch,
                train_comp,
                bounds_torch,
            )
        except Exception as exc:
            if verbose:
                print(f"Skipping respondent {respondent}: GP fitting failed ({exc}).")
            continue

        train_acc, train_correct, train_tied, train_wrong = _gp_pairwise_summary(
            model, item_features_torch, train_comp
        )
        test_acc, test_correct, test_tied, test_wrong = _gp_pairwise_summary(
            model, item_features_torch, test_comp
        )

        result = {
            "respondent": respondent,
            "model": model,
            "n_train": len(train_pairs),
            "n_test": len(test_pairs),
            "train_accuracy": train_acc,
            "test_accuracy": test_acc,
            "train_counts": {
                "correct": train_correct,
                "tied": train_tied,
                "wrong": train_wrong,
            },
            "test_counts": {
                "correct": test_correct,
                "tied": test_tied,
                "wrong": test_wrong,
            },
        }
        per_user_results.append(result)

        if verbose:
            print(
                f"Respondent {respondent}: "
                f"train_acc={train_acc:.2%} ({train_correct}/{len(train_pairs)} + {train_tied} ties), "
                f"test_acc={test_acc:.2%} ({test_correct}/{len(test_pairs)} + {test_tied} ties)"
            )

    if verbose and per_user_results:
        train_accs = [result["train_accuracy"] for result in per_user_results]
        test_accs = [result["test_accuracy"] for result in per_user_results]
        print(f"Users processed: {len(per_user_results)}")
        print(
            f"Mean train accuracy: {np.mean(train_accs):.2%} "
            f"(std: {np.std(train_accs):.2%})"
        )
        print(
            f"Mean test accuracy: {np.mean(test_accs):.2%} "
            f"(std: {np.std(test_accs):.2%})"
        )

    return per_user_results


def plot_presidential_user_tree(dataset=None, user_index=0, filename=None,
                                max_depth=None, verbose=False):
    """Fit a BDT on a single respondent's presidential choices and plot it.

    Args:
        dataset: output of load_presidential_trials(). Loaded fresh if None.
        user_index: index into the sorted respondent list.
        filename: path to save the figure (e.g. 'plots/presidential_user0.pdf').
            If None the plot is shown interactively.
        max_depth: truncate the plot below this depth; full tree is still fit.
        verbose: print tree text during fitting.

    Returns:
        (tree, fig, ax)
    """
    from matplotlib import pyplot as plt

    if dataset is None:
        dataset = load_presidential_trials()

    trials_by_respondent = _group_trials_by_respondent(dataset["trials"])

    respondent, user_trials = list(trials_by_respondent.items())[user_index]
    print(f"Respondent {respondent}  |  {len(user_trials)} comparisons")

    tree, comparisons = fit_presidential_tree(
        user_trials,
        bounds=dataset["bounds"],
        max_depth=3,
        min_samples_split=1,
        verbose=verbose,
    )

    print(f"Tree: {len(tree.leaf_nodes)} leaves, max depth {tree.get_max_depth()}")
    print(tree)

    # Build {feature_idx: {numeric_code: original_label}} for every categorical.
    category_decoders = {
        PROFILE_FEATURE_COLUMNS.index(col): {v: k for k, v in mapping.items()}
        for col, mapping in dataset["category_maps"].items()
    }
    education_idx = PROFILE_FEATURE_COLUMNS.index("Highest.education")
    category_decoders[education_idx] = {
        code: PRESIDENTIAL_PLOT_LABEL_OVERRIDES.get(label, label)
        for code, label in category_decoders[education_idx].items()
    }
    value_formatters = {
        PROFILE_FEATURE_COLUMNS.index("Annual.income"): _format_income_thousands,
    }
    edge_label_formatters = {
        PROFILE_FEATURE_COLUMNS.index("Position.on.health.care"): (
            _format_presidential_branch_label
        ),
    }

    fig, ax = tree.plot(
        feature_names=PROFILE_FEATURE_COLUMNS,
        binary_feature_indices=BINARY_FEATURE_INDICES,
        category_decoders=category_decoders,
        value_formatters=value_formatters,
        edge_label_formatters=edge_label_formatters,
        max_depth=max_depth,
        # title=f"Presidential preference tree  —  respondent {respondent}  (N={len(comparisons)} comparisons)",
        show_counts=False,
        filename=filename,
    )
    plt.tight_layout()
    if filename is None:
        plt.show()
    return tree, fig, ax


if __name__ == "__main__":
    dataset = load_presidential_trials()
    print(f"Loaded {len(dataset['trials'])} presidential pairwise trials.")

    # --- Plot tree for a single user ---
    tree, fig, ax = plot_presidential_user_tree(
        dataset,
        user_index=4,
        filename="plots/presidential_user4_tree.pdf",
    )


    tree_results = presidential_tree_per_user(num_users=1e99, test_frac=0.1, verbose=True)
    if tree_results:
        mean_train = sum(r["train_accuracy"] for r in tree_results) / len(tree_results)
        mean_test = sum(r["test_accuracy"] for r in tree_results) / len(tree_results)
        print(f"Tree mean train accuracy: {mean_train:.2%}")
        print(f"Tree mean test accuracy: {mean_test:.2%}")

    try:
        gp_results = presidential_gp_per_user(num_users=1e99, test_frac=0.1, verbose=True)
    except ModuleNotFoundError as exc:
        print(f"Skipping GP comparison: {exc}")
    else:
        if gp_results:
            mean_train = sum(r["train_accuracy"] for r in gp_results) / len(gp_results)
            mean_test = sum(r["test_accuracy"] for r in gp_results) / len(gp_results)
            print(f"GP mean train accuracy: {mean_train:.2%}")
            print(f"GP mean test accuracy: {mean_test:.2%}")
