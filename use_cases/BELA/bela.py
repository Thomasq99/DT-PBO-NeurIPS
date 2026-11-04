"""BELA per-user DT and GP preference comparisons.

The BELA dataset is a stated-preference discrete-choice experiment where each
task shows a respondent two alternatives (A and B) plus an explicit opt-out.
For the pairwise DT and GP routines in this file, opt-out trials are skipped
because they do not identify a strict preference between A and B.

Requires ``openpyxl`` to read ``BELA_dataset.xlsx``::

    pip install openpyxl
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PC_BDT import BayesianPairwiseTree  # noqa: E402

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


DATA_FILE = Path(__file__).with_name("BELA_dataset.xlsx")

FEATURE_COLUMNS = [
    "telephone_invitation",
    "appointment_right_away",
    "detailed_information",
    "combine_with_other_visits",
    "travel_time_min",
    "wait_in_queue_min",
    "doctor_not_known_as_good",
    "screening_mammography",
    "screening_mammo_plus_manual",
    "sensitivity_pct",
    "cost_brb",
]

FEATURE_LABELS = [
    "Telephone invitation",
    "Appointment right away",
    "Detailed information",
    "Combine with other visits",
    "Travel time (min)",
    "Wait in queue (min)",
    "Doctor NOT known as good",
    "Screening: mammography",
    "Screening: mammo + manual",
    "Sensitivity (%)",
    "Cost (BRB)",
]

FEATURE_BOUNDS = [
    (0.0, 1.0),
    (0.0, 1.0),
    (0.0, 1.0),
    (0.0, 1.0),
    (20.0, 90.0),
    (20.0, 60.0),
    (0.0, 1.0),
    (0.0, 1.0),
    (0.0, 1.0),
    (60.0, 90.0),
    (0.0, 40.0),
]

BINARY_FEATURE_INDICES = {0, 1, 2, 3, 6, 7, 8}
N_FEATURES = len(FEATURE_COLUMNS)
assert len(FEATURE_LABELS) == N_FEATURES
assert len(FEATURE_BOUNDS) == N_FEATURES


def _require_gp_dependencies():
    """Return torch or raise a helpful optional-deps error for GP fitting."""

    if torch is None:
        raise ModuleNotFoundError(
            "Gaussian-process preference fitting is unavailable because an "
            "optional dependency could not be imported. Install torch, "
            "botorch, and gpytorch to use BELA GP comparisons."
        ) from _GP_IMPORT_ERROR
    return torch


def _decode_reference_coded_level(
    row: pd.Series,
    dummy_columns: list[str],
    levels: list[float],
    feature_name: str,
) -> float:
    """Decode a reference-coded dummy block into one ordered numeric value."""

    active = row[dummy_columns].to_numpy(dtype=int)
    n_active = int(active.sum())
    if n_active == 0:
        return float(levels[0])
    if n_active == 1:
        return float(levels[int(np.argmax(active)) + 1])
    raise ValueError(
        f"Invalid encoding for {feature_name}: expected at most one active dummy "
        f"in {dummy_columns}, got {active.tolist()}."
    )


def encode_bela_alternative(row: pd.Series) -> np.ndarray:
    """Map one raw BELA alternative row to the mixed tree feature space."""

    return np.asarray(
        [
            float(row["d_att1_2"]),
            float(row["d_att2_2"]),
            float(row["d_att3_2"]),
            float(row["d_att4_2"]),
            _decode_reference_coded_level(
                row,
                ["d_att5_2", "d_att5_3", "d_att5_4"],
                [20.0, 40.0, 60.0, 90.0],
                "travel_time_min",
            ),
            _decode_reference_coded_level(
                row,
                ["d_att6_2", "d_att6_3"],
                [20.0, 40.0, 60.0],
                "wait_in_queue_min",
            ),
            float(row["d_att7_2"]),
            float(row["d_att8_2"]),
            float(row["d_att8_3"]),
            _decode_reference_coded_level(
                row,
                ["d_att9_2", "d_att9_3", "d_att9_4"],
                [60.0, 70.0, 80.0, 90.0],
                "sensitivity_pct",
            ),
            _decode_reference_coded_level(
                row,
                ["d_att10_2", "d_att10_3"],
                [0.0, 20.0, 40.0],
                "cost_brb",
            ),
        ],
        dtype=float,
    )


def _bela_trials_cache_path(file_path: str | Path) -> Path:
    """Return the pickle cache path for a BELA workbook."""

    path = Path(file_path)
    return path.with_suffix(path.suffix + ".trials.pkl")


def load_bela_trials(file_path: str | Path = DATA_FILE):
    """Return one record per (respondent, version, task) trial.

    Each record is a dict with keys ``xA``, ``xB``, ``outcome`` where outcome
    is ``'A'``, ``'B'``, or ``'opt_out'``.
    """

    file_path = Path(file_path)
    cache_path = _bela_trials_cache_path(file_path)
    stat = file_path.stat()

    if cache_path.exists():
        try:
            with cache_path.open("rb") as fh:
                cached = pickle.load(fh)
            if (
                cached.get("source_mtime_ns") == stat.st_mtime_ns
                and cached.get("source_size") == stat.st_size
            ):
                return cached["trials"]
        except (OSError, pickle.PickleError, EOFError, KeyError, TypeError):
            pass

    df = pd.read_excel(file_path, sheet_name=0)
    df = df[df["alt"].isin([1, 2])]  # Drop opt-out marker rows; their flag lives in Y.

    trials = []
    grouped = df.groupby(["resp_id", "version", "task"], sort=False)
    for (resp_id, version, task), block in grouped:
        a_row = block[block["alt"] == 1]
        b_row = block[block["alt"] == 2]
        if a_row.empty or b_row.empty:
            continue
        xA = encode_bela_alternative(a_row.iloc[0])
        xB = encode_bela_alternative(b_row.iloc[0])
        yA = int(a_row["Y"].iloc[0])
        yB = int(b_row["Y"].iloc[0])
        if yA == 1 and yB == 0:
            outcome = "A"
        elif yB == 1 and yA == 0:
            outcome = "B"
        else:
            outcome = "opt_out"
        trials.append(
            {
                "resp_id": int(resp_id),
                "version": int(version),
                "task": int(task),
                "xA": xA,
                "xB": xB,
                "outcome": outcome,
            }
        )

    try:
        with cache_path.open("wb") as fh:
            pickle.dump(
                {
                    "source_mtime_ns": stat.st_mtime_ns,
                    "source_size": stat.st_size,
                    "trials": trials,
                },
                fh,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
    except OSError:
        pass

    return trials


def _sorted_bela_respondents(trials) -> list[tuple[int, list]]:
    """Return BELA respondents sorted by ascending opt-out count."""

    trials_by_resp: dict[int, list] = {}
    for t in trials:
        trials_by_resp.setdefault(t["resp_id"], []).append(t)
    return sorted(
        trials_by_resp.items(),
        key=lambda item: sum(1 for t in item[1] if t["outcome"] == "opt_out"),
    )


def trials_to_comparison_history(trials) -> np.ndarray:
    """Convert strict A/B trials into the ``(N, 2, D)`` array PC_BDT expects."""

    rows = []
    for t in trials:
        if t["outcome"] == "A":
            rows.append((t["xA"], t["xB"]))
        elif t["outcome"] == "B":
            rows.append((t["xB"], t["xA"]))
    if not rows:
        return np.empty((0, 2, N_FEATURES), dtype=float)
    return np.asarray(rows, dtype=float)


def format_tree(node, feature_labels=FEATURE_LABELS, depth=0) -> str:
    """Pretty-print a fitted BELA tree with human-readable feature labels."""

    indent = "  " * depth
    if node.is_leaf:
        comps = getattr(node, "_node_comparisons", None)
        n_comp = 0 if comps is None else len(comps)
        pred = f"{node.prediction:+.3f}" if node.prediction is not None else "pending"
        return indent + f"Leaf {node.leaf_id}: u={pred} (N={n_comp})\n"

    label = feature_labels[node.split_feature_idx]
    if node.split_set is not None:
        header = f"Split: {label} in {node.split_set}"
        left_tag, right_tag = "in-set", "out"
    elif node.split_feature_idx in BINARY_FEATURE_INDICES:
        header = f"Split: {label}"
        left_tag, right_tag = "no", "yes"
    else:
        threshold = node.split_value
        header = f"Split: {label} at {threshold:.3f}"
        left_tag, right_tag = f"< {threshold:.3f}", f">= {threshold:.3f}"

    s = indent + header + "\n"
    if node.left:
        s += indent + f"  [{left_tag}]\n" + format_tree(
            node.left, feature_labels, depth + 2
        )
    if node.right:
        s += indent + f"  [{right_tag}]\n" + format_tree(
            node.right, feature_labels, depth + 2
        )
    return s


def fit_bela_tree(
    trials,
    max_depth=15,
    min_samples_split=1,
    verbose=False,
):
    """Fit a BayesianPairwiseTree on one respondent's strict BELA comparisons."""

    comparisons = trials_to_comparison_history(trials)
    if len(comparisons) < 2:
        raise ValueError("Need at least 2 strict A/B comparisons to fit a BELA tree.")
    tree = BayesianPairwiseTree(
        min_samples_split=min_samples_split,
        max_depth=max_depth,
        min_split_score=1,
        bounds=FEATURE_BOUNDS,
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


def fit_bela_gp_preference_model_laplace(all_item_features, train_comp, bounds):
    """Fit a BELA PairwiseGP using the same Laplace setup as sushi."""

    input_transform = Normalize(d=all_item_features.shape[-1], bounds=bounds)
    model = PairwiseGP(all_item_features, train_comp, input_transform=input_transform)
    mll = PairwiseLaplaceMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)
    return model


def _strict_bela_pair_indices(trials) -> tuple[np.ndarray, np.ndarray]:
    """Map strict BELA A/B trials to unique item features and index pairs."""

    item_index: dict[tuple[float, ...], int] = {}
    item_features: list[np.ndarray] = []
    pair_indices: list[tuple[int, int]] = []

    for trial in trials:
        if trial["outcome"] == "A":
            winner, loser = trial["xA"], trial["xB"]
        elif trial["outcome"] == "B":
            winner, loser = trial["xB"], trial["xA"]
        else:
            continue

        pair = []
        for item in (winner, loser):
            key = tuple(np.asarray(item, dtype=float).tolist())
            idx = item_index.get(key)
            if idx is None:
                idx = len(item_features)
                item_index[key] = idx
                item_features.append(np.asarray(item, dtype=float))
            pair.append(idx)
        pair_indices.append((pair[0], pair[1]))

    if not pair_indices:
        raise ValueError("No strict A/B comparisons available for GP fitting.")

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


def bela_tree_per_user(
    file_path: str | Path = DATA_FILE,
    num_users=50,
    test_frac=0.1,
    max_depth=15,
    min_samples_split=1,
    verbose=True,
):
    """Fit one BELA tree per respondent and report train/test accuracy."""

    trials = load_bela_trials(file_path)
    respondents = _sorted_bela_respondents(trials)
    n_respondents_considered = min(num_users, len(respondents))
    skipped_due_to_too_few_strict_trials = 0
    per_user_results = []

    for user_idx, (resp_id, user_trials) in enumerate(respondents):
        if user_idx >= num_users:
            break

        n_strict = sum(1 for t in user_trials if t["outcome"] in ("A", "B"))
        n_test_strict = max(1, int(round(test_frac * n_strict))) if n_strict else 1
        if n_strict < n_test_strict + 1:
            skipped_due_to_too_few_strict_trials += 1

        comparisons = trials_to_comparison_history(user_trials)
        if len(comparisons) < 2:
            if verbose:
                print(f"Skipping resp {resp_id}: fewer than 2 pairwise comparisons.")
            continue

        n_test = max(1, int(round(test_frac * len(comparisons))))
        if len(comparisons) <= n_test:
            if verbose:
                print(
                    f"Skipping resp {resp_id}: not enough comparisons for "
                    f"test_frac={test_frac}."
                )
            continue

        test_pairs = comparisons[:n_test]
        train_pairs = comparisons[n_test:]

        tree = BayesianPairwiseTree(
            min_samples_split=min_samples_split,
            max_depth=max_depth,
            min_split_score=1,
            bounds=FEATURE_BOUNDS,
        )
        tree.fit(train_pairs, verbose=False)

        train_acc, train_correct, train_tied, train_wrong = _pairwise_summary(
            tree, train_pairs
        )
        test_acc, test_correct, test_tied, test_wrong = _pairwise_summary(tree, test_pairs)

        result = {
            "resp_id": int(resp_id),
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
                f"Respondent {resp_id}: "
                f"train_acc={train_acc:.2%} ({train_correct}/{len(train_pairs)} + {train_tied} ties), "
                f"test_acc={test_acc:.2%} ({test_correct}/{len(test_pairs)} + {test_tied} ties)"
            )

    if verbose and per_user_results:
        train_accs = [result["train_accuracy"] for result in per_user_results]
        test_accs = [result["test_accuracy"] for result in per_user_results]
        print(
            "Skipped due to too few strict A/B trials: "
            f"{skipped_due_to_too_few_strict_trials}/{n_respondents_considered} respondents"
        )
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


def bela_gp_per_user(
    file_path: str | Path = DATA_FILE,
    num_users=50,
    test_frac=0.1,
    verbose=True,
    dtype=None,
):
    """Fit one BELA preference GP per respondent and report train/test accuracy."""

    torch_module = _require_gp_dependencies()
    if dtype is None:
        dtype = torch_module.double

    trials = load_bela_trials(file_path)
    respondents = _sorted_bela_respondents(trials)
    n_respondents_considered = min(num_users, len(respondents))
    skipped_due_to_too_few_strict_trials = 0
    per_user_results = []

    bounds_torch = torch_module.tensor(FEATURE_BOUNDS, dtype=dtype).T

    for user_idx, (resp_id, user_trials) in enumerate(respondents):
        if user_idx >= num_users:
            break

        strict_trials = [t for t in user_trials if t["outcome"] in ("A", "B")]
        n_strict = len(strict_trials)
        n_test = max(1, int(round(test_frac * n_strict))) if n_strict else 1

        if n_strict < n_test + 1:
            skipped_due_to_too_few_strict_trials += 1
            if verbose:
                print(
                    f"Skipping resp {resp_id}: not enough strict A/B trials "
                    f"for test_frac={test_frac}."
                )
            continue

        item_features, pair_indices = _strict_bela_pair_indices(strict_trials)
        train_pairs = pair_indices[n_test:]
        test_pairs = pair_indices[:n_test]

        item_features_torch = torch_module.tensor(item_features, dtype=dtype)
        train_comp = torch_module.tensor(train_pairs, dtype=torch_module.long)
        test_comp = torch_module.tensor(test_pairs, dtype=torch_module.long)

        try:
            model = fit_bela_gp_preference_model_laplace(
                item_features_torch,
                train_comp,
                bounds_torch,
            )
        except Exception as exc:
            if verbose:
                print(f"Skipping resp {resp_id}: GP fitting failed ({exc}).")
            continue

        train_acc, train_correct, train_tied, train_wrong = _gp_pairwise_summary(
            model, item_features_torch, train_comp
        )
        test_acc, test_correct, test_tied, test_wrong = _gp_pairwise_summary(
            model, item_features_torch, test_comp
        )

        result = {
            "resp_id": int(resp_id),
            "model": model,
            "n_train": len(train_pairs),
            "n_test": len(test_pairs),
            "n_strict": n_strict,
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
                f"Respondent {resp_id}: "
                f"train_acc={train_acc:.2%} ({train_correct}/{len(train_pairs)} + {train_tied} ties), "
                f"test_acc={test_acc:.2%} ({test_correct}/{len(test_pairs)} + {test_tied} ties)"
            )

    if verbose and per_user_results:
        train_accs = [result["train_accuracy"] for result in per_user_results]
        test_accs = [result["test_accuracy"] for result in per_user_results]
        print(
            "Skipped due to too few strict A/B trials: "
            f"{skipped_due_to_too_few_strict_trials}/{n_respondents_considered} respondents"
        )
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


def bela_leaf_support_counts(tree) -> list[int]:
    """Return the number of within-node comparisons stored in each leaf."""

    counts = []
    for leaf in tree.leaf_nodes:
        comps = getattr(leaf, "_node_comparisons", None)
        counts.append(0 if comps is None else len(comps))
    return counts


def plot_bela_user_tree(
    trials,
    user_index=0,
    filename=None,
    max_depth=None,
    verbose=False,
):
    """Fit a BDT on one BELA respondent's strict A/B trials and plot it."""

    from matplotlib import pyplot as plt

    respondents = _sorted_bela_respondents(trials)
    resp_id, user_trials = respondents[user_index]
    n_strict = sum(1 for t in user_trials if t["outcome"] in ("A", "B"))
    print(
        f"Respondent resp_id={resp_id} | trials: {len(user_trials)} total, "
        f"{n_strict} strict A/B"
    )

    tree, comparisons = fit_bela_tree(
        user_trials,
        max_depth=3,
        min_samples_split=1,
        verbose=verbose,
    )

    print(f"Tree: {len(tree.leaf_nodes)} leaves, max depth {tree.get_max_depth()}")
    support_counts = bela_leaf_support_counts(tree)
    zero_support = sum(count == 0 for count in support_counts)
    print(f"Leaf within-node comparison counts: {support_counts}")
    if zero_support:
        print(
            f"Warning: {zero_support}/{len(support_counts)} leaves have zero "
            "within-node comparisons. Those branches are usually not "
            "interpretable as stand-alone preference statements."
        )
    print(format_tree(tree, feature_labels=FEATURE_LABELS))

    fig, ax = tree.plot(
        feature_names=FEATURE_LABELS,
        binary_feature_indices=BINARY_FEATURE_INDICES,
        max_depth=max_depth,
        show_counts=True,
        filename=filename,
    )
    plt.tight_layout()
    if filename is None:
        plt.show()
    return tree, fig, ax
