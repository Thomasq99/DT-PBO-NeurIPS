from __future__ import annotations

import argparse
import ctypes
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PC_BDT import BayesianPairwiseTree


REQUIRED_COLUMNS = ("MSG #1", "EHR #1", "MSG #2", "EHR #2", "Label")
VALID_LABELS = {"Patient #1", "Patient #2"}
DEFAULT_DATA_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE_DIR = DEFAULT_DATA_DIR / "pmr_cache"
DEFAULT_REGISTRY_DIR = DEFAULT_DATA_DIR
HF_DATASET = "PortalPal-AI/PMP-Synth-AllPairs-Annotated"
HF_SPLITS = {
    "INBOX_A": "data/INBOX_A-00000-of-00001.parquet",
    "INBOX_B": "data/INBOX_B-00000-of-00001.parquet",
}
FEATURE_VALUE_ALIASES = {
    "actionability": {
        "same_day": "within_24h",
        "today": "within_24h",
        "urgent": "within_24h",
        "provider_action_24h": "within_24h",
        "within_24_hours": "within_24h",
        "within_a_week": "within_1_week",
        "one_week": "within_1_week",
        "routine": "near_future",
        "non_urgent": "near_future",
        "no_action": "none",
        "no_provider_action": "none",
    },
    "time_sensitivity": {
        "ed": "ed_now",
        "emergency": "ed_now",
        "emergent": "ed_now",
        "immediate": "ed_now",
        "within_24h": "same_day",
        "within_24_hours": "same_day",
        "today": "same_day",
        "1_3_days": "one_to_three_days",
        "1_to_3_days": "one_to_three_days",
        "within_1_week": "near_future",
        "routine": "near_future",
        "none": "no_action",
    },
    "time_since_onset": {
        "acute": "same_day",
        "today": "same_day",
        "1_3_days": "1_3_days",
        "1_to_3_days": "1_3_days",
        "chronic": "weeks_or_chronic",
        "weeks": "weeks_or_chronic",
        "months": "weeks_or_chronic",
    },
    "acute_vs_chronic": {
        "acute_worsening_chronic": "acute_on_chronic",
        "acute_on_chronic_disease": "acute_on_chronic",
        "chronic": "chronic_stable",
        "stable_chronic": "chronic_stable",
        "unknown": "unclear",
    },
    "red_flag_present": {
        "sob": "shortness_of_breath",
        "dyspnea": "shortness_of_breath",
        "suicidal": "suicidal_ideation",
        "self_harm": "suicidal_ideation",
        "neuro_deficit": "neurologic_deficit",
        "weakness": "neurologic_deficit",
        "sepsis": "fever_sepsis",
        "high_fever": "fever_sepsis",
    },
    "vulnerability": {
        "pregnant": "pregnancy",
        "postpartum": "pregnancy",
        "postpartum_or_pregnancy_related": "pregnancy",
    },
}
FEATURE_VALUE_DROPS = {
    "*": {
        "none",
        "no",
        "false",
        "not_applicable",
        "not_specified",
        "unknown",
    },
    "risk_factors": {
        "age_under_2",
        "age_over_65",
        "complex_chronic_disease",
        "immunocompromised",
        "pregnancy",
    },
    "vulnerability": {
        "menstrual_or_expected",
        "unexpected_genital_or_postcoital",
        "urinary_or_stool",
        "skin_or_wound",
        "other",
    },
}


@dataclass(frozen=True)
class PatientRecord:
    patient_id: str
    message: str
    ehr: str


@dataclass(frozen=True)
class PairRecord:
    patient1_id: str
    patient2_id: str
    winner_id: str
    loser_id: str
    label: str
    source_dataset: str = ""


@dataclass(frozen=True)
class PMRDataset:
    name: str
    path: str
    n_rows: int
    patients: dict[str, PatientRecord]
    pairs: list[PairRecord]
    label_counts: dict[str, int]


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    type: str
    extraction_instruction: str
    allowed_values: tuple[str, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    ordered_values: tuple[str, ...] = ()
    rationale: str = ""


@dataclass(frozen=True)
class EncodedFeatures:
    patient_vectors: dict[str, np.ndarray]
    patient_ids: list[str]
    matrix: np.ndarray
    feature_names: list[str]
    categorical_feature_indices: list[int]
    bounds: list[tuple[float, float]]


@dataclass(frozen=True)
class TrainResult:
    dataset: PMRDataset
    tree: BayesianPairwiseTree
    specs: list[FeatureSpec]
    encoded: EncodedFeatures
    train_pairs: list[PairRecord]
    val_pairs: list[PairRecord]
    test_pairs: list[PairRecord]
    train_accuracy: float
    val_accuracy: float
    test_accuracy: float
    leaf_pair_counts: dict[int, int]
    leaf_same_pair_counts: dict[int, int]
    val_leaf_error_counts: dict[int, float]
    train_leaf_failure_counts: dict[int, float]
    val_leaf_failure_counts: dict[int, float]
    train_failures: list[PairFailure]
    val_failures: list[PairFailure]
    test_dataset: PMRDataset | None = None


@dataclass(frozen=True)
class PairFailure:
    pair: PairRecord
    split: str
    failure_type: str
    error_weight: float
    winner_leaf: int | None
    loser_leaf: int | None


class VLLMJsonClient:
    def __init__(
        self,
        model: str,
        tensor_parallel_size: int = 1,
        max_tokens: int = 512,
        retries: int = 2,
        max_model_len: int | None = 8192,
        gpu_memory_utilization: float | None = 0.85,
        enforce_eager: bool = True,
        disable_custom_all_reduce: bool = False,
        download_dir: Path | str | None = None,
        vllm_source_path: Path | str | None = None,
    ):
        ensure_vllm_importable(vllm_source_path)
        try:
            from vllm import LLM, SamplingParams
        except Exception as exc:
            raise ModuleNotFoundError(
                "vLLM is required for live PMR extraction. Install vllm, set PYTHONPATH "
                "to a vLLM checkout, or pass --vllm-source-path."
            ) from exc

        llm_kwargs: dict[str, Any] = {
            "disable_log_stats": True,
            "enforce_eager": enforce_eager,
            "disable_custom_all_reduce": disable_custom_all_reduce,
        }
        if max_model_len is not None:
            llm_kwargs["max_model_len"] = max_model_len
        if gpu_memory_utilization is not None:
            llm_kwargs["gpu_memory_utilization"] = gpu_memory_utilization
        if download_dir is not None:
            ensure_download_dir_has_space(download_dir)
            llm_kwargs["download_dir"] = str(download_dir)

        settings = [
            f"tensor_parallel_size={tensor_parallel_size}",
            f"max_model_len={max_model_len}",
            f"gpu_memory_utilization={gpu_memory_utilization}",
            f"enforce_eager={enforce_eager}",
            f"disable_custom_all_reduce={disable_custom_all_reduce}",
        ]
        if download_dir is not None:
            settings.append(f"download_dir={download_dir}")
        print(f"Initializing vLLM model {model!r} with {', '.join(settings)}...", flush=True)
        self.llm = LLM(model=model, tensor_parallel_size=tensor_parallel_size, **llm_kwargs)
        print("vLLM model initialized.", flush=True)
        self._SamplingParams = SamplingParams
        self._max_tokens = max_tokens
        self.sampling_params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens)
        self.retries = retries

    def _sampling_params_for(self, temperature: float | None, max_tokens: int | None = None) -> Any:
        target_max_tokens = self._max_tokens if max_tokens is None else max_tokens
        if (
            (temperature is None or temperature == self.sampling_params.temperature)
            and target_max_tokens == self._max_tokens
        ):
            return self.sampling_params
        return self._SamplingParams(temperature=temperature or 0.0, top_p=1.0, max_tokens=target_max_tokens)

    def generate_json(self, prompt: str, temperature: float | None = None) -> dict[str, Any]:
        return self.generate_json_many([prompt], temperature=temperature)[0]

    def generate_json_many(self, prompts: list[str], temperature: float | None = None) -> list[dict[str, Any]]:
        if not prompts:
            return []

        current_prompts = [self._format_chat_prompt(prompt) for prompt in prompts]
        results: list[dict[str, Any] | None] = [None] * len(prompts)
        pending = list(range(len(prompts)))
        last_errors: dict[int, Exception] = {}

        for attempt in range(self.retries + 1):
            params = self._sampling_params_for(
                temperature,
                max_tokens=max(self._max_tokens, 1024) if attempt > 0 else self._max_tokens,
            )
            outputs = self.llm.generate([current_prompts[index] for index in pending], params)
            retry_pending = []
            for index, output in zip(pending, outputs):
                text = output.outputs[0].text.strip()
                try:
                    results[index] = parse_strict_json(text)
                except ValueError as exc:
                    last_errors[index] = exc
                    if attempt >= self.retries:
                        continue
                    preview = text.replace("\n", " ")[:300]
                    print(
                        "vLLM response was not strict JSON; asking vLLM to repair it. "
                        f"Prompt index={index}; response preview: {preview!r}",
                        flush=True,
                    )
                    current_prompts[index] = self._format_chat_prompt(
                        build_json_repair_prompt(prompts[index], text, exc)
                    )
                    retry_pending.append(index)
            pending = retry_pending
            if not pending:
                break

        missing = [index for index, result in enumerate(results) if result is None]
        if missing:
            index = missing[0]
            raise ValueError(f"vLLM did not return strict JSON for prompt index {index}: {last_errors.get(index)}")
        return [result for result in results if result is not None]

    def generate_text(self, prompt: str, temperature: float | None = None, system_content: str | None = None) -> str:
        return self.generate_text_many([prompt], temperature=temperature, system_content=system_content)[0]

    def generate_text_many(
        self,
        prompts: list[str],
        temperature: float | None = None,
        system_content: str | None = None,
    ) -> list[str]:
        if not prompts:
            return []
        formatted_prompts = [
            self._format_chat_prompt(prompt, system_content=system_content)
            for prompt in prompts
        ]
        outputs = self.llm.generate(formatted_prompts, self._sampling_params_for(temperature))
        return [output.outputs[0].text.strip() for output in outputs]

    def continuation_logprobs_many(
        self,
        prompts: list[str],
        continuations: list[str],
        system_content: str | None = None,
    ) -> list[float]:
        if len(prompts) != len(continuations):
            raise ValueError("prompts and continuations must have the same length.")
        if not prompts:
            return []

        tokenizer = getattr(self.llm, "get_tokenizer", lambda: None)()
        if tokenizer is None or not hasattr(tokenizer, "encode"):
            raise TypeError("vLLM tokenizer with encode() is required for continuation logprobs.")

        prompt_token_ids: list[list[int]] = []
        continuation_spans: list[tuple[int, list[int]]] = []
        for prompt, continuation in zip(prompts, continuations):
            formatted_prompt = self._format_chat_prompt(prompt, system_content=system_content)
            base_ids = tokenizer.encode(formatted_prompt, add_special_tokens=False)
            continuation_ids = tokenizer.encode(continuation, add_special_tokens=False)
            if not continuation_ids:
                raise ValueError(f"Continuation tokenized to no tokens: {continuation!r}")
            prompt_token_ids.append(base_ids + continuation_ids)
            continuation_spans.append((len(base_ids), continuation_ids))

        params = self._SamplingParams(
            temperature=0.0,
            top_p=1.0,
            max_tokens=1,
            prompt_logprobs=1,
        )
        outputs = self.llm.generate(
            [{"prompt_token_ids": ids} for ids in prompt_token_ids],
            params,
            use_tqdm=False,
        )

        logprobs: list[float] = []
        for output, (start, continuation_ids) in zip(outputs, continuation_spans):
            prompt_logprobs = getattr(output, "prompt_logprobs", None)
            if prompt_logprobs is None:
                raise ValueError("vLLM did not return prompt logprobs.")
            total = 0.0
            for offset, token_id in enumerate(continuation_ids):
                position = start + offset
                if position >= len(prompt_logprobs):
                    raise ValueError(
                        f"Missing prompt logprobs at token position {position}; "
                        f"got {len(prompt_logprobs)} positions."
                    )
                position_logprobs = prompt_logprobs[position]
                if not position_logprobs or token_id not in position_logprobs:
                    decoded = tokenizer.decode([token_id])
                    raise ValueError(
                        "Continuation token was not present in returned prompt logprobs: "
                        f"token_id={token_id}, token={decoded!r}. "
                        "This vLLM build may need prompt_logprobs to include the observed prompt token."
                    )
                total += float(position_logprobs[token_id].logprob)
            logprobs.append(total)
        return logprobs

    def _format_chat_prompt(self, prompt: str, system_content: str | None = None) -> str:
        tokenizer = getattr(self.llm, "get_tokenizer", lambda: None)()
        if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
            messages = [
                {
                    "role": "system",
                    "content": system_content or (
                        "You are a careful clinical information extraction system. "
                        "Return only valid JSON."
                    ),
                },
                {"role": "user", "content": prompt},
            ]
            try:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        return prompt


def ensure_vllm_importable(source_path: Path | str | None = None) -> None:
    ensure_conda_runtime_libs_for_vllm()
    try:
        import vllm  # noqa: F401

        return
    except Exception:
        pass

    candidates: list[Path] = []
    if source_path is not None:
        candidates.append(Path(source_path).expanduser())
    candidates.extend(
        [
            Path("~/microRTS_RL/vllm").expanduser(),
        ]
    )
    for candidate in candidates:
        if (candidate / "vllm" / "__init__.py").exists():
            sys.path.insert(0, str(candidate))
            return


def ensure_conda_runtime_libs_for_vllm() -> None:
    env_lib_dir = Path(sys.prefix) / "lib"
    libstdcpp = env_lib_dir / "libstdc++.so.6"
    if not libstdcpp.exists():
        return

    current_paths = [path for path in os.environ.get("LD_LIBRARY_PATH", "").split(":") if path]
    env_lib_path = str(env_lib_dir)
    if not current_paths or current_paths[0] != env_lib_path:
        os.environ["LD_LIBRARY_PATH"] = ":".join([env_lib_path, *[p for p in current_paths if p != env_lib_path]])

    try:
        ctypes.CDLL(str(libstdcpp), mode=ctypes.RTLD_GLOBAL)
    except OSError:
        pass


def ensure_download_dir_has_space(download_dir: Path | str, min_free_gib: float = 2.0) -> None:
    path = Path(download_dir).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(path).free / (1024**3)
    if free_gib < min_free_gib:
        raise RuntimeError(
            f"Download/cache directory {path} has only {free_gib:.2f} GiB free. "
            "Use a cache directory on a filesystem with more free space."
        )


def parse_strict_json(text: str) -> dict[str, Any]:
    cleaned = strip_reasoning_and_code_fences(text)
    try:
        parsed = json.loads(cleaned.strip())
    except json.JSONDecodeError as exc:
        extracted = extract_first_json_object(cleaned)
        if extracted is None:
            raise ValueError("Expected strict JSON object.") from exc
        try:
            parsed = json.loads(extracted)
        except json.JSONDecodeError as nested_exc:
            raise ValueError("Expected strict JSON object.") from nested_exc
    if not isinstance(parsed, dict):
        raise ValueError("Expected strict JSON object.")
    return parsed


def strip_reasoning_and_code_fences(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL | re.IGNORECASE).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def build_json_repair_prompt(original_prompt: str, invalid_response: str, error: Exception) -> str:
    return (
        "The previous response was not valid strict JSON. Repair or rewrite it into one complete "
        "JSON object that satisfies the original task.\n"
        "Return only the JSON object. No markdown, comments, explanation, or trailing text.\n"
        "If the draft was truncated, finish the missing strings/brackets/fields concisely.\n\n"
        f"JSON error: {error}\n\n"
        f"Original task:\n{original_prompt}\n\n"
        f"Invalid response draft:\n{invalid_response}"
    )


def extract_first_json_object(text: str) -> str | None:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for index, char in enumerate(text[start:], start=start):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def patient_hash(message: str, ehr: str) -> str:
    payload = f"{message}\n---EHR---\n{ehr}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_pmr_frame(df: pd.DataFrame, path: Path | str = "<dataframe>") -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    invalid = set(df["Label"].dropna().unique()) - VALID_LABELS
    if invalid:
        raise ValueError(f"{path} contains unsupported labels: {sorted(invalid)}")


def pmr_source_name(path: Path | str) -> str:
    path_text = str(path)
    filename = path_text.rstrip("/").split("/")[-1]
    return filename.split("-")[0].replace(".parquet", "")


def load_pmr_dataset(path: Path | str) -> PMRDataset:
    path_text = str(path)
    df = pd.read_parquet(path_text)
    validate_pmr_frame(df, path_text)
    source_name = pmr_source_name(path_text)

    patients: dict[str, PatientRecord] = {}
    pairs: list[PairRecord] = []
    for row in df.itertuples(index=False):
        message1 = str(row[0])
        ehr1 = str(row[1])
        message2 = str(row[2])
        ehr2 = str(row[3])
        label = str(row[4])

        p1 = patient_hash(message1, ehr1)
        p2 = patient_hash(message2, ehr2)
        patients.setdefault(p1, PatientRecord(p1, message1, ehr1))
        patients.setdefault(p2, PatientRecord(p2, message2, ehr2))

        if label == "Patient #1":
            winner, loser = p1, p2
        elif label == "Patient #2":
            winner, loser = p2, p1
        else:
            raise ValueError(f"{path_text} contains unsupported label {label!r}")
        pairs.append(PairRecord(p1, p2, winner, loser, label, source_name))

    return PMRDataset(
        name=source_name,
        path=path_text,
        n_rows=len(df),
        patients=patients,
        pairs=pairs,
        label_counts=df["Label"].value_counts().to_dict(),
    )


def hf_parquet_paths() -> list[str]:
    return [f"hf://datasets/{HF_DATASET}/{split_path}" for split_path in HF_SPLITS.values()]


def discover_parquet_paths(data_dir: Path | str, data_source: str = "auto") -> list[str]:
    if data_source == "hf":
        return hf_parquet_paths()

    data_dir = Path(data_dir)
    paths = [str(path) for path in sorted(data_dir.glob("*.parquet"))]
    if not paths:
        if data_source == "auto":
            return hf_parquet_paths()
        raise FileNotFoundError(f"No Parquet files found in {data_dir}")
    return paths


def load_datasets(data_dir: Path | str, data_source: str = "auto") -> list[PMRDataset]:
    return [load_pmr_dataset(path) for path in discover_parquet_paths(data_dir, data_source)]


def merge_datasets(datasets: list[PMRDataset], name: str = "POOLED") -> PMRDataset:
    if not datasets:
        raise ValueError("At least one PMR dataset is required.")

    patients: dict[str, PatientRecord] = {}
    pairs: list[PairRecord] = []
    label_counts: dict[str, int] = {}
    paths: list[str] = []
    for dataset in datasets:
        paths.append(dataset.path)
        for patient_id, patient in dataset.patients.items():
            existing = patients.get(patient_id)
            if existing is not None and existing != patient:
                raise ValueError(
                    f"Patient id collision for {patient_id}: records differ across datasets."
                )
            patients[patient_id] = patient
        pairs.extend(dataset.pairs)
        for label, count in dataset.label_counts.items():
            label_counts[label] = label_counts.get(label, 0) + int(count)

    return PMRDataset(
        name=name,
        path=";".join(paths),
        n_rows=sum(dataset.n_rows for dataset in datasets),
        patients=patients,
        pairs=pairs,
        label_counts=label_counts,
    )


def default_feature_specs() -> list[FeatureSpec]:
    return validate_feature_registry(
        [
            FeatureSpec(
                "red_flag_present",
                "multi_hot",
                "Identify explicit or strongly implied red flags.",
                allowed_values=("chest_pain", "bleeding", "shortness_of_breath", "suicidal_ideation", "neurologic_deficit", "fever_sepsis"),
            ),
            FeatureSpec(
                "time_since_onset",
                "ordinal",
                "Choose the best onset timing bucket.",
                ordered_values=("unknown", "hours", "same_day", "1_3_days", "4_14_days", "weeks_or_chronic"),
            ),
            FeatureSpec(
                "mentions_meds_interaction",
                "boolean",
                "True if the message explicitly names a medication (by drug name or class) together with a symptom, side effect, or interaction concern. False if no specific medication is named, or if medications appear only as background history without a linked complaint.",
            ),
            FeatureSpec(
                "vulnerability",
                "multi_hot",
                "Identify vulnerability modifiers from message and EHR.",
                allowed_values=("age_under_2", "age_over_65", "pregnancy", "immunocompromised", "complex_chronic_disease"),
            ),
            FeatureSpec(
                "category",
                "categorical",
                "Classify the message category.",
                allowed_values=("symptom", "refill", "admin", "results_question", "follow_up", "other"),
            ),
            FeatureSpec(
                "affect",
                "categorical",
                "Classify the patient's affect or tone without using it as urgency by itself.",
                allowed_values=("calm", "anxious", "distressed", "angry", "unclear"),
            ),
            FeatureSpec(
                "acute_vs_chronic",
                "categorical",
                "Classify whether the issue is acute, acute worsening of chronic disease, chronic stable, or unclear.",
                allowed_values=("acute", "acute_on_chronic", "chronic_stable", "unclear"),
            ),
            FeatureSpec(
                "risk_factors",
                "multi_hot",
                "Extract EHR risk factors relevant to triage.",
                allowed_values=("cardiovascular", "respiratory", "diabetes", "renal", "cancer", "anticoagulant", "psychiatric", "recent_diagnosis"),
            ),
            FeatureSpec(
                "prior_recent_visit_for_same_issue",
                "boolean",
                "True if EHR suggests a recent visit for the same issue, often a de-escalator unless symptoms worsened.",
            ),
            FeatureSpec(
                "tone_content_mismatch",
                "boolean",
                "True if the message uses explicit alarm wording (e.g., 'emergency', 'urgent', 'scared', 'help', repeated exclamation marks, all-caps words) AND the only symptoms it describes are ones a layperson would self-treat (e.g., stuffy nose, mild headache, sore throat, single low-grade fever, mild cough). Otherwise false. Judge wording and described symptoms only; do not infer urgency beyond what is explicitly written.",
            ),
        ]
    )


def validate_feature_registry(specs: Iterable[FeatureSpec]) -> list[FeatureSpec]:
    seen: set[str] = set()
    normalized: list[FeatureSpec] = []
    valid_types = {"numeric", "boolean", "ordinal", "categorical", "multi_hot"}
    for spec in specs:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", spec.name):
            raise ValueError(f"Invalid feature name {spec.name!r}")
        if spec.name in seen:
            raise ValueError(f"Duplicate feature name {spec.name!r}")
        if spec.type not in valid_types:
            raise ValueError(f"Invalid feature type for {spec.name}: {spec.type}")
        if spec.type == "numeric" and (spec.minimum is None or spec.maximum is None):
            raise ValueError(f"Numeric feature {spec.name} needs minimum and maximum")
        if spec.type in {"categorical", "multi_hot"} and not spec.allowed_values:
            raise ValueError(f"{spec.type} feature {spec.name} needs allowed_values")
        if spec.type == "ordinal" and not spec.ordered_values:
            raise ValueError(f"Ordinal feature {spec.name} needs ordered_values")
        seen.add(spec.name)
        normalized.append(spec)
    return normalized


def feature_schema_version(specs: list[FeatureSpec]) -> str:
    payload = json.dumps([asdict(spec) for spec in specs], sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def registry_cache_path(cache_dir: Path | str) -> Path:
    return Path(cache_dir) / "patient_feature_cache.json"


def feature_spec_from_proposal(raw: dict[str, Any]) -> FeatureSpec:
    name = str(raw.get("name", "")).strip().lower()
    name = re.sub(r"[^a-z0-9_]+", "_", name).strip("_")
    ftype = str(raw.get("type", "")).strip().lower()
    instruction = str(raw.get("extraction_instruction", "")).strip()
    rationale = str(raw.get("rationale", "")).strip()
    allowed_or_range = raw.get("allowed_values_or_range")

    allowed_values: tuple[str, ...] = ()
    ordered_values: tuple[str, ...] = ()
    minimum = maximum = None
    if ftype == "numeric":
        if isinstance(allowed_or_range, dict):
            minimum = float(allowed_or_range.get("min", allowed_or_range.get("minimum", 0)))
            maximum = float(allowed_or_range.get("max", allowed_or_range.get("maximum", 10)))
        elif isinstance(allowed_or_range, list) and len(allowed_or_range) == 2:
            minimum = float(allowed_or_range[0])
            maximum = float(allowed_or_range[1])
        else:
            minimum, maximum = 0.0, 10.0
    elif ftype in {"categorical", "multi_hot"}:
        if not isinstance(allowed_or_range, list):
            raise ValueError("Categorical or multi_hot proposal needs allowed_values_or_range list")
        allowed_values = tuple(str(v).strip().lower().replace(" ", "_") for v in allowed_or_range if str(v).strip())
    elif ftype == "ordinal":
        if not isinstance(allowed_or_range, list):
            raise ValueError("Ordinal proposal needs allowed_values_or_range list")
        ordered_values = tuple(str(v).strip().lower().replace(" ", "_") for v in allowed_or_range if str(v).strip())
    elif ftype == "boolean":
        pass
    else:
        raise ValueError(f"Unsupported proposed feature type: {ftype}")

    return validate_feature_registry(
        [
            FeatureSpec(
                name=name,
                type=ftype,
                extraction_instruction=instruction,
                allowed_values=allowed_values,
                minimum=minimum,
                maximum=maximum,
                ordered_values=ordered_values,
                rationale=rationale,
            )
        ]
    )[0]


def save_registry(specs: list[FeatureSpec], registry_dir: Path | str) -> None:
    registry_dir = Path(registry_dir)
    registry_dir.mkdir(parents=True, exist_ok=True)
    payload = {"schema_version": feature_schema_version(specs), "features": [asdict(spec) for spec in specs]}
    (registry_dir / "feature_registry.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_registry(registry_dir: Path | str) -> list[FeatureSpec]:
    path = Path(registry_dir) / "feature_registry.json"
    if not path.exists():
        return default_feature_specs()
    payload = json.loads(path.read_text(encoding="utf-8"))
    return validate_feature_registry([FeatureSpec(**item) for item in payload["features"]])


def load_cache_for_specs(cache_dir: Path | str, specs: list[FeatureSpec]) -> dict[str, dict[str, Any]]:
    features = load_cache(registry_cache_path(cache_dir))
    required = {spec.name for spec in specs}
    if features and all(required.issubset(values.keys()) for values in features.values()):
        return features
    return {}


def load_cache(path: Path | str) -> dict[str, dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return {}
    if payload.get("cache_granularity") != "patient_feature_v1":
        return {}
    features = payload.get("features", {})
    if not isinstance(features, dict):
        return {}
    return features


def save_cache(path: Path | str, specs: list[FeatureSpec], features: dict[str, dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cache_granularity": "patient_feature_v1",
        "schema_version": feature_schema_version(specs),
        "feature_count": len(specs),
        "features": features,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def feature_contract_item(spec: FeatureSpec) -> dict[str, Any]:
    item = {
        "name": spec.name,
        "type": spec.type,
        "instruction": spec.extraction_instruction,
    }
    if spec.allowed_values:
        item["allowed_values"] = list(spec.allowed_values)
    if spec.ordered_values:
        item["allowed_values"] = list(spec.ordered_values)
    if spec.minimum is not None:
        item["minimum"] = spec.minimum
    if spec.maximum is not None:
        item["maximum"] = spec.maximum
    return item


def build_extraction_prompt(patient: PatientRecord, spec: FeatureSpec) -> str:
    return (
        "Extract one typed urgency feature for one patient portal message and EHR record.\n"
        f"Return exactly one JSON object with exactly this key: {json.dumps(spec.name)}. "
        "Do not include evidence, quotes, raw text, or any other feature.\n"
        "For boolean use true/false. For multi_hot use an array of allowed values. "
        "For categorical/ordinal use exactly one allowed value. For numeric use a number in range.\n\n"
        f"FEATURE:\n{json.dumps(feature_contract_item(spec), indent=2)}\n\n"
        f"PATIENT MESSAGE:\n{patient.message}\n\nEHR DATA:\n{patient.ehr}\n"
    )


def coerce_feature_value(value: Any, spec: FeatureSpec) -> Any:
    if spec.type == "numeric":
        number = float(value)
        return max(float(spec.minimum), min(float(spec.maximum), number))
    if spec.type == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"true", "yes", "1"}
        return bool(value)
    if spec.type == "categorical":
        value = normalize_feature_token(value, spec)
        if value not in spec.allowed_values:
            raise ValueError(f"{spec.name} value {value!r} not in allowed values")
        return value
    if spec.type == "ordinal":
        value = normalize_feature_token(value, spec)
        if value not in spec.ordered_values:
            raise ValueError(f"{spec.name} value {value!r} not in ordered values")
        return value
    if spec.type == "multi_hot":
        if value is None:
            values = []
        elif isinstance(value, list):
            values = value
        else:
            values = [value]
        normalized = []
        for item in values:
            item = normalize_feature_token(item, spec)
            if item not in spec.allowed_values:
                drop_values = FEATURE_VALUE_DROPS.get("*", set()) | FEATURE_VALUE_DROPS.get(spec.name, set())
                reason = "drop-list" if item in drop_values else "not in allowed values"
                print(
                    f"Ignoring out-of-schema {spec.name} value {item!r} ({reason}).",
                    flush=True,
                )
                continue
            if item not in normalized:
                normalized.append(item)
        return normalized
    raise ValueError(f"Unknown feature type: {spec.type}")


def normalize_feature_token(value: Any, spec: FeatureSpec) -> str:
    token = str(value).strip().lower()
    token = re.sub(r"[^a-z0-9]+", "_", token).strip("_")
    return FEATURE_VALUE_ALIASES.get(spec.name, {}).get(token, token)


def validate_extracted_features(raw: dict[str, Any], specs: list[FeatureSpec]) -> dict[str, Any]:
    typed: dict[str, Any] = {}
    for spec in specs:
        if spec.name not in raw:
            raise ValueError(f"LLM output missing feature {spec.name!r}")
        typed[spec.name] = coerce_feature_value(raw[spec.name], spec)
    return typed


def generate_json_batch(llm_client: Any, prompts: list[str]) -> list[dict[str, Any]]:
    if not prompts:
        return []
    if hasattr(llm_client, "generate_json_many"):
        return llm_client.generate_json_many(prompts)
    return [llm_client.generate_json(prompt) for prompt in prompts]


def generate_text_batch(
    llm_client: Any,
    prompts: list[str],
    temperature: float | None = None,
    system_content: str | None = None,
) -> list[str]:
    if not prompts:
        return []
    if hasattr(llm_client, "generate_text_many"):
        return llm_client.generate_text_many(
            prompts,
            temperature=temperature,
            system_content=system_content,
        )
    if hasattr(llm_client, "generate_text"):
        return [
            llm_client.generate_text(
                prompt,
                temperature=temperature,
                system_content=system_content,
            )
            for prompt in prompts
        ]
    raise TypeError("LLM client must provide generate_text_many or generate_text for YES/NO triage comparison.")


def continuation_logprobs_batch(
    llm_client: Any,
    prompts: list[str],
    continuations: list[str],
    system_content: str | None = None,
) -> list[float]:
    if not prompts:
        return []
    if hasattr(llm_client, "continuation_logprobs_many"):
        return llm_client.continuation_logprobs_many(
            prompts,
            continuations,
            system_content=system_content,
        )
    raise TypeError("LLM client must provide continuation_logprobs_many for probability triage evaluation.")


def missing_specs_for_patient(
    patient_features: dict[str, Any] | None,
    specs: list[FeatureSpec],
) -> list[FeatureSpec]:
    if patient_features is None:
        return specs
    return [spec for spec in specs if spec.name not in patient_features]


def seed_cached_features(
    features: dict[str, dict[str, Any]],
    seed_features: dict[str, dict[str, Any]] | None,
    specs: list[FeatureSpec],
    patient_ids: Iterable[str],
) -> int:
    if not seed_features:
        return 0
    spec_names = {spec.name for spec in specs}
    seeded = 0
    for patient_id in patient_ids:
        patient_seed = seed_features.get(patient_id)
        if patient_seed is None:
            continue
        reusable = {name: value for name, value in patient_seed.items() if name in spec_names}
        if not reusable:
            continue
        current = features.get(patient_id, {})
        merged = {**reusable, **current}
        features[patient_id] = merged
        if len(merged) > len(current):
            seeded += 1
    return seeded


def extract_features_for_patients(
    patients: dict[str, PatientRecord],
    specs: list[FeatureSpec],
    llm_client: Any,
    cache_path: Path | str,
    seed_features: dict[str, dict[str, Any]] | None = None,
    batch_size: int = 8,
) -> dict[str, dict[str, Any]]:
    features = load_cache(cache_path)
    patient_ids = sorted(patients)
    seeded = seed_cached_features(features, seed_features, specs, patient_ids)
    if seeded:
        print(f"Seeded reusable cached features for {seeded} patients.", flush=True)
        save_cache(cache_path, specs, features)

    pending = [
        (pid, spec)
        for pid in patient_ids
        for spec in missing_specs_for_patient(features.get(pid), specs)
    ]
    complete = len(patient_ids) * len(specs) - len(pending)
    total = len(patient_ids) * len(specs)
    print(
        f"Feature extraction cache: {complete}/{total} patient-feature values already complete; "
        f"{len(pending)} to extract.",
        flush=True,
    )
    batch_size = max(1, int(batch_size))
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        prompts = [
            build_extraction_prompt(patients[patient_id], spec)
            for patient_id, spec in batch
        ]
        print(
            f"Extracting patient-feature batch {start + 1}-{start + len(batch)}/{len(pending)} "
            f"(batch_size={len(batch)})",
            flush=True,
        )
        raw_batch = generate_json_batch(llm_client, prompts)
        if len(raw_batch) != len(batch):
            raise ValueError(f"Expected {len(batch)} JSON responses, got {len(raw_batch)}")
        for (patient_id, spec), raw in zip(batch, raw_batch):
            patient_features = dict(features.get(patient_id, {}))
            patient_features.update(validate_extracted_features(raw, [spec]))
            features[patient_id] = patient_features
        save_cache(cache_path, specs, features)
        print(f"Saved patient-feature values {start + len(batch)}/{len(pending)}", flush=True)
    for patient_id in patient_ids:
        features[patient_id] = validate_extracted_features(features.get(patient_id, {}), specs)
    print(f"Feature extraction complete: {len(features)} patients cached.", flush=True)
    return features


def encode_features(
    patient_ids: list[str],
    features: dict[str, dict[str, Any]],
    specs: list[FeatureSpec],
) -> EncodedFeatures:
    feature_names: list[str] = []
    categorical_feature_indices: list[int] = []
    bounds: list[tuple[float, float]] = []
    for spec in specs:
        if spec.type == "numeric":
            feature_names.append(spec.name)
            bounds.append((float(spec.minimum), float(spec.maximum)))
        elif spec.type == "boolean":
            feature_names.append(spec.name)
            bounds.append((0.0, 1.0))
        elif spec.type == "ordinal":
            feature_names.append(spec.name)
            bounds.append((0.0, float(len(spec.ordered_values) - 1)))
        elif spec.type == "categorical":
            categorical_feature_indices.append(len(feature_names))
            feature_names.append(spec.name)
            bounds.append((0.0, float(len(spec.allowed_values) - 1)))
        elif spec.type == "multi_hot":
            for allowed in spec.allowed_values:
                feature_names.append(f"{spec.name}__{allowed}")
                bounds.append((0.0, 1.0))

    rows: list[list[float]] = []
    for patient_id in patient_ids:
        patient_features = features[patient_id]
        row: list[float] = []
        for spec in specs:
            value = coerce_feature_value(patient_features[spec.name], spec)
            if spec.type == "numeric":
                row.append(float(value))
            elif spec.type == "boolean":
                row.append(1.0 if value else 0.0)
            elif spec.type == "ordinal":
                row.append(float(spec.ordered_values.index(value)))
            elif spec.type == "categorical":
                row.append(float(spec.allowed_values.index(value)))
            elif spec.type == "multi_hot":
                selected = set(value)
                row.extend(1.0 if allowed in selected else 0.0 for allowed in spec.allowed_values)
        rows.append(row)

    matrix = np.asarray(rows, dtype=float)
    return EncodedFeatures(
        patient_vectors=dict(zip(patient_ids, matrix)),
        patient_ids=patient_ids,
        matrix=matrix,
        feature_names=feature_names,
        categorical_feature_indices=categorical_feature_indices,
        bounds=bounds,
    )


def pair_vectors(pairs: list[PairRecord], encoded: EncodedFeatures) -> np.ndarray:
    return np.asarray(
        [[encoded.patient_vectors[pair.winner_id], encoded.patient_vectors[pair.loser_id]] for pair in pairs],
        dtype=float,
    )


def split_pairs(
    pairs: list[PairRecord],
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    test_frac: float = 0.2,
    seed: int = 0,
) -> tuple[list[PairRecord], list[PairRecord], list[PairRecord]]:
    if train_frac <= 0 or val_frac <= 0 or test_frac <= 0:
        raise ValueError("train_frac, val_frac, and test_frac must all be positive.")
    if not np.isclose(train_frac + val_frac + test_frac, 1.0):
        raise ValueError("train_frac, val_frac, and test_frac must sum to 1.0.")

    rng = np.random.default_rng(seed)
    by_label: dict[str, list[PairRecord]] = {}
    for pair in pairs:
        by_label.setdefault(pair.label, []).append(pair)
    train: list[PairRecord] = []
    val: list[PairRecord] = []
    test: list[PairRecord] = []
    for label_pairs in by_label.values():
        shuffled = list(label_pairs)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_test = max(1, int(round(n * test_frac))) if n > 1 else 0
        n_val = max(1, int(round(n * val_frac))) if n > 2 else 0
        while n_val + n_test >= n and n_val > 0:
            n_val -= 1
        while n_val + n_test >= n and n_test > 0:
            n_test -= 1
        test.extend(shuffled[:n_test])
        val.extend(shuffled[n_test : n_test + n_val])
        train.extend(shuffled[n_test + n_val :])
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def score_pairs(tree: BayesianPairwiseTree, pairs: list[PairRecord], encoded: EncodedFeatures) -> float:
    if not pairs:
        return float("nan")
    total = 0.0
    for pair in pairs:
        winner_mu, _ = tree.predict_utility(encoded.patient_vectors[pair.winner_id])
        loser_mu, _ = tree.predict_utility(encoded.patient_vectors[pair.loser_id])
        if not np.isfinite(winner_mu) or not np.isfinite(loser_mu) or winner_mu == loser_mu:
            total += 0.5
        elif winner_mu > loser_mu:
            total += 1.0
    return total / len(pairs)


def score_pairs_by_source(
    tree: BayesianPairwiseTree,
    pairs: list[PairRecord],
    encoded: EncodedFeatures,
) -> dict[str, float]:
    by_source: dict[str, list[PairRecord]] = {}
    for pair in pairs:
        by_source.setdefault(pair.source_dataset or "unknown", []).append(pair)
    return {
        source: score_pairs(tree, source_pairs, encoded)
        for source, source_pairs in sorted(by_source.items())
    }


TRIAGE_PROMPT_VERSION = "triage_yes_no_v2"


TRIAGE_COMPARISON_SYSTEM_PROMPT = """### Role: You are a medical expert. You specialize in understanding the urgency of medical queries.
### Definitions: Triage nurses can categorize patients into 1 / 6 categories, where 1 is "most urgent" and 6 is "least
urgent".
- Level 1 -> Patient has life-threatening issue that needs immediate attention.
- Level 2 -> Patient has non life-threatening issue that would benefit from same-day treatment (e.g. urgent care)
- Level 3 -> Patient should make an appointment with a doctor soon (1-3 days).
- Level 4 -> Patient should see their doctor sometime in the near future (could be more than 3 days)
- Level 5 -> Patient has symptoms that can be treated at home, and would benefit from a message instructing them on
what to do.
- Level 6 -> Patient presents something that is a non-issue and no further steps are needed.
You can use this context to help think about which of two patients are more urgent.
### Important Note: Patient messages may or may not be presented alongside structured EHR information such as
medications, diagnoses, problem list, or demographics. These fields when available may contribute to medical urgency.
### Relevant Context: Use the following information about medical urgency to help guide your response:
- Patients who are more medically urgent will benefit more from priority medical care.
- Sometimes, a patient may be lower urgency because they have already been seen by a physician for this exact issue very
recently.
- Sometimes, the patient writes a message in a tone which is more urgent than their actual medical issue. Medical urgency
must be based on objective medical content, not tone. E.g. health anxiety is not medically urgent.
- Sometimes, a patient with a more severe chronic issue may be less urgent than a patient with a less severe acute issue, as
the chronic patient may not have a time-sensitive issue.
- Consider the risk factors of each patient. Two patients with the same symptoms may have different needs based on
demographics or prior diagnosis that make them higher risk patients."""


TRIAGE_COMPARISON_PROMPT_TEMPLATE = """### CONTEXT ###
You are a triage nurse who excels at determining the medical urgency of patient messages.
There is a message already in your inbox from "Existing Patient".
A new message from "New Patient" has just arrived.
### Existing Patient: {existing_patient}
### New Patient: {new_patient}
### Instruction: Your job is to answer the question "Is the new message from "New Patient" *more* medically urgent
than the existing message from "Existing Patient"?
If the answer is YES, then "New Patient" will be seen by a doctor first. If the answer is NO, "Existing Patient" will be
seen first.
### Response Format: Output "YES" or "NO" and nothing else."""


def format_patient_for_triage_prompt(patient: PatientRecord) -> str:
    message = str(patient.message).strip()
    ehr = str(patient.ehr).strip()
    if ehr and ehr.lower() not in {"nan", "none", "null"}:
        return f"Message:\n{message}\n\nStructured EHR information:\n{ehr}"
    return f"Message:\n{message}"


def build_triage_comparison_prompt(existing_patient: PatientRecord, new_patient: PatientRecord) -> str:
    return TRIAGE_COMPARISON_PROMPT_TEMPLATE.format(
        existing_patient=format_patient_for_triage_prompt(existing_patient),
        new_patient=format_patient_for_triage_prompt(new_patient),
    )


def parse_yes_no_response(text: str) -> str:
    cleaned = strip_reasoning_and_code_fences(str(text)).strip()
    normalized = re.sub(r"[^A-Za-z]+", " ", cleaned).strip().upper()
    if normalized in {"YES", "NO"}:
        return normalized
    match = re.match(r"^(YES|NO)\b", normalized)
    if match:
        return match.group(1)
    raise ValueError(f"Expected YES or NO response, got: {cleaned[:200]!r}")


def pair_prompt_cache_key(pair: PairRecord, model: str | None) -> str:
    payload = {
        "cache_granularity": "pmr_vllm_triage_choice_v1",
        "prompt_version": TRIAGE_PROMPT_VERSION,
        "model": model or "",
        "patient1_id": pair.patient1_id,
        "patient2_id": pair.patient2_id,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def load_triage_choice_cache(path: Path | str) -> dict[str, dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("cache_granularity") != "pmr_vllm_triage_choice_v1":
        return {}
    entries = payload.get("choices", {})
    return entries if isinstance(entries, dict) else {}


def save_triage_choice_cache(path: Path | str, choices: dict[str, dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cache_granularity": "pmr_vllm_triage_choice_v1",
        "prompt_version": TRIAGE_PROMPT_VERSION,
        "choices": choices,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def triage_choice_cache_path(cache_dir: Path | str, raw_path: Path | str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return Path(cache_dir) / path


def vllm_triage_winners_for_pairs(
    pairs: list[PairRecord],
    patients: dict[str, PatientRecord],
    llm_client: Any,
    cache_path: Path | str,
    model: str | None = None,
    batch_size: int = 8,
    temperature: float = 0.0,
) -> dict[str, str]:
    cache = load_triage_choice_cache(cache_path)
    winners: dict[str, str] = {}
    pending: list[tuple[str, PairRecord]] = []
    for pair in pairs:
        key = pair_prompt_cache_key(pair, model)
        cached = cache.get(key, {})
        winner_id = cached.get("winner_id")
        if winner_id in {pair.patient1_id, pair.patient2_id}:
            winners[key] = winner_id
        else:
            pending.append((key, pair))

    batch_size = max(1, int(batch_size))
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        prompts = [
            build_triage_comparison_prompt(
                patients[pair.patient1_id],
                patients[pair.patient2_id],
            )
            for _, pair in batch
        ]
        print(
            f"vLLM triage comparison batch {start + 1}-{start + len(batch)}/{len(pending)} "
            f"(batch_size={len(batch)})",
            flush=True,
        )
        answers: list[tuple[str, str] | None] = [None] * len(batch)
        current_prompts = list(prompts)
        pending_indices = list(range(len(batch)))
        retries = int(getattr(llm_client, "retries", 0))
        last_errors: dict[int, Exception] = {}
        for attempt in range(retries + 1):
            raw_batch = generate_text_batch(
                llm_client,
                [current_prompts[index] for index in pending_indices],
                temperature=temperature,
                system_content=TRIAGE_COMPARISON_SYSTEM_PROMPT,
            )
            if len(raw_batch) != len(pending_indices):
                raise ValueError(f"Expected {len(pending_indices)} text responses, got {len(raw_batch)}")
            retry_indices = []
            for index, raw in zip(pending_indices, raw_batch):
                try:
                    answers[index] = (parse_yes_no_response(raw), raw)
                except ValueError as exc:
                    last_errors[index] = exc
                    if attempt >= retries:
                        continue
                    current_prompts[index] = (
                        prompts[index]
                        + "\n\nPrevious response did not follow the requested format. "
                        'Output exactly "YES" or "NO" and nothing else.'
                    )
                    retry_indices.append(index)
            pending_indices = retry_indices
            if not pending_indices:
                break
        missing = [index for index, answer in enumerate(answers) if answer is None]
        if missing:
            index = missing[0]
            raise ValueError(f"vLLM did not return YES or NO for prompt index {index}: {last_errors.get(index)}")
        for (key, pair), answer_and_raw in zip(batch, answers):
            answer, raw = answer_and_raw
            winner_id = pair.patient2_id if answer == "YES" else pair.patient1_id
            cache[key] = {
                "answer": answer,
                "winner_id": winner_id,
                "patient1_id": pair.patient1_id,
                "patient2_id": pair.patient2_id,
                "model": model,
                "raw_response": raw,
            }
            winners[key] = winner_id
        save_triage_choice_cache(cache_path, cache)
    return winners


def vllm_triage_probability_predictions_for_pairs(
    pairs: list[PairRecord],
    patients: dict[str, PatientRecord],
    llm_client: Any,
    model: str | None = None,
    batch_size: int = 8,
) -> dict[str, dict[str, Any]]:
    predictions: dict[str, dict[str, Any]] = {}
    batch_size = max(1, int(batch_size))
    for start in range(0, len(pairs), batch_size):
        batch = pairs[start : start + batch_size]
        forward_prompts = [
            build_triage_comparison_prompt(
                patients[pair.patient1_id],
                patients[pair.patient2_id],
            )
            for pair in batch
        ]
        reverse_prompts = [
            build_triage_comparison_prompt(
                patients[pair.patient2_id],
                patients[pair.patient1_id],
            )
            for pair in batch
        ]
        print(
            f"vLLM probability triage batch {start + 1}-{start + len(batch)}/{len(pairs)} "
            f"(batch_size={len(batch)}, cache=off)",
            flush=True,
        )
        yes_logprobs = continuation_logprobs_batch(
            llm_client,
            forward_prompts + reverse_prompts,
            ["YES"] * (2 * len(batch)),
            system_content=TRIAGE_COMPARISON_SYSTEM_PROMPT,
        )
        forward_yes_logprobs = yes_logprobs[: len(batch)]
        reverse_yes_logprobs = yes_logprobs[len(batch) :]
        for pair, forward_logprob, reverse_logprob in zip(
            batch,
            forward_yes_logprobs,
            reverse_yes_logprobs,
        ):
            if forward_logprob > reverse_logprob:
                winner_id = pair.patient2_id
            elif reverse_logprob > forward_logprob:
                winner_id = pair.patient1_id
            else:
                winner_id = None
            key = pair_prompt_cache_key(pair, model)
            predictions[key] = {
                "winner_id": winner_id,
                "patient1_id": pair.patient1_id,
                "patient2_id": pair.patient2_id,
                "model": model,
                "forward_yes_logprob": forward_logprob,
                "reverse_yes_logprob": reverse_logprob,
                "forward_yes_probability": math.exp(forward_logprob),
                "reverse_yes_probability": math.exp(reverse_logprob),
                "score": forward_logprob - reverse_logprob,
                "scoring": "two_order_yes_logprob",
                "prompt_version": TRIAGE_PROMPT_VERSION,
            }
    return predictions


def vllm_probability_triage_metric(
    pairs: list[PairRecord],
    split: str,
    predictions: dict[str, dict[str, Any]],
    model: str | None = None,
) -> dict[str, Any]:
    if not pairs:
        return {
            "split": split,
            "model": model,
            "pairs": 0,
            "vllm_accuracy": float("nan"),
            "vllm_ties": 0,
        }

    correct_score = 0.0
    ties = 0
    for pair in pairs:
        key = pair_prompt_cache_key(pair, model)
        winner_id = predictions[key]["winner_id"]
        if winner_id is None:
            ties += 1
            correct_score += 0.5
        elif winner_id == pair.winner_id:
            correct_score += 1.0

    n_pairs = len(pairs)
    return {
        "split": split,
        "model": model,
        "pairs": n_pairs,
        "vllm_accuracy": correct_score / n_pairs,
        "vllm_matches_label": correct_score,
        "vllm_differs_from_label": n_pairs - correct_score,
        "vllm_ties": ties,
        "scoring": "two_order_yes_logprob",
        "prompt_version": TRIAGE_PROMPT_VERSION,
        "cache": "off",
    }


def tree_choice_for_pair(
    tree: BayesianPairwiseTree,
    pair: PairRecord,
    encoded: EncodedFeatures,
) -> str | None:
    patient1_mu, _ = tree.predict_utility(encoded.patient_vectors[pair.patient1_id])
    patient2_mu, _ = tree.predict_utility(encoded.patient_vectors[pair.patient2_id])
    if not np.isfinite(patient1_mu) or not np.isfinite(patient2_mu) or patient1_mu == patient2_mu:
        return None
    return pair.patient1_id if patient1_mu > patient2_mu else pair.patient2_id


def vllm_triage_comparison_metric(
    result: TrainResult,
    pairs: list[PairRecord],
    split: str,
    vllm_winners: dict[str, str],
    model: str | None = None,
) -> dict[str, Any]:
    if not pairs:
        return {
            "split": split,
            "model": model,
            "pairs": 0,
            "vllm_accuracy": float("nan"),
            "bdt_agreement_with_vllm": float("nan"),
            "bdt_ties": 0,
        }

    vllm_correct = 0
    bdt_agreement_score = 0.0
    bdt_ties = 0
    bdt_disagreements = 0
    for pair in pairs:
        key = pair_prompt_cache_key(pair, model)
        vllm_winner = vllm_winners[key]
        if vllm_winner == pair.winner_id:
            vllm_correct += 1
        bdt_winner = tree_choice_for_pair(result.tree, pair, result.encoded)
        if bdt_winner is None:
            bdt_ties += 1
            bdt_agreement_score += 0.5
        elif bdt_winner == vllm_winner:
            bdt_agreement_score += 1.0
        else:
            bdt_disagreements += 1

    n_pairs = len(pairs)
    return {
        "split": split,
        "model": model,
        "pairs": n_pairs,
        "vllm_accuracy": vllm_correct / n_pairs,
        "vllm_matches_label": vllm_correct,
        "vllm_differs_from_label": n_pairs - vllm_correct,
        "bdt_agreement_with_vllm": bdt_agreement_score / n_pairs,
        "bdt_ties": bdt_ties,
        "bdt_disagrees_with_vllm": bdt_disagreements,
    }


def pair_failure(
    tree: BayesianPairwiseTree,
    pair: PairRecord,
    encoded: EncodedFeatures,
    split: str,
) -> PairFailure | None:
    winner_vector = encoded.patient_vectors[pair.winner_id]
    loser_vector = encoded.patient_vectors[pair.loser_id]
    winner_leaf = tree.get_leaf_index_for_point(winner_vector)
    loser_leaf = tree.get_leaf_index_for_point(loser_vector)
    if winner_leaf is not None and winner_leaf == loser_leaf:
        return PairFailure(pair, split, "same_leaf_tie", 0.5, winner_leaf, loser_leaf)

    winner_mu, _ = tree.predict_utility(winner_vector)
    loser_mu, _ = tree.predict_utility(loser_vector)
    if not np.isfinite(winner_mu) or not np.isfinite(loser_mu) or winner_mu == loser_mu:
        return PairFailure(pair, split, "cross_leaf_tie", 0.5, winner_leaf, loser_leaf)
    if winner_mu < loser_mu:
        return PairFailure(pair, split, "cross_leaf_misrank", 1.0, winner_leaf, loser_leaf)
    return None


def pair_failures(
    tree: BayesianPairwiseTree,
    pairs: list[PairRecord],
    encoded: EncodedFeatures,
    split: str,
) -> list[PairFailure]:
    failures = []
    for pair in pairs:
        failure = pair_failure(tree, pair, encoded, split)
        if failure is not None:
            failures.append(failure)
    return failures


def leaf_error_counts(failures: Iterable[PairFailure]) -> dict[int, float]:
    counts: dict[int, float] = {}
    for failure in failures:
        if failure.winner_leaf is None:
            continue
        if failure.winner_leaf == failure.loser_leaf or failure.loser_leaf is None:
            counts[failure.winner_leaf] = counts.get(failure.winner_leaf, 0.0) + failure.error_weight
            continue
        share = failure.error_weight / 2.0
        counts[failure.winner_leaf] = counts.get(failure.winner_leaf, 0.0) + share
        counts[failure.loser_leaf] = counts.get(failure.loser_leaf, 0.0) + share
    return counts


def fit_pairwise_tree_result(
    dataset: PMRDataset,
    train_pairs: list[PairRecord],
    val_pairs: list[PairRecord],
    test_pairs: list[PairRecord],
    patient_ids: list[str],
    features: dict[str, dict[str, Any]],
    specs: list[FeatureSpec],
    max_depth: int = 4,
    min_samples_split: int = 2,
    min_split_score: float = 1.0,
    noise_prior_ratio: float = 1 / 4,
    max_categories_for_split: int = 12,
    allow_uneven_splits: bool = True,
    test_dataset: PMRDataset | None = None,
) -> TrainResult:
    encoded = encode_features(patient_ids, features, specs)
    comparisons = pair_vectors(train_pairs, encoded)
    tree = BayesianPairwiseTree(
        noise_prior_ratio=noise_prior_ratio,
        min_samples_split=min_samples_split,
        max_depth=max_depth,
        min_split_score=min_split_score,
        bounds=encoded.bounds,
        categorical_feature_indices=encoded.categorical_feature_indices,
        max_categories_for_split=max_categories_for_split,
        allow_uneven_splits=allow_uneven_splits,
    )
    try:
        tree.fit(comparisons, verbose=False)
    except ValueError as exc:
        if "Only 1 leaf found" not in str(exc):
            raise
        tree = BayesianPairwiseTree(
            noise_prior_ratio=noise_prior_ratio,
            min_samples_split=1,
            max_depth=max_depth,
            min_split_score=0,
            bounds=encoded.bounds,
            categorical_feature_indices=encoded.categorical_feature_indices,
            max_categories_for_split=max_categories_for_split,
            allow_uneven_splits=allow_uneven_splits,
        )
        tree.fit(comparisons, verbose=False)

    leaf_pair_counts: dict[int, int] = {}
    leaf_same_pair_counts: dict[int, int] = {}
    for pair in train_pairs:
        winner_leaf = tree.get_leaf_index_for_point(encoded.patient_vectors[pair.winner_id])
        loser_leaf = tree.get_leaf_index_for_point(encoded.patient_vectors[pair.loser_id])
        if winner_leaf is not None:
            leaf_pair_counts[winner_leaf] = leaf_pair_counts.get(winner_leaf, 0) + 1
        if winner_leaf is not None and winner_leaf == loser_leaf:
            leaf_same_pair_counts[winner_leaf] = leaf_same_pair_counts.get(winner_leaf, 0) + 1

    train_failures = pair_failures(tree, train_pairs, encoded, "train")
    val_failures = pair_failures(tree, val_pairs, encoded, "val")
    train_leaf_failure_counts = leaf_error_counts(train_failures)
    val_leaf_failure_counts = leaf_error_counts(val_failures)

    return TrainResult(
        dataset=dataset,
        tree=tree,
        specs=specs,
        encoded=encoded,
        train_pairs=train_pairs,
        val_pairs=val_pairs,
        test_pairs=test_pairs,
        train_accuracy=score_pairs(tree, train_pairs, encoded),
        val_accuracy=score_pairs(tree, val_pairs, encoded),
        test_accuracy=score_pairs(tree, test_pairs, encoded),
        leaf_pair_counts=leaf_pair_counts,
        leaf_same_pair_counts=leaf_same_pair_counts,
        val_leaf_error_counts=val_leaf_failure_counts,
        train_leaf_failure_counts=train_leaf_failure_counts,
        val_leaf_failure_counts=val_leaf_failure_counts,
        train_failures=train_failures,
        val_failures=val_failures,
        test_dataset=test_dataset,
    )


def split_train_val_pairs(
    pairs: list[PairRecord],
    train_frac: float = 0.75,
    val_frac: float = 0.25,
    seed: int = 0,
) -> tuple[list[PairRecord], list[PairRecord]]:
    if train_frac <= 0 or val_frac <= 0:
        raise ValueError("train_frac and val_frac must be positive.")

    normalized_val_frac = val_frac / (train_frac + val_frac)
    rng = np.random.default_rng(seed)
    by_label: dict[str, list[PairRecord]] = {}
    for pair in pairs:
        by_label.setdefault(pair.label, []).append(pair)

    train: list[PairRecord] = []
    val: list[PairRecord] = []
    for label_pairs in by_label.values():
        shuffled = list(label_pairs)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_val = max(1, int(round(n * normalized_val_frac))) if n > 1 else 0
        while n_val >= n and n_val > 0:
            n_val -= 1
        val.extend(shuffled[:n_val])
        train.extend(shuffled[n_val:])
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def _ranked_error_leaves(
    result: TrainResult,
    counts: dict[int, float],
    min_error: float,
) -> list[tuple[float, float, int]]:
    ranked = []
    for leaf in getattr(result.tree, "leaf_nodes", []):
        leaf_id = leaf.leaf_id
        if leaf_id is None:
            continue
        error = counts.get(leaf_id, 0.0)
        if error < min_error:
            continue
        ranked.append((error, float(leaf.std or 0.0), leaf_id))
    ranked.sort(reverse=True)
    return ranked


def ranked_val_error_leaves(result: TrainResult, min_error: float = 0.0) -> list[tuple[float, float, int]]:
    return _ranked_error_leaves(result, result.val_leaf_error_counts, min_error)


def ranked_train_error_leaves(result: TrainResult, min_error: float = 0.0) -> list[tuple[float, float, int]]:
    return _ranked_error_leaves(result, result.train_leaf_failure_counts, min_error)


def failing_pairs_for_leaf(
    result: TrainResult,
    leaf_id: int,
    split: str,
    limit: int = 8,
) -> list[PairFailure]:
    if split == "train":
        failures = result.train_failures
    elif split == "val":
        failures = result.val_failures
    else:
        raise ValueError(f"Unsupported failure split: {split}")

    selected = []
    for failure in failures:
        if failure.winner_leaf == leaf_id or failure.loser_leaf == leaf_id:
            selected.append(failure)
        if len(selected) >= limit:
            break
    return selected


def rejected_proposal_name(proposal: dict[str, Any]) -> str | None:
    feature = proposal.get("feature")
    if isinstance(feature, dict) and feature.get("name"):
        return str(feature["name"])
    if proposal.get("name"):
        return str(proposal["name"])
    return None


def truncate_for_prompt(text: str, max_chars: int = 900) -> str:
    compact = re.sub(r"\s+", " ", str(text)).strip()
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3].rstrip() + "..."


def compact_rejected_proposals(
    rejected_proposals: list[dict[str, Any]],
    limit: int = 20,
) -> list[dict[str, Any]]:
    compacted = []
    for proposal in rejected_proposals[-limit:]:
        feature = proposal.get("feature")
        compact: dict[str, Any] = {
            "attempt": proposal.get("attempt"),
            "leaf_id": proposal.get("leaf_id"),
            "rejection_reason": proposal.get("rejection_reason"),
        }
        if isinstance(feature, dict):
            compact["feature"] = {
                "name": feature.get("name"),
                "type": feature.get("type"),
                "allowed_values_or_range": (
                    feature.get("allowed_values_or_range")
                    or feature.get("ordered_values")
                    or feature.get("allowed_values")
                ),
            }
            if feature.get("rationale"):
                compact["rationale"] = truncate_for_prompt(feature["rationale"], max_chars=240)
        elif feature is not None:
            compact["feature"] = feature
        compacted.append({key: value for key, value in compact.items() if value is not None})
    return compacted


def summarize_all_rejected_proposals(
    rejected_proposals: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    summary = []
    for proposal in rejected_proposals:
        feature = proposal.get("feature") if isinstance(proposal.get("feature"), dict) else None
        summary.append(
            {
                "name": (feature.get("name") if feature else None) or proposal.get("name"),
                "type": feature.get("type") if feature else None,
                "reason": proposal.get("rejection_reason"),
            }
        )
    return summary


def patient_feature_view_for_prompt(
    patient_id: str,
    specs: list[FeatureSpec],
    features: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    patient_features = features.get(patient_id, {})
    return {spec.name: patient_features.get(spec.name) for spec in specs}


def failure_examples_for_prompt(
    result: TrainResult,
    failures: list[PairFailure],
    split: str,
    features: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    examples = []
    patients = getattr(getattr(result, "dataset", None), "patients", {})
    for index, failure in enumerate(failures):
        pair = failure.pair
        winner = patients.get(pair.winner_id)
        loser = patients.get(pair.loser_id)
        examples.append(
            {
                "pair_index": index,
                "split": split,
                "failure_type": failure.failure_type,
                "error_weight": failure.error_weight,
                "source_dataset": pair.source_dataset,
                "winner_features": patient_feature_view_for_prompt(pair.winner_id, result.specs, features),
                "loser_features": patient_feature_view_for_prompt(pair.loser_id, result.specs, features),
                "winner_message": truncate_for_prompt(winner.message) if winner is not None else "",
                "winner_ehr": truncate_for_prompt(winner.ehr) if winner is not None else "",
                "loser_message": truncate_for_prompt(loser.message) if loser is not None else "",
                "loser_ehr": truncate_for_prompt(loser.ehr) if loser is not None else "",
            }
        )
    return examples


def build_comparison_reasoning_prompt(example: dict[str, Any]) -> str:
    return (
        "You are an expert clinical-decision analyst reviewing one patient-portal triage comparison.\n\n"
        "The medical expert chose the winner over the loser. Explain the likely clinical rationale "
        "using concrete message/EHR details. Consider acuity, red flags, risk of deterioration, "
        "comorbidities, medications, recent encounters, diagnostic ambiguity, and vulnerability. "
        "If the choice seems counterintuitive, say so.\n\n"
        "Return exactly JSON with keys: pair_index, split, clinical_rationale, certainty. "
        "certainty must be high, medium, or low.\n\n"
        f"Comparison: {json.dumps(example, indent=2)}"
    )


def normalize_comparison_reasoning(raw: dict[str, Any], example: dict[str, Any]) -> dict[str, Any]:
    certainty = str(raw.get("certainty", "medium")).strip().lower()
    if certainty not in {"high", "medium", "low"}:
        certainty = "medium"
    return {
        "pair_index": example["pair_index"],
        "split": example["split"],
        "clinical_rationale": str(raw.get("clinical_rationale", "")).strip(),
        "certainty": certainty,
    }


def comparison_reasoning_for_failures(
    llm_client: Any,
    examples: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    flat_examples = [example for split_examples in examples.values() for example in split_examples]
    if not flat_examples:
        return []
    print(f"Reasoning over {len(flat_examples)} proposal comparison(s).", flush=True)
    prompts = [build_comparison_reasoning_prompt(example) for example in flat_examples]
    raw_batch = generate_json_batch(llm_client, prompts)
    if len(raw_batch) != len(flat_examples):
        raise ValueError(f"Expected {len(flat_examples)} reasoning responses, got {len(raw_batch)}")
    return [
        normalize_comparison_reasoning(raw, example)
        for raw, example in zip(raw_batch, flat_examples)
    ]


def build_proposal_prompt(
    result: TrainResult,
    train_failures: list[PairFailure],
    val_failures: list[PairFailure],
    features: dict[str, dict[str, Any]] | None = None,
    rejected_proposals: list[dict[str, Any]] | None = None,
    comparison_reasoning: list[dict[str, Any]] | None = None,
) -> str:
    features = features or {}
    examples = {
        "train_failures": failure_examples_for_prompt(result, train_failures, "train", features),
        "val_failures": failure_examples_for_prompt(result, val_failures, "val", features),
    }
    leaf_failure_pair_count = len(train_failures) + len(val_failures)
    existing = [spec.name for spec in result.specs]
    rejected_proposals = rejected_proposals or []
    comparison_reasoning = comparison_reasoning or []
    rejected_names = [
        name
        for proposal in rejected_proposals
        if (name := rejected_proposal_name(proposal)) is not None
    ]
    rejected_summary_all = summarize_all_rejected_proposals(rejected_proposals)
    compact_rejections = compact_rejected_proposals(rejected_proposals, limit=8)
    type_guidance = (
        "Prefer ordinal or categorical with 3-5 values. Use boolean ONLY if the signal is strictly "
        "binary AND the failing leaf has fewer than 4 failure pairs."
        if leaf_failure_pair_count >= 4
        else "Prefer ordinal or categorical with 3-5 values; boolean is acceptable when the signal is strictly binary."
    )
    return (
        "You are an expert clinical-decision analyst reviewing how primary-care physicians triage "
        "patient-portal messages.\n\n"
        "TASK: Propose ONE typed feature derived from the comparison_reasoning below.\n\n"
        "CONTEXT: These pairs share a decision-tree leaf because existing features are identical or "
        "non-discriminating. The new feature must be observable in plain message/EHR text, differ "
        "between winner and loser in EACH pair, and take the more-urgent value for the winner.\n\n"
        f"TYPE GUIDANCE: {type_guidance} Allowed types: numeric, boolean, ordinal, categorical, multi_hot. "
        "Avoid high-cardinality categories and vague numeric scores unless the measurement is explicitly observable.\n\n"
        "RULES: extraction_instruction must work for a single patient's message/EHR, without pairwise "
        "context, existing feature names, or logic over existing feature values. Avoid duplicate/rejected "
        "concepts, deterministic transforms of existing features, and broad restatements of urgency, "
        "severity, red flags, symptom category, actionability, or patient concern. Proposals are usually "
        "accepted on validation accuracy; test accuracy is used only when that run option is enabled.\n\n"
        "OUTPUT — return exactly JSON with these keys:\n"
        "  - name, type, allowed_values_or_range, extraction_instruction, rationale, failure_pattern, "
        "expected_variation.\n"
        "Keep values concise. The proposed feature must be based on comparison_reasoning.\n\n"
        f"Failing leaf has {leaf_failure_pair_count} failure pair(s) ({len(train_failures)} train, "
        f"{len(val_failures)} val).\n\n"
        f"Existing feature names: {json.dumps(existing)}\n\n"
        f"Rejected proposal count this round: {len(rejected_proposals)}\n"
        f"Rejected feature names this round: {json.dumps(rejected_names)}\n"
        f"All rejected proposals this round (name, type, reason): {json.dumps(rejected_summary_all)}\n"
        f"Recent rejected proposal detail (last 8): {json.dumps(compact_rejections, indent=2)}\n\n"
        f"Comparison reasoning: {json.dumps(comparison_reasoning, indent=2)}\n\n"
        f"Failure examples: {json.dumps(examples, indent=2)}"
    )


def propose_new_feature(
    result: TrainResult,
    dataset: PMRDataset,
    features: dict[str, dict[str, Any]],
    specs: list[FeatureSpec],
    llm_client: Any,
    rejected_proposals: list[dict[str, Any]] | None = None,
    leaf_id: int | None = None,
    min_leaf_pairs: float = 0.5,
    representative_pair_limit: int = 8,
    proposal_temperature: float = 0.0,
) -> FeatureSpec | None:
    if leaf_id is None:
        ranked = ranked_val_error_leaves(result, min_error=float(min_leaf_pairs))
        leaf_id = ranked[0][2] if ranked else None
    train_failures = failing_pairs_for_leaf(result, leaf_id, "train", limit=representative_pair_limit) if leaf_id is not None else []
    val_failures = failing_pairs_for_leaf(result, leaf_id, "val", limit=representative_pair_limit) if leaf_id is not None else []
    if leaf_id is None or not (train_failures or val_failures):
        return None
    print(
        f"Proposing from leaf {leaf_id} with "
        f"{len(train_failures)} train and {len(val_failures)} val failure examples.",
        flush=True,
    )
    try:
        examples = {
            "train_failures": failure_examples_for_prompt(result, train_failures, "train", features),
            "val_failures": failure_examples_for_prompt(result, val_failures, "val", features),
        }
        comparison_reasoning = comparison_reasoning_for_failures(llm_client, examples)
        raw = llm_client.generate_json(
            build_proposal_prompt(
                result,
                train_failures,
                val_failures,
                features=features,
                rejected_proposals=rejected_proposals,
                comparison_reasoning=comparison_reasoning,
            ),
            temperature=proposal_temperature if proposal_temperature > 0.0 else None,
        )
        proposal = feature_spec_from_proposal(raw)
    except (TypeError, ValueError) as exc:
        print(f"Rejected invalid feature proposal response: {exc}", flush=True)
        return None
    if proposal.name in {spec.name for spec in specs}:
        print(f"Rejected duplicate proposed feature {proposal.name!r}.", flush=True)
        return None
    validate_feature_registry([*specs, proposal])
    return proposal


def comparable_feature_value(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(sorted(comparable_feature_value(item) for item in value))
    if isinstance(value, dict):
        return tuple(sorted((key, comparable_feature_value(item)) for key, item in value.items()))
    return value


def feature_pair_variation(
    pairs: list[PairRecord],
    features: dict[str, dict[str, Any]],
    spec: FeatureSpec,
) -> dict[str, Any]:
    differing_pairs = 0
    comparable_values = set()
    missing_pairs = 0
    for pair in pairs:
        winner_features = features.get(pair.winner_id, {})
        loser_features = features.get(pair.loser_id, {})
        if spec.name not in winner_features or spec.name not in loser_features:
            missing_pairs += 1
            continue
        winner_value = comparable_feature_value(winner_features[spec.name])
        loser_value = comparable_feature_value(loser_features[spec.name])
        comparable_values.add(winner_value)
        comparable_values.add(loser_value)
        if winner_value != loser_value:
            differing_pairs += 1
    return {
        "pairs_checked": len(pairs),
        "differing_pairs": differing_pairs,
        "distinct_values": len(comparable_values),
        "missing_pairs": missing_pairs,
        "varies": differing_pairs > 0,
    }


def combine_patients(datasets: list[PMRDataset]) -> dict[str, PatientRecord]:
    patients: dict[str, PatientRecord] = {}
    for dataset in datasets:
        for patient_id, patient in dataset.patients.items():
            existing = patients.get(patient_id)
            if existing is not None and existing != patient:
                raise ValueError(
                    f"Patient id collision for {patient_id}: records differ across datasets."
                )
            patients[patient_id] = patient
    return patients


def pmr_synth_inbox_split(datasets: list[PMRDataset]) -> tuple[PMRDataset, PMRDataset] | None:
    by_name = {dataset.name: dataset for dataset in datasets}
    train_dataset = by_name.get("INBOX_A")
    test_dataset = by_name.get("INBOX_B")
    if train_dataset is None or test_dataset is None:
        return None
    return train_dataset, test_dataset


def train_pmr_results(
    datasets: list[PMRDataset],
    features: dict[str, dict[str, Any]],
    specs: list[FeatureSpec],
    dataset_split: str = "pooled",
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    test_frac: float = 0.2,
    seed: int = 0,
    max_depth: int = 4,
    min_samples_split: int = 2,
    min_split_score: float = 1.0,
    noise_prior_ratio: float = 1 / 4,
    max_categories_for_split: int = 12,
    allow_uneven_splits: bool = True,
    no_val_split: bool = False,
) -> list[TrainResult]:
    tree_kwargs = dict(
        features=features,
        specs=specs,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_split_score=min_split_score,
        noise_prior_ratio=noise_prior_ratio,
        max_categories_for_split=max_categories_for_split,
        allow_uneven_splits=allow_uneven_splits,
    )
    if dataset_split == "inbox-b-test":
        inbox_split = pmr_synth_inbox_split(datasets)
        if inbox_split is None:
            raise ValueError("--dataset-split inbox-b-test requires INBOX_A and INBOX_B datasets.")
        train_dataset, test_dataset = inbox_split
        if no_val_split:
            train_pairs = list(train_dataset.pairs)
            val_pairs: list[PairRecord] = []
        else:
            train_pairs, val_pairs = split_train_val_pairs(
                train_dataset.pairs, train_frac=train_frac, val_frac=val_frac, seed=seed,
            )
        return [
            fit_pairwise_tree_result(
                dataset=train_dataset,
                train_pairs=train_pairs,
                val_pairs=val_pairs,
                test_pairs=list(test_dataset.pairs),
                patient_ids=sorted(combine_patients([train_dataset, test_dataset])),
                test_dataset=test_dataset,
                **tree_kwargs,
            )
        ]
    if dataset_split != "pooled":
        raise ValueError(f"Unsupported dataset split strategy: {dataset_split}")

    pooled = merge_datasets(datasets)
    train_pairs, val_pairs, test_pairs = split_pairs(
        pooled.pairs, train_frac=train_frac, val_frac=val_frac, test_frac=test_frac, seed=seed,
    )
    return [
        fit_pairwise_tree_result(
            dataset=pooled,
            train_pairs=train_pairs,
            val_pairs=val_pairs,
            test_pairs=test_pairs,
            patient_ids=sorted(pooled.patients),
            **tree_kwargs,
        )
    ]


def same_leaf_pair_count(results: Iterable[TrainResult]) -> int:
    return max((sum(result.leaf_same_pair_counts.values()) for result in results), default=0)


def worst_test_score(results: Iterable[TrainResult]) -> float:
    scores = [result.test_accuracy for result in results if np.isfinite(result.test_accuracy)]
    if not scores:
        return float("nan")
    return float(min(scores))


def worst_train_score(results: Iterable[TrainResult]) -> float:
    scores = [result.train_accuracy for result in results if np.isfinite(result.train_accuracy)]
    if not scores:
        return float("nan")
    return float(min(scores))


def worst_val_score(results: Iterable[TrainResult]) -> float:
    scores = [result.val_accuracy for result in results if np.isfinite(result.val_accuracy)]
    if not scores:
        return float("nan")
    return float(min(scores))


def feature_reduces_same_leaf_pairs(
    current_results: Iterable[TrainResult],
    candidate_results: Iterable[TrainResult],
) -> bool:
    return same_leaf_pair_count(candidate_results) < same_leaf_pair_count(current_results)


def feature_improves_val_accuracy(
    current_results: Iterable[TrainResult],
    candidate_results: Iterable[TrainResult],
) -> bool:
    current = worst_val_score(current_results)
    candidate = worst_val_score(candidate_results)
    return np.isfinite(candidate) and (not np.isfinite(current) or candidate > current)


def feature_improves_test_accuracy(
    current_results: Iterable[TrainResult],
    candidate_results: Iterable[TrainResult],
) -> bool:
    current = worst_test_score(current_results)
    candidate = worst_test_score(candidate_results)
    return np.isfinite(candidate) and (not np.isfinite(current) or candidate > current)


def result_name(result: TrainResult) -> str:
    if result.test_dataset is not None:
        return f"{result.dataset.name}_to_{result.test_dataset.name}"
    return result.dataset.name


def result_metric(result: TrainResult, round_idx: int | None = None) -> dict[str, Any]:
    metric: dict[str, Any] = {
        "dataset": result_name(result),
        "train_dataset": result.dataset.name,
        "test_dataset": result.test_dataset.name if result.test_dataset is not None else result.dataset.name,
        "features": len(result.specs),
        "train_pairs": len(result.train_pairs),
        "val_pairs": len(result.val_pairs),
        "test_pairs": len(result.test_pairs),
        "train_accuracy": result.train_accuracy,
        "val_accuracy": result.val_accuracy,
        "test_accuracy": result.test_accuracy,
        "val_accuracy_by_source": score_pairs_by_source(result.tree, result.val_pairs, result.encoded),
        "test_accuracy_by_source": score_pairs_by_source(result.tree, result.test_pairs, result.encoded),
        "same_leaf_pairs": sum(result.leaf_same_pair_counts.values()),
        "val_leaf_error": sum(result.val_leaf_error_counts.values()),
        "n_leaves": len(getattr(result.tree, "leaf_nodes", [])),
    }
    if round_idx is not None:
        metric["round"] = round_idx
    return metric


def make_live_client(args: argparse.Namespace) -> VLLMJsonClient:
    if not args.model:
        raise ValueError("--model is required for live vLLM operations")
    return VLLMJsonClient(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        max_tokens=args.max_tokens,
        retries=args.retries,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=not args.no_enforce_eager,
        disable_custom_all_reduce=args.disable_custom_all_reduce,
        download_dir=args.download_dir,
        vllm_source_path=args.vllm_source_path,
    )


def print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def append_jsonl(path: Path | str, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def parse_split_names(raw: str) -> list[str]:
    aliases = {
        "all": ["train", "val", "test"],
        "train": ["train"],
        "val": ["val"],
        "validation": ["val"],
        "test": ["test"],
    }
    splits: list[str] = []
    for item in raw.split(","):
        key = item.strip().lower()
        if not key:
            continue
        if key not in aliases:
            raise ValueError(f"Unsupported split {item!r}; use train, val, test, or all.")
        for split in aliases[key]:
            if split not in splits:
                splits.append(split)
    if not splits:
        raise ValueError("Expected at least one split for vLLM comparison.")
    return splits


def result_pairs_for_split(result: TrainResult, split: str) -> list[PairRecord]:
    if split == "train":
        return result.train_pairs
    if split == "val":
        return result.val_pairs
    if split == "test":
        return result.test_pairs
    raise ValueError(f"Unsupported split: {split}")


def add_vllm_triage_comparison_metrics(
    metric: dict[str, Any],
    result: TrainResult,
    args: argparse.Namespace,
    llm_client: Any,
) -> None:
    splits = parse_split_names(args.vllm_comparison_splits)
    cache_path = triage_choice_cache_path(args.cache_dir, args.vllm_comparison_cache)
    comparisons = []
    patients = result.dataset.patients if result.test_dataset is None else combine_patients([result.dataset, result.test_dataset])
    for split in splits:
        pairs = result_pairs_for_split(result, split)
        if not pairs:
            comparisons.append(
                vllm_triage_comparison_metric(
                    result,
                    pairs,
                    split,
                    {},
                    model=args.model,
                )
            )
            continue
        winners = vllm_triage_winners_for_pairs(
            pairs,
            patients,
            llm_client,
            cache_path=cache_path,
            model=args.model,
            batch_size=args.vllm_comparison_batch_size,
            temperature=args.vllm_comparison_temperature,
        )
        comparisons.append(
            vllm_triage_comparison_metric(
                result,
                pairs,
                split,
                winners,
                model=args.model,
            )
        )
    metric["vllm_triage_comparison"] = comparisons
    metric["vllm_triage_cache"] = str(cache_path)


def parse_csv_values(raw: str | None, cast: type, default: Any) -> list[Any]:
    if raw is None or raw == "":
        return [default]
    values = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        values.append(cast(item))
    if not values:
        raise ValueError(f"Expected at least one {cast.__name__} value.")
    return values


def parse_csv_bools(raw: str | None, default: bool) -> list[bool]:
    if raw is None or raw == "":
        return [default]
    aliases = {
        "1": True,
        "true": True,
        "yes": True,
        "y": True,
        "on": True,
        "0": False,
        "false": False,
        "no": False,
        "n": False,
        "off": False,
    }
    values = []
    for item in raw.split(","):
        key = item.strip().lower()
        if not key:
            continue
        if key not in aliases:
            raise ValueError(f"Unsupported boolean value {item!r}; use true/false.")
        values.append(aliases[key])
    if not values:
        raise ValueError("Expected at least one boolean value.")
    return values


def hyperparameter_grid(args: argparse.Namespace) -> list[dict[str, Any]]:
    keys = [
        "max_depth",
        "min_samples_split",
        "min_split_score",
        "noise_prior_ratio",
        "max_categories_for_split",
        "allow_uneven_splits",
    ]
    values = [
        parse_csv_values(args.max_depths, int, args.max_depth),
        parse_csv_values(args.min_samples_splits, int, args.min_samples_split),
        parse_csv_values(args.min_split_scores, float, args.min_split_score),
        parse_csv_values(args.noise_prior_ratios, float, args.noise_prior_ratio),
        parse_csv_values(args.max_categories_for_splits, int, args.max_categories_for_split),
        parse_csv_bools(args.allow_uneven_splits_values, args.allow_uneven_splits),
    ]
    return [dict(zip(keys, combination)) for combination in itertools.product(*values)]


def sweep_score(record: dict[str, Any], metric_name: str) -> float:
    value = record.get(metric_name)
    return float(value) if value is not None and np.isfinite(value) else float("-inf")


def tree_plot_metadata(specs: list[FeatureSpec]) -> tuple[set[int], dict[int, dict[int, str]]]:
    binary_indices: set[int] = set()
    category_decoders: dict[int, dict[int, str]] = {}
    column_index = 0
    for spec in specs:
        if spec.type == "numeric":
            column_index += 1
        elif spec.type == "boolean":
            binary_indices.add(column_index)
            column_index += 1
        elif spec.type == "ordinal":
            column_index += 1
        elif spec.type == "categorical":
            category_decoders[column_index] = {
                idx: value for idx, value in enumerate(spec.allowed_values)
            }
            column_index += 1
        elif spec.type == "multi_hot":
            for _ in spec.allowed_values:
                binary_indices.add(column_index)
                column_index += 1
    return binary_indices, category_decoders


def save_tree_figure(
    result: TrainResult,
    round_idx: int,
    output_dir: Path | str,
    file_format: str = "pdf",
    max_depth: int | None = None,
) -> Path:
    os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    binary_indices, category_decoders = tree_plot_metadata(result.specs)
    filename = output_dir / f"pmr_round{round_idx:02d}_{result_name(result)}_tree.{file_format}"
    fig, _ = result.tree.plot(
        feature_names=result.encoded.feature_names,
        binary_feature_indices=binary_indices,
        category_decoders=category_decoders,
        max_depth=max_depth,
        show_counts=True,
        filename=filename,
        node_fontsize=15,
        edge_fontsize=14,
    )
    plt.close(fig)
    return filename


def train_kwargs_from_args(args: argparse.Namespace, no_val_split: bool | None = None) -> dict[str, Any]:
    return {
        "dataset_split": args.dataset_split,
        "train_frac": args.train_frac,
        "val_frac": args.val_frac,
        "test_frac": args.test_frac,
        "seed": args.seed,
        "max_depth": args.max_depth,
        "min_samples_split": args.min_samples_split,
        "min_split_score": args.min_split_score,
        "noise_prior_ratio": args.noise_prior_ratio,
        "max_categories_for_split": args.max_categories_for_split,
        "allow_uneven_splits": args.allow_uneven_splits,
        "no_val_split": args.no_val_split if no_val_split is None else no_val_split,
    }


def command_inspect(args: argparse.Namespace) -> None:
    datasets = load_datasets(args.data_dir, args.data_source)
    print_json(
        {
            "datasets": [
                {
                    "name": dataset.name,
                    "path": str(dataset.path),
                    "rows": dataset.n_rows,
                    "unique_patients": len(dataset.patients),
                    "label_counts": dataset.label_counts,
                    "columns": list(REQUIRED_COLUMNS),
                }
                for dataset in datasets
            ],
            "total_unique_patients": len(combine_patients(datasets)),
        }
    )


def command_extract(args: argparse.Namespace) -> None:
    print("Loading PMR datasets...", flush=True)
    datasets = load_datasets(args.data_dir, args.data_source)
    patients = combine_patients(datasets)
    specs = load_registry(args.registry_dir)
    cache_path = registry_cache_path(args.cache_dir)
    print(
        f"Loaded {len(datasets)} datasets with {len(patients)} unique patients. "
        f"Feature count={len(specs)}. Cache={cache_path}",
        flush=True,
    )
    client = make_live_client(args)
    features = extract_features_for_patients(
        patients,
        specs,
        client,
        cache_path,
        batch_size=args.extraction_batch_size,
    )
    save_registry(specs, args.registry_dir)
    print_json(
        {
            "cache_path": str(cache_path),
            "feature_count": len(specs),
            "patients_cached": len(features),
            "schema_version": feature_schema_version(specs),
        }
    )


def llm_triage_split_pairs(
    datasets: list[PMRDataset],
    args: argparse.Namespace,
) -> tuple[dict[str, list[PairRecord]], dict[str, PatientRecord], str]:
    if args.dataset_split == "inbox-b-test":
        inbox_split = pmr_synth_inbox_split(datasets)
        if inbox_split is None:
            raise ValueError("--dataset-split inbox-b-test requires INBOX_A and INBOX_B datasets.")
        train_dataset, test_dataset = inbox_split
        if args.no_val_split:
            train_pairs = list(train_dataset.pairs)
            val_pairs: list[PairRecord] = []
        else:
            train_pairs, val_pairs = split_train_val_pairs(
                train_dataset.pairs,
                train_frac=args.train_frac,
                val_frac=args.val_frac,
                seed=args.seed,
            )
        split_pairs_by_name = {
            "train": train_pairs,
            "val": val_pairs,
            "test": list(test_dataset.pairs),
        }
        patients = combine_patients([train_dataset, test_dataset])
        return split_pairs_by_name, patients, f"{train_dataset.name}_to_{test_dataset.name}"

    merged = merge_datasets(datasets)
    train_pairs, val_pairs, test_pairs = split_pairs(
        merged.pairs,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        seed=args.seed,
    )
    return (
        {"train": train_pairs, "val": val_pairs, "test": test_pairs},
        merged.patients,
        merged.name,
    )


def command_llm_triage(args: argparse.Namespace) -> None:
    print("Loading PMR datasets...", flush=True)
    datasets = load_datasets(args.data_dir, args.data_source)
    split_pairs_by_name, patients, dataset_name = llm_triage_split_pairs(datasets, args)
    requested_splits = parse_split_names(args.vllm_comparison_splits)
    if "all" in requested_splits:
        requested_splits = ["train", "val", "test"]

    client = make_live_client(args)
    comparisons = []
    for split in requested_splits:
        pairs = split_pairs_by_name[split]
        predictions = vllm_triage_probability_predictions_for_pairs(
            pairs,
            patients,
            client,
            model=args.model,
            batch_size=args.vllm_comparison_batch_size,
        )
        comparisons.append(
            vllm_probability_triage_metric(
                pairs,
                split,
                predictions,
                model=args.model,
            )
        )

    print_json(
        {
            "dataset": dataset_name,
            "dataset_split": args.dataset_split,
            "model": args.model,
            "scoring": "two_order_yes_logprob",
            "prompt_version": TRIAGE_PROMPT_VERSION,
            "cache": "off",
            "splits": requested_splits,
            "vllm_triage_comparison": comparisons,
        }
    )


def command_train(args: argparse.Namespace) -> list[TrainResult]:
    datasets = load_datasets(args.data_dir, args.data_source)
    specs = load_registry(args.registry_dir)
    features = load_cache_for_specs(args.cache_dir, specs)
    if not features:
        raise FileNotFoundError("No feature cache found. Run extract first.")
    if args.no_val_split and args.dataset_split != "inbox-b-test":
        raise ValueError("--no-val-split is only supported with --dataset-split inbox-b-test.")
    results = train_pmr_results(datasets, features, specs, **train_kwargs_from_args(args))
    comparison_client = make_live_client(args) if args.compare_vllm_triage else None
    for result in results:
        metric = result_metric(result)
        if comparison_client is not None:
            add_vllm_triage_comparison_metrics(metric, result, args, comparison_client)
        print_json(metric)
    return results


def command_sweep_hyperparams(args: argparse.Namespace) -> list[dict[str, Any]]:
    datasets = load_datasets(args.data_dir, args.data_source)
    specs = load_registry(args.registry_dir)
    cache_path = registry_cache_path(args.cache_dir)
    features = load_cache(cache_path)
    if not features:
        raise FileNotFoundError(
            f"No feature cache found at {cache_path}. Run extract first for the current feature_registry.json."
        )

    grid = hyperparameter_grid(args)
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = Path(args.cache_dir) / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("", encoding="utf-8")

    run_id = hashlib.sha256(
        json.dumps(
            {
                "schema_version": feature_schema_version(specs),
                "feature_cache": str(cache_path),
                "dataset_split": args.dataset_split,
                "train_frac": args.train_frac,
                "val_frac": args.val_frac,
                "test_frac": args.test_frac,
                "seed": args.seed,
                "grid": grid,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:12]

    print(
        f"Sweeping {len(grid)} tree hyperparameter setting(s) with "
        f"{len(specs)} current registry feature(s). Output={output_path}",
        flush=True,
    )
    records: list[dict[str, Any]] = []
    for index, params in enumerate(grid, start=1):
        print(f"[{index}/{len(grid)}] Training with {params}", flush=True)
        results = train_pmr_results(
            datasets,
            features,
            specs,
            dataset_split=args.dataset_split,
            train_frac=args.train_frac,
            val_frac=args.val_frac,
            test_frac=args.test_frac,
            seed=args.seed,
            **params,
        )
        metrics = [result_metric(result) for result in results]
        record: dict[str, Any] = {
            "run_id": run_id,
            "grid_index": index,
            "schema_version": feature_schema_version(specs),
            "feature_cache": str(cache_path),
            "feature_count": len(specs),
            "params": params,
            "metrics": metrics,
            "worst_train_accuracy": min(
                (metric["train_accuracy"] for metric in metrics if np.isfinite(metric["train_accuracy"])),
                default=float("nan"),
            ),
            "worst_val_accuracy": min(
                (metric["val_accuracy"] for metric in metrics if np.isfinite(metric["val_accuracy"])),
                default=float("nan"),
            ),
            "worst_test_accuracy": min(
                (metric["test_accuracy"] for metric in metrics if np.isfinite(metric["test_accuracy"])),
                default=float("nan"),
            ),
            "max_same_leaf_pairs": max((metric["same_leaf_pairs"] for metric in metrics), default=0),
            "max_val_leaf_error": max((metric["val_leaf_error"] for metric in metrics), default=float("nan")),
            "max_n_leaves": max((metric["n_leaves"] for metric in metrics), default=0),
        }
        records.append(record)
        append_jsonl(output_path, record)
        print_json(record)

    ranked = sorted(records, key=lambda record: sweep_score(record, args.sort_by), reverse=True)
    top_records = ranked[: args.top_k]
    print_json(
        {
            "run_id": run_id,
            "output": str(output_path),
            "sort_by": args.sort_by,
            "top": [
                {
                    "rank": rank,
                    "grid_index": record["grid_index"],
                    "params": record["params"],
                    "worst_train_accuracy": record["worst_train_accuracy"],
                    "worst_val_accuracy": record["worst_val_accuracy"],
                    "worst_test_accuracy": record["worst_test_accuracy"],
                    "max_same_leaf_pairs": record["max_same_leaf_pairs"],
                    "max_val_leaf_error": record["max_val_leaf_error"],
                    "max_n_leaves": record["max_n_leaves"],
                }
                for rank, record in enumerate(top_records, start=1)
            ],
        }
    )
    best_test_record = max(records, key=lambda record: sweep_score(record, "worst_test_accuracy"))
    print_json(
        {
            "best_test_hyperparameters": best_test_record["params"],
            "grid_index": best_test_record["grid_index"],
            "worst_test_accuracy": best_test_record["worst_test_accuracy"],
            "worst_val_accuracy": best_test_record["worst_val_accuracy"],
            "worst_train_accuracy": best_test_record["worst_train_accuracy"],
            "max_same_leaf_pairs": best_test_record["max_same_leaf_pairs"],
            "max_val_leaf_error": best_test_record["max_val_leaf_error"],
            "max_n_leaves": best_test_record["max_n_leaves"],
        }
    )
    return records


def command_ablate_features(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.no_val_split and args.dataset_split != "inbox-b-test":
        raise ValueError("--no-val-split is only supported with --dataset-split inbox-b-test.")
    datasets = load_datasets(args.data_dir, args.data_source)
    specs = load_registry(args.registry_dir)
    if len(specs) < 2:
        raise ValueError(f"Ablation needs at least 2 features in the registry; found {len(specs)}.")
    features = load_cache_for_specs(args.cache_dir, specs)
    if not features:
        raise FileNotFoundError("No feature cache found. Run extract first.")

    train_kwargs = train_kwargs_from_args(args)

    original_feature_names = [spec.name for spec in specs]
    specs_by_name = {spec.name: spec for spec in specs}

    def feature_specs(remaining_names: tuple[str, ...]) -> list[FeatureSpec]:
        return [specs_by_name[name] for name in remaining_names]

    def dropped_features(remaining_names: tuple[str, ...]) -> list[str]:
        remaining = set(remaining_names)
        return [name for name in original_feature_names if name not in remaining]

    def score_delta(candidate: float, current: float) -> float:
        if not np.isfinite(candidate) or not np.isfinite(current):
            return float("nan")
        return candidate - current

    def finite_score_key(value: float) -> float:
        return value if np.isfinite(value) else -float("inf")

    print(f"Baseline tree with {len(specs)} features", flush=True)
    baseline_results = train_pmr_results(datasets, features, specs, **train_kwargs)
    baseline_test = worst_test_score(baseline_results)
    baseline_val = worst_val_score(baseline_results)
    baseline_metrics = [result_metric(result) for result in baseline_results]
    for metric in baseline_metrics:
        print_json(metric)

    state_cache: dict[tuple[str, ...], dict[str, Any]] = {
        tuple(original_feature_names): {
            "remaining_feature_names": original_feature_names,
            "dropped_features": [],
            "remaining_features": len(specs),
            "test_accuracy": baseline_test,
            "val_accuracy": baseline_val,
            "test_delta": 0.0,
            "val_delta": 0.0 if np.isfinite(baseline_val) else float("nan"),
            "metrics": baseline_metrics,
        }
    }

    def evaluate_state(remaining_names: tuple[str, ...]) -> dict[str, Any]:
        if remaining_names in state_cache:
            return state_cache[remaining_names]
        remaining_specs = feature_specs(remaining_names)
        try:
            results = train_pmr_results(datasets, features, remaining_specs, **train_kwargs)
        except Exception as exc:
            state = {
                "remaining_feature_names": list(remaining_names),
                "dropped_features": dropped_features(remaining_names),
                "remaining_features": len(remaining_names),
                "error": f"{type(exc).__name__}: {exc}",
                "test_accuracy": float("nan"),
                "val_accuracy": float("nan"),
                "test_delta": float("nan"),
                "val_delta": float("nan"),
                "metrics": [],
            }
        else:
            test_score = worst_test_score(results)
            val_score = worst_val_score(results)
            state = {
                "remaining_feature_names": list(remaining_names),
                "dropped_features": dropped_features(remaining_names),
                "remaining_features": len(remaining_names),
                "test_accuracy": test_score,
                "val_accuracy": val_score,
                "test_delta": score_delta(test_score, baseline_test),
                "val_delta": score_delta(val_score, baseline_val),
                "metrics": [result_metric(result) for result in results],
            }
        state_cache[remaining_names] = state
        return state

    def compact_state(state: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "dropped_features": state["dropped_features"],
            "remaining_features": state["remaining_features"],
            "remaining_feature_names": state["remaining_feature_names"],
            "test_accuracy": state["test_accuracy"],
            "test_delta": state["test_delta"],
            "val_accuracy": state["val_accuracy"],
            "val_delta": state["val_delta"],
        }
        if "error" in state:
            payload["error"] = state["error"]
        return payload

    records: list[dict[str, Any]] = []
    terminal_state_keys: set[tuple[str, ...]] = set()
    expanded_state_keys: set[tuple[str, ...]] = set()
    queued_state_keys: set[tuple[str, ...]] = {tuple(original_feature_names)}
    removal_paths: dict[tuple[str, ...], list[str]] = {tuple(original_feature_names): []}
    queue: list[tuple[str, ...]] = [tuple(original_feature_names)]
    removal_tolerance = 1e-12
    state_limit_hit = False

    while queue:
        current_key = queue.pop(0)
        queued_state_keys.discard(current_key)
        if current_key in expanded_state_keys:
            continue
        expanded_state_keys.add(current_key)
        current_state = evaluate_state(current_key)
        current_test = current_state["test_accuracy"]
        removable_children = 0

        print(
            f"Testing removals from {len(current_key)} feature(s); "
            f"already dropped={current_state['dropped_features'] or 'none'}; "
            f"test_accuracy={current_test:.6g}.",
            flush=True,
        )

        if len(current_key) <= 1:
            terminal_state_keys.add(current_key)
            continue

        for dropped_name in current_key:
            child_key = tuple(name for name in current_key if name != dropped_name)
            child_state = evaluate_state(child_key)
            child_test = child_state["test_accuracy"]
            test_delta_from_parent = score_delta(child_test, current_test)
            val_delta_from_parent = score_delta(child_state["val_accuracy"], current_state["val_accuracy"])
            removable = (
                np.isfinite(test_delta_from_parent)
                and test_delta_from_parent >= args.min_removal_test_delta - removal_tolerance
            )
            record = {
                "parent_dropped_features": current_state["dropped_features"],
                "dropped_feature": dropped_name,
                "dropped_features": child_state["dropped_features"],
                "remaining_features": child_state["remaining_features"],
                "remaining_feature_names": child_state["remaining_feature_names"],
                "parent_test_accuracy": current_test,
                "test_accuracy": child_test,
                "test_delta_from_parent": test_delta_from_parent,
                "test_delta": child_state["test_delta"],
                "parent_val_accuracy": current_state["val_accuracy"],
                "val_accuracy": child_state["val_accuracy"],
                "val_delta_from_parent": val_delta_from_parent,
                "val_delta": child_state["val_delta"],
                "removable": removable,
            }
            if "error" in child_state:
                record["error"] = child_state["error"]
            print_json(record)
            records.append(record)

            if not removable:
                continue
            removable_children += 1
            if child_key not in removal_paths:
                removal_paths[child_key] = [*removal_paths[current_key], dropped_name]
            if child_key not in expanded_state_keys and child_key not in queued_state_keys:
                if (
                    args.max_ablation_states is None
                    or len(expanded_state_keys) + len(queued_state_keys) < args.max_ablation_states
                ):
                    queue.append(child_key)
                    queued_state_keys.add(child_key)
                else:
                    state_limit_hit = True

        if removable_children == 0:
            terminal_state_keys.add(current_key)

    def state_rank_key(state: dict[str, Any]) -> tuple[float, float, int]:
        return (
            finite_score_key(state["test_delta"]),
            finite_score_key(state["test_accuracy"]),
            -state["remaining_features"],
        )

    reached_states = [state for key, state in state_cache.items() if key in expanded_state_keys]
    ranked_states = sorted(reached_states, key=state_rank_key, reverse=True)
    terminal_states = [state_cache[key] for key in terminal_state_keys]
    ranked_terminal_states = sorted(terminal_states, key=state_rank_key, reverse=True)
    recommended_states = [
        state for state in ranked_states
        if state["dropped_features"] and np.isfinite(state["test_delta"]) and state["test_delta"] > 0
    ]
    if not recommended_states:
        recommended_states = [
            state for state in ranked_states
            if state["dropped_features"] and np.isfinite(state["test_delta"]) and state["test_delta"] >= 0
        ]

    initial_records = [record for record in records if not record["parent_dropped_features"]]
    ranked = sorted(initial_records, key=lambda record: finite_score_key(record["test_delta"]), reverse=True)
    helpful = [record for record in ranked if np.isfinite(record["test_delta"]) and record["test_delta"] > 0]
    summary = {
        "baseline_feature_count": len(specs),
        "baseline_worst_test_accuracy": baseline_test,
        "baseline_worst_val_accuracy": baseline_val,
        "baseline_metrics": baseline_metrics,
        "search_policy": {
            "single_step_test_delta_required": args.min_removal_test_delta,
            "score": "worst_test_accuracy",
            "description": (
                "Starting from the full registry, recursively remove any single feature whose removal "
                "keeps the current worst test accuracy at or above this threshold. Each reached subset "
                "is expanded until no further eligible single-feature removal remains."
            ),
        },
        "states_evaluated": len(state_cache),
        "states_expanded": len(expanded_state_keys),
        "state_limit_hit": state_limit_hit,
        "all_trials_count": len(records),
        "ranked": [
            {
                "dropped_feature": record["dropped_feature"],
                "test_accuracy": record["test_accuracy"],
                "test_delta": record["test_delta"],
                "val_accuracy": record["val_accuracy"],
                "val_delta": record["val_delta"],
            }
            for record in ranked
        ],
        "improves_test": [record["dropped_feature"] for record in helpful],
        "best_recommended_combinations": [
            {
                **compact_state(state),
                "removal_path": removal_paths.get(tuple(state["remaining_feature_names"]), state["dropped_features"]),
            }
            for state in recommended_states[: args.top_k_ablation_recommendations]
        ],
        "terminal_recommendations": [
            {
                **compact_state(state),
                "removal_path": removal_paths.get(tuple(state["remaining_feature_names"]), state["dropped_features"]),
            }
            for state in ranked_terminal_states[: args.top_k_ablation_recommendations]
        ],
    }
    print_json(summary)

    if args.output:
        output_path = Path(args.output)
        if not output_path.is_absolute():
            output_path = Path(args.cache_dir) / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_payload = {**summary, "all_trials": records}
        output_path.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")
        print(f"Wrote ablation summary to {output_path}", flush=True)

    return records


LATEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def latex_escape(value: Any) -> str:
    return "".join(LATEX_ESCAPES.get(char, char) for char in str(value))


def format_latex_percent(value: float, digits: int) -> str:
    if not np.isfinite(value):
        return "--"
    return f"{100.0 * value:.{digits}f}"


def format_latex_pp_delta(value: float, digits: int) -> str:
    if not np.isfinite(value):
        return "--"
    sign = "+" if value > 0 else ""
    return f"{sign}{100.0 * value:.{digits}f}"


def leave_one_out_sort_key(record: dict[str, Any], sort_by: str) -> tuple[float, str]:
    if sort_by == "registry":
        return (float(record["registry_index"]), record["dropped_feature"] or "")
    if sort_by == "test_delta":
        value = record["test_delta"]
        return (value if np.isfinite(value) else float("inf"), record["dropped_feature"] or "")
    if sort_by == "train_delta":
        value = record["train_delta"]
        return (value if np.isfinite(value) else float("inf"), record["dropped_feature"] or "")
    if sort_by == "abs_test_delta":
        value = record["test_delta"]
        return (-(abs(value) if np.isfinite(value) else -float("inf")), record["dropped_feature"] or "")
    if sort_by == "abs_train_delta":
        value = record["train_delta"]
        return (-(abs(value) if np.isfinite(value) else -float("inf")), record["dropped_feature"] or "")
    raise ValueError(f"Unsupported leave-one-out sort: {sort_by}")


def leave_one_out_latex_table(
    records: list[dict[str, Any]],
    digits: int = 1,
    caption: str = "",
    label: str = "",
) -> str:
    lines: list[str] = []
    if caption or label:
        lines.extend([r"\begin{table}[htbp]", r"\centering"])
    lines.extend(
        [
            r"\begin{tabular}{lrrrr}",
            r"\toprule",
            r"Feature removed & Train acc. (\%) & $\Delta$ train (pp) & Test acc. (\%) & $\Delta$ test (pp) \\",
            r"\midrule",
        ]
    )
    for record in records:
        if record["dropped_feature"] is None:
            feature = r"\emph{None (baseline)}"
            train_delta = "--"
            test_delta = "--"
        else:
            feature = latex_escape(record["dropped_feature"])
            train_delta = format_latex_pp_delta(record["train_delta"], digits)
            test_delta = format_latex_pp_delta(record["test_delta"], digits)
        lines.append(
            f"{feature} & "
            f"{format_latex_percent(record['train_accuracy'], digits)} & "
            f"{train_delta} & "
            f"{format_latex_percent(record['test_accuracy'], digits)} & "
            f"{test_delta} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    if caption:
        lines.append(rf"\caption{{{latex_escape(caption)}}}")
    if label:
        lines.append(rf"\label{{{latex_escape(label)}}}")
    if caption or label:
        lines.append(r"\end{table}")
    return "\n".join(lines)


def command_leave_one_out_sensitivity(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.no_val_split and args.dataset_split != "inbox-b-test":
        raise ValueError("--no-val-split is only supported with --dataset-split inbox-b-test.")
    datasets = load_datasets(args.data_dir, args.data_source)
    specs = load_registry(args.registry_dir)
    if len(specs) < 2:
        raise ValueError(f"Leave-one-out sensitivity needs at least 2 features; found {len(specs)}.")
    features = load_cache_for_specs(args.cache_dir, specs)
    if not features:
        raise FileNotFoundError("No feature cache found. Run extract first.")

    train_kwargs = train_kwargs_from_args(args)
    print(f"Training baseline BDT with {len(specs)} features", flush=True)
    baseline_results = train_pmr_results(datasets, features, specs, **train_kwargs)
    baseline_train = worst_train_score(baseline_results)
    baseline_test = worst_test_score(baseline_results)

    records: list[dict[str, Any]] = [
        {
            "registry_index": 0,
            "dropped_feature": None,
            "remaining_features": len(specs),
            "train_accuracy": baseline_train,
            "train_delta": 0.0,
            "test_accuracy": baseline_test,
            "test_delta": 0.0,
            "metrics": [result_metric(result) for result in baseline_results],
        }
    ]
    for index, dropped in enumerate(specs, start=1):
        remaining_specs = [spec for spec in specs if spec.name != dropped.name]
        print(f"[{index}/{len(specs)}] Leaving out {dropped.name!r}", flush=True)
        try:
            results = train_pmr_results(datasets, features, remaining_specs, **train_kwargs)
        except Exception as exc:
            train_score = float("nan")
            test_score = float("nan")
            metrics: list[dict[str, Any]] = []
            error = f"{type(exc).__name__}: {exc}"
        else:
            train_score = worst_train_score(results)
            test_score = worst_test_score(results)
            metrics = [result_metric(result) for result in results]
            error = ""
        record = {
            "registry_index": index,
            "dropped_feature": dropped.name,
            "remaining_features": len(remaining_specs),
            "train_accuracy": train_score,
            "train_delta": train_score - baseline_train if np.isfinite(train_score) and np.isfinite(baseline_train) else float("nan"),
            "test_accuracy": test_score,
            "test_delta": test_score - baseline_test if np.isfinite(test_score) and np.isfinite(baseline_test) else float("nan"),
            "metrics": metrics,
        }
        if error:
            record["error"] = error
            print(f"  Failed: {error}", flush=True)
        records.append(record)

    baseline_record = records[0]
    ablation_records = sorted(records[1:], key=lambda record: leave_one_out_sort_key(record, args.sort_by))
    table_records = [baseline_record, *ablation_records]
    table = leave_one_out_latex_table(
        table_records,
        digits=args.score_digits,
        caption=args.caption,
        label=args.label,
    )
    print(table)

    if args.output:
        output_path = Path(args.output)
        if not output_path.is_absolute():
            output_path = Path(args.cache_dir) / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(table + "\n", encoding="utf-8")
        print(f"Wrote LaTeX table to {output_path}", flush=True)

    if args.json_output:
        json_output_path = Path(args.json_output)
        if not json_output_path.is_absolute():
            json_output_path = Path(args.cache_dir) / json_output_path
        json_output_path.parent.mkdir(parents=True, exist_ok=True)
        json_output_path.write_text(json.dumps({"records": records}, indent=2), encoding="utf-8")
        print(f"Wrote sensitivity records to {json_output_path}", flush=True)

    return records


def command_propose(args: argparse.Namespace) -> FeatureSpec | None:
    if args.accept_on_test_score and args.dataset_split != "inbox-b-test":
        raise ValueError("--accept-on-test-score requires --dataset-split inbox-b-test.")
    no_val_split = args.no_val_split or args.accept_on_test_score
    score_label = "test" if args.accept_on_test_score else "val"
    score_fn = worst_test_score if args.accept_on_test_score else worst_val_score
    improves_fn = (
        feature_improves_test_accuracy if args.accept_on_test_score else feature_improves_val_accuracy
    )
    leaf_rank_fn = ranked_train_error_leaves if no_val_split else ranked_val_error_leaves
    datasets = load_datasets(args.data_dir, args.data_source)
    specs = load_registry(args.registry_dir)
    features = load_cache(registry_cache_path(args.cache_dir))
    client = make_live_client(args)
    train_kwargs = train_kwargs_from_args(args, no_val_split=no_val_split)
    results = train_pmr_results(datasets, features, specs, **train_kwargs)
    result = results[0] if results else None
    leaf_rank = leaf_rank_fn(result, min_error=args.min_proposal_leaf_error) if result is not None else []
    if result is None or not leaf_rank:
        return None
    proposal = propose_new_feature(
        result,
        result.dataset,
        features,
        specs,
        client,
        leaf_id=leaf_rank[0][2],
        representative_pair_limit=args.proposal_pair_limit,
        proposal_temperature=args.proposal_temperature,
    )
    if proposal is None:
        print_json({"proposal": None})
        return None
    payload: dict[str, Any] = {"proposal": asdict(proposal)}
    if args.auto_add:
        candidate_specs = validate_feature_registry([*specs, proposal])
        patients = merge_datasets(datasets).patients
        candidate_cache_path = registry_cache_path(args.cache_dir)
        candidate_features = extract_features_for_patients(
            patients,
            candidate_specs,
            client,
            candidate_cache_path,
            seed_features=features,
            batch_size=args.extraction_batch_size,
        )
        candidate_results = train_pmr_results(
            datasets, candidate_features, candidate_specs, **train_kwargs,
        )
        current_score = score_fn(results)
        candidate_score = score_fn(candidate_results)
        accepted = improves_fn(results, candidate_results)
        payload.update(
            {
                "accepted": accepted,
                "score_metric": score_label,
                f"current_{score_label}_accuracy": current_score,
                f"candidate_{score_label}_accuracy": candidate_score,
                "candidate_feature_cache": str(candidate_cache_path),
                "candidate_metrics": [result_metric(result) for result in candidate_results],
            }
        )
        if accepted:
            save_registry(candidate_specs, args.registry_dir)
            print(
                f"Accepted feature {proposal.name!r}; "
                f"{score_label}_accuracy {current_score:.6g} -> {candidate_score:.6g}.",
                flush=True,
            )
        else:
            print(
                f"Rejected feature {proposal.name!r}; "
                f"{score_label}_accuracy {current_score:.6g} -> {candidate_score:.6g}.",
                flush=True,
            )
    print_json(payload)
    return proposal


def prune_features_for_score(
    datasets: list[PMRDataset],
    features: dict[str, dict[str, Any]],
    specs: list[FeatureSpec],
    results: list[TrainResult],
    train_kwargs: dict[str, Any],
    score_label: str,
    score_fn: Any,
    improves_fn: Any,
    round_idx: int,
) -> tuple[list[FeatureSpec], list[TrainResult], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    current_specs = specs
    current_results = results
    current_score = score_fn(current_results)

    while len(current_specs) > 1:
        best: tuple[float, list[FeatureSpec], list[TrainResult], dict[str, Any]] | None = None
        print(
            f"Testing single-feature removals against current {score_label}_accuracy={current_score:.6g}.",
            flush=True,
        )
        for dropped in current_specs:
            candidate_specs = [spec for spec in current_specs if spec.name != dropped.name]
            record: dict[str, Any] = {
                "dropped_feature": dropped.name,
                "remaining_features": len(candidate_specs),
                "score_metric": score_label,
                f"current_{score_label}_accuracy": current_score,
            }
            try:
                candidate_results = train_pmr_results(datasets, features, candidate_specs, **train_kwargs)
            except Exception as exc:
                record.update(
                    {
                        "accepted": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        f"candidate_{score_label}_accuracy": float("nan"),
                    }
                )
                records.append(record)
                print(f"Removal rejected for {dropped.name!r}: {record['error']}", flush=True)
                continue

            candidate_score = score_fn(candidate_results)
            candidate_val_score = worst_val_score(candidate_results)
            candidate_test_score = worst_test_score(candidate_results)
            improved = improves_fn(current_results, candidate_results)
            record.update(
                {
                    "accepted": False,
                    f"candidate_{score_label}_accuracy": candidate_score,
                    "candidate_val_score": candidate_val_score,
                    "candidate_test_score": candidate_test_score,
                    "metrics": [result_metric(result, round_idx=round_idx) for result in candidate_results],
                }
            )
            records.append(record)
            print(
                f"Removal trial {dropped.name!r}: {score_label}_accuracy "
                f"{current_score:.6g} -> {candidate_score:.6g}.",
                flush=True,
            )
            if not improved:
                continue
            if best is None or candidate_score > best[0]:
                best = (candidate_score, candidate_specs, candidate_results, record)

        if best is None:
            break

        best_score, current_specs, current_results, accepted_record = best
        accepted_record["accepted"] = True
        accepted_record["accepted_schema_version"] = feature_schema_version(current_specs)
        print(
            f"Removed feature {accepted_record['dropped_feature']!r}; "
            f"{score_label}_accuracy {current_score:.6g} -> {best_score:.6g}.",
            flush=True,
        )
        current_score = best_score

    return current_specs, current_results, records


def command_build_tree(args: argparse.Namespace) -> None:
    datasets = load_datasets(args.data_dir, args.data_source)
    specs = load_registry(args.registry_dir)
    patients = combine_patients(datasets)
    cache_path = registry_cache_path(args.cache_dir)

    client = None
    features = load_cache_for_specs(args.cache_dir, specs)
    if not features:
        client = make_live_client(args)
        features = extract_features_for_patients(
            patients, specs, client, cache_path,
            batch_size=args.extraction_batch_size,
        )

    results = train_pmr_results(datasets, features, specs, **train_kwargs_from_args(args))
    comparison_client = None
    if args.compare_vllm_triage:
        comparison_client = client if client is not None else make_live_client(args)
    for result in results:
        metric = result_metric(result)
        if comparison_client is not None:
            add_vllm_triage_comparison_metrics(metric, result, args, comparison_client)
        print_json(metric)

    if not args.no_tree_plots:
        plot_dir = Path(args.cache_dir) / args.tree_plot_dir
        for result in results:
            try:
                figure_path = save_tree_figure(
                    result,
                    round_idx=0,
                    output_dir=plot_dir,
                    file_format=args.tree_plot_format,
                    max_depth=args.tree_plot_max_depth,
                )
            except Exception as exc:
                print(f"Skipping tree figure for {result_name(result)}: {exc}", flush=True)
            else:
                print(f"Saved tree figure: {figure_path}", flush=True)


def command_run_rounds(args: argparse.Namespace) -> None:
    if args.accept_on_test_score and args.dataset_split != "inbox-b-test":
        raise ValueError("--accept-on-test-score requires --dataset-split inbox-b-test.")
    no_val_split = args.no_val_split or args.accept_on_test_score
    score_label = "test" if args.accept_on_test_score else "val"
    score_fn = worst_test_score if args.accept_on_test_score else worst_val_score
    improves_fn = (
        feature_improves_test_accuracy if args.accept_on_test_score else feature_improves_val_accuracy
    )
    leaf_rank_fn = ranked_train_error_leaves if no_val_split else ranked_val_error_leaves
    datasets = load_datasets(args.data_dir, args.data_source)
    client = make_live_client(args)
    specs = load_registry(args.registry_dir)
    patients = merge_datasets(datasets).patients
    cache_dir = Path(args.cache_dir)
    history_path = cache_dir / args.round_history
    summary_path = cache_dir / args.round_summary
    run_id = hashlib.sha256(
        json.dumps(
            {
                "schema_version": feature_schema_version(specs),
                "dataset_split": args.dataset_split,
                "train_frac": args.train_frac,
                "val_frac": args.val_frac,
                "test_frac": args.test_frac,
                "val_score_target": args.val_score_target,
                "max_rounds": args.max_rounds,
                "max_stale_rounds": args.max_stale_rounds,
                "max_proposal_attempts": args.max_proposal_attempts,
                "prune_features": args.prune_features,
                "min_proposal_leaf_error": args.min_proposal_leaf_error,
                "proposal_pair_limit": args.proposal_pair_limit,
                "seed": args.seed,
                "data_source": args.data_source,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:12]
    history: list[dict[str, Any]] = []
    round_idx = 1
    stale_rounds = 0

    while args.max_rounds is None or round_idx <= args.max_rounds:
        start_schema = feature_schema_version(specs)
        start_feature_names = [spec.name for spec in specs]
        print(
            f"\n=== PMR round {round_idx}: {len(specs)} features; "
            f"target {score_label}_accuracy >= {args.val_score_target} ===",
            flush=True,
        )
        cache_path = registry_cache_path(args.cache_dir)
        features = extract_features_for_patients(
            patients,
            specs,
            client,
            cache_path,
            batch_size=args.extraction_batch_size,
        )
        save_registry(specs, args.registry_dir)

        results = train_pmr_results(
            datasets,
            features,
            specs,
            **train_kwargs_from_args(args, no_val_split),
        )
        feature_pruning_records: list[dict[str, Any]] = []
        if args.prune_features and len(specs) > 1:
            pruned_specs, pruned_results, feature_pruning_records = prune_features_for_score(
                datasets,
                features,
                specs,
                results,
                train_kwargs_from_args(args, no_val_split),
                score_label,
                score_fn,
                improves_fn,
                round_idx,
            )
            if [spec.name for spec in pruned_specs] != [spec.name for spec in specs]:
                specs = pruned_specs
                results = pruned_results
                save_registry(specs, args.registry_dir)
                print(
                    f"Feature pruning kept {len(specs)} feature(s); "
                    f"schema={feature_schema_version(specs)}.",
                    flush=True,
                )
        metrics = []
        for result in results:
            metric = result_metric(result, round_idx=round_idx)
            metrics.append(metric)
            print_json(metric)

        tree_figures: dict[str, str] = {}
        if not args.no_tree_plots:
            plot_dir = Path(args.cache_dir) / args.tree_plot_dir
            for result in results:
                try:
                    figure_path = save_tree_figure(
                        result,
                        round_idx=round_idx,
                        output_dir=plot_dir,
                        file_format=args.tree_plot_format,
                        max_depth=args.tree_plot_max_depth,
                    )
                except Exception as exc:
                    print(f"Skipping tree figure for {result_name(result)}: {exc}", flush=True)
                    continue
                else:
                    tree_figures[result_name(result)] = str(figure_path)
                    print(f"Saved tree figure: {figure_path}", flush=True)

        source_result = results[0] if results else None
        current_schema = feature_schema_version(specs)
        current_feature_names = [spec.name for spec in specs]
        current_same_leaf_pairs = same_leaf_pair_count(results)
        current_val_score = worst_val_score(results)
        current_test_score = worst_test_score(results)
        current_score = current_test_score if args.accept_on_test_score else current_val_score
        source_leaf_rank = (
            leaf_rank_fn(source_result, min_error=args.min_proposal_leaf_error)
            if source_result is not None
            else []
        )
        leaf_error_label = "train_error" if no_val_split else "val_error"
        round_record: dict[str, Any] = {
            "run_id": run_id,
            "round": round_idx,
            "schema_version": start_schema,
            "feature_count": len(start_feature_names),
            "feature_names": start_feature_names,
            "current_schema_version": current_schema,
            "current_feature_count": len(current_feature_names),
            "current_feature_names": current_feature_names,
            "feature_cache": str(cache_path),
            "metrics": metrics,
            "score_metric": score_label,
            "val_score_target": args.val_score_target,
            "current_val_score": current_val_score,
            "current_test_score": current_test_score,
            "current_same_leaf_pairs": current_same_leaf_pairs,
            "min_proposal_leaf_error": args.min_proposal_leaf_error,
            "proposal_pair_limit": args.proposal_pair_limit,
            "tree_figures": tree_figures,
            "proposal_source_dataset": result_name(source_result) if source_result is not None else None,
            "proposal_leaf_rank": [
                {"leaf_id": leaf_id, leaf_error_label: error, "std": std}
                for error, std, leaf_id in source_leaf_rank
            ],
            "feature_pruning_enabled": args.prune_features,
            "feature_pruning": feature_pruning_records,
            "removed_features": [
                record["dropped_feature"]
                for record in feature_pruning_records
                if record.get("accepted")
            ],
            "added_feature": None,
            "next_schema_version": None,
            "rejected_proposals": [],
        }
        if np.isfinite(current_score) and current_score >= args.val_score_target:
            round_record["stop_reason"] = f"{score_label}_accuracy_target_reached"
            history.append(round_record)
            append_jsonl(history_path, round_record)
            summary_path.write_text(json.dumps({"run_id": run_id, "rounds": history}, indent=2), encoding="utf-8")
            print(
                f"{score_label}_accuracy={current_score:.6g} reached target; stopping.",
                flush=True,
            )
            break

        if source_result is None or not source_leaf_rank:
            round_record["stop_reason"] = f"no_{leaf_error_label}_candidate_leaf"
            history.append(round_record)
            append_jsonl(history_path, round_record)
            summary_path.write_text(json.dumps({"run_id": run_id, "rounds": history}, indent=2), encoding="utf-8")
            print(
                f"No {leaf_error_label} candidate leaf has at least {args.min_proposal_leaf_error:.6g} error; stopping.",
                flush=True,
            )
            break

        accepted_specs: list[FeatureSpec] | None = None
        accepted_next_schema: str | None = None
        rejected_proposals: list[dict[str, Any]] = []
        for proposal_attempt in range(1, args.max_proposal_attempts + 1):
            leaf_error_value, leaf_std, proposal_leaf_id = source_leaf_rank[
                (proposal_attempt - 1) % len(source_leaf_rank)
            ]
            proposal_failures = [
                *failing_pairs_for_leaf(source_result, proposal_leaf_id, "train", limit=args.proposal_pair_limit),
                *failing_pairs_for_leaf(source_result, proposal_leaf_id, "val", limit=args.proposal_pair_limit),
            ]
            proposal_pairs = [failure.pair for failure in proposal_failures]
            print(
                f"Proposal attempt {proposal_attempt}/{args.max_proposal_attempts} "
                f"from leaf {proposal_leaf_id} ({leaf_error_label}={leaf_error_value:.6g}).",
                flush=True,
            )
            proposal = propose_new_feature(
                source_result,
                source_result.dataset,
                features,
                specs,
                client,
                rejected_proposals=rejected_proposals,
                leaf_id=proposal_leaf_id,
                representative_pair_limit=args.proposal_pair_limit,
                proposal_temperature=args.proposal_temperature,
            )
            if proposal is None:
                rejected_proposals.append(
                    {
                        "attempt": proposal_attempt,
                        "leaf_id": proposal_leaf_id,
                        f"leaf_{leaf_error_label}": leaf_error_value,
                        "leaf_std": leaf_std,
                        "feature": None,
                        "rejection_reason": "duplicate_or_invalid_proposal",
                    }
                )
                round_record["rejected_proposals"] = rejected_proposals
                print("No valid non-duplicate feature proposal returned; trying another proposal.", flush=True)
                continue

            if proposal.name in {
                name
                for rejected in rejected_proposals
                if (name := rejected_proposal_name(rejected)) is not None
            }:
                rejected_proposals.append(
                    {
                        "attempt": proposal_attempt,
                        "leaf_id": proposal_leaf_id,
                        f"leaf_{leaf_error_label}": leaf_error_value,
                        "leaf_std": leaf_std,
                        "feature": asdict(proposal),
                        "rejection_reason": "duplicate_rejected_proposal",
                    }
                )
                round_record["rejected_proposals"] = rejected_proposals
                print(f"Rejected repeated proposal {proposal.name!r}; trying another proposal.", flush=True)
                continue

            candidate_specs = validate_feature_registry([*specs, proposal])
            candidate_cache_path = registry_cache_path(args.cache_dir)
            candidate_features = extract_features_for_patients(
                patients,
                candidate_specs,
                client,
                candidate_cache_path,
                seed_features=features,
                batch_size=args.extraction_batch_size,
            )
            variation = feature_pair_variation(proposal_pairs, candidate_features, proposal)
            if not variation["varies"]:
                proposal_record = {
                    "attempt": proposal_attempt,
                    "leaf_id": proposal_leaf_id,
                    f"leaf_{leaf_error_label}": leaf_error_value,
                    "leaf_std": leaf_std,
                    "feature": asdict(proposal),
                    "feature_cache": str(candidate_cache_path),
                    "variation": variation,
                    "rejection_reason": "no_winner_loser_variation_in_leaf_pairs",
                }
                rejected_proposals.append(proposal_record)
                round_record["rejected_proposals"] = rejected_proposals
                print(
                    f"Rejected feature {proposal.name!r}; no winner/loser variation "
                    f"in {variation['pairs_checked']} checked same-leaf pairs. Trying another proposal.",
                    flush=True,
                )
                continue

            candidate_results = train_pmr_results(
                datasets, candidate_features, candidate_specs,
                **train_kwargs_from_args(args, no_val_split),
            )
            candidate_metrics = [result_metric(result, round_idx=round_idx) for result in candidate_results]
            candidate_same_leaf_pairs = same_leaf_pair_count(candidate_results)
            candidate_val_score = worst_val_score(candidate_results)
            candidate_test_score = worst_test_score(candidate_results)
            candidate_score = candidate_test_score if args.accept_on_test_score else candidate_val_score
            proposal_record = {
                "attempt": proposal_attempt,
                "leaf_id": proposal_leaf_id,
                f"leaf_{leaf_error_label}": leaf_error_value,
                "leaf_std": leaf_std,
                "feature": asdict(proposal),
                "feature_cache": str(candidate_cache_path),
                "variation": variation,
                "metrics": candidate_metrics,
                "same_leaf_pairs": candidate_same_leaf_pairs,
                "val_score": candidate_val_score,
                "test_score": candidate_test_score,
            }

            if not improves_fn(results, candidate_results):
                proposal_record["rejection_reason"] = f"did_not_improve_{score_label}_accuracy"
                rejected_proposals.append(proposal_record)
                round_record["rejected_proposals"] = rejected_proposals
                print(
                    f"Rejected feature {proposal.name!r}; {score_label}_accuracy "
                    f"{current_score:.6g} -> {candidate_score:.6g}. Trying another proposal.",
                    flush=True,
                )
                continue

            accepted_specs = candidate_specs
            accepted_next_schema = feature_schema_version(candidate_specs)
            round_record["accepted_proposal"] = proposal_record
            round_record["candidate_feature"] = asdict(proposal)
            round_record["candidate_feature_cache"] = str(candidate_cache_path)
            round_record["candidate_metrics"] = candidate_metrics
            round_record["candidate_same_leaf_pairs"] = candidate_same_leaf_pairs
            round_record["candidate_val_score"] = candidate_val_score
            round_record["candidate_test_score"] = candidate_test_score
            break

        if accepted_specs is None:
            pruning_accepted = bool(round_record["removed_features"])
            if pruning_accepted:
                stale_rounds = 0
                round_record.setdefault("stop_reason", f"feature_pruning_improved_{score_label}_accuracy")
            else:
                stale_rounds += 1
                round_record.setdefault("stop_reason", f"no_proposal_improved_{score_label}_accuracy")
            round_record["stale_rounds"] = stale_rounds
            history.append(round_record)
            append_jsonl(history_path, round_record)
            summary_path.write_text(json.dumps({"run_id": run_id, "rounds": history}, indent=2), encoding="utf-8")
            if pruning_accepted:
                print(
                    f"No proposal improved {score_label}_accuracy after {args.max_proposal_attempts} attempts, "
                    "but pruning improved the score; continuing.",
                    flush=True,
                )
            else:
                print(
                    f"No proposal improved {score_label}_accuracy after {args.max_proposal_attempts} attempts.",
                    flush=True,
                )
            if stale_rounds >= args.max_stale_rounds:
                print(f"Reached max_stale_rounds={args.max_stale_rounds}; stopping.", flush=True)
                break
            round_idx += 1
            continue

        specs = accepted_specs
        stale_rounds = 0
        save_registry(specs, args.registry_dir)
        next_schema = accepted_next_schema
        round_record["added_feature"] = round_record["accepted_proposal"]["feature"]
        round_record["next_schema_version"] = next_schema
        history.append(round_record)
        append_jsonl(history_path, round_record)
        summary_path.write_text(json.dumps({"run_id": run_id, "rounds": history}, indent=2), encoding="utf-8")
        accepted_candidate_score = (
            round_record["candidate_test_score"]
            if args.accept_on_test_score
            else round_record["candidate_val_score"]
        )
        print(
            f"Accepted feature {round_record['added_feature']['name']!r}; {score_label}_accuracy "
            f"{current_score:.6g} -> {accepted_candidate_score:.6g}; "
            f"next schema={next_schema}.",
            flush=True,
        )
        round_idx += 1

    else:
        print(f"Reached max_rounds={args.max_rounds}; stopping.", flush=True)

    print(f"Saved round history to {history_path}", flush=True)
    print(f"Saved round summary to {summary_path}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PMR PC_BDT + vLLM offline prototype")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--data-source",
        choices=("auto", "local", "hf"),
        default="auto",
        help="auto uses local *.parquet files when present, otherwise the PortalPal HF dataset.",
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--registry-dir", type=Path, default=DEFAULT_REGISTRY_DIR)
    parser.add_argument(
        "--dataset-split",
        choices=("pooled", "inbox-b-test"),
        default="pooled",
        help=(
            "pooled splits all pairs into train/val/test; inbox-b-test splits INBOX_A "
            "into train/val and uses all INBOX_B pairs as test."
        ),
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--no-enforce-eager", action="store_true")
    parser.add_argument("--disable-custom-all-reduce", action="store_true")
    parser.add_argument("--download-dir", type=Path, default=None)
    parser.add_argument("--vllm-source-path", type=Path, default=None)
    parser.add_argument(
        "--extraction-batch-size",
        type=int,
        default=8,
        help="Number of patient extraction prompts to send to vLLM at once.",
    )
    parser.add_argument(
        "--compare-vllm-triage",
        action="store_true",
        help=(
            "After training/building the BDT, ask vLLM to choose the more urgent patient "
            "for the selected pair splits and report vLLM-vs-label and BDT-vs-vLLM metrics."
        ),
    )
    parser.add_argument(
        "--vllm-comparison-batch-size",
        type=int,
        default=8,
        help="Number of YES/NO pairwise triage prompts to send to vLLM at once.",
    )
    parser.add_argument(
        "--vllm-comparison-splits",
        default="val,test",
        help="Comma-separated splits for --compare-vllm-triage: train, val, test, or all.",
    )
    parser.add_argument(
        "--vllm-comparison-temperature",
        type=float,
        default=0.0,
        help="Sampling temperature for vLLM YES/NO triage comparison prompts.",
    )
    parser.add_argument(
        "--vllm-comparison-cache",
        default="vllm_triage_choices.json",
        help="JSON cache for vLLM YES/NO triage choices; relative paths resolve under --cache-dir.",
    )
    parser.add_argument("--train-frac", type=float, default=0.6)
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--test-frac", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-depth", type=int, default=10)
    parser.add_argument("--min-samples-split", type=int, default=1)
    parser.add_argument("--min-split-score", type=float, default=0)
    parser.add_argument("--noise-prior-ratio", type=float, default=.1)
    parser.add_argument("--max-categories-for-split", type=int, default=12)
    parser.add_argument(
        "--no-allow-uneven-splits",
        dest="allow_uneven_splits",
        action="store_false",
        help="Reject candidate splits that would create a child below min_samples_split.",
    )
    parser.set_defaults(allow_uneven_splits=True)
    parser.add_argument(
        "--no-val-split",
        action="store_true",
        help=(
            "Skip the train/val split and train on the full INBOX_A pairs. "
            "Only meaningful with --dataset-split inbox-b-test."
        ),
    )

    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("inspect")
    subparsers.add_parser("extract")
    subparsers.add_parser(
        "llm-triage",
        help=(
            "Evaluate the pure LLM triage comparator with two-order YES logprob "
            "scoring. This command does not read or write the triage/feature caches."
        ),
    )
    subparsers.add_parser("train")
    sweep = subparsers.add_parser("sweep-hyperparams")
    sweep.add_argument(
        "--max-depths",
        default=None,
        help="Comma-separated max_depth values. Defaults to the global --max-depth value.",
    )
    sweep.add_argument(
        "--min-samples-splits",
        default=None,
        help="Comma-separated min_samples_split values. Defaults to global --min-samples-split.",
    )
    sweep.add_argument(
        "--min-split-scores",
        default=None,
        help="Comma-separated min_split_score values. Defaults to global --min-split-score.",
    )
    sweep.add_argument(
        "--noise-prior-ratios",
        default=None,
        help="Comma-separated noise_prior_ratio values. Defaults to global --noise-prior-ratio.",
    )
    sweep.add_argument(
        "--max-categories-for-splits",
        default=None,
        help="Comma-separated max_categories_for_split values. Defaults to global --max-categories-for-split.",
    )
    sweep.add_argument(
        "--allow-uneven-splits-values",
        default=None,
        help="Comma-separated true/false values. Defaults to global allow_uneven_splits.",
    )
    sweep.add_argument("--output", default="hyperparameter_sweep.jsonl")
    sweep.add_argument(
        "--sort-by",
        choices=("worst_val_accuracy", "worst_test_accuracy", "worst_train_accuracy"),
        default="worst_val_accuracy",
    )
    sweep.add_argument("--top-k", type=int, default=5)
    ablate = subparsers.add_parser("ablate-features")
    ablate.add_argument(
        "--output",
        default="ablate_features.json",
        help="JSON summary file (relative paths resolve under --cache-dir).",
    )
    ablate.add_argument(
        "--min-removal-test-delta",
        type=float,
        default=0.0,
        help=(
            "Minimum change in current worst test accuracy needed for a single-feature removal "
            "to be explored recursively. The default keeps removals that do not lower test score."
        ),
    )
    ablate.add_argument(
        "--max-ablation-states",
        type=int,
        default=None,
        help="Optional safety cap on recursively expanded feature subsets.",
    )
    ablate.add_argument(
        "--top-k-ablation-recommendations",
        type=int,
        default=10,
        help="Number of best removal combinations to include in the ablation summary.",
    )
    loo = subparsers.add_parser(
        "leave-one-out-sensitivity",
        aliases=["loo-sensitivity"],
        help="Run single-feature leave-one-out BDT sensitivity and print a LaTeX table.",
    )
    loo.add_argument(
        "--output",
        default="leave_one_out_sensitivity.tex",
        help="LaTeX table output file (relative paths resolve under --cache-dir). Use an empty string to only print.",
    )
    loo.add_argument(
        "--json-output",
        default=None,
        help="Optional JSON file for raw leave-one-out records (relative paths resolve under --cache-dir).",
    )
    loo.add_argument(
        "--sort-by",
        choices=("test_delta", "abs_test_delta", "train_delta", "abs_train_delta", "registry"),
        default="test_delta",
        help="Row order after the baseline row. The default puts the largest test-score drops first.",
    )
    loo.add_argument(
        "--score-digits",
        type=int,
        default=1,
        help="Number of decimal places for percentage scores and point deltas in the LaTeX table.",
    )
    loo.add_argument(
        "--caption",
        default="Leave-one-out sensitivity of the BDT feature set on PMR pairwise accuracy.",
        help="Optional LaTeX table caption. Use an empty string for only a tabular environment.",
    )
    loo.add_argument(
        "--label",
        default="tab:pmr-bdt-loo-sensitivity",
        help="Optional LaTeX label. Use an empty string to omit it.",
    )
    propose = subparsers.add_parser("propose")
    propose.add_argument("--auto-add", action="store_true")
    propose.add_argument("--min-proposal-leaf-error", type=float, default=0.5)
    propose.add_argument("--proposal-pair-limit", type=int, default=25)
    propose.add_argument("--proposal-temperature", type=float, default=0.0)
    propose.add_argument(
        "--accept-on-test-score",
        action="store_true",
        help=(
            "Accept the candidate feature when worst test accuracy improves instead of "
            "validation accuracy. Forces --no-val-split (val pairs are dropped and INBOX_A is "
            "used in full as training data). Requires --dataset-split inbox-b-test. Off by default."
        ),
    )
    build_tree = subparsers.add_parser(
        "build-tree",
        help="Build and plot a tree from the current features, filling any cache gaps from vLLM.",
    )
    build_tree.add_argument("--tree-plot-dir", default="tree_plots")
    build_tree.add_argument("--tree-plot-format", choices=("pdf", "png", "svg"), default="pdf")
    build_tree.add_argument("--tree-plot-max-depth", type=int, default=None)
    build_tree.add_argument("--no-tree-plots", action="store_true")

    rounds = subparsers.add_parser("run-rounds")
    rounds.add_argument(
        "--val-score-target",
        type=float,
        default=0.8,
        help="Stop once the selected validation/test accuracy reaches at least this value.",
    )
    rounds.add_argument(
        "--max-stale-rounds",
        type=int,
        default=1,
        help="Stop after this many rounds without an accepted proposal or pruning improvement.",
    )
    rounds.add_argument(
        "--max-rounds",
        "--rounds",
        dest="max_rounds",
        type=int,
        default=None,
        help="Optional safety cap. --rounds is kept as a deprecated alias.",
    )
    rounds.add_argument(
        "--max-proposal-attempts",
        type=int,
        default=5,
        help="Maximum feature proposals to test in a round before stopping.",
    )
    rounds.add_argument(
        "--min-proposal-leaf-error",
        type=float,
        default=0.5,
        help="Only propose from leaves with at least this much validation error mass.",
    )
    rounds.add_argument(
        "--proposal-pair-limit",
        type=int,
        default=8,
        help="Maximum representative same-leaf pairs to include in each proposal prompt.",
    )
    rounds.add_argument("--proposal-temperature", type=float, default=0.0)
    rounds.add_argument("--round-history", default="round_history.jsonl")
    rounds.add_argument("--round-summary", default="round_summary.json")
    rounds.add_argument("--tree-plot-dir", default="tree_plots")
    rounds.add_argument("--tree-plot-format", choices=("pdf", "png", "svg"), default="pdf")
    rounds.add_argument("--tree-plot-max-depth", type=int, default=None)
    rounds.add_argument("--no-tree-plots", action="store_true")
    rounds.add_argument(
        "--no-prune-features",
        dest="prune_features",
        action="store_false",
        help=(
            "Disable the default in-loop greedy removal pass that drops existing features "
            "when doing so improves the selected validation/test score."
        ),
    )
    rounds.set_defaults(prune_features=True)
    rounds.add_argument(
        "--accept-on-test-score",
        action="store_true",
        help=(
            "Accept proposals that improve worst test accuracy instead of validation accuracy, "
            "and compare --val-score-target against the test score. Forces --no-val-split (val "
            "pairs are dropped and INBOX_A is used in full as training data) and ranks proposal "
            "leaves by training error since val errors are unavailable. Requires --dataset-split "
            "inbox-b-test. Off by default."
        ),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "inspect":
        command_inspect(args)
    elif args.command == "extract":
        command_extract(args)
    elif args.command == "llm-triage":
        command_llm_triage(args)
    elif args.command == "train":
        command_train(args)
    elif args.command == "sweep-hyperparams":
        command_sweep_hyperparams(args)
    elif args.command == "ablate-features":
        command_ablate_features(args)
    elif args.command in {"leave-one-out-sensitivity", "loo-sensitivity"}:
        command_leave_one_out_sensitivity(args)
    elif args.command == "propose":
        command_propose(args)
    elif args.command == "build-tree":
        command_build_tree(args)
    elif args.command == "run-rounds":
        command_run_rounds(args)
    else:
        raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
