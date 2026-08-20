from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from hashlib import sha1
from typing import Any


class CorrectionKind(str, Enum):
    FACT = "fact"
    BEHAVIOR = "behavior"
    STYLE = "style"
    SAFETY = "safety"
    DOMAIN = "domain"
    UNKNOWN = "unknown"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class AlgorithmName(str, Enum):
    DATA_PREP = "data_prep"
    MEMORY_STORE = "memory_store"
    MEMORY_LEDGER = "memory_ledger"
    SERAC_LITE_MEMORY_EDIT = "serac_lite_memory_edit"
    ROME_EASYEDIT = "rome_easyedit"
    MEMIT_EASYEDIT = "memit_easyedit"
    LORA_SFT = "lora_sft"
    QLORA_SFT = "qlora_sft"
    SIMPO = "simpo"
    DPO = "dpo"
    KTO = "kto"
    RAG_CONTEXT_PATCH = "rag_context_patch"


class CorrectionScale(str, Enum):
    SMALL = "small"
    MIDDLE = "middle"
    MANY = "many"


class ControlMode(str, Enum):
    DATA_PREPARATION = "data_preparation"
    LEDGER_ONLY = "ledger_only"
    MEMORY_WINS = "memory_wins"
    STRICT_MEMORY_WINS = "strict_memory_wins"
    TRAIN_ADAPTER = "train_adapter"
    PREFERENCE_TUNE = "preference_tune"


DEFAULT_DISPLAY_NAMES = {
    AlgorithmName.DATA_PREP: "Data preparation",
    AlgorithmName.MEMORY_STORE: "Memory Store",
    AlgorithmName.MEMORY_LEDGER: "Memory Store",
    AlgorithmName.SERAC_LITE_MEMORY_EDIT: "Memory Store runtime patch (SERAC-lite)",
    AlgorithmName.ROME_EASYEDIT: "Weight edit (ROME export)",
    AlgorithmName.MEMIT_EASYEDIT: "Mass weight edit (MEMIT export)",
    AlgorithmName.LORA_SFT: "SFT (LoRA adapter)",
    AlgorithmName.QLORA_SFT: "SFT (QLoRA adapter)",
    AlgorithmName.SIMPO: "Preference tuning (SimPO)",
    AlgorithmName.DPO: "Preference tuning (DPO export)",
    AlgorithmName.KTO: "Preference tuning (KTO export)",
    AlgorithmName.RAG_CONTEXT_PATCH: "Context patch",
}


DEFAULT_TRAINING_OBJECTIVES = {
    AlgorithmName.LORA_SFT: "sft",
    AlgorithmName.QLORA_SFT: "sft",
    AlgorithmName.SIMPO: "preference_tuning",
    AlgorithmName.DPO: "preference_tuning",
    AlgorithmName.KTO: "preference_tuning",
}


DEFAULT_IMPLEMENTATIONS = {
    AlgorithmName.DATA_PREP: "dataset_preparation",
    AlgorithmName.LORA_SFT: "lora_adapter",
    AlgorithmName.QLORA_SFT: "qlora_adapter",
    AlgorithmName.SIMPO: "simpo_lora_adapter",
    AlgorithmName.DPO: "dpo_export",
    AlgorithmName.KTO: "kto_export",
    AlgorithmName.MEMORY_STORE: "memory_store_runtime",
    AlgorithmName.MEMORY_LEDGER: "external_memory_ledger",
    AlgorithmName.SERAC_LITE_MEMORY_EDIT: "external_memory_patch",
    AlgorithmName.RAG_CONTEXT_PATCH: "context_patch",
    AlgorithmName.ROME_EASYEDIT: "easyedit_export",
    AlgorithmName.MEMIT_EASYEDIT: "easyedit_export",
}


def _stable_id(prompt: str, desired: str | None) -> str:
    digest = sha1(f"{prompt}\n{desired or ''}".encode("utf-8")).hexdigest()
    return f"corr-{digest[:12]}"


def _coerce_enum(enum_cls: type[Enum], value: Any, default: Enum) -> Enum:
    if value is None:
        return default
    if isinstance(value, enum_cls):
        return value
    try:
        return enum_cls(str(value).lower())
    except ValueError:
        return default


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)]


@dataclass(frozen=True)
class CorrectionRequest:
    prompt: str
    id: str | None = None
    kind: CorrectionKind = CorrectionKind.UNKNOWN
    target_output: str | None = None
    bad_output: str | None = None
    chosen: str | None = None
    rejected: str | None = None
    scope: str = "single"
    evidence: str | None = None
    tags: list[str] = field(default_factory=list)
    risk_level: RiskLevel = RiskLevel.LOW
    paraphrases: list[str] = field(default_factory=list)
    locality_prompts: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "kind",
            _coerce_enum(CorrectionKind, self.kind, CorrectionKind.UNKNOWN),
        )
        object.__setattr__(
            self,
            "risk_level",
            _coerce_enum(RiskLevel, self.risk_level, RiskLevel.LOW),
        )
        object.__setattr__(self, "tags", _as_str_list(self.tags))
        object.__setattr__(self, "paraphrases", _as_str_list(self.paraphrases))
        object.__setattr__(self, "locality_prompts", _as_str_list(self.locality_prompts))
        desired = self.desired_output
        if not self.id:
            object.__setattr__(self, "id", _stable_id(self.prompt, desired))

    @property
    def desired_output(self) -> str | None:
        return self.chosen or self.target_output

    @property
    def undesired_output(self) -> str | None:
        return self.rejected or self.bad_output

    @property
    def has_preference_pair(self) -> bool:
        explicit_pair = bool(self.chosen and self.rejected)
        synthetic_behavior_pair = bool(self.is_behavioral and self.target_output and self.bad_output)
        return bool(self.prompt and (explicit_pair or synthetic_behavior_pair))

    @property
    def is_behavioral(self) -> bool:
        explicit_preference_data = bool(self.chosen and self.rejected)
        return explicit_preference_data or self.kind in {
            CorrectionKind.BEHAVIOR,
            CorrectionKind.STYLE,
            CorrectionKind.SAFETY,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CorrectionRequest":
        raw_kind = data.get("kind", data.get("type"))
        raw_risk = data.get("risk_level", data.get("risk", "low"))
        return cls(
            id=data.get("id"),
            prompt=str(data["prompt"]),
            kind=_coerce_enum(CorrectionKind, raw_kind, CorrectionKind.UNKNOWN),
            target_output=data.get("target_output", data.get("target")),
            bad_output=data.get("bad_output", data.get("bad")),
            chosen=data.get("chosen", data.get("preferred")),
            rejected=data.get("rejected", data.get("dispreferred")),
            scope=str(data.get("scope", "single")),
            evidence=data.get("evidence"),
            tags=_as_str_list(data.get("tags")),
            risk_level=_coerce_enum(RiskLevel, raw_risk, RiskLevel.LOW),
            paraphrases=_as_str_list(data.get("paraphrases")),
            locality_prompts=_as_str_list(data.get("locality_prompts")),
            metadata=dict(data.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["kind"] = self.kind.value
        data["risk_level"] = self.risk_level.value
        return data


@dataclass(frozen=True)
class BatchStats:
    total: int
    fact_count: int
    behavior_count: int
    domain_count: int
    preference_pairs: int
    target_pairs: int
    high_risk_count: int
    broad_scope_count: int
    conflict_hint_count: int
    fact_conflict_hint_count: int

    @classmethod
    def from_requests(cls, requests: list[CorrectionRequest]) -> "BatchStats":
        return cls(
            total=len(requests),
            fact_count=sum(item.kind == CorrectionKind.FACT for item in requests),
            behavior_count=sum(item.is_behavioral for item in requests),
            domain_count=sum(item.kind == CorrectionKind.DOMAIN for item in requests),
            preference_pairs=sum(item.has_preference_pair for item in requests),
            target_pairs=sum(bool(item.desired_output) for item in requests),
            high_risk_count=sum(item.risk_level == RiskLevel.HIGH for item in requests),
            broad_scope_count=sum(item.scope in {"broad", "domain", "global"} for item in requests),
            conflict_hint_count=sum(bool(item.bad_output or item.rejected) for item in requests),
            fact_conflict_hint_count=sum(item.kind == CorrectionKind.FACT and bool(item.bad_output) for item in requests),
        )

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class AlgorithmPlan:
    algorithm: AlgorithmName
    reason: str
    confidence: float
    batch_size: int
    requires_training: bool
    requires_model_weights: bool
    scale: CorrectionScale = CorrectionScale.MIDDLE
    control_mode: ControlMode = ControlMode.LEDGER_ONLY
    requires_verifier: bool = False
    display_name: str | None = None
    training_objective: str | None = None
    implementation: str | None = None
    fallback: AlgorithmName | None = None
    candidates: list[AlgorithmName] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    promotion_rule: str | None = None
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["algorithm"] = self.algorithm.value
        data["display_name"] = self.display_name or DEFAULT_DISPLAY_NAMES.get(self.algorithm, self.algorithm.value)
        data["training_objective"] = self.training_objective or DEFAULT_TRAINING_OBJECTIVES.get(self.algorithm)
        data["implementation"] = self.implementation or DEFAULT_IMPLEMENTATIONS.get(self.algorithm)
        data["scale"] = self.scale.value
        data["control_mode"] = self.control_mode.value
        data["fallback"] = self.fallback.value if self.fallback else None
        data["candidates"] = [item.value for item in self.candidates]
        return data
