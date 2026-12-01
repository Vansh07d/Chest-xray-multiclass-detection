"""Typed configuration: YAML -> dataclasses, with `--set a.b=c` style overrides."""
from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional

import yaml


@dataclass
class Paths:
    nih_root: str = "data/nih"
    chexpert_root: Optional[str] = None
    mimic_root: Optional[str] = None
    work_dir: str = "./work"


@dataclass
class CacheCfg:
    enabled: bool = False
    size: int = 256


@dataclass
class DataCfg:
    classes: List[str] = field(default_factory=lambda: [
        "Atelectasis", "Cardiomegaly", "Effusion", "Pneumonia", "Pneumothorax", "Consolidation", "Edema"])
    image_size: int = 224
    val_fraction: float = 0.10
    split_seed: int = 42
    on_patient_overlap: str = "drop"
    num_workers: int = 4
    max_images: Optional[int] = None
    cache: CacheCfg = field(default_factory=CacheCfg)


@dataclass
class ModelCfg:
    backbone: str = "densenet121"
    pretrained: bool = True
    dropout: float = 0.0


@dataclass
class AugmentCfg:
    rotation_deg: float = 10
    translate: float = 0.05
    scale: List[float] = field(default_factory=lambda: [0.95, 1.05])
    brightness: float = 0.1
    contrast: float = 0.1


@dataclass
class TrainCfg:
    loss: str = "weighted_bce"
    focal_alpha: Optional[float] = 0.25
    focal_gamma: float = 2.0
    max_pos_weight: Optional[float] = None
    batch_size: int = 32
    head_epochs: int = 2
    finetune_epochs: int = 20
    lr_head: float = 1e-3
    lr_finetune: float = 1e-4
    weight_decay: float = 0.0
    scheduler: str = "plateau"
    plateau_factor: float = 0.1
    plateau_patience: int = 1
    early_stopping_patience: int = 4
    amp: bool = True
    grad_clip: Optional[float] = 1.0
    seed: int = 0
    deterministic: bool = False
    tensorboard: bool = False
    augment: AugmentCfg = field(default_factory=AugmentCfg)


@dataclass
class EvalCfg:
    threshold_strategy: str = "youden"
    n_bootstrap: int = 1000
    ci: float = 0.95
    batch_size: int = 64


@dataclass
class GradcamCfg:
    min_dev_images: int = 30
    dev_fraction_fallback: float = 0.3
    thresholds: List[float] = field(default_factory=lambda: [0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    box_mode: str = "all"
    min_component_frac: float = 0.002
    grid: int = 256
    pointing_tolerance_px: int = 0
    iou_hit_thresholds: List[float] = field(default_factory=lambda: [0.1, 0.3, 0.5])
    randomization: List[str] = field(default_factory=lambda: ["head", "full"])
    n_examples: int = 12


@dataclass
class ExternalCfg:
    chexpert_csvs: List[str] = field(default_factory=lambda: ["valid.csv"])
    uncertain_policy: str = "zeros"
    frontal_only: bool = True
    max_images: Optional[int] = None
    mimic_split: str = "test"


@dataclass
class ExperimentsCfg:
    seeds: List[int] = field(default_factory=lambda: [0])
    backbones: List[str] = field(default_factory=lambda: ["densenet121", "efficientnet_b0", "convnext_tiny"])
    losses: List[str] = field(default_factory=lambda: ["bce", "weighted_bce", "focal"])
    loss_ablation_backbone: str = "densenet121"
    include_scratch_baseline: bool = True
    include_vit: bool = False


@dataclass
class Config:
    paths: Paths = field(default_factory=Paths)
    data: DataCfg = field(default_factory=DataCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    gradcam: GradcamCfg = field(default_factory=GradcamCfg)
    external: ExternalCfg = field(default_factory=ExternalCfg)
    experiments: ExperimentsCfg = field(default_factory=ExperimentsCfg)

    # ---- helpers -----------------------------------------------------------------------------
    @property
    def num_classes(self) -> int:
        return len(self.data.classes)

    @property
    def work(self) -> Path:
        return Path(self.paths.work_dir)

    @property
    def splits_dir(self) -> Path:
        return self.work / "splits"

    @property
    def runs_dir(self) -> Path:
        return self.work / "runs"

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _build(cls, d: Any):
    """Recursively build dataclass `cls` from dict `d`; unknown keys raise (typos are bugs)."""
    if d is None:
        return cls()
    names = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(d) - set(names)
    if unknown:
        raise KeyError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for k, v in d.items():
        ftype = cls.__dataclass_fields__[k].type
        sub = _resolve_dc(ftype)
        kwargs[k] = _build(sub, v) if sub is not None and isinstance(v, dict) else v
    return cls(**kwargs)


def _resolve_dc(ftype):
    if isinstance(ftype, str):
        ftype = globals().get(ftype)
    return ftype if dataclasses.is_dataclass(ftype) else None


def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def apply_overrides(d: dict, overrides: Optional[List[str]]) -> dict:
    d = copy.deepcopy(d)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like a.b=value, got '{item}'")
        key, raw = item.split("=", 1)
        parts = key.strip().split(".")
        cur = d
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = yaml.safe_load(raw)
    return d


def validate(cfg: Config) -> Config:
    if cfg.model.backbone not in {"densenet121", "efficientnet_b0", "convnext_tiny", "vit_b_16"}:
        raise ValueError(f"Unsupported backbone: {cfg.model.backbone}")
    if cfg.train.loss not in {"bce", "weighted_bce", "focal"}:
        raise ValueError(f"Unsupported loss: {cfg.train.loss}")
    if cfg.train.scheduler not in {"plateau", "cosine", "none"}:
        raise ValueError(f"Unsupported scheduler: {cfg.train.scheduler}")
    if cfg.eval.threshold_strategy not in {"youden", "f1"}:
        raise ValueError("eval.threshold_strategy must be youden or f1")
    if cfg.external.uncertain_policy not in {"zeros", "ones", "ignore"}:
        raise ValueError("external.uncertain_policy must be zeros, ones or ignore")
    if cfg.data.on_patient_overlap not in {"drop", "error"}:
        raise ValueError("data.on_patient_overlap must be drop or error")
    if cfg.gradcam.box_mode not in {"all", "largest"}:
        raise ValueError("gradcam.box_mode must be all or largest")
    if cfg.model.backbone == "vit_b_16" and cfg.data.image_size != 224:
        raise ValueError("vit_b_16 requires data.image_size=224")
    if cfg.data.cache.enabled and cfg.data.cache.size < cfg.data.image_size:
        raise ValueError("data.cache.size must be >= data.image_size")
    if not 0 < cfg.data.val_fraction < 0.5:
        raise ValueError("data.val_fraction must be in (0, 0.5)")
    return cfg


def load_config(path: Optional[str] = None, overrides: Optional[List[str]] = None) -> Config:
    raw: dict = {}
    if path:
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
    raw = apply_overrides(raw, overrides)
    return validate(_build(Config, raw))


def config_from_dict(d: dict) -> Config:
    return validate(_build(Config, d))
