"""Model and speculative drafter catalog backed by Unsloth GGUF checkpoints."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class DrafterSpec:
    """Configuration for a speculative decoding drafter (DSpark, DFlash, or MTP)."""

    method: str  # "dspark", "dflash", "mtp"
    spec_type: str  # "draft-dspark", "draft-dflash", "draft-dflash2", "draft-mtp"
    hf_repo: str
    files_by_quant: Dict[str, str]
    default_quant: str
    default_n_max: int
    default_p_min: float = 0.0
    default_sampling: str = "greedy"
    requires_same_device: bool = True
    vision_warning: Optional[str] = None
    compatibility_note: Optional[str] = None
    fallback_spec_type: Optional[str] = None

    def resolve_filename(self, quant: Optional[str] = None) -> str:
        """Return the GGUF filename for the requested drafter quantization."""
        q = (quant or self.default_quant).strip()
        if q in self.files_by_quant:
            return self.files_by_quant[q]
        for key, fn in self.files_by_quant.items():
            if key.lower() == q.lower():
                return fn
        valid = ", ".join(self.files_by_quant.keys())
        raise ValueError(
            f"Unknown drafter quant {q!r} for {self.hf_repo}. Available: {valid}"
        )


@dataclass(frozen=True)
class TargetModelSpec:
    """Configuration for a target open-source model packaged by Unsloth."""

    key: str
    aliases: Tuple[str, ...]
    display_name: str
    hf_repo: str
    file_prefix: str
    default_quant: str
    available_quants: Tuple[str, ...]
    mmproj_file: str
    default_ctx_size: int = 65536
    extra_llama_args: Tuple[str, ...] = ()
    drafters: Dict[str, DrafterSpec] = field(default_factory=dict)

    def resolve_filename(self, quant: Optional[str] = None) -> str:
        """Return the target GGUF filename for a given quantization preset."""
        q = (quant or self.default_quant).strip()
        if q.endswith(".gguf"):
            return q
        return f"{self.file_prefix}-{q}.gguf"


MODELS: Dict[str, TargetModelSpec] = {
    "qwen27b": TargetModelSpec(
        key="qwen27b",
        aliases=("qwen", "qwen-27b", "qwen3.8", "qwen3.8-27b", "qwen38-27b"),
        display_name="Qwen 3.8 27B",
        hf_repo="unsloth/Qwen3.8-27B-GGUF",
        file_prefix="Qwen3.8-27B",
        default_quant="UD-Q4_K_XL",
        available_quants=(
            "UD-Q4_K_XL",
            "UD-Q4_K_M",
            "UD-Q5_K_XL",
            "UD-Q6_K_XL",
            "UD-Q8_K_XL",
            "UD-IQ3_XXS",
            "UD-Q2_K_XL",
            "Q4_0",
            "Q8_0",
        ),
        mmproj_file="mmproj-F16.gguf",
        default_ctx_size=65536,
        drafters={
            "dspark": DrafterSpec(
                method="dspark",
                spec_type="draft-dspark",
                hf_repo="erlidev/Qwen3.8-27B-DSpark-GGUF",
                files_by_quant={
                    "Q8_0": "Qwen3.8-27B-DSpark-Q8_0.gguf",
                    "BF16": "Qwen3.8-27B-DSpark-BF16.gguf",
                },
                default_quant="Q8_0",
                default_n_max=7,
                default_p_min=0.0,
                default_sampling="probabilistic",
                vision_warning=(
                    "Qwen 3.8 27B uses M-RoPE for images; if an external DSpark GGUF "
                    "lacks rope_sections, image OCR may reject M-RoPE jumps. Use --no-vision "
                    "for text-only grading (`bench.py --transcripts-from ...`)."
                ),
            ),
            "dflash": DrafterSpec(
                method="dflash",
                spec_type="draft-dflash2",
                hf_repo="z-lab/Qwen3.8-27B-DFlash2-GGUF",
                files_by_quant={
                    "Q8_0": "Qwen3.8-27B-DFlash2-Q8_0.gguf",
                    "Q4_K_M": "Qwen3.8-27B-DFlash2-Q4_K_M.gguf",
                    "BF16": "Qwen3.8-27B-DFlash2-BF16.gguf",
                },
                default_quant="Q8_0",
                default_n_max=7,
                default_p_min=0.0,
                default_sampling="greedy",
                vision_warning=(
                    "Unsloth/llama.cpp notes DFlash drafters without M-RoPE sections cannot "
                    "carry past image inputs on M-RoPE targets like Qwen 3.8 27B. Use "
                    "--no-vision for text-only grading (`bench.py --transcripts-from ...`)."
                ),
            ),
            "mtp": DrafterSpec(
                method="mtp",
                spec_type="draft-mtp",
                hf_repo="unsloth/Qwen3.8-27B-GGUF",
                files_by_quant={"Q4_0": "MTP/mtp-Qwen3.8-27B-Q4_0.gguf"},
                default_quant="Q4_0",
                default_n_max=3,
                default_p_min=0.0,
                default_sampling="probabilistic",
            ),
        },
    ),
    "inkling2": TargetModelSpec(
        key="inkling2",
        aliases=("inkling", "inkling-2-mini", "inkling2-mini", "inkling-2"),
        display_name="Inkling 2 Mini",
        hf_repo="unsloth/Inkling-2-Mini-GGUF",
        file_prefix="Inkling-2-Mini",
        default_quant="UD-Q4_K_XL",
        available_quants=(
            "UD-Q4_K_XL",
            "UD-Q4_K_M",
            "UD-IQ4_XS",
            "UD-Q3_K_XL",
            "UD-Q8_K_XL",
            "UD-Q2_K_XL",
        ),
        mmproj_file="mmproj-F16.gguf",
        default_ctx_size=65536,
        drafters={
            "dspark": DrafterSpec(
                method="dspark",
                spec_type="draft-dspark",
                hf_repo="unsloth/Inkling-2-Mini-GGUF",
                files_by_quant={
                    "Q8_0": "dspark-Inkling-2-Mini-Q8_0.gguf",
                    "BF16": "dspark/dspark-Inkling-2-Mini-BF16.gguf",
                },
                default_quant="Q8_0",
                default_n_max=3,
                default_p_min=0.0,
                default_sampling="probabilistic",
                compatibility_note=(
                    "Uses Unsloth's f_rnn DSpark format (paired with Unsloth's llama.cpp "
                    "prebuilt). Block size is 8 (n_max clamped to 7); do not pass -devd."
                ),
            ),
            "dflash": DrafterSpec(
                method="dflash",
                spec_type="draft-dflash2",
                hf_repo="maternion/Inkling-2-Mini-DFlash2-GGUF",
                files_by_quant={
                    "Q8_0": "Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf",
                    "Q6_K": "Inkling-2-Mini-DFlash2-Draft-Q6_K.gguf",
                    "Q5_K_M": "Inkling-2-Mini-DFlash2-Draft-Q5_K_M.gguf",
                    "Q4_K_M": "Inkling-2-Mini-DFlash2-Draft-Q4_K_M.gguf",
                    "BF16": "Inkling-2-Mini-DFlash2-Draft-BF16.gguf",
                },
                default_quant="Q8_0",
                default_n_max=7,
                default_p_min=0.0,
                default_sampling="greedy",
                compatibility_note=(
                    "Uses unpadded 200,058 vocab + token_embd_norm.weight (supported by "
                    "Unsloth llama.cpp b13042+)."
                ),
            ),
        },
    ),
    "gemma4-12b": TargetModelSpec(
        key="gemma4-12b",
        aliases=("gemma4", "gemma-4", "gemma-4-12b", "gemma4-12b-it", "gemma-4-12b-it"),
        display_name="Gemma 4 12B IT",
        hf_repo="unsloth/gemma-4-12b-it-GGUF",
        file_prefix="gemma-4-12b-it",
        default_quant="UD-Q4_K_XL",
        available_quants=(
            "UD-Q4_K_XL",
            "Q4_K_M",
            "UD-Q5_K_XL",
            "UD-Q6_K_XL",
            "UD-Q8_K_XL",
            "Q8_0",
            "BF16",
        ),
        mmproj_file="mmproj-F16.gguf",
        default_ctx_size=65536,
        # Default 280 image tokens is too low-res for handwritten quiz scans and causes OCR loops.
        extra_llama_args=("--image-max-tokens", "1120"),
        drafters={
            "dspark": DrafterSpec(
                method="dspark",
                spec_type="draft-dspark",
                hf_repo="williamliao/dspark_gemma4_12b-GGUF",
                files_by_quant={
                    "Q8_0": "gemma4_12b-DSpark-Q8_0.gguf",
                    "Q6_K": "gemma4_12b-DSpark-Q6_K.gguf",
                    "Q5_K_M": "gemma4_12b-DSpark-Q5_K_M.gguf",
                    "Q4_K_M": "gemma4_12b-DSpark-Q4_K_M.gguf",
                    "IQ4_XS": "gemma4_12b-DSpark-IQ4_XS.gguf",
                    "BF16": "gemma4_12b-DSpark.gguf",
                },
                default_quant="Q8_0",
                default_n_max=7,
                default_p_min=0.0,
                default_sampling="greedy",
                fallback_spec_type="draft-dflash",
                compatibility_note=(
                    "Public GGUF conversion of deepseek-ai/dspark_gemma4_12b_block7 in "
                    "williamliao/dspark_gemma4_12b-GGUF stores the DFlash backbone without "
                    "markov_w1/conf_proj tensors (upstream Gemma4DSparkModel rejects "
                    "final_logit_softcapping=30.0). If markov_w1 is absent in GGUF headers, "
                    "unsloth-mtp auto-selects --spec-type draft-dflash unless a full Markov "
                    "GGUF is supplied via --draft-file."
                ),
            ),
            "dflash": DrafterSpec(
                method="dflash",
                spec_type="draft-dflash",
                hf_repo="williamliao/gemma-4-12B-it-DFlash-GGUF",
                files_by_quant={
                    "Q8_0": "gemma-4-12B-it-DFlash-Q8_0.gguf",
                    "Q6_K": "gemma-4-12B-it-DFlash-Q6_K.gguf",
                    "Q5_K_M": "gemma-4-12B-it-DFlash-Q5_K_M.gguf",
                    "Q4_K_M": "gemma-4-12B-it-DFlash-Q4_K_M.gguf",
                    "IQ4_XS": "gemma-4-12B-it-DFlash-IQ4_XS.gguf",
                    "F16": "gemma-4-12B-it-DFlash-F16.gguf",
                },
                default_quant="Q8_0",
                default_n_max=4,
                default_p_min=0.0,
                default_sampling="greedy",
            ),
            "mtp": DrafterSpec(
                method="mtp",
                spec_type="draft-mtp",
                hf_repo="unsloth/gemma-4-12b-it-GGUF",
                files_by_quant={
                    "Q8_0": "MTP/mtp-gemma-4-12b-it-Q8_0.gguf",
                    "F16": "MTP/mtp-gemma-4-12b-it-F16.gguf",
                    "BF16": "MTP/mtp-gemma-4-12b-it-BF16.gguf",
                },
                default_quant="Q8_0",
                default_n_max=4,
                default_p_min=0.0,
                default_sampling="greedy",
            ),
        },
    ),
}

_ALIAS_MAP: Dict[str, str] = {}
for _key, _spec in MODELS.items():
    _ALIAS_MAP[_key.lower()] = _key
    for _alias in _spec.aliases:
        _ALIAS_MAP[_alias.lower()] = _key


VALID_MTP_METHODS = ("dspark", "dflash", "mtp", "none")


def normalize_method(method: str) -> str:
    """Normalize user-provided MTP/speculative method names."""
    m = method.strip().lower()
    aliases = {
        "dspark": "dspark",
        "draft-dspark": "dspark",
        "dflash": "dflash",
        "dflash2": "dflash",
        "draft-dflash": "dflash",
        "draft-dflash2": "dflash",
        "mtp": "mtp",
        "draft-mtp": "mtp",
        "none": "none",
        "off": "none",
    }
    if m not in aliases:
        raise ValueError(
            f"Unsupported MTP implementation {method!r}. Choose one of: {', '.join(VALID_MTP_METHODS)}"
        )
    return aliases[m]


def resolve_model(name: str) -> TargetModelSpec:
    """Resolve a canonical model key or alias to a TargetModelSpec."""
    key = _ALIAS_MAP.get(name.strip().lower())
    if not key:
        known = ", ".join(MODELS.keys())
        raise ValueError(f"Unknown model {name!r}. Supported models: {known}")
    return MODELS[key]


def resolve_drafter(model: TargetModelSpec, method: str) -> Optional[DrafterSpec]:
    """Return the DrafterSpec for (model, method), or None when method == 'none'."""
    norm = normalize_method(method)
    if norm == "none":
        return None
    if norm not in model.drafters:
        avail = ", ".join(model.drafters.keys())
        raise ValueError(
            f"Model {model.key!r} does not ship a {norm!r} drafter. Available for {model.key}: {avail}, none"
        )
    return model.drafters[norm]
