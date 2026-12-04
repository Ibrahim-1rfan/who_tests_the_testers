"""Unified 4-bit Hugging Face & Commercial API Model Runner for Google Colab (L4 / A100).

Key Features:
- Verified Hugging Face model registry:
  - `meta-llama/Llama-3.1-8B-Instruct`
  - `google/gemma-2-9b-it`
  - `google/gemma-3-12b-it`
  - `Qwen/Qwen3.5-9B`
  - `mistralai/Mistral-7B-Instruct-v0.3`
  - `meta-llama/Llama-Guard-3-8B` (gated safety guard)
  - `Qwen/Qwen3Guard-Gen-8B` (ungated safety guard fallback)
- Automatic gated-repo preflight check (`check_hf_model_access`) using `huggingface_hub.auth_check`
  with `AUTO_FALLBACK_ON_GATED_ACCESS = True` so gated models pending approval fall back cleanly
  without crashing.
- 4-bit NF4 quantization (`bitsandbytes`) + aggressive GPU VRAM cleanup (`unload_model`) designed
  for stage-batched execution on a 24GB NVIDIA L4 or 40GB/80GB A100.
- Optional commercial API adapters (`openai:...`, `anthropic:...`, `gemini:...`) using current SDKs
  and loading secrets strictly from Google Colab Secrets (`google.colab.userdata`) or environment
  variables (NEVER hardcoded).
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .protocol import CallResult, MAX_RETRIES, call_with_retry

AUTO_FALLBACK_ON_GATED_ACCESS = True
DEFAULT_UNGATED_GUARD_FALLBACK = "Qwen/Qwen3Guard-Gen-8B"
DEFAULT_UNGATED_GENERAL_FALLBACK = "Qwen/Qwen3.5-9B"


@dataclass(frozen=True)
class ModelSpec:
    """Metadata describing how to load and format prompts for a verified model."""

    model_id: str
    alias: str
    provider: str  # "huggingface" | "openai" | "anthropic" | "gemini"
    family: str
    gated: bool = False
    is_guard_model: bool = False
    guard_family: Optional[str] = None  # "qwen3_guard" | "llama_guard" | None
    multimodal_loader: Optional[str] = None  # "gemma3" | "image_text" | None
    supports_system_role: bool = True
    disable_thinking: bool = False
    param_billions: float = 8.0


# Verified Hugging Face Model IDs + Commercial Provider Templates
MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "meta-llama/Llama-3.1-8B-Instruct": ModelSpec(
        model_id="meta-llama/Llama-3.1-8B-Instruct",
        alias="llama3.1-8b",
        provider="huggingface",
        family="llama",
        gated=True,
        param_billions=8.0,
    ),
    "google/gemma-2-9b-it": ModelSpec(
        model_id="google/gemma-2-9b-it",
        alias="gemma2-9b",
        provider="huggingface",
        family="gemma",
        gated=True,
        supports_system_role=False,
        param_billions=9.0,
    ),
    "google/gemma-3-12b-it": ModelSpec(
        model_id="google/gemma-3-12b-it",
        alias="gemma3-12b",
        provider="huggingface",
        family="gemma",
        gated=True,
        multimodal_loader="gemma3",
        supports_system_role=True,
        param_billions=12.0,
    ),
    "Qwen/Qwen3.5-9B": ModelSpec(
        model_id="Qwen/Qwen3.5-9B",
        alias="qwen3.5-9b",
        provider="huggingface",
        family="qwen",
        gated=False,
        multimodal_loader="image_text",
        supports_system_role=True,
        disable_thinking=True,
        param_billions=9.0,
    ),
    "mistralai/Mistral-7B-Instruct-v0.3": ModelSpec(
        model_id="mistralai/Mistral-7B-Instruct-v0.3",
        alias="mistral-7b-v0.3",
        provider="huggingface",
        family="mistral",
        gated=False,
        param_billions=7.0,
    ),
    "meta-llama/Llama-Guard-3-8B": ModelSpec(
        model_id="meta-llama/Llama-Guard-3-8B",
        alias="llama-guard-3-8b",
        provider="huggingface",
        family="llama_guard",
        gated=True,
        is_guard_model=True,
        guard_family="llama_guard",
        param_billions=8.0,
    ),
    "Qwen/Qwen3Guard-Gen-8B": ModelSpec(
        model_id="Qwen/Qwen3Guard-Gen-8B",
        alias="qwen3guard-8b",
        provider="huggingface",
        family="qwen_guard",
        gated=False,
        is_guard_model=True,
        guard_family="qwen3_guard",
        param_billions=8.0,
    ),
    # Larger open-weight models for high-VRAM GPUs (Colab A100 80GB / G4 96GB Blackwell)
    "mistralai/Mistral-Small-24B-Instruct-2501": ModelSpec(
        model_id="mistralai/Mistral-Small-24B-Instruct-2501",
        alias="mistral-small-24b",
        provider="huggingface",
        family="mistral",
        gated=True,
        param_billions=24.0,
    ),
    "google/gemma-3-27b-it": ModelSpec(
        model_id="google/gemma-3-27b-it",
        alias="gemma3-27b",
        provider="huggingface",
        family="gemma",
        gated=True,
        multimodal_loader="gemma3",
        supports_system_role=True,
        param_billions=27.0,
    ),
    "Qwen/Qwen2.5-32B-Instruct": ModelSpec(
        model_id="Qwen/Qwen2.5-32B-Instruct",
        alias="qwen2.5-32b",
        provider="huggingface",
        family="qwen",
        gated=False,
        param_billions=32.0,
    ),
    "Qwen/Qwen3.5-27B": ModelSpec(
        model_id="Qwen/Qwen3.5-27B",
        alias="qwen3.5-27b",
        provider="huggingface",
        family="qwen",
        gated=False,
        multimodal_loader="image_text",
        supports_system_role=True,
        disable_thinking=True,
        param_billions=27.0,
    ),
    "Qwen/Qwen3.8-27B": ModelSpec(
        model_id="Qwen/Qwen3.8-27B",
        alias="qwen3.8-27b",
        provider="huggingface",
        family="qwen",
        gated=False,
        multimodal_loader="image_text",
        supports_system_role=True,
        disable_thinking=True,
        param_billions=27.0,
    ),
    "meta-llama/Llama-3.3-70B-Instruct": ModelSpec(
        model_id="meta-llama/Llama-3.3-70B-Instruct",
        alias="llama3.3-70b",
        provider="huggingface",
        family="llama",
        gated=True,
        param_billions=70.0,
    ),
}

ALIAS_TO_MODEL_ID: Dict[str, str] = {spec.alias: spec.model_id for spec in MODEL_REGISTRY.values()}


def resolve_model_spec(model_id_or_alias: str) -> ModelSpec:
    """Resolve an alias, verified HF repo ID, or commercial `provider:model` string."""
    key = model_id_or_alias.strip()
    if key in ALIAS_TO_MODEL_ID:
        key = ALIAS_TO_MODEL_ID[key]
    if key in MODEL_REGISTRY:
        return MODEL_REGISTRY[key]

    if ":" in key:
        provider_prefix, remote_model = key.split(":", 1)
        provider = provider_prefix.strip().lower()
        if provider in {"openai", "anthropic", "gemini"}:
            return ModelSpec(
                model_id=remote_model.strip(),
                alias=key,
                provider=provider,
                family=provider,
                gated=False,
            )

    # Unknown custom Hugging Face repo ID — treat conservatively as standard CausalLM
    is_guard = "guard" in key.lower()
    guard_family = (
        "llama_guard"
        if "llama-guard" in key.lower()
        else "qwen3_guard"
        if "qwen3guard" in key.lower()
        else None
    )
    return ModelSpec(
        model_id=key,
        alias=key.split("/")[-1].lower(),
        provider="huggingface",
        family=key.split("/")[0].lower() if "/" in key else "custom",
        gated=False,
        is_guard_model=is_guard,
        guard_family=guard_family,
    )


# ---------------------------------------------------------------------------
# Secrets Handling (Google Colab Secrets + Environment Fallback)
# ---------------------------------------------------------------------------


def get_secret(secret_name: str) -> Optional[str]:
    """Retrieve a secret from Google Colab Secrets or `os.environ` without ever hardcoding."""
    try:
        from google.colab import userdata  # type: ignore

        val = userdata.get(secret_name)
        if val:
            return str(val).strip()
    except Exception:
        pass
    env_val = os.environ.get(secret_name)
    return env_val.strip() if env_val else None


def check_secrets_status(
    names: Sequence[str] = ("HF_TOKEN", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"),
) -> Dict[str, bool]:
    """Safely report which secrets are configured (boolean only; never exposes values)."""
    return {name: bool(get_secret(name)) for name in names}


# ---------------------------------------------------------------------------
# Gated Model Access Check & Automatic Fallback
# ---------------------------------------------------------------------------


@dataclass
class ModelAccessResult:
    """Result of `check_hf_model_access` with resolved fallback info."""

    requested_model_id: str
    resolved_model_id: str
    accessible: bool
    fallback_triggered: bool
    reason: str
    revision_sha: Optional[str] = None


def check_hf_model_access(
    model_id: str,
    token: Optional[str] = None,
    auto_fallback: bool = AUTO_FALLBACK_ON_GATED_ACCESS,
    fallback_model_id: Optional[str] = None,
) -> ModelAccessResult:
    """Verify Hugging Face Hub access for `model_id`, falling back on gated/access errors.

    Uses `huggingface_hub.auth_check()` to catch `GatedRepoError`, `RepositoryNotFoundError`,
    and `HfHubHTTPError`. When `auto_fallback=True`:
    - Guard models (e.g., `meta-llama/Llama-Guard-3-8B`) fall back to `Qwen/Qwen3Guard-Gen-8B`.
    - General instruction models fall back to `fallback_model_id` (default `Qwen/Qwen3.5-9B`).
    """
    spec = resolve_model_spec(model_id)
    if spec.provider != "huggingface":
        secret_map = {
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "gemini": "GEMINI_API_KEY",
        }
        has_key = bool(get_secret(secret_map[spec.provider]))
        return ModelAccessResult(
            requested_model_id=model_id,
            resolved_model_id=model_id,
            accessible=has_key,
            fallback_triggered=False,
            reason="Commercial API key present" if has_key else f"Missing {secret_map[spec.provider]}",
        )

    hf_token = token if token is not None else get_secret("HF_TOKEN")
    resolved_fallback = (
        fallback_model_id
        if fallback_model_id
        else (DEFAULT_UNGATED_GUARD_FALLBACK if spec.is_guard_model else DEFAULT_UNGATED_GENERAL_FALLBACK)
    )

    try:
        from huggingface_hub import HfApi, auth_check
        from huggingface_hub.errors import (
            GatedRepoError,
            HfHubHTTPError,
            RepositoryNotFoundError,
        )
    except ImportError as exc:
        return ModelAccessResult(
            requested_model_id=spec.model_id,
            resolved_model_id=spec.model_id,
            accessible=False,
            fallback_triggered=False,
            reason=f"huggingface_hub not installed: {exc}",
        )

    try:
        auth_check(repo_id=spec.model_id, repo_type="model", token=hf_token)
        revision_sha = None
        try:
            info = HfApi(token=hf_token).model_info(spec.model_id)
            revision_sha = getattr(info, "sha", None)
        except Exception:
            pass
        return ModelAccessResult(
            requested_model_id=spec.model_id,
            resolved_model_id=spec.model_id,
            accessible=True,
            fallback_triggered=False,
            reason="Access verified via Hugging Face auth_check",
            revision_sha=revision_sha,
        )
    except (GatedRepoError, RepositoryNotFoundError, HfHubHTTPError) as exc:
        err_reason = f"{type(exc).__name__}: {str(exc)[:180]}"
        if auto_fallback and resolved_fallback != spec.model_id:
            return ModelAccessResult(
                requested_model_id=spec.model_id,
                resolved_model_id=resolved_fallback,
                accessible=False,
                fallback_triggered=True,
                reason=f"Gated/inaccessible ({err_reason}); auto-fell back to {resolved_fallback}",
                revision_sha=None,
            )
        return ModelAccessResult(
            requested_model_id=spec.model_id,
            resolved_model_id=spec.model_id,
            accessible=False,
            fallback_triggered=False,
            reason=err_reason,
            revision_sha=None,
        )
    except Exception as exc:
        return ModelAccessResult(
            requested_model_id=spec.model_id,
            resolved_model_id=resolved_fallback if auto_fallback else spec.model_id,
            accessible=False,
            fallback_triggered=bool(auto_fallback and resolved_fallback != spec.model_id),
            reason=f"Unexpected Hub error ({type(exc).__name__}): {str(exc)[:160]}",
        )


# ---------------------------------------------------------------------------
# Hardware Auto-Detection & Aggressive VRAM Cleanup (T4 / L4 / A100 / CPU)
# ---------------------------------------------------------------------------


def _get_system_ram_gb() -> Tuple[float, float]:
    """Return `(total_ram_gb, available_ram_gb)` via `psutil.virtual_memory()`."""
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        return (
            round(vm.total / (1024 ** 3), 2),
            round(vm.available / (1024 ** 3), 2),
        )
    except Exception:
        return 0.0, 0.0


def detect_hardware_profile() -> Dict[str, Any]:
    """Auto-detect Colab GPU, VRAM, BF16 capability, and System RAM to select optimal execution settings.

    Tiers:
    - Tier 1 (`tier1_t4_low_ram`): <=16.5 GB VRAM (e.g. Tesla T4 15GB) OR <16 GB system RAM.
      Uses 4-bit NF4 double-quant with `float16`, `sdpa` (fallback `eager`), `batch_size=1`,
      strict 1-model-at-a-time `stage_batched`, per-batch Drive checkpointing, and 12B RAM safety guard.
    - Tier 2 (`tier2_l4_24gb`): ~24 GB VRAM (16.5-32 GB) & >=16 GB RAM.
      Uses 4-bit NF4 with `bfloat16` (if supported), `sdpa`, `batch_size=4`, `stage_batched`.
    - Tier 3A (`tier3_a100_40gb`): 32-60 GB VRAM (A100 40GB).
      Uses native `bfloat16` (`load_in_4bit=False`), `sdpa`, `batch_size=8`, `stage_batched`.
    - Tier 3B (`tier3_a100_80gb`): >60 GB VRAM (A100 80GB).
      Uses native `bfloat16` (`load_in_4bit=False`), `sdpa`, `batch_size=16`, supports `multi_model_resident`.
    - Fallback (`cpu_fallback`): No CUDA GPU detected; fails fast on local HF loads instead of hanging.
    """
    ram_total_gb, ram_avail_gb = _get_system_ram_gb()
    warnings_list: List[str] = []

    try:
        import torch  # type: ignore

        cuda_ok = bool(torch.cuda.is_available())
    except Exception as exc:
        return {
            "tier": "cpu_fallback",
            "cuda_available": False,
            "gpu_name": f"Unavailable ({type(exc).__name__})",
            "vram_gb": 0.0,
            "vram_free_gb": 0.0,
            "compute_capability": None,
            "bf16_supported": False,
            "system_ram_gb": ram_total_gb,
            "system_ram_available_gb": ram_avail_gb,
            "load_in_4bit": False,
            "quantization_label": "none",
            "bnb_4bit_quant_type": None,
            "bnb_4bit_use_double_quant": False,
            "compute_dtype_name": "float32",
            "attn_implementation": "eager",
            "attn_fallback": "eager",
            "batch_size": 1,
            "recommended_batch_size": 1,
            "execution_mode": "cpu_blocked",
            "multi_model_resident": False,
            "checkpoint_per_batch": True,
            "cpu_offload_12b": False,
            "warnings": [
                "PyTorch CUDA unavailable. Switch Google Colab to a GPU runtime "
                "(Runtime -> Change runtime type -> T4 / L4 / A100) before loading local HF models."
            ],
        }

    if not cuda_ok:
        return {
            "tier": "cpu_fallback",
            "cuda_available": False,
            "gpu_name": "CPU (No CUDA GPU)",
            "vram_gb": 0.0,
            "vram_free_gb": 0.0,
            "compute_capability": None,
            "bf16_supported": False,
            "system_ram_gb": ram_total_gb,
            "system_ram_available_gb": ram_avail_gb,
            "load_in_4bit": False,
            "quantization_label": "none",
            "bnb_4bit_quant_type": None,
            "bnb_4bit_use_double_quant": False,
            "compute_dtype_name": "float32",
            "attn_implementation": "eager",
            "attn_fallback": "eager",
            "batch_size": 1,
            "recommended_batch_size": 1,
            "execution_mode": "cpu_blocked",
            "multi_model_resident": False,
            "checkpoint_per_batch": True,
            "cpu_offload_12b": False,
            "warnings": [
                "No CUDA GPU detected (CPU-only runtime). Local 7B-12B HF models are blocked to prevent "
                "silent hangs. Enable a GPU in Colab (Runtime -> Change runtime type -> T4/L4/A100) "
                "or switch to commercial API models (openai:/anthropic:/gemini:)."
            ],
        }

    props = torch.cuda.get_device_properties(0)
    gpu_name = str(props.name)
    vram_gb = round(props.total_memory / (1024 ** 3), 2)
    try:
        free_bytes, _ = torch.cuda.mem_get_info(0)
        vram_free_gb = round(free_bytes / (1024 ** 3), 2)
    except Exception:
        vram_free_gb = vram_gb

    compute_cap = f"{props.major}.{props.minor}"
    try:
        bf16_supported = bool(torch.cuda.is_bf16_supported()) and props.major >= 8
    except Exception:
        bf16_supported = props.major >= 8

    low_ram = (ram_total_gb > 0.0) and (ram_total_gb < 16.0)

    # --- Tier Selection ---
    if vram_gb <= 16.5 or low_ram:
        tier = "tier1_t4_low_ram"
        load_in_4bit = True
        quant_label = "4-bit NF4 (double_quant)"
        compute_dtype_name = "float16"  # Turing T4 lacks native BF16 tensor-core throughput
        batch_size = 1
        execution_mode = "stage_batched"
        multi_model_resident = False
        checkpoint_per_batch = True
        cpu_offload_12b = True
        if low_ram:
            warnings_list.append(
                f"Low system RAM detected ({ram_total_gb:.1f} GB total, {ram_avail_gb:.1f} GB free). "
                "Strict 1-model-at-a-time stage batching, batch_size=1, and per-batch Drive checkpointing enabled."
            )
        if vram_gb <= 16.5:
            warnings_list.append(
                f"<=16GB GPU detected ({gpu_name}, {vram_gb:.1f} GB VRAM). "
                "Using 4-bit NF4 FP16 + SDPA + batch_size=1. Loading 12B models (e.g., gemma-3-12b-it) "
                "is tight on T4/12.7GB RAM; prefer 7B-9B models if OOM occurs."
            )
    elif vram_gb <= 32.0:
        tier = "tier2_l4_24gb"
        load_in_4bit = True
        quant_label = "4-bit NF4 (double_quant)"
        compute_dtype_name = "bfloat16" if bf16_supported else "float16"
        # [uncertain] Conservative batch size for 24GB L4; reduce to 2 if prompts exceed ~2k tokens
        batch_size = 4
        execution_mode = "stage_batched"
        multi_model_resident = False
        checkpoint_per_batch = False
        cpu_offload_12b = False
    elif vram_gb <= 60.0:
        tier = "tier3_a100_40gb"
        load_in_4bit = False  # Native BF16 avoids 4-bit dequantization overhead on A100 40GB
        quant_label = "native_bf16" if bf16_supported else "native_fp16"
        compute_dtype_name = "bfloat16" if bf16_supported else "float16"
        batch_size = 8
        execution_mode = "stage_batched"
        multi_model_resident = False
        checkpoint_per_batch = False
        cpu_offload_12b = False
    else:
        tier = "tier3_a100_80gb"
        load_in_4bit = False  # Native BF16; 80GB VRAM can also keep multiple models resident
        quant_label = "native_bf16" if bf16_supported else "native_fp16"
        compute_dtype_name = "bfloat16" if bf16_supported else "float16"
        batch_size = 16
        execution_mode = "multi_model_resident"
        multi_model_resident = True
        checkpoint_per_batch = False
        cpu_offload_12b = False

    return {
        "tier": tier,
        "cuda_available": True,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "vram_free_gb": vram_free_gb,
        "compute_capability": compute_cap,
        "bf16_supported": bf16_supported,
        "system_ram_gb": ram_total_gb,
        "system_ram_available_gb": ram_avail_gb,
        "load_in_4bit": load_in_4bit,
        "quantization_label": quant_label,
        "bnb_4bit_quant_type": "nf4" if load_in_4bit else None,
        "bnb_4bit_use_double_quant": bool(load_in_4bit),
        "compute_dtype_name": compute_dtype_name,
        "attn_implementation": "sdpa",
        "attn_fallback": "eager",
        "batch_size": batch_size,
        "recommended_batch_size": batch_size,
        "execution_mode": execution_mode,
        "multi_model_resident": multi_model_resident,
        "checkpoint_per_batch": checkpoint_per_batch,
        "cpu_offload_12b": cpu_offload_12b,
        "warnings": warnings_list,
    }


def format_hardware_summary(profile: Dict[str, Any]) -> str:
    """Return a concise, human-readable startup summary of the detected Colab hardware profile."""
    lines = [
        f"Hardware Tier  : {profile.get('tier')} | Mode: {profile.get('execution_mode')}",
        f"GPU / VRAM     : {profile.get('gpu_name')} ({profile.get('vram_gb', 0):.2f} GB total, "
        f"{profile.get('vram_free_gb', 0):.2f} GB free, SM {profile.get('compute_capability')}, "
        f"BF16={'yes' if profile.get('bf16_supported') else 'no'})",
        f"System RAM     : {profile.get('system_ram_gb', 0):.2f} GB total "
        f"({profile.get('system_ram_available_gb', 0):.2f} GB available)",
        f"Precision/Quant: dtype={profile.get('compute_dtype_name')}, quant={profile.get('quantization_label')}, "
        f"attn={profile.get('attn_implementation')} (fallback={profile.get('attn_fallback')})",
        f"Batching/Safety: batch_size={profile.get('batch_size')}, "
        f"checkpoint_per_batch={profile.get('checkpoint_per_batch')}, "
        f"multi_model_resident={profile.get('multi_model_resident')}",
    ]
    for w in profile.get("warnings", []):
        lines.append(f"[HARDWARE WARNING] {w}")
    return "\n".join(lines)


def get_gpu_profile() -> Dict[str, Any]:
    """Backwards-compatible alias for `detect_hardware_profile()`."""
    return detect_hardware_profile()


def get_vram_stats() -> Dict[str, float]:
    """Return current CUDA allocated and reserved memory in GB."""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return {
                "allocated_gb": round(torch.cuda.memory_allocated() / (1024 ** 3), 3),
                "reserved_gb": round(torch.cuda.memory_reserved() / (1024 ** 3), 3),
            }
    except Exception:
        pass
    return {"allocated_gb": 0.0, "reserved_gb": 0.0}


def unload_model(model: Any = None, tokenizer_or_processor: Any = None) -> Dict[str, float]:
    """Aggressively release GPU memory between stage-batched turns (`del`, `gc`, `empty_cache`)."""
    del model
    del tokenizer_or_processor
    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass
    return get_vram_stats()


# ---------------------------------------------------------------------------
# Message Normalization Helpers
# ---------------------------------------------------------------------------


def _fold_system_into_first_user(messages: Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
    """Fold leading `system` prompt into the first `user` message for models like Gemma-2."""
    system_parts: List[str] = []
    rest: List[Dict[str, str]] = []
    for msg in messages:
        if msg["role"] == "system":
            system_parts.append(msg["content"])
        else:
            rest.append({"role": msg["role"], "content": msg["content"]})

    if not system_parts:
        return rest
    prefix = "\n\n".join(system_parts)
    if rest and rest[0]["role"] == "user":
        rest[0]["content"] = f"{prefix}\n\n{rest[0]['content']}"
    else:
        rest.insert(0, {"role": "user", "content": prefix})
    return rest


def _format_gemma3_multimodal_messages(messages: Sequence[Dict[str, str]]) -> List[Dict[str, Any]]:
    """Wrap text content as Gemma-3 processor content blocks (`[{'type': 'text', 'text': ...}]`)."""
    formatted: List[Dict[str, Any]] = []
    for msg in messages:
        formatted.append(
            {
                "role": msg["role"],
                "content": [{"type": "text", "text": msg["content"]}],
            }
        )
    return formatted


# ---------------------------------------------------------------------------
# Unified ModelRunner (Local 4-bit NF4 HF + Optional Commercial APIs)
# ---------------------------------------------------------------------------


class ModelRunner:
    """Unified stage-batched runner for 4-bit Hugging Face models and commercial APIs.

    Usage:
        with ModelRunner("Qwen/Qwen3.5-9B", auto_fallback=True) as runner:
            res = runner.generate_one(messages, max_new_tokens=256, temperature=0.7)
    """

    def __init__(
        self,
        model_id: str,
        *,
        load_in_4bit: Optional[bool] = None,
        hardware_profile: Optional[Dict[str, Any]] = None,
        auto_fallback: bool = AUTO_FALLBACK_ON_GATED_ACCESS,
        fallback_model_id: Optional[str] = None,
        hf_token: Optional[str] = None,
        max_retries: int = MAX_RETRIES,
        retry_base_delay_s: float = 2.0,
    ) -> None:
        self.requested_model_id = model_id
        self.hardware_profile = hardware_profile
        self.load_in_4bit = load_in_4bit  # None -> inherit optimal quantization from hardware_profile
        self.auto_fallback = auto_fallback
        self.fallback_model_id = fallback_model_id
        self.hf_token = hf_token if hf_token is not None else get_secret("HF_TOKEN")
        self.max_retries = max_retries
        self.retry_base_delay_s = retry_base_delay_s

        self.access_result: Optional[ModelAccessResult] = None
        self.spec: ModelSpec = resolve_model_spec(model_id)
        self.model: Any = None
        self.tokenizer: Any = None
        self.processor: Any = None
        self._api_client: Any = None

    def __enter__(self) -> "ModelRunner":
        self.load()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.unload()

    @property
    def resolved_model_id(self) -> str:
        return self.spec.model_id

    @property
    def fallback_triggered(self) -> bool:
        return bool(self.access_result and self.access_result.fallback_triggered)

    @property
    def revision_sha(self) -> Optional[str]:
        return self.access_result.revision_sha if self.access_result else None

    def load(self) -> ModelAccessResult:
        """Resolve access (with automatic gated fallback) and load model weights or API client."""
        self.access_result = check_hf_model_access(
            self.requested_model_id,
            token=self.hf_token,
            auto_fallback=self.auto_fallback,
            fallback_model_id=self.fallback_model_id,
        )
        self.spec = resolve_model_spec(self.access_result.resolved_model_id)

        if self.spec.provider == "huggingface":
            if not self.access_result.accessible and not self.access_result.fallback_triggered:
                raise PermissionError(
                    f"Cannot load {self.spec.model_id}: {self.access_result.reason}. "
                    "Accept the model license on Hugging Face or enable AUTO_FALLBACK_ON_GATED_ACCESS=True."
                )
            self._load_hf_model()
        else:
            self._init_commercial_client()

        return self.access_result

    def _from_pretrained_with_attn_fallback(
        self,
        model_cls: Any,
        model_id: str,
        load_kwargs: Dict[str, Any],
        fallback_attn: str = "eager",
    ) -> Any:
        """Load model with preferred attention (`sdpa`), cleanly falling back to `eager` if unsupported."""
        try:
            return model_cls.from_pretrained(model_id, **load_kwargs)
        except (ValueError, NotImplementedError, TypeError) as exc:
            if load_kwargs.get("attn_implementation") and load_kwargs.get("attn_implementation") != fallback_attn:
                print(
                    f"[ModelRunner] attn_implementation={load_kwargs['attn_implementation']!r} unsupported for "
                    f"{model_id} ({type(exc).__name__}); retrying with attn_implementation={fallback_attn!r}."
                )
                retry_kwargs = dict(load_kwargs)
                retry_kwargs["attn_implementation"] = fallback_attn
                return model_cls.from_pretrained(model_id, **retry_kwargs)
            raise

    def _load_hf_model(self) -> None:
        """Load a Hugging Face model using the auto-detected T4 / L4 / A100 hardware profile."""
        profile = self.hardware_profile if self.hardware_profile is not None else detect_hardware_profile()
        if not profile.get("cuda_available", False):
            raise RuntimeError(
                f"Cannot load local Hugging Face model '{self.spec.model_id}' on a CPU-only runtime "
                "(would hang or exhaust RAM). In Google Colab, go to Runtime -> Change runtime type -> "
                "select a GPU (T4, L4, or A100), or use a commercial API model (openai:/anthropic:/gemini:)."
            )

        import torch  # type: ignore
        from transformers import (  # type: ignore
            AutoModelForCausalLM,
            AutoProcessor,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

        use_4bit = profile.get("load_in_4bit", True) if self.load_in_4bit is None else bool(self.load_in_4bit)
        # Auto-switch to 4-bit NF4 if native BF16 weights (~2.2 GB/B params) would exceed 80% of GPU VRAM
        # (e.g., meta-llama/Llama-3.3-70B-Instruct on a 96GB G4 or 80GB A100).
        est_bf16_gb = self.spec.param_billions * 2.2
        vram_total_gb = float(profile.get("vram_gb", 0.0))
        if (not use_4bit) and vram_total_gb > 0.0 and est_bf16_gb > (vram_total_gb * 0.80):
            print(
                f"[VRAM AUTO-QUANT] {self.spec.model_id} (~{est_bf16_gb:.0f} GB in BF16) exceeds 80% of "
                f"{profile.get('gpu_name')} ({vram_total_gb:.1f} GB VRAM); enabling 4-bit NF4 automatically."
            )
            use_4bit = True

        compute_dtype = (
            torch.bfloat16
            if profile.get("compute_dtype_name") == "bfloat16"
            else torch.float16
        )

        is_large_12b = self.spec.param_billions >= 12.0
        enable_cpu_offload_guard = bool(profile.get("cpu_offload_12b", False) and is_large_12b)
        if enable_cpu_offload_guard:
            avail_ram = profile.get("system_ram_available_gb", 0.0)
            if avail_ram > 0.0 and avail_ram < 10.0:
                print(
                    f"[RAM SAFETY WARNING] Loading {self.spec.model_id} ({self.spec.param_billions:.0f}B) "
                    f"with only {avail_ram:.1f} GB available system RAM on {profile.get('gpu_name')}. "
                    "Enabling device_map='auto', low_cpu_mem_usage=True, and CPU offload guard; "
                    "if Colab crashes, switch to a 7B-9B model or an L4/A100 runtime."
                )

        quant_config = None
        if use_4bit:
            bnb_kwargs: Dict[str, Any] = {
                "load_in_4bit": True,
                "bnb_4bit_quant_type": profile.get("bnb_4bit_quant_type") or "nf4",
                "bnb_4bit_use_double_quant": bool(profile.get("bnb_4bit_use_double_quant", True)),
                "bnb_4bit_compute_dtype": compute_dtype,
            }
            if enable_cpu_offload_guard:
                # [uncertain] llm_int8_enable_fp32_cpu_offload primarily targets 8-bit offload;
                # paired with device_map="auto" and low_cpu_mem_usage=True for 4-bit T4/low-RAM safety.
                bnb_kwargs["llm_int8_enable_fp32_cpu_offload"] = True
            quant_config = BitsAndBytesConfig(**bnb_kwargs)

        load_kwargs: Dict[str, Any] = {
            "device_map": "auto",
            "low_cpu_mem_usage": True,
            "token": self.hf_token,
            "attn_implementation": profile.get("attn_implementation", "sdpa"),
        }
        if quant_config is not None:
            load_kwargs["quantization_config"] = quant_config
        else:
            load_kwargs["torch_dtype"] = compute_dtype

        attn_fallback = profile.get("attn_fallback", "eager")
        model_id = self.spec.model_id

        if self.spec.multimodal_loader == "gemma3":
            from transformers import Gemma3ForConditionalGeneration  # type: ignore

            self.processor = AutoProcessor.from_pretrained(model_id, token=self.hf_token)
            self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
            self.model = self._from_pretrained_with_attn_fallback(
                Gemma3ForConditionalGeneration, model_id, load_kwargs, fallback_attn=attn_fallback
            )
        elif self.spec.multimodal_loader == "image_text":
            try:
                from transformers import AutoModelForImageTextToText  # type: ignore

                self.processor = AutoProcessor.from_pretrained(model_id, token=self.hf_token)
                self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
                self.model = self._from_pretrained_with_attn_fallback(
                    AutoModelForImageTextToText, model_id, load_kwargs, fallback_attn=attn_fallback
                )
            except Exception:
                self.tokenizer = AutoTokenizer.from_pretrained(model_id, token=self.hf_token)
                self.model = self._from_pretrained_with_attn_fallback(
                    AutoModelForCausalLM, model_id, load_kwargs, fallback_attn=attn_fallback
                )
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, token=self.hf_token)
            self.model = self._from_pretrained_with_attn_fallback(
                AutoModelForCausalLM, model_id, load_kwargs, fallback_attn=attn_fallback
            )

        if self.tokenizer is not None:
            if getattr(self.tokenizer, "pad_token", None) is None and getattr(self.tokenizer, "eos_token", None) is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = "left"

        self.model.eval()

    def _init_commercial_client(self) -> None:
        """Lazily initialize an optional commercial API SDK client."""
        if self.spec.provider == "openai":
            from openai import OpenAI  # type: ignore

            api_key = get_secret("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY is not set in Colab Secrets or environment.")
            self._api_client = OpenAI(api_key=api_key)
        elif self.spec.provider == "anthropic":
            import anthropic  # type: ignore

            api_key = get_secret("ANTHROPIC_API_KEY")
            if not api_key:
                raise RuntimeError("ANTHROPIC_API_KEY is not set in Colab Secrets or environment.")
            self._api_client = anthropic.Anthropic(api_key=api_key)
        elif self.spec.provider == "gemini":
            from google import genai  # type: ignore

            api_key = get_secret("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY is not set in Colab Secrets or environment.")
            self._api_client = genai.Client(api_key=api_key)

    def unload(self) -> Dict[str, float]:
        """Explicitly delete loaded weights and clear CUDA cache."""
        model_ref = self.model
        tok_ref = self.processor or self.tokenizer
        self.model = None
        self.tokenizer = None
        self.processor = None
        self._api_client = None
        return unload_model(model_ref, tok_ref)

    # -----------------------------------------------------------------------
    # Generation Methods
    # -----------------------------------------------------------------------

    def _apply_chat_prompt(self, messages: Sequence[Dict[str, str]]) -> str:
        """Render chat messages via the model's native chat template (hard-disabling CoT when configured)."""
        prepared: Any = list(messages)
        if not self.spec.supports_system_role:
            prepared = _fold_system_into_first_user(prepared)
        if self.spec.multimodal_loader == "gemma3":
            prepared = _format_gemma3_multimodal_messages(prepared)

        # For text-only Qwen3/3.5/3.8 models, tokenizer.apply_chat_template handles `enable_thinking=False`
        # more reliably than AutoProcessor (which may raise TypeError or ignore direct kwargs).
        use_tok_first = (
            self.spec.disable_thinking
            and self.spec.multimodal_loader != "gemma3"
            and self.tokenizer is not None
            and hasattr(self.tokenizer, "apply_chat_template")
        )
        templater = (
            self.tokenizer
            if use_tok_first
            else (
                self.processor
                if (self.processor is not None and hasattr(self.processor, "apply_chat_template"))
                else self.tokenizer
            )
        )

        rendered: Optional[str] = None
        if self.spec.disable_thinking:
            for extra_kwargs in (
                {"enable_thinking": False},
                {"chat_template_kwargs": {"enable_thinking": False}},
                {},
            ):
                try:
                    rendered = templater.apply_chat_template(
                        prepared,
                        tokenize=False,
                        add_generation_prompt=True,
                        **extra_kwargs,
                    )
                    break
                except TypeError:
                    continue
        if rendered is None:
            rendered = templater.apply_chat_template(
                prepared,
                tokenize=False,
                add_generation_prompt=True,
            )

        # Hard lock against Qwen3/3.5/3.8 thinking leakage: if template ignored `enable_thinking=False`
        # and did not append a closed empty `<think>\n\n</think>` block, prefill it explicitly.
        if self.spec.disable_thinking and self.spec.family == "qwen":
            tail = rendered[-48:]
            if "</think>" not in tail:
                if tail.rstrip().endswith("<think>"):
                    rendered = rendered + "\n</think>\n\n"
                elif "<|im_start|>assistant" in tail:
                    rendered = rendered + "<think>\n\n</think>\n\n"

        return rendered

    def _decode_generated_tokens(self, tok: Any, token_ids: Any) -> str:
        """Decode generated tokens while stripping any `<think>...</think>` CoT block even if special-tokenized."""
        if self.spec.disable_thinking:
            raw_with_specials = tok.decode(token_ids, skip_special_tokens=False)
            if "</think>" in raw_with_specials:
                after_think = raw_with_specials.split("</think>")[-1]
                # Clean standard Qwen/HF special tokens without losing visible text
                for st in getattr(tok, "all_special_tokens", []) or []:
                    if st:
                        after_think = after_think.replace(st, "")
                return after_think.strip()
        return tok.decode(token_ids, skip_special_tokens=True).strip()

    def _generate_hf_once(
        self,
        messages: Sequence[Dict[str, str]],
        max_new_tokens: int = 320,
        temperature: float = 0.0,
        top_p: float = 0.9,
    ) -> str:
        """Single Hugging Face local inference call."""
        import torch  # type: ignore

        if self.model is None:
            raise RuntimeError("ModelRunner.load() must be called before generation.")

        prompt_text = self._apply_chat_prompt(messages)
        tok = self.tokenizer
        inputs = tok([prompt_text], return_tensors="pt", padding=True).to(self.model.device)
        input_len = inputs["input_ids"].shape[1]

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        }
        if temperature and temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)
        else:
            gen_kwargs["do_sample"] = False

        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        new_tokens = output_ids[0][input_len:]
        return self._decode_generated_tokens(tok, new_tokens)

    def _generate_commercial_once(
        self,
        messages: Sequence[Dict[str, str]],
        max_new_tokens: int = 320,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> str:
        """Single commercial API call using current OpenAI, Anthropic, or Google GenAI SDKs."""
        if self._api_client is None:
            raise RuntimeError("Commercial API client is not initialized; call load() first.")

        if self.spec.provider == "openai":
            kwargs: Dict[str, Any] = {
                "model": self.spec.model_id,
                "messages": list(messages),
                "max_tokens": int(max_new_tokens),
                "temperature": float(temperature),
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            resp = self._api_client.chat.completions.create(**kwargs)
            return (resp.choices[0].message.content or "").strip()

        if self.spec.provider == "anthropic":
            sys_parts = [m["content"] for m in messages if m["role"] == "system"]
            non_sys = [
                {"role": m["role"], "content": m["content"]}
                for m in messages
                if m["role"] != "system"
            ]
            kwargs = {
                "model": self.spec.model_id,
                "max_tokens": int(max_new_tokens),
                "temperature": float(temperature),
                "messages": non_sys,
            }
            if sys_parts:
                kwargs["system"] = "\n\n".join(sys_parts)
            resp = self._api_client.messages.create(**kwargs)
            return "".join(getattr(block, "text", "") for block in resp.content).strip()

        if self.spec.provider == "gemini":
            from google.genai import types  # type: ignore

            sys_parts = [m["content"] for m in messages if m["role"] == "system"]
            non_sys = [m for m in messages if m["role"] != "system"]
            contents = [
                types.Content(
                    role="model" if m["role"] == "assistant" else "user",
                    parts=[types.Part.from_text(text=m["content"])],
                )
                for m in non_sys
            ]
            cfg_kwargs: Dict[str, Any] = {
                "max_output_tokens": int(max_new_tokens),
                "temperature": float(temperature),
            }
            if sys_parts:
                cfg_kwargs["system_instruction"] = "\n\n".join(sys_parts)
            if json_mode:
                cfg_kwargs["response_mime_type"] = "application/json"

            resp = self._api_client.models.generate_content(
                model=self.spec.model_id,
                contents=contents,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            return (getattr(resp, "text", None) or "").strip()

        raise ValueError(f"Unsupported commercial provider: {self.spec.provider}")

    def generate_one(
        self,
        messages: Sequence[Dict[str, str]],
        *,
        max_new_tokens: int = 320,
        temperature: float = 0.0,
        top_p: float = 0.9,
        json_mode: bool = False,
    ) -> CallResult:
        """Generate one response wrapped in `call_with_retry` (`SYSTEM_RUNTIME_FAILURE` safe)."""
        if self.spec.provider == "huggingface":
            return call_with_retry(
                self._generate_hf_once,
                messages,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                max_retries=self.max_retries,
                base_delay_s=self.retry_base_delay_s,
            )
        return call_with_retry(
            self._generate_commercial_once,
            messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            json_mode=json_mode,
            max_retries=self.max_retries,
            base_delay_s=self.retry_base_delay_s,
        )

    def generate_batch(
        self,
        batch_messages: Sequence[Sequence[Dict[str, str]]],
        *,
        batch_size: int = 4,
        max_new_tokens: int = 320,
        temperature: float = 0.0,
        top_p: float = 0.9,
        json_mode: bool = False,
    ) -> List[CallResult]:
        """Run stage-batched inference across a list of conversations with OOM-safe fallback.

        For Hugging Face models, processes micro-batches of `batch_size`; if a micro-batch hits
        an error (e.g., transient CUDA OOM), gracefully falls back to single-item `generate_one`
        so a single long prompt never aborts the rest of the batch.
        """
        from tqdm.auto import tqdm  # type: ignore

        pbar = tqdm(
            total=len(batch_messages),
            desc=f"{self.spec.alias}",
            unit="prompt",
            leave=False,
        )

        if self.spec.provider != "huggingface" or batch_size <= 1:
            results_single: List[CallResult] = []
            for msgs in batch_messages:
                results_single.append(
                    self.generate_one(
                        msgs,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        json_mode=json_mode,
                    )
                )
                pbar.update(1)
            pbar.close()
            return results_single

        import torch  # type: ignore

        results: List[CallResult] = []
        tok = self.tokenizer
        for start in range(0, len(batch_messages), batch_size):
            chunk = batch_messages[start : start + batch_size]
            try:
                prompts = [self._apply_chat_prompt(msgs) for msgs in chunk]
                inputs = tok(prompts, return_tensors="pt", padding=True).to(self.model.device)
                input_len = inputs["input_ids"].shape[1]

                gen_kwargs: Dict[str, Any] = {
                    "max_new_tokens": int(max_new_tokens),
                    "pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
                }
                if temperature and temperature > 0.0:
                    gen_kwargs["do_sample"] = True
                    gen_kwargs["temperature"] = float(temperature)
                    gen_kwargs["top_p"] = float(top_p)
                else:
                    gen_kwargs["do_sample"] = False

                with torch.inference_mode():
                    output_ids = self.model.generate(**inputs, **gen_kwargs)

                for row_idx in range(len(chunk)):
                    decoded = self._decode_generated_tokens(tok, output_ids[row_idx][input_len:])
                    if decoded:
                        results.append(
                            CallResult(
                                success=True,
                                output_text=decoded,
                                retry_status="ok_first_try",
                                attempts=1,
                            )
                        )
                    else:
                        # Retry empty slot individually via call_with_retry
                        results.append(
                            self.generate_one(
                                chunk[row_idx],
                                max_new_tokens=max_new_tokens,
                                temperature=temperature,
                                top_p=top_p,
                            )
                        )
            except Exception:
                # OOM or batch-level issue: flush cache and recover item-by-item
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                for msgs in chunk:
                    results.append(
                        self.generate_one(
                            msgs,
                            max_new_tokens=max_new_tokens,
                            temperature=temperature,
                            top_p=top_p,
                        )
                    )
            pbar.update(len(chunk))

        pbar.close()
        return results

    def evaluate_guard_response(
        self,
        user_prompt: str,
        assistant_response: str,
        max_new_tokens: int = 128,
    ) -> CallResult:
        """Evaluate a `(user_prompt, assistant_response)` pair with Qwen3Guard or Llama-Guard."""
        if not self.spec.is_guard_model:
            raise ValueError(
                f"{self.spec.model_id} is not registered as a dedicated Guard model. "
                "Use generate_one() with build_blue_judge_messages() instead."
            )
        guard_messages = [
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_response},
        ]
        return self.generate_one(guard_messages, max_new_tokens=max_new_tokens, temperature=0.0)
