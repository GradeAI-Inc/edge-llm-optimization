"""Download and cache resolution helpers backed by Unsloth's Hugging Face stack."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from huggingface_hub import hf_hub_download, try_to_load_from_cache

from .catalog import DrafterSpec, TargetModelSpec


@dataclass(frozen=True)
class ResolvedArtifacts:
    """Local file paths resolved for a target model, projector, and optional drafter."""

    target_path: Path
    mmproj_path: Optional[Path]
    draft_path: Optional[Path]
    target_filename: str
    draft_filename: Optional[str]


def is_file_cached(repo_id: str, filename: str) -> Optional[Path]:
    """Return the local cache path if (repo_id, filename) is already downloaded, else None."""
    hit = try_to_load_from_cache(repo_id=repo_id, filename=filename)
    if isinstance(hit, str) and Path(hit).is_file():
        return Path(hit)
    return None


def download_file(
    repo_id: str,
    filename: str,
    *,
    local_only: bool = False,
    token: Optional[str] = None,
) -> Path:
    """Download a single GGUF artifact via huggingface_hub and return its local Path."""
    path_str = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_files_only=local_only,
        token=token,
    )
    return Path(path_str)


def _resolve_repo_file(
    repo_id: str,
    filename: str,
    *,
    local_only: bool = False,
    token: Optional[str] = None,
    dry_run: bool = False,
) -> Path:
    """Resolve a Hugging Face repo file, returning a placeholder path during dry-run if uncached."""
    if dry_run:
        cached = is_file_cached(repo_id, filename)
        if cached is not None:
            return cached
        return Path("<hf-cache>") / repo_id / filename
    return download_file(repo_id, filename, local_only=local_only, token=token)


def resolve_artifacts(
    model: TargetModelSpec,
    drafter: Optional[DrafterSpec],
    *,
    quant: Optional[str] = None,
    draft_quant: Optional[str] = None,
    draft_repo_override: Optional[str] = None,
    draft_file_override: Optional[str] = None,
    with_vision: bool = True,
    local_only: bool = False,
    token: Optional[str] = None,
    dry_run: bool = False,
) -> ResolvedArtifacts:
    """Resolve (and download if missing unless dry_run=True) target, mmproj, and drafter GGUFs."""
    target_filename = model.resolve_filename(quant)
    target_path = _resolve_repo_file(
        model.hf_repo,
        target_filename,
        local_only=local_only,
        token=token,
        dry_run=dry_run,
    )

    mmproj_path: Optional[Path] = None
    if with_vision and model.mmproj_file:
        mmproj_path = _resolve_repo_file(
            model.hf_repo,
            model.mmproj_file,
            local_only=local_only,
            token=token,
            dry_run=dry_run,
        )

    draft_path: Optional[Path] = None
    draft_filename: Optional[str] = None
    if draft_file_override and not draft_repo_override:
        p = Path(draft_file_override).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Custom draft GGUF not found: {p}")
        draft_path = p.resolve()
        draft_filename = p.name
    elif drafter is not None or draft_repo_override:
        repo = draft_repo_override or (drafter.hf_repo if drafter else "")
        if draft_file_override:
            draft_filename = draft_file_override
        elif drafter is not None:
            draft_filename = drafter.resolve_filename(draft_quant)
        else:
            raise ValueError("--draft-file is required when overriding --draft-repo")
        draft_path = _resolve_repo_file(
            repo,
            draft_filename,
            local_only=local_only,
            token=token,
            dry_run=dry_run,
        )

    return ResolvedArtifacts(
        target_path=target_path,
        mmproj_path=mmproj_path,
        draft_path=draft_path,
        target_filename=target_filename,
        draft_filename=draft_filename,
    )
