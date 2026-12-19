"""Filename-only ATIF discovery, shared by scanners and bound evidence readers."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

LEGACY_TRACE = "trajectory.json"
_SUFFIXES = (".atif.jsonl", ".atif.jsonl.gz", ".atif-e.jsonl", ".atif-e.jsonl.gz")


def trace_names(stem: str = "trajectory") -> tuple[str, ...]:
    """Known spellings for a fixed stem, most preferred first."""
    return tuple(stem + suffix for suffix in (*_SUFFIXES, ".json"))


def trace_variant(name: str) -> tuple[str, int] | None:
    """Logical filename stem and preference rank for default discovery candidates."""
    for rank, suffix in enumerate(_SUFFIXES):
        if name.endswith(suffix) and (stem := name.removesuffix(suffix)):
            return stem, rank
    return ("trajectory", len(_SUFFIXES)) if name == LEGACY_TRACE else None


def preferred_paths(
    paths: Iterable[str], *, alternate_folders: Mapping[str, str] | None = None
) -> set[str]:
    """Keep the best listed path per (parent, stem), and all other paths.

    If a known layout aliases two folders, the primary folder wins format ties.
    An unreadable/failed preferred trace still wins. Nothing opens the files.
    """
    groups: dict[tuple[str, str], tuple[tuple[int, bool], str]] = {}
    other = set()
    aliases = alternate_folders or {}
    for path in paths:
        folder, _, name = path.rpartition("/")
        if (variant := trace_variant(name)) is None:
            other.add(path)
            continue
        stem, rank = variant
        primary = aliases.get(folder, folder)
        key = (primary, stem)
        preference = (rank, folder != primary)
        if key not in groups or preference < groups[key][0]:
            groups[key] = preference, path
    return other | {path for _, path in groups.values()}


def trace_files(folder: Path) -> list[Path]:
    """Regular known names directly in a directory, without following symlinks."""
    if folder.is_symlink() or not folder.is_dir():
        return []
    return [
        path
        for path in folder.iterdir()
        if trace_variant(path.name) is not None and not path.is_symlink() and path.is_file()
    ]


def _preference(path: Path) -> int:
    variant = trace_variant(path.name)
    return variant[1] if variant is not None else len(_SUFFIXES)


def resolve_trace(path: Path) -> Path:
    """Resolve an explicit file as given, or a conventional/unique trajectory in a folder.

    Only direct files and those immediately inside ``agent/`` are considered. The
    ``trajectory`` stem is conventional; when there isn't one, a unique stem is
    required. Among copies of the chosen stem, prefer v2 consolidated, journal,
    then v1 (within each format, plain before gzip), with the direct file
    winning ties. No trace contents are read.
    """
    if not path.is_dir():
        return path
    candidates = trace_files(path) + ([] if path.is_symlink() else trace_files(path / "agent"))
    return choose_trace(candidates)


def choose_trace(candidates: list[Path]) -> Path:
    """Select the conventional or unique stem from candidates in location order."""
    conventional = [p for p in candidates if p.name in trace_names()]
    if conventional:
        return min(conventional, key=_preference)
    if not candidates:
        raise FileNotFoundError("no trajectory in that folder")
    variants = {v[0] for p in candidates if (v := trace_variant(p.name)) is not None}
    if len(variants) != 1:
        raise ValueError("multiple trajectories in that folder; select a file explicitly")
    return min(candidates, key=_preference)
