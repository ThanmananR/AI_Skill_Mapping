"""
utils/artifact_loader.py

Loads and validates the seven Colab-produced artifacts (career_model.pkl,
skill_vectorizer.pkl, label_encoder.pkl, master_skills_list.pkl,
skill_category_map.pkl, role_skill_map.pkl, feature_importance.pkl) that
Module 4 packaged into models/.

This module has two jobs, kept separate on purpose:

1. verify_artifacts()  -> structural/integrity check using artifacts_manifest.json
                          (file exists, size matches, SHA-256 hash matches).
                          This catches a missing file, a truncated upload, or
                          an accidentally-swapped file BEFORE we ever try to
                          unpickle anything.

2. load_all_artifacts() -> actually unpickles every artifact and returns them
                          in one dict. Wrapped in st.cache_resource so the
                          ~65 MB model is only deserialized once per server
                          process, not on every rerun/widget interaction.
"""

import hashlib
import json
import pickle

import streamlit as st

import config


def _sha256_of(path):
    """Return the SHA-256 hex digest of a file, read in chunks to stay memory-light."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_artifacts():
    """
    Validate every required artifact against artifacts_manifest.json.

    Returns
    -------
    (is_valid: bool, errors: list[str], manifest: dict | None)
    """
    errors = []

    if not config.MANIFEST_FILE.exists():
        errors.append(
            f"Manifest file not found at '{config.MANIFEST_FILE}'. "
            f"Did you copy the full exported_models/ folder from Module 4 into models/?"
        )
        return False, errors, None

    try:
        with open(config.MANIFEST_FILE, "r") as f:
            manifest = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        errors.append(f"Could not read artifacts_manifest.json: {e}")
        return False, errors, None

    manifest_entries = {entry["filename"]: entry for entry in manifest.get("artifacts", [])}

    for filename, path in config.REQUIRED_ARTIFACTS.items():
        if not path.exists():
            errors.append(f"Missing required file: '{filename}' (expected at {path})")
            continue

        entry = manifest_entries.get(filename)
        if entry is None:
            errors.append(f"'{filename}' is not listed in artifacts_manifest.json")
            continue

        actual_size = path.stat().st_size
        if actual_size != entry["size_bytes"]:
            errors.append(
                f"'{filename}' size mismatch: expected {entry['size_bytes']} bytes, "
                f"found {actual_size} bytes (file may be corrupted or incomplete)"
            )
            continue

        actual_hash = _sha256_of(path)
        if actual_hash != entry["sha256"]:
            errors.append(
                f"'{filename}' SHA-256 mismatch (file content does not match Module 4's output)"
            )

    is_valid = len(errors) == 0
    return is_valid, errors, manifest


@st.cache_resource(show_spinner="Loading trained model and skill mappings...")
def load_all_artifacts():
    """
    Unpickle all seven artifacts and return them in a single dict.

    Cached with st.cache_resource so this only runs once per server process
    (the ~65 MB Random Forest is expensive to deserialize on every rerun).

    Returns
    -------
    dict with keys:
        model, vectorizer, label_encoder, master_skills, skill_category_map,
        role_skill_map, feature_importance
    """
    with open(config.MODEL_FILE, "rb") as f:
        model = pickle.load(f)

    with open(config.VECTORIZER_FILE, "rb") as f:
        vectorizer = pickle.load(f)

    with open(config.LABEL_ENCODER_FILE, "rb") as f:
        label_encoder = pickle.load(f)

    with open(config.MASTER_SKILLS_FILE, "rb") as f:
        master_skills = pickle.load(f)

    with open(config.SKILL_CATEGORY_FILE, "rb") as f:
        skill_category_map = pickle.load(f)

    with open(config.ROLE_SKILL_MAP_FILE, "rb") as f:
        role_skill_map = pickle.load(f)

    with open(config.FEATURE_IMPORTANCE_FILE, "rb") as f:
        feature_importance = pickle.load(f)

    return {
        "model": model,
        "vectorizer": vectorizer,
        "label_encoder": label_encoder,
        "master_skills": master_skills,
        "skill_category_map": skill_category_map,
        "role_skill_map": role_skill_map,
        "feature_importance": feature_importance,
    }
