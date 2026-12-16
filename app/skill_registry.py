"""Instruction-only Skills for the local General Chat workspace.

Skills are Markdown playbooks. This module never executes scripts or follows
paths supplied by a skill. Public custom skills are kept in Streamlit session
state by the UI; persistent multi-user storage needs user-scoped records.
"""

import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml


BUILTIN_DIR = Path(__file__).resolve().parent.parent / "skills"
MAX_SKILL_BYTES = 16_384
MAX_SKILLS = 50
SLUG = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def custom_dir():
    return Path(os.getenv("DOCUMIND_DATA_DIR", "data")) / "skills"


def custom_skills_enabled():
    """User-created skills stay local until authenticated user storage exists."""
    return (os.getenv("DOCUMIND_ENABLE_GENERAL_WORKSPACE", "false").lower() == "true"
            and os.getenv("DOCUMIND_PUBLIC_GENERAL_CHAT", "false").lower() != "true"
            and os.getenv("DOCUMIND_PUBLIC_WORKSPACE", "false").lower() != "true")


def _parse(raw, slug=None, *, builtin):
    if len(raw.encode("utf-8")) > MAX_SKILL_BYTES:
        raise ValueError("Skill must be smaller than 16 KB")
    match = re.fullmatch(r"---\n(.*?)\n---\n(.*)", raw.replace("\r\n", "\n"), re.DOTALL)
    if not match:
        raise ValueError("Skill must start with YAML metadata between --- lines")
    try:
        fields = yaml.safe_load(match.group(1))
    except yaml.YAMLError as exc:
        raise ValueError("Invalid YAML metadata") from exc
    if not isinstance(fields, dict):
        raise ValueError("Skill metadata must be a mapping")
    name = fields.get("name")
    description = fields.get("description")
    instructions = match.group(2).strip()
    if not isinstance(name, str) or not SLUG.fullmatch(name) or len(name) > 64:
        raise ValueError("Skill name must be a lowercase slug of at most 64 characters")
    if slug is not None and name != slug:
        raise ValueError("Skill name must match its directory")
    if not isinstance(description, str) or not 1 <= len(description) <= 1024 or not instructions:
        raise ValueError("Skill needs a name, description, and instructions")
    if len(instructions) > 12_000:
        raise ValueError("Instructions are too long")
    metadata = fields.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise ValueError("Skill metadata field must be a mapping")
    trigger_text = metadata.get("documind-triggers", "")
    if not isinstance(trigger_text, str):
        raise ValueError("Auto triggers must be text")
    triggers = [term.strip().lower() for term in trigger_text.split(",") if term.strip()]
    if len(triggers) > 12 or any(len(term) > 60 for term in triggers):
        raise ValueError("Use at most 12 short trigger phrases")
    return {"id": name, "name": name, "display_name": name.replace("-", " ").title(),
            "description": description,
            "triggers": triggers, "instructions": instructions,
            "builtin": builtin, "raw": raw}


def _read_directory(root, *, builtin):
    found = {}
    if not root.is_dir() or root.is_symlink():
        return found
    for child in sorted(root.iterdir()):
        if len(found) >= MAX_SKILLS:
            break
        if not SLUG.fullmatch(child.name) or not child.is_dir() or child.is_symlink():
            continue
        path = child / "SKILL.md"
        if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_SKILL_BYTES:
            continue
        try:
            found[child.name] = _parse(path.read_text(encoding="utf-8"), child.name, builtin=builtin)
        except (OSError, UnicodeError, ValueError):
            continue
    return found


def list_skills():
    """Return reviewed built-ins and locally created instruction-only skills."""
    builtins = _read_directory(BUILTIN_DIR, builtin=True)
    custom = _read_directory(custom_dir(), builtin=False) if custom_skills_enabled() else {}
    return {**custom, **builtins}


def save_skill(raw):
    """Install a user-supplied SKILL.md as inert Markdown only."""
    skill = parse_skill(raw)
    _write_skill(skill, overwrite=False)
    return skill


def parse_skill(raw):
    if not isinstance(raw, str):
        raise ValueError("Skill content must be text")
    return _parse(raw, builtin=False)


def _write_skill(skill, *, overwrite):
    slug = skill["id"]
    if slug in _read_directory(BUILTIN_DIR, builtin=True):
        raise ValueError("A built-in skill already uses this name")
    root = custom_dir()
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink():
        raise ValueError("Skills directory cannot be a symbolic link")
    target = root / slug
    if target.is_symlink():
        raise ValueError("Skill directory cannot be a symbolic link")
    path = target / "SKILL.md"
    if target.exists() and not overwrite:
        raise ValueError("A skill with this name already exists")
    if overwrite and (not path.is_file() or path.is_symlink()):
        raise ValueError("Custom skill not found")
    if not target.exists() and len(_read_directory(root, builtin=False)) >= MAX_SKILLS:
        raise ValueError("Skill limit reached")
    target.mkdir(exist_ok=True)
    if path.is_symlink():
        raise ValueError("Skill file cannot be a symbolic link")
    temp_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=target, suffix=".tmp", delete=False) as temp:
            temp.write(skill["raw"])
            temp_path = Path(temp.name)
        os.replace(temp_path, path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def replace_skill(slug, raw):
    if not SLUG.fullmatch(slug):
        raise ValueError("Invalid skill ID")
    skill = _parse(raw, slug, builtin=False)
    _write_skill(skill, overwrite=True)
    return skill


def create_skill(name, description, instructions, triggers=""):
    return save_skill(build_skill(name, description, instructions, triggers)["raw"])


def build_skill(name, description, instructions, triggers=""):
    for value in (name, description, triggers):
        if "\n" in value or "\r" in value:
            raise ValueError("Skill metadata must be on one line")
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    fields = {"name": slug, "description": description.strip()}
    if triggers.strip():
        fields["metadata"] = {"documind-triggers": triggers.strip()}
    raw = "---\n" + yaml.safe_dump(fields, sort_keys=False, allow_unicode=True) + "---\n" + instructions.strip() + "\n"
    return parse_skill(raw)


def delete_skill(slug):
    if not SLUG.fullmatch(slug):
        raise ValueError("Invalid skill ID")
    root = custom_dir()
    if root.is_symlink():
        raise ValueError("Skills directory cannot be a symbolic link")
    target = root / slug
    path = target / "SKILL.md"
    if target.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("Custom skill not found")
    path.unlink()
    target.rmdir()


def select_skill(question, selected="Auto", skills=None):
    """Match explicit choice, or the longest whole-phrase trigger."""
    skills = skills if skills is not None else list_skills()
    if selected != "Auto":
        return skills.get(selected)
    matches = []
    for skill in skills.values():
        for trigger in skill["triggers"]:
            if re.search(r"(?<!\w)" + re.escape(trigger) + r"(?!\w)", question.lower()):
                matches.append((len(trigger), skill["id"], skill))
    return max(matches, key=lambda row: (row[0], row[1]))[2] if matches else None
