"""Instruction-only Skills for both chat modes.

Skills are Markdown playbooks. This module never executes scripts or follows
paths supplied by a skill. Only reviewed built-ins are loaded from disk;
custom Skills live in the current Streamlit session.
"""

import re
from pathlib import Path

import yaml


BUILTIN_DIR = Path(__file__).resolve().parent.parent / "skills"
MAX_SKILL_BYTES = 16_384
MAX_SKILLS = 50
SLUG = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def _parse(raw, slug=None, *, builtin):
    if len(raw.encode("utf-8")) > MAX_SKILL_BYTES:
        raise ValueError("Skill must be smaller than 16 KB")
    # Some editors prepend a UTF-8 BOM. It is an encoding marker, not Skill content.
    raw = raw.removeprefix("\ufeff")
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
    """Return reviewed built-ins; custom Skills are supplied by the UI session."""
    return _read_directory(BUILTIN_DIR, builtin=True)


def parse_skill(raw):
    if not isinstance(raw, str):
        raise ValueError("Skill content must be text")
    return _parse(raw, builtin=False)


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
