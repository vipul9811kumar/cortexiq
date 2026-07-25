"""
Domain registry — the data mesh (spec section 5.2). Each business function is
a YAML file conforming to _blueprint.yaml. Adding a domain is a config change,
not a code change (Appendix B); the registry is also the single source of
truth ACL enforcement reads from, and will feed FinOps attribution once that
lands (Phase 5).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

VALID_SENSITIVITY = {"public", "internal", "confidential", "restricted"}


@dataclass
class Domain:
    name: str
    owner_group: str
    description: str = ""
    acl: list[str] = field(default_factory=list)
    sensitivity: str = "internal"
    sources: list[dict] = field(default_factory=list)
    tenant_id: str = "default"

    def __post_init__(self):
        if not self.acl:
            # Least-privilege by default (spec 5.2): unwidened, only the
            # owning department can read its own domain.
            self.acl = [self.owner_group]
        if self.sensitivity not in VALID_SENSITIVITY:
            raise ValueError(
                f"domain '{self.name}': sensitivity '{self.sensitivity}' must be one of {VALID_SENSITIVITY}"
            )


class DomainRegistry:
    def __init__(self, config_dir: str | None = None):
        self._config_dir = Path(config_dir or os.environ.get("DOMAINS_PATH", "./config/domains"))
        self._domains: dict[str, Domain] = {}
        self.reload()

    def reload(self) -> None:
        self._domains = {}
        if not self._config_dir.exists():
            return
        for path in sorted(self._config_dir.glob("*.yaml")):
            if path.name.startswith("_"):
                continue  # templates (e.g. _blueprint.yaml), not domains
            with open(path) as f:
                raw = yaml.safe_load(f) or {}
            domain = self._parse(raw, path)
            self._domains[domain.name] = domain

    @staticmethod
    def _parse(raw: dict, path: Path) -> Domain:
        missing = [k for k in ("name", "owner_group") if not raw.get(k)]
        if missing:
            raise ValueError(f"{path}: missing required field(s) {missing}")
        return Domain(
            name=raw["name"],
            owner_group=raw["owner_group"],
            description=raw.get("description", ""),
            acl=list(raw.get("acl") or []),
            sensitivity=raw.get("sensitivity", "internal"),
            sources=list(raw.get("sources") or []),
            tenant_id=raw.get("tenant_id", "default"),
        )

    def all(self) -> list[Domain]:
        return list(self._domains.values())

    def get(self, name: str) -> Domain | None:
        return self._domains.get(name)

    def visible_to(self, groups: list[str]) -> list[Domain]:
        group_set = set(groups)
        return [d for d in self._domains.values() if group_set & set(d.acl)]

    def can_ingest(self, name: str, groups: list[str]) -> bool:
        domain = self.get(name)
        return domain is not None and domain.owner_group in groups
