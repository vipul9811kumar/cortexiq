"""Unit tests for the domain registry — least-privilege default, ingest
authorization, and visibility filtering, independent of the HTTP layer."""
import textwrap

from src.cortexiq.registry import DomainRegistry


def _write_domain(tmp_path, filename, content):
    (tmp_path / filename).write_text(textwrap.dedent(content))


def test_least_privilege_default_when_acl_omitted(tmp_path):
    _write_domain(
        tmp_path,
        "finance.yaml",
        """
        name: finance
        owner_group: finance-team
        """,
    )
    registry = DomainRegistry(config_dir=str(tmp_path))
    finance = registry.get("finance")
    assert finance.acl == ["finance-team"]


def test_blueprint_template_is_skipped(tmp_path):
    _write_domain(tmp_path, "_blueprint.yaml", "name: template\nowner_group: nobody\n")
    _write_domain(tmp_path, "legal.yaml", "name: legal\nowner_group: legal-team\n")
    registry = DomainRegistry(config_dir=str(tmp_path))
    assert [d.name for d in registry.all()] == ["legal"]


def test_can_ingest_requires_owner_group(tmp_path):
    _write_domain(tmp_path, "legal.yaml", "name: legal\nowner_group: legal-team\n")
    registry = DomainRegistry(config_dir=str(tmp_path))
    assert registry.can_ingest("legal", ["legal-team"]) is True
    assert registry.can_ingest("legal", ["eng-team"]) is False


def test_visible_to_filters_by_acl(tmp_path):
    _write_domain(
        tmp_path,
        "hr.yaml",
        """
        name: hr
        owner_group: hr-team
        acl:
          - hr-team
          - leadership
        """,
    )
    _write_domain(tmp_path, "eng.yaml", "name: eng\nowner_group: eng-team\n")
    registry = DomainRegistry(config_dir=str(tmp_path))

    assert {d.name for d in registry.visible_to(["hr-team"])} == {"hr"}
    assert {d.name for d in registry.visible_to(["eng-team"])} == {"eng"}
    assert {d.name for d in registry.visible_to(["leadership"])} == {"hr"}
    assert registry.visible_to(["marketing-team"]) == []
