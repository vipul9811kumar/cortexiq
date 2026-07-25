"""
Connector SDK (spec section 5.1): "a new source is a config + credentials,
not bespoke code." Every connector yields RawDocument objects — text plus
provenance — regardless of where it came from; app.py's ingest pipeline
(chunk -> redact -> embed -> ACL-tag -> upsert) doesn't care which connector
produced them.

UploadConnector is the only real one — it's what backs the dev file-upload
path. The rest are stubs: real enough to construct from a domain blueprint's
`sources` config and to fail loudly and specifically when actually asked to
pull data, proving the seam (and the exact next implementation step) without
pretending a live integration exists.

Change-data-capture / incremental sync (spec 5.1) is further hardening not
built here — discover() always does a full pull; a CDC-aware connector would
take a cursor/watermark and expose an incremental variant.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class RawDocument:
    text: str
    source: str  # human-readable name: filename, page title, ticket key, ...
    deep_link: str | None = None  # system-of-record link, when the connector can produce one
    metadata: dict = field(default_factory=dict)


class Connector(ABC):
    def __init__(self, config: dict):
        self.config = config

    @abstractmethod
    def discover(self) -> list[RawDocument]:
        """Full pull of every document this connector can currently see."""
        ...


class UploadConnector(Connector):
    """Backs the dev file-upload path (POST /ingest's multipart files).
    There's no discovery step for an upload — the caller already has the
    bytes — so discover() is a no-op; app.py builds RawDocument objects
    directly from the uploaded files rather than calling this. It exists so
    "upload" is a first-class, real entry in the connector registry rather
    than a special case the SDK doesn't know about."""

    def discover(self) -> list[RawDocument]:
        return []


class ConfluenceConnector(Connector):
    """Production stub — Confluence Cloud/Server via REST API."""

    def discover(self) -> list[RawDocument]:
        raise NotImplementedError(
            "ConfluenceConnector: set config {base_url, space_key} in the domain's "
            "blueprint and credentials {email, api_token} (or OAuth) in a secrets "
            "vault; implement discover() via the Confluence REST API's /content "
            "endpoint, paginating by space."
        )


class SharePointConnector(Connector):
    """Production stub — SharePoint Online via Microsoft Graph."""

    def discover(self) -> list[RawDocument]:
        raise NotImplementedError(
            "SharePointConnector: set config {site_id, drive_id} and credentials "
            "{tenant_id, client_id, client_secret} (app-only Graph auth); implement "
            "discover() via Graph's /drives/{drive-id}/root/children, recursing folders."
        )


class SlackConnector(Connector):
    """Production stub — Slack channel history via the Slack Web API."""

    def discover(self) -> list[RawDocument]:
        raise NotImplementedError(
            "SlackConnector: set config {channel_ids} and credentials {bot_token}; "
            "implement discover() via conversations.history, paginating by cursor, "
            "plus conversations.replies for threads."
        )


class GitHubConnector(Connector):
    """Production stub — GitHub repo docs/READMEs via the REST API."""

    def discover(self) -> list[RawDocument]:
        raise NotImplementedError(
            "GitHubConnector: set config {org, repo, paths} and credentials "
            "{installation_token} (GitHub App) or {pat}; implement discover() via "
            "the Contents API, filtering to markdown under `paths`."
        )


class SalesforceConnector(Connector):
    """Production stub — Salesforce Knowledge / custom objects via REST API."""

    def discover(self) -> list[RawDocument]:
        raise NotImplementedError(
            "SalesforceConnector: set config {object, fields} and credentials "
            "{instance_url, client_id, client_secret} (OAuth client-credentials "
            "flow); implement discover() via the SOQL query REST endpoint."
        )


_CONNECTORS = {
    "upload": UploadConnector,
    "confluence": ConfluenceConnector,
    "sharepoint": SharePointConnector,
    "slack": SlackConnector,
    "github": GitHubConnector,
    "salesforce": SalesforceConnector,
}


def get_connector(source_config: dict) -> Connector:
    source_type = source_config.get("type")
    cls = _CONNECTORS.get(source_type)
    if cls is None:
        raise ValueError(f"Unknown connector type '{source_type}'. Options: {list(_CONNECTORS)}")
    return cls(source_config)
