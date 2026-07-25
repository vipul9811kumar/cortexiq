"""Unit tests for the connector SDK (spec section 5.1) — the factory, the
one real connector, and that every stub fails loudly and specifically."""
import pytest

from src.cortexiq.connectors import (
    ConfluenceConnector,
    GitHubConnector,
    SalesforceConnector,
    SharePointConnector,
    SlackConnector,
    UploadConnector,
    get_connector,
)


def test_get_connector_returns_upload_connector():
    connector = get_connector({"type": "upload"})
    assert isinstance(connector, UploadConnector)
    assert connector.discover() == []


def test_get_connector_unknown_type_raises_value_error():
    with pytest.raises(ValueError, match="Unknown connector type"):
        get_connector({"type": "not-a-real-source"})


@pytest.mark.parametrize(
    "cls,type_name",
    [
        (ConfluenceConnector, "confluence"),
        (SharePointConnector, "sharepoint"),
        (SlackConnector, "slack"),
        (GitHubConnector, "github"),
        (SalesforceConnector, "salesforce"),
    ],
)
def test_stub_connectors_construct_from_config_and_fail_loudly_on_discover(cls, type_name):
    connector = get_connector({"type": type_name, "some_config_key": "value"})
    assert isinstance(connector, cls)
    with pytest.raises(NotImplementedError, match=cls.__name__):
        connector.discover()
