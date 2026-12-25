"""GitHub helpers use bounded requests and do not send tokens to arbitrary hosts."""

from unittest.mock import patch

import pytest

from autoresearch.skill_installer import github_utils as helpers


def test_contents_url_encodes_query_and_unicode() -> None:
    url = helpers.github_api_contents_url(
        "owner/repo", "目录 with space/SKILL.md", "feature/a&b"
    )
    assert "feature%2Fa%26b" in url
    assert " " not in url


def test_request_uses_timeout_and_auth_without_printing() -> None:
    with (
        patch.dict(helpers.os.environ, {"GITHUB_TOKEN": "secret-value"}),
        patch.object(helpers.urllib.request, "urlopen") as open_url,
    ):
        open_url.return_value.__enter__.return_value.read.return_value = b"data"
        assert (
            helpers.github_request("https://api.github.com/repos/o/r", "test")
            == b"data"
        )
        assert open_url.call_args.kwargs["timeout"] == 30
        assert (
            open_url.call_args.args[0].get_header("Authorization")
            == "token secret-value"
        )
        assert helpers.redact_credentials("failed secret-value") == "failed [REDACTED]"


@pytest.mark.parametrize(
    "url",
    [
        "http://api.github.com/x",
        "https://evil.example/x",
        "https://user:pass@api.github.com/x",
    ],
)
def test_invalid_hosts_are_rejected_before_request(url) -> None:
    with patch.object(helpers.urllib.request, "urlopen") as request:
        with pytest.raises(ValueError):
            helpers.github_request(url, "test")
        request.assert_not_called()


def test_token_is_only_attached_to_the_original_request():
    with (
        patch.dict(helpers.os.environ, {"GITHUB_TOKEN": "fixture-token"}),
        patch.object(helpers.urllib.request, "urlopen") as open_url,
    ):
        helpers.github_request("https://api.github.com/repos/o/r", "test")
        original = open_url.call_args.args[0]
        assert original.get_header("Authorization") == "token fixture-token"
        redirected = helpers.urllib.request.HTTPRedirectHandler().redirect_request(
            original, None, 302, "Found", {}, "https://example.invalid/resource"
        )
        assert not redirected.has_header("Authorization")
