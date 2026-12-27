from collections.abc import Collection
from urllib.parse import urlsplit

from arxiv_scaled.core.errors import UnsafeURLError


def check_url(url: str, allowed_hosts: Collection[str]) -> str:
    """Call this for the first URL and again for every redirect target."""
    parts = urlsplit(url)
    if (
        parts.scheme != "https"
        or parts.hostname not in allowed_hosts
        or parts.username is not None
        or parts.port not in (None, 443)
    ):
        raise UnsafeURLError(
            f"The URL '{url}' is not an HTTPS URL on an allowed host.",
            f"Use one of these hosts: {', '.join(sorted(allowed_hosts))}.",
        )
    return url
