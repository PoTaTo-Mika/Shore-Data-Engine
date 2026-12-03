"""HTTP transport between the engine and stage backends."""

import logging
import time
from typing import cast

import httpx

logger = logging.getLogger(__name__)


def post(
    client: httpx.Client, request: httpx.Request, retry: dict[str, object]
) -> httpx.Response:
    """Send with exponential backoff on transport errors and retryable statuses."""
    attempts = cast(int, retry["max_attempts"])
    backoff = cast(float, retry["backoff_s"])
    retryable = set(cast(list[int], retry["status_codes"]))
    attempt = 0
    while True:
        attempt += 1
        try:
            response = client.send(request)
        except httpx.TransportError as exc:
            if attempt >= attempts:
                raise
            logger.warning(
                "Transport error on attempt %d/%d: %s", attempt, attempts, exc
            )
        else:
            if response.status_code not in retryable or attempt >= attempts:
                if response.is_error:
                    raise httpx.HTTPStatusError(
                        f"{request.url} returned {response.status_code}: "
                        f"{response.text}",
                        request=request,
                        response=response,
                    )
                return response
            logger.warning(
                "Retryable status %d on attempt %d/%d",
                response.status_code,
                attempt,
                attempts,
            )
        time.sleep(backoff * 2 ** (attempt - 1))
