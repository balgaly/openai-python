from __future__ import annotations

import httpx

from openai._exceptions import (
    APIError,
    NotFoundError,
    APIStatusError,
    RateLimitError,
)

request = httpx.Request("GET", "https://api.openai.com/v1/chat/completions")


def _response(status_code: int, body: dict[str, object]) -> httpx.Response:
    return httpx.Response(status_code, request=request, json={"error": body})


class TestAPIStatusErrorCode:
    def test_code_is_coerced_to_str_when_server_sends_int(self) -> None:
        response = _response(404, {"message": "nope", "type": "invalid_request_error", "code": 404})
        err = NotFoundError("boom", response=response, body=response.json()["error"])

        assert err.code == "404"
        assert isinstance(err.code, str)

    def test_code_stays_str_when_server_sends_str(self) -> None:
        response = _response(429, {"message": "slow down", "type": "requests", "code": "rate_limit_exceeded"})
        err = RateLimitError("boom", response=response, body=response.json()["error"])

        assert err.code == "rate_limit_exceeded"

    def test_code_is_none_when_absent(self) -> None:
        response = _response(500, {"message": "oops", "type": "server_error"})
        err = APIStatusError("boom", response=response, body=response.json()["error"])

        assert err.code is None

    def test_code_is_none_when_body_is_not_a_dict(self) -> None:
        err = APIError("boom", request, body="just a plain string")

        assert err.code is None
        assert err.param is None
        assert err.type is None
