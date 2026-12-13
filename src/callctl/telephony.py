"""Phone calls over Twilio Media Streams: answer, dial out, transfer.

Security:
- /twilio/voice checks Twilio's X-Twilio-Signature (HMAC-SHA1 with the auth token).
- The media websocket only runs a call when the stream carries a one-time token that
  /twilio/voice minted for that call, so a random client cannot open a session.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
from html import escape
from urllib.parse import urlparse

import aiohttp
from loguru import logger

TWILIO_API = "https://api.twilio.com/2010-04-01"
REQUIRED_ENV = ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN")


class TelephonyError(Exception):
    """Phone setup is missing something, or Twilio refused a request."""


def check_env() -> None:
    missing = [v for v in REQUIRED_ENV if not os.environ.get(v)]
    if missing:
        raise TelephonyError(f"not set: {', '.join(missing)}")


def twilio_signature(auth_token: str, url: str, params: dict[str, str]) -> str:
    """Twilio's request signature: base64 HMAC-SHA1 of URL + sorted key/value pairs."""
    data = url + "".join(k + params[k] for k in sorted(params))
    mac = hmac.new(auth_token.encode(), data.encode(), hashlib.sha1)
    return base64.b64encode(mac.digest()).decode()


def valid_twilio_request(url: str, params: dict[str, str], signature: str | None) -> bool:
    token = os.environ.get("TWILIO_AUTH_TOKEN", "")
    if not token or not signature:
        return False
    return hmac.compare_digest(twilio_signature(token, url, params), signature)


class StreamTokens:
    """One-time tokens tying a media stream to the call /twilio/voice accepted."""

    def __init__(self) -> None:
        self._tokens: dict[str, str] = {}

    def mint(self, call_sid: str) -> str:
        token = secrets.token_urlsafe(24)
        self._tokens[token] = call_sid
        return token

    def redeem(self, token: str | None, call_sid: str) -> bool:
        if not token:
            return False
        expected = self._tokens.pop(token, None)
        return expected is not None and hmac.compare_digest(expected, call_sid)


def stream_twiml(public_url: str, token: str, direction: str, caller: str = "") -> str:
    host = urlparse(public_url).netloc
    return (
        '<?xml version="1.0" encoding="UTF-8"?><Response><Connect>'
        f'<Stream url="wss://{escape(host)}/twilio/stream">'
        f'<Parameter name="token" value="{escape(token)}"/>'
        f'<Parameter name="direction" value="{escape(direction)}"/>'
        f'<Parameter name="caller" value="{escape(caller)}"/>'
        "</Stream></Connect></Response>"
    )


def reject_twiml() -> str:
    return '<?xml version="1.0" encoding="UTF-8"?><Response><Reject/></Response>'


def _auth() -> aiohttp.BasicAuth:
    # Account SID + auth token: the same credential Twilio signs webhooks with.
    return aiohttp.BasicAuth(os.environ["TWILIO_ACCOUNT_SID"], os.environ["TWILIO_AUTH_TOKEN"])


async def _twilio_post(path: str, data: dict[str, str]) -> dict:
    check_env()
    url = f"{TWILIO_API}/Accounts/{os.environ['TWILIO_ACCOUNT_SID']}/{path}"
    async with (
        aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as session,
        session.post(url, data=data, auth=_auth()) as resp,
    ):
        body = await resp.json(content_type=None)
        if resp.status >= 400:
            # Twilio's error message names the problem (bad number, unverified, etc.)
            raise TelephonyError(f"Twilio {resp.status}: {body.get('message', 'request failed')}")
        return body


async def dial(to: str, from_: str, public_url: str) -> str:
    """Start an outbound call. Twilio fetches /twilio/voice when it connects."""
    body = await _twilio_post(
        "Calls.json",
        {
            "To": to,
            "From": from_,
            "Url": public_url.rstrip("/") + "/twilio/voice",
            "Method": "POST",
            # Final status (completed, busy, no-answer, failed, canceled) for campaigns.
            "StatusCallback": public_url.rstrip("/") + "/twilio/status",
            "StatusCallbackMethod": "POST",
        },
    )
    logger.info(f"dialing, call {body['sid']}")
    return body["sid"]


async def transfer(call_sid: str, number: str) -> bool:
    """Move a live call to a person. Ends the media stream; Twilio dials the number."""
    twiml = (
        f'<?xml version="1.0" encoding="UTF-8"?><Response><Dial>{escape(number)}</Dial></Response>'
    )
    try:
        await _twilio_post(f"Calls/{call_sid}.json", {"Twiml": twiml})
        return True
    except TelephonyError as e:
        logger.error(f"transfer failed: {e}")
        return False


async def hang_up(call_sid: str) -> bool:
    """End a live call from the business side. Closing the media stream normally ends a
    <Connect><Stream> call; this makes sure a half-open stream cannot keep it running."""
    try:
        await _twilio_post(f"Calls/{call_sid}.json", {"Status": "completed"})
        return True
    except TelephonyError as e:
        logger.warning(f"hang-up failed (the call may already be over): {e}")
        return False
