import os
import re
import time

import requests
from dotenv import load_dotenv

load_dotenv()

DEFAULT_BASE_URL = "http://127.0.0.1:3102"
REQUEST_TIMEOUT = 20
JOB_TIMEOUT = 600
POLL_INTERVAL = 0.5


class MaxAPIError(RuntimeError):
    pass


def is_confirmation(text):
    text = str(text or "").strip().lower()
    if re.search(r"\\b(no|nope|cancel|deny|don't|dont)\\b", text):
        return False
    return bool(re.search(r"\\b(yes|yeah|yep|sure|okay|ok|approve|confirm|go ahead)\\b", text))


class MaxAPI:
    """HTTP client for Turbo Ecosystem's private Max API."""

    def __init__(self):
        self.base_url = os.getenv("TURBO_MAX_API_URL", DEFAULT_BASE_URL).rstrip("/")
        self.token = os.getenv("TURBO_MAX_API_TOKEN", "").strip()
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        })
        self.conversation_id = None

    def _request(self, method, path, **kwargs):
        if not self.token:
            raise MaxAPIError("TURBO_MAX_API_TOKEN is not configured.")
        try:
            response = self.session.request(
                method,
                f"{self.base_url}{path}",
                timeout=kwargs.pop("timeout", REQUEST_TIMEOUT),
                **kwargs,
            )
        except requests.RequestException as error:
            raise MaxAPIError(f"Could not reach Turbo Max at {self.base_url}: {error}") from error
        if not response.ok:
            try:
                detail = response.json().get("error", response.text)
            except ValueError:
                detail = response.text
            raise MaxAPIError(f"Turbo Max returned HTTP {response.status_code}: {detail}")
        try:
            return response.json()
        except ValueError as error:
            raise MaxAPIError("Turbo Max returned an invalid JSON response.") from error

    def connect(self):
        result = self._request("POST", "/api/max/conversations", json={})
        self.conversation_id = (result.get("conversation") or {}).get("sessionId")
        if not self.conversation_id:
            raise MaxAPIError("Turbo Max did not return a conversation session ID.")
        return self.conversation_id

    def _approve(self, request, on_approval):
        approval_id = request.get("id")
        if not approval_id:
            raise MaxAPIError("Turbo Max sent an approval request without an ID.")
        description = request.get("action_description") or request.get("description") or "the requested action"
        approved = bool(on_approval(description)) if on_approval else False
        return self._request(
            "POST",
            f"/api/max/approvals/{approval_id}",
            json={"decision": "approve" if approved else "deny"},
        )

    def send_message(self, message, on_approval=None):
        if not self.conversation_id:
            self.connect()

        started = self._request(
            "POST",
            "/api/max/chat/start",
            json={"message": str(message), "sessionId": self.conversation_id},
        )
        job_id = started.get("jobId")
        if not job_id:
            raise MaxAPIError("Turbo Max did not return a generation job ID.")

        deadline = time.monotonic() + JOB_TIMEOUT
        last_event_id = 0
        handled_approvals = set()

        while time.monotonic() < deadline:
            job = self._request(
                "GET",
                f"/api/max/jobs/{job_id}",
                params={"after": last_event_id},
            )
            last_event_id = max(last_event_id, int(job.get("nextEventId") or 0))

            for event in job.get("events", []):
                if event.get("type") == "approval_required":
                    approval_id = event.get("id")
                    if approval_id and approval_id not in handled_approvals:
                        handled_approvals.add(approval_id)
                        self._approve(event, on_approval)

            if job.get("done"):
                if job.get("error"):
                    raise MaxAPIError(job["error"])
                response = (job.get("result") or {}).get("response")
                if response is None:
                    raise MaxAPIError("Turbo Max finished without a response.")
                return str(response)
            time.sleep(POLL_INTERVAL)

        try:
            self._request("POST", f"/api/max/jobs/{job_id}/stop", json={})
        except MaxAPIError:
            pass
        raise MaxAPIError("Turbo Max took too long to respond.")
