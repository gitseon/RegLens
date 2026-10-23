"""외부 API 호출 공통부: 호출 간격, 재시도, 식별 정보(User-Agent). (NF2006)"""
from __future__ import annotations

import time

import requests

from config import get_settings, user_agent


class ExternalApiError(RuntimeError):
    """외부 API 호출이 재시도 끝에 실패했을 때. 화면에는 내부 정보 없이 안내만 보여 준다."""


class ThrottledSession:
    def __init__(self, session: requests.Session | None = None, sleep=time.sleep, clock=time.monotonic):
        self._session = session or requests.Session()
        self._sleep = sleep
        self._clock = clock
        self._last_call = 0.0

    def get_json(self, url: str, params: dict) -> dict:
        s = get_settings()
        wait = 1.5
        last_error: Exception | None = None
        for attempt in range(1, s.max_retries + 1):
            gap = s.request_interval_sec - (self._clock() - self._last_call)
            if gap > 0:
                self._sleep(gap)
            self._last_call = self._clock()
            try:
                resp = self._session.get(
                    url, params=params, headers={"User-Agent": user_agent()}, timeout=s.timeout_sec
                )
            except requests.RequestException as exc:
                last_error = exc
                self._sleep(wait)
                wait *= 2
                continue
            if resp.status_code == 200:
                try:
                    return resp.json()
                except ValueError as exc:  # JSON 이 아닌 오류 페이지
                    last_error = exc
                    break
            if resp.status_code in (429, 500, 502, 503, 504):
                retry_after = resp.headers.get("Retry-After")
                self._sleep(float(retry_after) if retry_after and retry_after.isdigit() else wait)
                wait *= 2
                last_error = RuntimeError(f"HTTP {resp.status_code}")
                continue
            last_error = RuntimeError(f"HTTP {resp.status_code}")
            break
        raise ExternalApiError("외부 문서 출처를 불러오지 못했습니다.") from last_error
