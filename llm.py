"""LLM·임베딩 연결과 LLM 출력 파싱. 키가 없으면 MissingKeyError 로 알려 화면이 안내하게 한다."""
from __future__ import annotations

import json
import re

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from config import get_settings, gms_key


class MissingKeyError(RuntimeError):
    """GMS_KEY 환경변수가 없을 때."""


def _require_key() -> str:
    key = gms_key()
    if not key:
        raise MissingKeyError("GMS_KEY가 설정되지 않았습니다.")
    return key


def get_chat_model(fast: bool = False) -> ChatOpenAI:
    """fast=True 면 단순한 작업용 빠른 모델(검색어 추출·후보 선별), 아니면 답변용 모델."""
    s = get_settings()
    return ChatOpenAI(model=s.fast_model if fast else s.chat_model, api_key=_require_key(), base_url=s.base_url)


def get_embeddings() -> OpenAIEmbeddings:
    s = get_settings()
    # check_embedding_ctx_length=False: 토큰 수 계산용 tokenizer 를 내려받지 않고 문자열을 그대로 보낸다.
    return OpenAIEmbeddings(model=s.embedding_model, api_key=_require_key(), base_url=s.base_url,
                            check_embedding_ctx_length=False)


def ask(model, prompt: str) -> str:
    """프롬프트 한 덩어리를 보내고 응답 텍스트를 돌려준다."""
    return str(model.invoke(prompt).content)


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _strip_fence(text: str) -> str:
    return _FENCE.sub("", text.strip()).strip()


def parse_json_array(text: str) -> list:
    """LLM 이 낸 JSON 배열을 파싱한다. 코드펜스나 앞뒤 설명이 붙어도 첫 배열을 찾아 읽는다. 실패하면 빈 목록."""
    cleaned = _strip_fence(text)
    for candidate in (cleaned, _first_bracket(cleaned, "[", "]")):
        if not candidate:
            continue
        try:
            value = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(value, list):
            return value
    return []


def parse_json_object(text: str) -> dict:
    cleaned = _strip_fence(text)
    for candidate in (cleaned, _first_bracket(cleaned, "{", "}")):
        if not candidate:
            continue
        try:
            value = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return {}


def _first_bracket(text: str, open_: str, close: str) -> str:
    start, end = text.find(open_), text.rfind(close)
    return text[start:end + 1] if start != -1 and end > start else ""
