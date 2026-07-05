"""VLM API 客户端：FinixDoc multipart 上传、并发、PNG 转换、缓存与重试。"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

import requests
from PIL import Image
from tqdm import tqdm

DEFAULT_API_URL = os.environ.get(
    "FINIXDOC_API_URL",
    "https://finixdocapi.alipay.com/api/finix_doc/call_with_file",
)
DEFAULT_USER_ID = os.environ.get("FINIXDOC_USER_ID", "finixB2002")
DEFAULT_API_KEY = os.environ.get(
    "FINIXDOC_API_KEY", "F935A5503983FB19F26FA3F00A94EBF9"
)


def strip_markdown_fence(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```\s*markdown\s*\n?", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^```\s*\n?", "", text)
    text = re.sub(r"\n?```\s*$", "", text)
    return text.strip()


_VLM_ERROR_MARKERS = (
    "RateLimitError",
    "RPM_LIMIT_EXCEEDED",
    "RPM_LIMIT",
    "请求发生错误",
    '"success": false',
    '"success":false',
    "Error code: 429",
    '"code": 429',
    '"code": "429"',
    "请求额度超限",
)


def _looks_like_vlm_error(text: str) -> bool:
    """轻量纯文本匹配：判断 VLM 返回是否为报错内容（429/限流等）。"""
    if not text:
        return False
    low = text
    for marker in _VLM_ERROR_MARKERS:
        if marker in low:
            return True
    return False


def extract_markdown(response_data: dict[str, Any] | str) -> str:
    """从 FinixDoc API JSON 响应中提取 Markdown。"""
    if isinstance(response_data, str):
        try:
            response_data = json.loads(response_data)
        except json.JSONDecodeError:
            return strip_markdown_fence(response_data)

    if not isinstance(response_data, dict):
        return strip_markdown_fence(str(response_data))

    for key in ("markdown", "content", "text"):
        if key in response_data and isinstance(response_data[key], str):
            return strip_markdown_fence(response_data[key])

    inner = response_data.get("result")
    if isinstance(inner, str):
        try:
            inner = json.loads(inner)
        except json.JSONDecodeError:
            return strip_markdown_fence(inner)
    elif inner is None:
        inner = response_data

    if isinstance(inner, dict):
        result_field = inner.get("result")
        if isinstance(result_field, str):
            try:
                inner = json.loads(result_field)
            except json.JSONDecodeError:
                return strip_markdown_fence(result_field)
        elif isinstance(result_field, dict):
            inner = result_field

    if isinstance(inner, dict):
        choices = inner.get("choices")
        if isinstance(choices, list) and choices:
            msg = choices[0].get("message") or choices[0]
            content = msg.get("content") if isinstance(msg, dict) else None
            if isinstance(content, str):
                return strip_markdown_fence(content)

        for key in ("markdown", "content", "text", "data"):
            val = inner.get(key)
            if isinstance(val, str):
                return strip_markdown_fence(val)

    return strip_markdown_fence(json.dumps(response_data, ensure_ascii=False))


class VLMClient:
    """FinixDoc 视觉文档解析 HTTP 客户端。"""

    def __init__(
        self,
        api_url: str = DEFAULT_API_URL,
        user_id: str = DEFAULT_USER_ID,
        api_key: str = DEFAULT_API_KEY,
        max_workers: int = 4,
        cache_dir: Optional[Path] = None,
        max_retries: int = 6,
        retry_delay: float = 1.0,
        timeout: int = 120,
    ) -> None:
        self.api_url = api_url or DEFAULT_API_URL
        self.user_id = user_id or os.environ.get("FINIXDOC_USER_ID", DEFAULT_USER_ID)
        self.api_key = api_key or os.environ.get("FINIXDOC_API_KEY", DEFAULT_API_KEY)
        self.max_workers = max_workers
        self.cache_dir = Path(cache_dir) if cache_dir else Path(".cache/vlm")
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.timeout = timeout
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _image_to_png_bytes(self, img: Image.Image | Path | str) -> bytes:
        if isinstance(img, (str, Path)):
            img = Image.open(img).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def _image_hash(self, png_bytes: bytes) -> str:
        return hashlib.sha256(png_bytes).hexdigest()

    def _read_cache(self, key: str) -> Optional[str]:
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            with open(path, encoding="utf-8") as f:
                return json.load(f).get("text")
        return None

    def _write_cache(self, key: str, text: str) -> None:
        if not text.strip():
            return
        path = self.cache_dir / f"{key}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"text": text}, f, ensure_ascii=False)

    def _call_api_once(self, png_bytes: bytes, file_name: str) -> str:
        files = {"file": (file_name, png_bytes, "image/png")}
        data = {
            "userId": self.user_id,
            "apiKey": self.api_key,
            "fileName": file_name,
        }
        resp = requests.post(
            self.api_url,
            data=data,
            files=files,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return extract_markdown(resp.json())

    def parse_image(
        self,
        image: Image.Image | Path | str,
        file_name: str,
        use_cache: bool = True,
    ) -> str:
        """上传单张图像并返回 Markdown（无 prompt 字段）。"""
        if not self.api_key:
            return "[VLM stub: 未设置 FINIXDOC_API_KEY]"

        png_bytes = self._image_to_png_bytes(image)
        cache_key = self._image_hash(png_bytes)
        if use_cache:
            cached = self._read_cache(cache_key)
            if cached is not None:
                if _looks_like_vlm_error(cached):
                    print(f"[VLM] cache hit but looks like error payload, drop: {cached[:120]!r}")
                    return ""
                return cached

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                text = self._call_api_once(png_bytes, file_name)
                if _looks_like_vlm_error(text):
                    # VLM 返回错误响应体：视为可重试失败，不立即返回空串
                    last_err = RuntimeError(f"VLM error payload: {text[:120]!r}")
                    print(f"[VLM] response looks like error payload (attempt {attempt + 1}/{self.max_retries}), retry: {text[:120]!r}")
                    time.sleep(self.retry_delay * (attempt + 1))
                    continue
                if use_cache:
                    self._write_cache(cache_key, text)
                return text
            except Exception as exc:
                last_err = exc
                print(f"[VLM] call failed (attempt {attempt + 1}/{self.max_retries}): {exc}")
                time.sleep(self.retry_delay * (attempt + 1))

        # 全部重试失败：抛异常中断整个流程，避免错误 tile 进入下游
        raise RuntimeError(f"VLM failed after {self.max_retries} retries: {last_err}")

    def batch_parse(
        self,
        items: list[tuple[str, Image.Image | Path | str]],
        use_cache: bool = True,
    ) -> list[str]:
        """并发批量上传；每项为 (file_name, image)。"""
        results: list[str] = [""] * len(items)
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {
                pool.submit(self.parse_image, img, file_name, use_cache): i
                for i, (file_name, img) in enumerate(items)
            }
            with tqdm(total=len(items), desc="VLM API") as pbar:
                for fut in as_completed(futures):
                    idx = futures[fut]
                    results[idx] = fut.result()
                    pbar.update(1)
        return results
