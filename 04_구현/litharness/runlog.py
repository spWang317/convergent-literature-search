"""실행마다 폴더 하나에 기록한다: 문서 풀(올라오는 대로), 입력 카드, 결과, 실행 환경, 소스 호출, 사건.

API 키는 설정값에도 원자료에도 남기지 않는다.
- 설정값은 허용한 이름만 옮긴다(SAFE_CONFIG_KEYS).
- 파일을 쓸 때마다 알려진 키 값과 <key> 요소를 가린다. 본문 속 다른 사이트 주소의 key= 값은 건드리지 않는다
  (지우면 JSON이 깨진다).
- 실행이 끝나면 scan_for_secrets로 폴더 전체에 키 값이 없는지 확인한다.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import threading
import time
import uuid
from importlib import metadata
from pathlib import Path

from .pool import INPUT_CARD, RESULT, Document, DocumentPool
from .sources.redact import redact

PACKAGE_DIR = Path(__file__).resolve().parent
SAFE_CONFIG_KEYS = ("settings", "time_limits", "model", "sources", "llm", "limits", "previous_run_id", "note")


def script_hashes(root: Path = PACKAGE_DIR) -> dict[str, str]:
    return {str(p.relative_to(root.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*.py"))}


def prompt_hashes(root: Path = PACKAGE_DIR) -> dict[str, str]:
    """지시문 파일(llm/prompts/*.md)의 SHA-256. 실행마다 어떤 지시문으로 돌았는지 남긴다."""
    return {str(p.relative_to(root.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*.md"))}


def environment(config: dict) -> dict:
    pkgs = {}
    for name in ("anthropic", "httpx", "pydantic"):
        try:
            pkgs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pkgs[name] = None
    from . import __version__
    return {"python": sys.version, "platform": platform.platform(), "litharness": __version__, "packages": pkgs,
            "script_sha256": script_hashes(), "prompt_sha256": prompt_hashes(), "config": {k: config[k] for k in SAFE_CONFIG_KEYS if k in config},
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}


def scan_for_secrets(run_dir: Path, secrets: list[str]) -> list[str]:
    """폴더의 파일 가운데 키 값이 들어 있는 것(있으면 안 됨). 값은 돌려주지 않는다."""
    bad = []
    enc = [s.encode("utf-8") for s in secrets if s]
    for p in Path(run_dir).rglob("*"):
        if p.is_file():
            data = p.read_bytes()
            if any(s in data for s in enc):
                bad.append(str(p))
    return bad


class RunRecorder:
    def __init__(self, base_dir: Path, config: dict | None = None, secrets: list[str] | None = None,
                 run_id: str | None = None):
        self.run_id = run_id or time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        self.dir = Path(base_dir) / self.run_id
        self.dir.mkdir(parents=True, exist_ok=False)
        self._secrets = [s for s in (secrets or []) if s]   # KCI 키, OpenAlex 키, LLM API 키 등
        self.config = dict(config or {})
        self._write_lock = threading.Lock()
        self.write_json("environment.json", environment(self.config))

    @property
    def raw_dir(self) -> Path:
        return self.dir / "raw"

    def _text(self, text: str) -> str:
        return redact(text, self._secrets)

    def write_json(self, name: str, obj) -> Path:
        p = self.dir / name
        p.write_text(self._text(json.dumps(obj, ensure_ascii=False, indent=1)), encoding="utf-8")
        return p

    def add_secrets(self, secrets) -> None:
        self._secrets += [s for s in secrets if s and s not in self._secrets]

    def _append_line(self, name: str, obj) -> None:
        line = self._text(json.dumps(obj, ensure_ascii=False)) + "\n"
        with self._write_lock:
            with (self.dir / name).open("a", encoding="utf-8") as f:
                f.write(line)

    def attach(self, pool: DocumentPool, usage=None) -> None:
        """문서 풀(pool.jsonl)과 LLM 호출 기록(llm_calls.jsonl)을 올라오는 대로 쓴다."""
        def on_post(doc: Document) -> None:
            self._append_line("pool.jsonl", doc.to_dict())
            if doc.kind == INPUT_CARD:
                self.write_json("input_card.json", doc.content)
            if doc.kind == RESULT:
                self.write_json("result.json", doc.content)

        pool.add_listener(on_post)
        if usage is not None:
            usage.add_listener(lambda entry: self._append_line("llm_calls.jsonl", entry))

    def finish(self, pool: DocumentPool, outcome: dict, clients: dict | None = None, usage=None) -> list[str]:
        """마무리 기록(소스 호출, LLM 사용량 요약, 문서 풀, 결과)을 쓰고 키 검사 결과(키가 든 파일 목록,
        비어야 함)를 돌려준다. 연결들이 가진 키도 가리기·검사 대상에 더한다."""
        for c in (clients or {}).values():
            self.add_secrets(getattr(c, "secrets", []))
        calls = [e for c in (clients or {}).values() for e in getattr(getattr(c, "caller", None), "log", [])]
        self.write_json("source_calls.json", calls)
        if usage is not None:
            self.write_json("llm_usage_summary.json", usage.summary())
        self.write_json("pool_final.json", pool.dump())
        self.write_json("outcome.json", {**outcome, "rejected_posts": pool.rejected,
                                         "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        return scan_for_secrets(self.dir, self._secrets)
