"""시작 조건이 갖춰진 단계를 띄우고, 시간 상한과 끝남 규칙을 지킨다.

- 단계는 각자 데몬 스레드에서 돈다. 시간 상한을 넘기면 규칙이 "시간 초과" 완료를 올린다. 그 단계는
  다음 소스·LLM 호출 전에 자기 완료를 보고 멈추고, 늦게 올리는 문서는 풀이 거절한다.
  실행기는 시간을 넘긴 스레드가 끝나기를 기다리지 않는다.
- 처리기가 예외로 끝나거나 완료 없이 끝나면 규칙이 "실패" 완료를 대신 올린다(그때까지의 수와 함께).
- S0가 정상이 아니면 진행하지 않는다(설계 S0 f).
- 처리기가 없는 단계(S0)는 문서를 직접 넣어야 시작된다(s1_rules.seed_input_card).
- 실행 시간 한도는 잠자기 동안 멈추는 시계(time.monotonic)로 잰다. 순환마다 벽시계 증가와 이 시계 증가의
  차이를 보고, 문턱(30초)을 넘으면 프로세스가 멈춰 있었던 것으로 보고 사건 "프로세스 중단"을 남긴다.
  중단이 한 번이라도 있으면 실행 결과에 valid=False와 멈춘 시간의 합(suspended_sec)을 적는다.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from .pool import ASSEMBLE, RULE, S0, S1, ST_FAILED, ST_OK, STAGES, StageClosedError
from .s1_rules import run_s1
from .sources.redact import safe_error
from .stages import DEFAULT_HANDLERS, Context


@dataclass
class RunOutcome:
    finished: bool                                   # 결과 조립의 완료가 올라왔는지
    stuck: list[str] = field(default_factory=list)   # 완료가 없는 단계
    errors: dict[str, str] = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    elapsed_sec: float = 0.0                         # 잠자기 동안 멈추는 시계로 잰 시간
    suspended_sec: float = 0.0                       # 프로세스가 멈춰 있던 시간의 합(벽시계 − 멈추는 시계)
    valid: bool = True                               # 중단이 없었는지

    def as_dict(self) -> dict:
        return {"finished": self.finished, "stuck": self.stuck, "errors": self.errors, "events": self.events,
                "elapsed_sec": round(self.elapsed_sec, 1), "suspended_sec": round(self.suspended_sec, 1),
                "valid": self.valid}


class Runner:
    def __init__(self, ctx: Context, handlers: dict | None = None, poll_sec: float = 0.02,
                 wall_clock=time.time, mono_clock=time.monotonic, suspend_threshold_sec: float = 30.0):
        self.ctx = ctx
        self.wall_clock, self.mono_clock = wall_clock, mono_clock
        self.suspend_threshold_sec = suspend_threshold_sec
        self.handlers = dict({S1: run_s1, **DEFAULT_HANDLERS} if handlers is None else handlers)
        self.poll_sec = poll_sec
        self.threads: dict[str, threading.Thread] = {}
        self.errors: dict[str, str] = {}
        self.events: list[dict] = []
        self._secrets = [s for c in ctx.clients.values() for s in getattr(c, "secrets", [])]

    def _event(self, what: str, stage: str, note: str = "") -> None:
        self.events.append({"t": round(self.wall_clock(), 3), "event": what, "stage": stage, "note": note})

    def _wrap(self, stage: str):
        pool = self.ctx.pool

        def target():
            try:
                self.handlers[stage](self.ctx, stage)
            except StageClosedError:
                self._event("늦은 작업 멈춤", stage)
                return
            except Exception as e:  # noqa: BLE001 어떤 경우에도 완료를 올린다
                self.errors[stage] = safe_error(e, self._secrets)
                self._event("예외", stage, self.errors[stage])
            if not pool.is_closed(stage):
                try:
                    pool.post_done(RULE, ST_FAILED, of=stage, meta={"posted_by": "runner"},
                                   error=self.errors.get(stage, "완료 없이 끝남"),
                                   fields_fn=lambda: pool.rule_done_fields(stage))
                    self._event("실패", stage)
                except StageClosedError:
                    pass

        return target

    def _startable(self) -> list[str]:
        pool = self.ctx.pool
        return [st for st in STAGES if st not in self.threads and st in self.handlers
                and not pool.is_closed(st) and pool.is_ready(st)]

    def step(self) -> None:
        for d in self.ctx.pool.enforce_timeouts():
            self._event("시간 초과", d.tag)
        for st in self._startable():
            t = threading.Thread(target=self._wrap(st), name=f"stage-{st}", daemon=True)
            self.threads[st] = t
            self._event("시작", st)
            t.start()

    def run(self, wall_limit_sec: float | None = None) -> RunOutcome:
        pool = self.ctx.pool
        t0 = self.mono_clock()
        last_wall, last_mono = self.wall_clock(), t0
        suspended = 0.0
        while not pool.is_closed(ASSEMBLE):
            now_wall, now_mono = self.wall_clock(), self.mono_clock()
            gap = (now_wall - last_wall) - (now_mono - last_mono)
            if gap > self.suspend_threshold_sec:
                suspended += gap
                self._event("프로세스 중단", "", f"{gap:.0f}초")
            last_wall, last_mono = now_wall, now_mono
            s0 = pool.done_of(S0)
            if s0 is not None and s0.content.get("status") != ST_OK and not pool.is_closed(S1):
                self._event("멈춤", S0, f"S0 완료 상태 {s0.content.get('status')}")
                break
            self.step()
            running = [s for s, t in self.threads.items() if t.is_alive() and not pool.is_closed(s)]
            if not running and not self._startable():
                break
            if wall_limit_sec is not None and self.mono_clock() - t0 > wall_limit_sec:
                self._event("멈춤", "", "실행 시간 한도")
                break
            time.sleep(self.poll_sec)
        stuck = [s for s in STAGES if not pool.is_closed(s)]
        return RunOutcome(pool.is_closed(ASSEMBLE), stuck, dict(self.errors), list(self.events),
                          self.mono_clock() - t0, round(suspended, 3), suspended == 0.0)
