"""갈래 없는 판(비교 기준선)을 입력 카드 하나로 돌린다. 하네스(run.py)와 같은 소스·모델·상한·기록이고,
물음을 갈래로 나누지 않는 것만 다르다(litharness/baseline.py).

실행(macOS: 전원을 연결하고 덮개를 연 채로):
  cd 04_구현
  caffeinate -i -s python3 run_baseline.py 입력카드.json [--benchmarks 기준문헌.md] [--cap-usd 1.5]
  python3 run_baseline.py 입력카드.json --dry   # 키·지시문·계산된 소스 몫과 검색어 수만 확인(호출 없음)

실행 폴더는 runs/<시각>-<id>-baseline/이고 environment.json의 config.note.variant가 "baseline"이다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from litharness.baseline import (NAMES_PROMPT_PATH, PROMPT_PATH, UNIFIED, VARIANT, BaselineSlots, baseline_handlers,  # noqa: E402
                                 baseline_settings, baseline_time_limits, harness_quotas)
from litharness.benchmarks import check_run, load_doi_list  # noqa: E402
from litharness.config import Settings  # noqa: E402
from litharness.llm.anthropic_slots import MODEL, SLOT_MODEL, CostMeter, load_prompts  # noqa: E402
from litharness.llm_gate import LLMGate  # noqa: E402
from litharness.pool import BRANCHES, DocumentPool  # noqa: E402
from litharness.runlog import RunRecorder, scan_for_secrets  # noqa: E402
from litharness.runner import Runner  # noqa: E402
from litharness.s1_rules import seed_input_card  # noqa: E402
from litharness.s2_rules import academy_text, allocate  # noqa: E402
from litharness.sources import KciClient, OpenAlexClient  # noqa: E402
from litharness.sources.cache import CachingTransport, CallLedger, openalex_remaining_usd  # noqa: E402
from litharness.stages import Context  # noqa: E402
from litharness.baseline import judgment_from_run, needs_judgment, write_baseline_reports  # noqa: E402
from run import KEY_NAMES, missing_keys, read_env  # noqa: E402


def plan(card: dict, judgment: dict | None = None) -> tuple[Settings, dict, dict]:
    """(설정, 시간 상한, 계산 내역). 소스 몫은 하네스의 몫 함수를 다섯 갈래에 불러 더한 값과 같다.
    judgment: 짝이 되는 하네스 실행 S1의 학계 소스 판정(표시 말이 없는 카드에서 몫이 하네스와 같아지게)."""
    base = Settings()
    text = academy_text(card)   # 하네스와 같은 칸(대상, 대상 분야, 자료와 표현)으로 학계 소스를 정한다
    judged = {s: v.get("related") for s, v in (judgment or {}).items()}
    settings = baseline_settings(text, base, judged=judged)
    limits = baseline_time_limits(settings)
    detail = {
        "harness_quotas_sum": harness_quotas(text, base, judged=judged),
        "harness_recheck_quotas_sum": harness_quotas(text, base, cap=base.recheck_cap, judged=judged),
        "quotas": allocate(UNIFIED, text, settings=settings, judged=judged).quotas,
        "recheck_quotas": allocate(UNIFIED, text, settings=settings, judged=judged,
                                   cap=settings.recheck_cap).quotas,
        "academy_judgment": judgment or {},
        "branch_cap": settings.branch_cap, "recheck_cap": settings.recheck_cap,
        "max_terms_per_lang": settings.max_terms_per_lang, "max_term_words": settings.max_term_words,
        "recheck_detail_max": settings.recheck_detail_max,
    }
    return settings, limits, detail


def main(argv: list[str] | None = None, env_path: Path = HERE / ".env") -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("card")
    ap.add_argument("--cap-usd", type=float, default=1.5, help="이 실행의 LLM 비용 상한(달러)")
    ap.add_argument("--max-concurrent", type=int, default=8, help="LLM 동시 호출 수(S3는 그 절반)")
    ap.add_argument("--wall-sec", type=float, default=3600)
    ap.add_argument("--min-openalex-usd", type=float, default=0.3, help="OpenAlex 남은 하루 예산이 이보다 적으면 시작 안 함")
    ap.add_argument("--kci-limit", type=int, default=400, help="이 실행의 KCI 실제 호출 상한")
    ap.add_argument("--openalex-limit", type=int, default=300, help="이 실행의 OpenAlex 실제 호출 상한")
    ap.add_argument("--benchmarks", default=None, help="기준 문헌 파일(표의 'DOI 10.…' 줄). 실행 뒤 결과와 대조")
    ap.add_argument("--dry", action="store_true", help="키·지시문·설정만 확인하고 아무것도 부르지 않음")
    ap.add_argument("--judged-from", default=None,
                    help="짝이 되는 하네스 실행 폴더. 카드에 한국을 가리키는 말이 없으면 그 실행 S1의 KCI 판정을 그대로 쓴다")
    args = ap.parse_args(argv)

    env = read_env(env_path)
    missing = missing_keys(env)
    if missing:
        print(f"키가 없어 시작하지 않음: {', '.join(missing)} (.env)")
        return 2
    llm_key, kci_key, oa_key = (env[k] for k in KEY_NAMES)
    secrets = [llm_key, kci_key, oa_key]
    card = json.loads(Path(args.card).read_text(encoding="utf-8"))
    try:
        judgment = judgment_from_run(Path(args.judged_from), card) if args.judged_from else {}
    except ValueError as e:
        print(f"--judged-from: {e}")
        return 2
    if any((v or {}).get("by") == "연결 안 됨" for v in judgment.values()):
        print("짝 실행에서 KCI가 연결되지 않아 판정이 없다. 같은 조건으로 비교할 수 없어 시작하지 않음")
        return 2
    if needs_judgment(card) and not judgment and not args.dry:
        print("카드에 한국을 가리키는 말이 없어 하네스는 S1에서 KCI를 찾을지 LLM으로 판정한다. 같은 판정을 쓰도록 "
              "--judged-from <짝이 되는 하네스 실행 폴더>를 주세요")
        return 2
    settings, limits, detail = plan(card, judgment)
    settings.branch_workers = args.max_concurrent
    prompts = load_prompts()
    if args.dry:
        print(f"갈래 없는 판: 키 {len(KEY_NAMES)}개 있음, 지시문 {len(prompts)}개 + {PROMPT_PATH.name}·"
              f"{NAMES_PROMPT_PATH.name}(baseline/), "
              f"모델 {MODEL}(S6 {SLOT_MODEL.get('s6_check', MODEL)})")
        print(f"소스 몫 {json.dumps(detail['quotas'], ensure_ascii=False)} "
              f"(하네스 다섯 갈래 합 {json.dumps(detail['harness_quotas_sum'], ensure_ascii=False)}), "
              f"재검색 몫 {json.dumps(detail['recheck_quotas'], ensure_ascii=False)}")
        print(f"검색어 언어별 {detail['max_terms_per_lang']}개(세 낱말까지), 후보 상한 {detail['branch_cap']}, "
              f"재검색 상한 {detail['recheck_cap']}, KCI 상세 조회 상한 {detail['recheck_detail_max']}, "
              f"재검색 문턱 근거 논문 {settings.recheck_min_papers}편 미만")
        print(f"설정 {json.dumps(settings.as_dict(), ensure_ascii=False)}")
        print(f"시간 상한 {json.dumps(limits, ensure_ascii=False)}")
        return 0

    oa_before = openalex_remaining_usd(oa_key)
    print(f"OpenAlex 남은 하루 예산(실행 전): {oa_before}")
    if oa_before is not None and oa_before < args.min_openalex_usd:
        print(f"OpenAlex 예산이 {args.min_openalex_usd}달러보다 적어 시작하지 않음")
        return 3

    run_limits = {"cap_usd": args.cap_usd, "KCI": args.kci_limit, "OpenAlex": args.openalex_limit,
                  "max_concurrent": args.max_concurrent, "wall_sec": args.wall_sec}
    import time
    import uuid
    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6] + "-" + VARIANT
    rec = RunRecorder(HERE / "runs", config={"llm": MODEL, "settings": settings.as_dict(), "time_limits": limits,
                                             "sources": ["KCI", "OpenAlex"], "limits": run_limits,
                                             "note": {"variant": VARIANT, "plan": detail}},
                      secrets=secrets, run_id=run_id)
    ledger = CallLedger(HERE / "ledger" / "source_calls.json", {"KCI": args.kci_limit, "OpenAlex": args.openalex_limit})
    cache = HERE / "source_cache"
    kt = CachingTransport("KCI", cache, ledger, [kci_key])
    ot = CachingTransport("OpenAlex", cache, ledger, [oa_key])
    clients = {"KCI": KciClient(kci_key, transport=kt, raw_dir=rec.raw_dir),
               "OpenAlex": OpenAlexClient(api_key=oa_key, transport=ot, raw_dir=rec.raw_dir)}
    meter = CostMeter(args.cap_usd, HERE / "ledger" / "llm_spend.jsonl",
                      on_entry=lambda e: rec._append_line("llm_requests.jsonl", {**e, "run_id": rec.run_id}))
    import anthropic  # 실제 실행에서만 필요하다
    sdk = anthropic.Anthropic(api_key=llm_key, max_retries=0)
    llm = BaselineSlots(sdk, meter, secrets=secrets)
    pool = DocumentPool(time_limits=limits)
    ctx = Context(pool, llm, clients, settings=settings,
                  gate=LLMGate(timeout_sec=600, max_concurrent=args.max_concurrent, secrets=secrets))
    rec.attach(pool, ctx.usage)
    seed_input_card(pool, card)
    out = Runner(ctx, handlers=baseline_handlers(judgment), poll_sec=0.05).run(wall_limit_sec=args.wall_sec)

    limit_hit = {"KCI": kt.refused > 0, "OpenAlex": ot.refused > 0}
    outcome = {**out.as_dict(), "peak_concurrent_llm": ctx.gate.peak_concurrent, "variant": VARIANT,
               "source_limit_hit": limit_hit}
    bad = rec.finish(pool, outcome, clients, ctx.usage)
    rec.write_json("llm_cost_summary.json", meter.summary())
    sources = {"KCI": kt.summary(), "OpenAlex": ot.summary(), "this_run": ledger.this_run, "all_runs": ledger.total,
               "limit_hit": limit_hit}
    oa_after = openalex_remaining_usd(oa_key)
    sources["openalex_remaining_usd"] = {"before": oa_before, "after": oa_after}
    rec.write_json("source_summary.json", sources)
    summary = write_baseline_reports(rec.dir, card, list(meter.entries), sources, outcome, redact=rec._text)
    if args.benchmarks:
        report = check_run(rec.dir, load_doi_list(Path(args.benchmarks)))
        rec.write_json("benchmarks.json", report)
        for r in report:
            print(f"기준 문헌 {r['doi']}: {r['verdict']}")
    bad = sorted(set(bad) | set(scan_for_secrets(rec.dir, secrets)))

    s = meter.summary()["total"]
    status = {st: (pool.done_of(st).content.get("status") if pool.done_of(st) else None)
              for st in ("S1", *BRANCHES, "S3", "S4", "S5", "S6", "assemble")}
    print(f"실행 {rec.run_id}: 끝남 {out.finished}, {out.elapsed_sec:.0f}초")
    print(f"단계 상태 {json.dumps(status, ensure_ascii=False)}")
    print(f"LLM 요청 {s['requests']}(실패 {s['failed']}, 잘림 {s['truncated']}), 입력 {s['input_tokens']}, "
          f"출력 {s['output_tokens']}, 비용 ${s['cost_usd']:.4f}, 10만 토큰 넘은 요청 {s['over_100k']}")
    if s.get("unpriced"):
        print(f"단가 미확인 모델의 요청 {s['unpriced']}개: 위 비용에 들어 있지 않음(llm_cost_summary.json의 자리별 토큰 참고)")
    print(f"소스 실제 호출: KCI {kt.network_calls}(보관본 {kt.hits}), OpenAlex {ot.network_calls}(보관본 {ot.hits}), "
          f"OpenAlex 예산 소진 {ot.exhausted is not None}")
    if any(limit_hit.values()):
        print(f"소스 호출 상한에 닿음: {json.dumps(limit_hit, ensure_ascii=False)} (KCI 거절 {kt.refused}, OpenAlex 거절 {ot.refused})")
    print(f"OpenAlex 남은 하루 예산(실행 뒤): {oa_after}")
    print(f"S6 판정 {json.dumps(summary['s6_verdicts'], ensure_ascii=False)}")
    print(f"키가 든 파일 {len(bad)}개")
    if not out.valid:
        print(f"무효(중단 {out.suspended_sec:.0f}초): 프로세스가 멈춰 있었다. 이 실행의 결과는 쓰지 않는다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
