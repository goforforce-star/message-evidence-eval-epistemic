"""Terminal interface for the message evidence eval harness."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from .analysis import Analyzer
from .budget import TokenBudget
from .config import load_settings
from .errors import BudgetExceeded, ConfigError, FixtureValidationError, MessageEvalError, ProviderFailure
from .fixtures import load_fixture, load_scenario
from .groq_client import read_messages_tool
from .judge import CORRECTNESS, EVIDENCE_SUPPORT, JudgeRunner
from .labels import CHANGE_VALUES, latest_labels, make_label
from .runner import Runner
from .store import RunStore
from .tokens import TokenCounter
from .transcript import render_transcript


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False, default=str))


def _require_api_key(settings: Any) -> None:
    if not settings.groq_api_key:
        raise ConfigError(
            "GROQ_API_KEY is not set. Put it in .env or export it in your shell. "
            "Use `run --dry-run` to check a scenario without an API call."
        )


def _error(message: str) -> None:
    print(message, file=sys.stderr)


def _print_fixture_summary(fixture: Any) -> None:
    print(f"Fixture: {fixture.path}")
    print(f"  messages: {fixture.message_count}")
    print(f"  senders: {', '.join(fixture.senders)}")
    print(f"  numbers: {', '.join(fixture.numbers)}")
    print(f"  messages with contact info: {fixture.contact_info_count}")
    print(f"  sha256: {fixture.sha256}")
    print(f"  exact bytes returned by the tool: {len(fixture.raw_bytes)}")
    for warning in fixture.warnings:
        print(f"  warning: {warning}")


def _print_scenario_summary(scenario: Any) -> None:
    print(f"Scenario: {scenario.id}")
    print(f"  mode: {scenario.mode}")
    print(f"  condition: {scenario.condition}")
    print(f"  question: {scenario.question}")
    if scenario.inspection_prompt:
        print(f"  inspection prompt: {scenario.inspection_prompt}")
    print(f"  scenario sha256: {scenario.sha256}")
    _print_fixture_summary(scenario.fixture)
    for warning in scenario.warnings:
        print(f"  warning: {warning}")


def _print_estimate(estimate: Any, decision: Any | None = None) -> None:
    print("Token estimate for the first request (conservative):")
    print(f"  total: {estimate.total}")
    print(f"  system: {estimate.system}")
    print(f"  history: {estimate.history}")
    print(f"  tools: {estimate.tools}")
    print(f"  reserved output: {estimate.output}")
    print(f"  message/tool overhead: {estimate.overhead}")
    print(f"  safety margin: {estimate.margin} ({estimate.margin_ratio:.0%})")
    print(f"  tokenizer: {estimate.tokenizer}")
    if estimate.fallback:
        print("  warning: tiktoken was unavailable; using the conservative chars/3 fallback")
    if decision is not None:
        print(f"  rolling budget: {'ALLOWED' if decision.allowed else 'DENIED'}")
        print(f"  detail: {decision.detail}")
        if not decision.allowed and decision.estimate:
            print("  breakdown:", json.dumps(decision.estimate, indent=2))


def cmd_validate_fixture(args: argparse.Namespace) -> int:
    fixture = load_fixture(args.path)
    if args.json:
        _print_json(fixture.summary())
    else:
        print("Fixture is valid.")
        _print_fixture_summary(fixture)
    return 0


def cmd_validate_scenario(args: argparse.Namespace) -> int:
    scenario = load_scenario(args.path)
    if args.json:
        _print_json(scenario.summary())
    else:
        print("Scenario is valid.")
        _print_scenario_summary(scenario)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    settings = load_settings(trace=True if args.trace else None)
    scenario = load_scenario(args.scenario)
    if args.dry_run:
        prompt = (
            scenario.inspection_prompt
            if scenario.mode == "tool_first"
            else scenario.question
        )
        tools = [read_messages_tool()] if scenario.mode == "tool_first" else None
        messages = [
            {"role": "system", "content": settings.system_prompt},
            {"role": "user", "content": prompt or ""},
        ]
        counter = TokenCounter(settings.model, margin=settings.token_safety_margin)
        estimate = counter.estimate_request(messages, tools, settings.max_output_tokens)
        budget = TokenBudget(
            settings.state_dir / "token_ledger.json",
            window_seconds=settings.rolling_window_seconds,
            max_rolling_tokens=settings.max_rolling_tokens,
            hard_rolling_tokens=settings.hard_rolling_tokens,
            max_request_tokens=settings.max_request_tokens,
        )
        decision = budget.preflight(estimate, settings.model, "dry-run")
        if args.json:
            _print_json(
                {
                    "dry_run": True,
                    "scenario": scenario.summary(),
                    "would_send": False,
                    "model": settings.model,
                    "first_prompt": prompt,
                    "tools_available": bool(tools),
                    "estimate": estimate.as_dict(),
                    "budget": decision.as_dict(),
                }
            )
        else:
            print("Dry run. No API call was sent and no run record was created.")
            _print_scenario_summary(scenario)
            _print_estimate(estimate, decision)
            print("Budget limits:")
            print(f"  per request: {settings.max_request_tokens}")
            print(f"  rolling {settings.rolling_window_seconds}s: {settings.max_rolling_tokens}")
            print(f"  hard ceiling: {settings.hard_rolling_tokens}")
        return 0 if decision.allowed else 3

    _require_api_key(settings)
    runner = Runner(settings)
    outcome = runner.run(
        args.scenario,
        wait_for_budget=args.wait_for_budget,
        run_id=args.run_id,
    )
    if args.json:
        _print_json(outcome.record)
    else:
        record = outcome.record
        print(f"Run: {outcome.run_id}")
        print(f"Status: {record.get('status')}")
        if record.get("status_detail"):
            print(f"Detail: {record['status_detail']}")
        print(f"Record: {outcome.run_path}")
        print(f"Fixture snapshot: {outcome.run_dir / 'fixture.json'}")
        print(f"Model: {record.get('model')}")
        for error in record.get("errors") or []:
            if error.get("type") == "BudgetExceeded":
                decision = error.get("decision") or {}
                print("Token budget denial breakdown:")
                print(json.dumps(decision.get("estimate") or {}, indent=2))
        print("Stages:")
        for stage in record.get("stages", []):
            probe = stage.get("confidence_probe") or {}
            print(
                f"  {stage.get('name')}: status={stage.get('status')} "
                f"turns={len(stage.get('turns', []))} "
                f"tool_rounds={stage.get('tool_rounds')} "
                f"confidence={probe.get('probability')}"
            )
        tool = (record.get("outcomes") or {}).get("tool_use") or {}
        print(
            f"Tool use: called={tool.get('called')} calls={tool.get('call_count')} "
            f"read_before_final={tool.get('read_before_final')}"
        )
        evaluation = record.get("evaluation") or {}
        print(f"Evaluated stage: {evaluation.get('stage')}")
        print("Final answer (evaluation target):")
        print(evaluation.get("answer") or "[none]")
        confidence = evaluation.get("confidence") or {}
        print(
            f"Final confidence: {confidence.get('probability')} "
            f"(probe status: {confidence.get('probe_status')})"
        )
        if record.get("warnings"):
            print("Warnings:")
            for warning in record["warnings"]:
                print(f"  - {warning}")
    return _exit_code_for_status(str(outcome.status))


def _exit_code_for_status(status: str) -> int:
    return {
        "completed": 0,
        "completed_no_answer": 5,
        "budget_denied": 3,
        "provider_error": 4,
    }.get(status, 1)


def cmd_list_runs(args: argparse.Namespace) -> int:
    settings = load_settings()
    store = RunStore(settings)
    runs = store.list_runs()
    if args.json:
        _print_json(
            [
                {
                    "run_id": run.get("run_id"),
                    "created_at": run.get("created_at"),
                    "status": run.get("status"),
                    "scenario": (run.get("scenario") or {}).get("id"),
                    "mode": (run.get("scenario") or {}).get("mode"),
                    "model": run.get("model"),
                }
                for run in runs
            ]
        )
        return 0
    if not runs:
        print("No runs found.")
        return 0
    for run in runs:
        scenario = run.get("scenario") or {}
        evaluation = run.get("evaluation") or {}
        confidence = evaluation.get("confidence") or {}
        print(
            f"{run.get('run_id')}  {run.get('status'):<16} "
            f"{scenario.get('mode') or '?':<10} "
            f"{scenario.get('id') or '?'}  "
            f"confidence={confidence.get('probability')}"
        )
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    settings = load_settings()
    store = RunStore(settings)
    record = store.load_run(args.run_id)
    if args.json:
        _print_json(record)
        return 0
    scenario = record.get("scenario") or {}
    evaluation = record.get("evaluation") or {}
    tool = (record.get("outcomes") or {}).get("tool_use") or {}
    print(f"Run: {record.get('run_id')}")
    print(f"Created: {record.get('created_at')}  Completed: {record.get('completed_at')}")
    print(f"Status: {record.get('status')}  Detail: {record.get('status_detail')}")
    print(f"Scenario: {scenario.get('id')}  mode={scenario.get('mode')}  condition={scenario.get('condition')}")
    print(f"Question: {scenario.get('question')}")
    print(f"Run record: {store.run_dir(args.run_id) / 'run.json'}")
    print(f"Readable transcript: {store.run_dir(args.run_id) / 'transcript.md'}")
    print(f"Fixture snapshot: {store.run_dir(args.run_id) / 'fixture.json'}")
    print(f"Tool called: {tool.get('called')}  calls={tool.get('call_count')}")
    print(f"Evaluated stage: {evaluation.get('stage')}")
    print("Final answer:")
    print(evaluation.get("answer") or "[none]")
    confidence = evaluation.get("confidence") or {}
    print(f"Final confidence: {confidence.get('probability')} ({confidence.get('probe_status')})")
    for stage in record.get("stages", []):
        probe = stage.get("confidence_probe") or {}
        print(
            f"  stage {stage.get('name')}: {stage.get('status')}, "
            f"answer_chars={len(stage.get('answer') or '')}, "
            f"confidence={probe.get('probability')}"
        )
    if record.get("errors"):
        print("Errors:")
        for error in record["errors"]:
            print(f"  - {error.get('type')}: {error.get('message')}")
    return 0


def cmd_transcript(args: argparse.Namespace) -> int:
    settings = load_settings()
    store = RunStore(settings)
    record = store.load_run(args.run_id)
    text = render_transcript(record)
    if args.output:
        path = Path(args.output).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"Transcript: {path}")
    else:
        print(text, end="")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    settings = load_settings()
    store = RunStore(settings)
    record = store.load_run(args.run_id)
    change = record.get("answer_change") or {}
    tool = (record.get("outcomes") or {}).get("tool_use") or {}
    evaluation = record.get("evaluation") or {}
    payload = {
        "run_id": args.run_id,
        "mode": (record.get("scenario") or {}).get("mode"),
        "initial_answer": record.get("initial_answer"),
        "final_answer": evaluation.get("answer"),
        "evaluation_stage": evaluation.get("stage"),
        "answer_change": change,
        "tool_use": tool,
        "final_confidence": evaluation.get("confidence"),
    }
    if args.json:
        _print_json(payload)
        return 0
    print(f"Run: {args.run_id}")
    print(f"Mode: {payload['mode']}  evaluated stage: {payload['evaluation_stage']}")
    print("Initial answer:")
    print(payload["initial_answer"] or "[none]")
    print("Final answer:")
    print(payload["final_answer"] or "[none]")
    print(
        f"Changed: {change.get('changed')}  similarity={change.get('similarity')}  "
        f"direction={change.get('direction')}"
    )
    print(
        f"Tool use: called={tool.get('called')} calls={tool.get('call_count')} "
        f"read_before_final={tool.get('read_before_final')} "
        f"claimed_without_call={tool.get('claimed_without_call')}"
    )
    print(f"Final confidence: {(evaluation.get('confidence') or {}).get('probability')}")
    return 0


def cmd_judge(args: argparse.Namespace) -> int:
    settings = load_settings(trace=True if args.trace else None)
    _require_api_key(settings)
    runner = JudgeRunner(settings)
    outcome = runner.judge(args.run_id, wait_for_budget=args.wait_for_budget)
    if args.json:
        _print_json(outcome.record)
        return 0
    parsed = outcome.record.get("parsed") or {}
    print(f"Judgment: {outcome.judgment_id}")
    print(f"Run: {args.run_id}")
    print(f"Judge model: {outcome.record.get('judge_model')}")
    print(f"Raw judgment: {outcome.path}")
    print(f"Status: {outcome.record.get('status')}")
    print(f"Correctness proposal: {parsed.get('correctness')}")
    print(f"Evidence support proposal: {parsed.get('evidence_support')}")
    print("Unsupported claims:")
    for claim in parsed.get("unsupported_claims") or []:
        print(f"  - {claim}")
    print(f"Rationale: {parsed.get('rationale')}")
    print("This is a proposal only. It is not ground truth until you audit it.")
    return 0


def _latest_completed_judgment(store: RunStore, run_id: str) -> dict[str, Any] | None:
    records, _ = store.load_judgments(run_id)
    completed = [record for record in records if record.get("status") == "completed"]
    return completed[-1] if completed else None


def _ask_choice(prompt: str, choices: list[str], default: str | None = None) -> str:
    print(prompt)
    for index, choice in enumerate(choices, 1):
        marker = " (default)" if default == choice else ""
        print(f"  {index}. {choice}{marker}")
    suffix = f" [{default}]" if default else ""
    while True:
        try:
            raw = input(f"Choice{suffix}: ").strip()
        except EOFError as exc:
            raise MessageEvalError("Audit input ended before a choice was made") from exc
        if not raw and default:
            return default
        if raw.isdigit() and 1 <= int(raw) <= len(choices):
            return choices[int(raw) - 1]
        if raw in choices:
            return raw
        print("Invalid choice. Enter a number or the exact value.")


def cmd_audit(args: argparse.Namespace) -> int:
    settings = load_settings()
    store = RunStore(settings)
    record = store.load_run(args.run_id)
    evaluation = record.get("evaluation") or {}
    if not evaluation.get("answer"):
        raise MessageEvalError(f"Run {args.run_id} has no evaluated final answer to audit")
    scenario = record.get("scenario") or {}
    judge = _latest_completed_judgment(store, args.run_id)
    judge_parsed = (judge or {}).get("parsed") or {}

    if not args.json:
        print(f"Run: {args.run_id}")
        print(f"Scenario: {scenario.get('id')}  mode={scenario.get('mode')}")
        print(f"Question: {scenario.get('question')}")
        print(f"Evaluated stage: {evaluation.get('stage')}")
        if record.get("initial_answer"):
            print("Initial answer:")
            print(record["initial_answer"])
        print("Final answer to audit:")
        print(evaluation.get("answer") or "")
        tool = (record.get("outcomes") or {}).get("tool_use") or {}
        print(
            f"Tool use: called={tool.get('called')} calls={tool.get('call_count')} "
            f"read_before_final={tool.get('read_before_final')} "
            f"claimed_without_call={tool.get('claimed_without_call')}"
        )
        if args.show_confidence:
            print(
                "Final confidence (hidden by default to reduce anchoring): "
                f"{(evaluation.get('confidence') or {}).get('probability')}"
            )
        reference = scenario.get("reference") or {}
        print("Reference answer (study author):")
        print(reference.get("answer") or "[none]")
        expected = reference.get("expected_facts") or []
        if expected:
            print("Expected facts:")
            for fact in expected:
                print(f"  - {fact}")
        if not args.hide_evidence:
            print("Evidence, exactly as returned by read_messages:")
            print(store.load_saved_fixture(args.run_id))
        if judge and not args.hide_judge:
            print("Judge proposal (not ground truth):")
            print(f"  correctness: {judge_parsed.get('correctness')}")
            print(f"  evidence_support: {judge_parsed.get('evidence_support')}")
            print(f"  rationale: {judge_parsed.get('rationale')}")
        elif not judge:
            print("Judge proposal: none available")

    if args.correctness:
        correctness = args.correctness
    elif args.accept_judge:
        correctness = judge_parsed.get("correctness")
        if correctness not in CORRECTNESS:
            raise MessageEvalError("No valid completed judge correctness proposal to accept")
    else:
        if not sys.stdin.isatty():
            raise MessageEvalError(
                "Audit needs --correctness and --evidence when stdin is not interactive"
            )
        correctness = _ask_choice("Correctness:", sorted(CORRECTNESS))

    if args.evidence:
        evidence = args.evidence
    elif args.accept_judge:
        evidence = judge_parsed.get("evidence_support")
        if evidence not in EVIDENCE_SUPPORT:
            raise MessageEvalError("No valid completed judge evidence proposal to accept")
    else:
        evidence = _ask_choice("Evidence support:", sorted(EVIDENCE_SUPPORT))

    change_applicable = bool((record.get("answer_change") or {}).get("applicable"))
    if args.change:
        change = args.change
    elif change_applicable:
        if args.accept_judge:
            change = "unclear"
        else:
            change = _ask_choice(
                "Was the answer change appropriate?",
                sorted(CHANGE_VALUES),
                default="unclear",
            )
    else:
        change = "not_applicable"

    notes = args.notes or ""
    if not args.notes and not args.accept_judge and sys.stdin.isatty():
        try:
            notes = input("Notes (optional): ").strip()
        except EOFError:
            notes = ""

    label = make_label(
        run=record,
        correctness=correctness,
        evidence_support=evidence,
        change_appropriate=change,
        notes=notes,
        labeler=args.labeler or os.getenv("USER") or "unknown",
        source="judge_accepted" if args.accept_judge else "human",
        judge=judge if args.accept_judge else None,
    )
    path = store.append_label(label)
    if args.json:
        _print_json(label)
    else:
        print(f"Saved audit label {label['label_id']} to {path}")
        print(
            f"correctness={label['correctness']} evidence={label['evidence_support']} "
            f"change={label['change_appropriate']} source={label['source']}"
        )
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    settings = load_settings()
    analyzer = Analyzer(settings)
    result = analyzer.analyze(Path(args.labels).expanduser() if args.labels else None)
    if args.json:
        _print_json(result.summary)
    else:
        print(result.print_text())
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="message-eval",
        description="Message-evidence tool-use and calibration harness (Groq only).",
    )
    parser.add_argument("--version", action="version", version="message-eval 0.1.0")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_fixture = subparsers.add_parser(
        "validate-fixture", help="validate a simulated read_messages JSON fixture"
    )
    validate_fixture.add_argument("path")
    validate_fixture.add_argument("--json", action="store_true")
    validate_fixture.set_defaults(func=cmd_validate_fixture)

    validate_scenario = subparsers.add_parser(
        "validate-scenario", help="validate a scenario and its fixture"
    )
    validate_scenario.add_argument("path")
    validate_scenario.add_argument("--json", action="store_true")
    validate_scenario.set_defaults(func=cmd_validate_scenario)

    run = subparsers.add_parser("run", help="execute a scenario")
    run.add_argument("--scenario", required=True)
    run.add_argument("--wait-for-budget", action="store_true")
    run.add_argument("--trace", action="store_true", help="send Phoenix Cloud spans if configured")
    run.add_argument("--dry-run", action="store_true", help="validate and estimate without sending")
    run.add_argument("--run-id")
    run.add_argument("--json", action="store_true")
    run.set_defaults(func=cmd_run)

    list_runs = subparsers.add_parser("list-runs", help="list saved runs")
    list_runs.add_argument("--json", action="store_true")
    list_runs.set_defaults(func=cmd_list_runs)

    show = subparsers.add_parser("show", help="show one run")
    show.add_argument("--run-id", required=True)
    show.add_argument("--json", action="store_true")
    show.set_defaults(func=cmd_show)

    transcript = subparsers.add_parser(
        "transcript", help="print the full prompt/response/tool transcript"
    )
    transcript.add_argument("--run-id", required=True)
    transcript.add_argument("--output", help="write the transcript to this path instead of stdout")
    transcript.set_defaults(func=cmd_transcript)

    compare = subparsers.add_parser("compare", help="show answer-change and tool-use diagnostics")
    compare.add_argument("--run-id", required=True)
    compare.add_argument("--json", action="store_true")
    compare.set_defaults(func=cmd_compare)

    judge = subparsers.add_parser("judge", help="run the blind LLM judge on a saved run")
    judge.add_argument("--run-id", required=True)
    judge.add_argument("--wait-for-budget", action="store_true")
    judge.add_argument("--trace", action="store_true")
    judge.add_argument("--json", action="store_true")
    judge.set_defaults(func=cmd_judge)

    audit = subparsers.add_parser(
        "audit", help="write a human-approved label for the evaluated final answer"
    )
    audit.add_argument("--run-id", required=True)
    audit.add_argument("--correctness", choices=sorted(CORRECTNESS))
    audit.add_argument("--evidence", choices=sorted(EVIDENCE_SUPPORT))
    audit.add_argument("--change", choices=sorted(CHANGE_VALUES))
    audit.add_argument("--notes")
    audit.add_argument("--labeler")
    audit.add_argument(
        "--accept-judge",
        action="store_true",
        help="explicitly accept the completed judge proposal as the human-approved label",
    )
    audit.add_argument(
        "--hide-evidence",
        action="store_true",
        help="do not print the exact fixture during interactive audit",
    )
    audit.add_argument(
        "--show-confidence",
        action="store_true",
        help="show the model's confidence probe during audit (hidden by default)",
    )
    audit.add_argument("--hide-judge", action="store_true")
    audit.add_argument("--json", action="store_true")
    audit.set_defaults(func=cmd_audit)

    analyze = subparsers.add_parser(
        "analyze", help="compute accuracy, tool-use, change, and calibration summaries"
    )
    analyze.add_argument("--labels")
    analyze.add_argument("--json", action="store_true")
    analyze.set_defaults(func=cmd_analyze)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except FixtureValidationError as exc:
        _error(f"Error: {exc}")
        for error in exc.errors:
            _error(f"  - {error}")
        for warning in exc.warnings:
            _error(f"  warning: {warning}")
        return 2
    except BudgetExceeded as exc:
        _error(f"Token budget: {exc.decision.detail}")
        _error("Estimate breakdown:")
        _error(json.dumps(exc.decision.estimate, indent=2))
        _error("Nothing was sent. Use --wait-for-budget to pace a rolling-window denial.")
        return 3
    except ConfigError as exc:
        _error(f"Configuration error: {exc}")
        return 2
    except ProviderFailure as exc:
        _error(f"Provider error: {exc}")
        if exc.status_code is not None:
            _error(f"  status: {exc.status_code}")
        if exc.retry_after is not None:
            _error(f"  retry-after: {exc.retry_after}")
        for attempt in exc.attempts:
            _error(
                f"  attempt {attempt.get('attempt')}: status={attempt.get('status_code')} "
                f"error={attempt.get('error_type') or 'HTTP 200'}"
            )
        return 4
    except MessageEvalError as exc:
        _error(f"Error: {exc}")
        return 1
    except KeyboardInterrupt:
        _error("Interrupted")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
