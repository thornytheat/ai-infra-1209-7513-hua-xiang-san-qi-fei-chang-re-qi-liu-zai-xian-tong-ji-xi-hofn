from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Sequence

from paraglider_ridge_rank.pilot_ctx_prep import PilotInputError
from paraglider_ridge_rank.pipeline import RidgeDispatchPipeline
from paraglider_ridge_rank.ridge_wal_db import (
    OptimisticLockError,
    PolicyNotFoundError,
    StaleDispatchError,
)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _run_demo(pipeline: RidgeDispatchPipeline) -> dict[str, Any]:
    req = {
        "request_id": "DEMO-RIDGE-001",
        "wing_rating": "EN-B",
        "orientation": "E",
        "wind_speed": "21.6 km/h",
        "launch_time_utc": "2026-06-15T06:30:00Z",
        "top_k": 5,
    }
    dispatch = pipeline.run_rerank(req)
    chain = pipeline.journal_service.verify_persisted_chain()
    return {
        "mode": "demo",
        "dispatch": dispatch,
        "chain_verification": chain.to_dict(),
    }


def _run_degraded(args: argparse.Namespace) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="ridge_degraded_") as tmp_dir:
        blocker = Path(tmp_dir) / "blocker_file"
        blocker.write_text("regular file blocking directory creation", encoding="utf-8")
        unwritable_db = blocker / "nested.sqlite"

        degraded_pipe = RidgeDispatchPipeline(db_path=unwritable_db)
        try:
            dirty_path = _project_root() / "sample_data" / "dirty_ridge_telemetry.json"
            if dirty_path.is_file():
                dirty_payload = _load_json(dirty_path)
                sites = dirty_payload.get("sites", [])
            else:
                sites = degraded_pipe.default_sites()

            req = {
                "request_id": "DEGRADED-RIDGE-001",
                "wing_rating": "ＥＮ－Ｂ",
                "orientation": "NE",
                "wind_speed": "11.5 kt",
                "launch_time_utc": "2026-06-15T14:25:00+08:00",
                "top_k": 4,
            }
            dispatch = degraded_pipe.run_rerank(req, sites=sites)
            eval_summary = degraded_pipe.evaluate_benchmarks()
            return {
                "mode": "degraded",
                "db_status": degraded_pipe.store.status_snapshot(),
                "dispatch": dispatch,
                "eval_summary": eval_summary,
            }
        finally:
            degraded_pipe.close()


def _run_rerank(pipeline: RidgeDispatchPipeline, args: argparse.Namespace) -> dict[str, Any]:
    sites = None
    if args.sites_file:
        raw = _load_json(Path(args.sites_file))
        sites = raw.get("sites", raw) if isinstance(raw, dict) else raw
    req = {
        "request_id": args.request_id,
        "wing_rating": args.rating,
        "orientation": args.orientation,
        "wind_speed": args.wind_speed,
        "launch_time_utc": args.launch_time,
        "top_k": args.top_k,
    }
    return pipeline.run_rerank(req, sites=sites)


def _run_policy(pipeline: RidgeDispatchPipeline, args: argparse.Namespace) -> dict[str, Any]:
    action = args.policy_action
    if action == "show":
        return {"active": pipeline.policy_vault.get_active().to_dict()}
    if action == "history":
        return {"history": pipeline.policy_vault.list_history()}
    if action == "publish":
        updates = json.loads(args.updates_json)
        return pipeline.publish_policy(
            expected_version=args.expected_version,
            updates=updates,
            actor=args.actor,
            note=args.note,
        )
    if action == "rollback":
        return pipeline.rollback_policy(
            expected_version=args.expected_version,
            target_version=args.target_version,
            actor=args.actor,
            note=args.note,
        )
    raise ValueError(f"unsupported policy action: {action}")


def _run_eval(pipeline: RidgeDispatchPipeline, args: argparse.Namespace) -> dict[str, Any]:
    queries = None
    if args.eval_file:
        queries = _load_json(Path(args.eval_file))
    return pipeline.evaluate_benchmarks(queries=queries)


def _run_bench(pipeline: RidgeDispatchPipeline, args: argparse.Namespace) -> dict[str, Any]:
    from paraglider_ridge_rank.traffic_replay import (
        build_pilot_requests,
        build_sites,
        replay_traffic,
    )

    sites = build_sites(count=args.site_count)
    requests = build_pilot_requests(count=args.request_count)
    report = replay_traffic(
        pipeline,
        requests,
        sites,
        repeat=args.repeat,
        shuffled=not args.ordered,
    )
    return {"mode": "bench", "report": report.to_dict()}


def _run_fault_replay(pipeline: RidgeDispatchPipeline, args: argparse.Namespace) -> dict[str, Any]:
    from paraglider_ridge_rank.traffic_replay import (
        build_pilot_requests,
        build_sites,
        replay_fault_race,
    )

    sites = build_sites(count=args.site_count)
    requests = build_pilot_requests(count=args.request_count)
    report = replay_fault_race(pipeline, requests, sites)
    return {"mode": "fault-replay", "report": report.to_dict()}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="paraglider_ridge_rank",
        description="Paraglider launch site fine ranking, wind-aspect diversity, and thermal window CLI.",
    )
    parser.add_argument("--db-path", default=None, help="Optional SQLite WAL path (defaults to :memory:)")

    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("demo", help="Run normal end-to-end launch site ranking demo")
    subparsers.add_parser("degraded", help="Run degraded DB fallback and dirty meteo/shear exclusion demo")

    rerank_p = subparsers.add_parser("rerank", help="Execute launch site ranking for a pilot context")
    rerank_p.add_argument("--request-id", default="CLI-REQ-001")
    rerank_p.add_argument("--rating", required=True, help="Pilot wing rating (EN-A/B/C/D)")
    rerank_p.add_argument("--orientation", default="E", help="Target azimuth degrees or cardinal")
    rerank_p.add_argument("--wind-speed", default="5.5", help="Wind speed with optional unit (m/s, km/h, kt)")
    rerank_p.add_argument("--launch-time", default="2026-06-15T06:30:00Z", help="Launch UTC ISO-8601 timestamp")
    rerank_p.add_argument("--top-k", type=int, default=5)
    rerank_p.add_argument("--sites-file", default=None, help="Optional JSON file overriding candidate sites")

    policy_p = subparsers.add_parser("policy", help="Inspect, publish, or rollback ridge policy versions")
    policy_sub = policy_p.add_subparsers(dest="policy_action", required=True)
    policy_sub.add_parser("show", help="Show active policy version and config_hash")
    policy_sub.add_parser("history", help="List all policy revisions")

    pub_p = policy_sub.add_parser("publish", help="Publish policy update with optimistic version lock")
    pub_p.add_argument("--expected-version", type=int, required=True)
    pub_p.add_argument("--updates-json", required=True, help="JSON object of policy updates")
    pub_p.add_argument("--actor", default="cli-operator")
    pub_p.add_argument("--note", default="cli publish")

    rb_p = policy_sub.add_parser("rollback", help="Rollback to an earlier policy version")
    rb_p.add_argument("--expected-version", type=int, required=True)
    rb_p.add_argument("--target-version", type=int, required=True)
    rb_p.add_argument("--actor", default="cli-operator")
    rb_p.add_argument("--note", default="")

    eval_p = subparsers.add_parser("eval", help="Run offline NDCG@k, MRR, and ILD evaluation")
    eval_p.add_argument("--eval-file", default=None, help="Optional evaluation benchmark JSON file")

    bench_p = subparsers.add_parser("bench", help="Replay deterministic peak traffic and measure latency/memory")
    bench_p.add_argument("--request-count", type=int, default=64)
    bench_p.add_argument("--site-count", type=int, default=48)
    bench_p.add_argument("--repeat", type=int, default=2, help="Traffic replay passes (later passes exercise retries)")
    bench_p.add_argument("--ordered", action="store_true", help="Disable shuffle to replay fixed order")

    fault_p = subparsers.add_parser(
        "fault-replay",
        help="Replay a shear-policy rollback racing concurrent dispatches",
    )
    fault_p.add_argument("--request-count", type=int, default=32)
    fault_p.add_argument("--site-count", type=int, default=48)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.command == "degraded":
            payload = _run_degraded(args)
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return 0

        pipeline = RidgeDispatchPipeline(db_path=args.db_path)
        try:
            if args.command == "demo":
                payload = _run_demo(pipeline)
            elif args.command == "rerank":
                payload = _run_rerank(pipeline, args)
            elif args.command == "policy":
                payload = _run_policy(pipeline, args)
            elif args.command == "eval":
                payload = _run_eval(pipeline, args)
            elif args.command == "bench":
                payload = _run_bench(pipeline, args)
            elif args.command == "fault-replay":
                payload = _run_fault_replay(pipeline, args)
            else:
                raise ValueError(f"unknown command: {args.command}")
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return 0
        finally:
            pipeline.close()
    except (
        PilotInputError,
        OptimisticLockError,
        StaleDispatchError,
        PolicyNotFoundError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        err_payload = {"status": "error", "error_type": type(exc).__name__, "message": str(exc)}
        print(json.dumps(err_payload, indent=2, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
