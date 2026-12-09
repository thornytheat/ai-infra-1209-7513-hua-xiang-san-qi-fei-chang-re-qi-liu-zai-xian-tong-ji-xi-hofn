from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from threading import RLock
from typing import Any, Sequence

from paraglider_ridge_rank.aspect_div_mixer import AspectDivMixerService, AspectMixConfig
from paraglider_ridge_rank.common_caches import BoundedLruCache, DEFAULT_CACHE_CAPACITY
from paraglider_ridge_rank.glider_rank_journal import GliderRankJournalService, JournalEntry
from paraglider_ridge_rank.launch_safety_ranker import LaunchSafetyRankerService, SafetyRankerConfig
from paraglider_ridge_rank.pilot_ctx_prep import PilotContextService
from paraglider_ridge_rank.ridge_policy_vault import RidgePolicyVaultService, StaleDispatchError
from paraglider_ridge_rank.ridge_wal_db import RidgeWalStore
from paraglider_ridge_rank.shear_win_rerank import ShearWinConfig, ShearWinRerankService
from paraglider_ridge_rank.thermal_rank_eval import ThermalRankEvalService
from paraglider_ridge_rank.thermal_welford_norm import ThermalWelfordNormService


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_policy_path() -> Path:
    env_path = os.environ.get("PARAGLIDER_POLICY_PATH")
    if env_path:
        return Path(env_path)
    return _project_root() / "configs" / "ridge_policy.json"


def _default_sites_path() -> Path:
    env_path = os.environ.get("PARAGLIDER_SITES_PATH")
    if env_path:
        return Path(env_path)
    return _project_root() / "configs" / "launch_sites_seed.json"


class RidgeDispatchPipeline:
    """End-to-end orchestrator wiring all 8 paraglider ranking subsystems."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        policy_path: str | Path | None = None,
        sites_path: str | Path | None = None,
    ) -> None:
        resolved_db = db_path if db_path is not None else os.environ.get("PARAGLIDER_DB_PATH", ":memory:")
        self.store = RidgeWalStore(resolved_db)
        self.policy_path = Path(policy_path) if policy_path is not None else _default_policy_path()
        self.sites_path = Path(sites_path) if sites_path is not None else _default_sites_path()

        self.pilot_service = PilotContextService()
        self.welford_service = ThermalWelfordNormService()
        self.ranker_service = LaunchSafetyRankerService()
        self.aspect_mixer = AspectDivMixerService()
        self.shear_reranker = ShearWinRerankService()
        self.journal_service = GliderRankJournalService(self.store)
        self.policy_vault = RidgePolicyVaultService(
            store=self.store,
            ranker=self.ranker_service,
            shear_reranker=self.shear_reranker,
            journal=self.journal_service,
        )
        self.eval_service = ThermalRankEvalService()

        # Serializes the "rank -> staleness gate -> journal" critical section
        # so a rollback racing an emission cannot interleave between the gate
        # check and the journal append.
        self._dispatch_lock = RLock()

        # Whole-pipeline stage memoization: a replayed request with identical
        # pilot + sites + policy hash reuses every stage output and skips the
        # Welford/envelope/head/mix/rerank recomputation entirely. Bounded so
        # peak memory stays flat regardless of traffic history length.
        self._stage_cache: BoundedLruCache[str, dict[str, Any]] = BoundedLruCache(DEFAULT_CACHE_CAPACITY)
        # Pilot normalization is a pure function of the raw request; memoize it
        # so retried/replayed requests skip re-parsing rating/azimuth/wind/timestamp.
        self._pilot_cache: BoundedLruCache[str, Any] = BoundedLruCache(DEFAULT_CACHE_CAPACITY)

        self._seed_sites_cache: dict[str, Any] = self._load_sites_seed()
        self._bootstrap_policy()

    @property
    def stage_cache_stats(self) -> dict[str, Any]:
        return self._stage_cache.stats()

    @property
    def pilot_cache_stats(self) -> dict[str, Any]:
        return self._pilot_cache.stats()

    def _prepare_pilot_cached(self, pilot_request: dict[str, Any]) -> Any:
        raw = json.dumps(pilot_request, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        key = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        cached = self._pilot_cache.get(key)
        if cached is not None:
            return cached
        pilot_ctx = self.pilot_service.prepare(pilot_request)
        self._pilot_cache.set(key, pilot_ctx)
        return pilot_ctx

    def _stage_fingerprint(
        self,
        pilot_ctx: Any,
        site_list: Sequence[dict[str, Any]],
        valid_mask: Sequence[int] | None,
        config_hash: str,
    ) -> str:
        # Lightweight structural fingerprint: a tuple of the scalar inputs that
        # actually feed the ranking math, avoiding full per-site JSON encoding.
        parts: list[Any] = [config_hash, pilot_ctx.request_id, pilot_ctx.wing_rating,
                            pilot_ctx.rating_rank, pilot_ctx.target_azimuth_deg,
                            pilot_ctx.max_wind_ms, pilot_ctx.max_crosswind_ms,
                            pilot_ctx.max_turbulence, pilot_ctx.top_k,
                            pilot_ctx.launch_time_utc]
        mask = valid_mask if valid_mask is not None else [1] * len(site_list)
        for s, m in zip(site_list, mask):
            parts.append((
                m,
                s.get("site_id"),
                s.get("wind_speed_ms"),
                s.get("thermal_lift_ms"),
                s.get("lapse_rate_c_km"),
                s.get("turbulence_idx"),
                s.get("launch_azimuth_deg"),
                s.get("wind_dir_deg"),
                s.get("min_wing_rating"),
                s.get("aspect_bucket"),
                s.get("terrain_type"),
                s.get("thermal_peak_utc"),
                tuple(tuple(sorted(w.items())) for w in s.get("shear_warnings", ())),
            ))
        return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()

    def _load_sites_seed(self) -> dict[str, Any]:
        if self.sites_path.is_file():
            return json.loads(self.sites_path.read_text(encoding="utf-8"))
        return {"reference_time_utc": "2026-06-15T06:30:00Z", "sites": []}

    def _bootstrap_policy(self) -> None:
        if self.policy_path.is_file():
            rev = self.policy_vault.load_seed_file(self.policy_path)
        else:
            rev = self.policy_vault.bootstrap(
                {
                    "policy_id": "ridge-default-policy",
                    "version": 1,
                    "temperature": 1.25,
                    "ood_energy_threshold": -1.2,
                    "ood_zscore_cap": 6.5,
                    "max_consecutive_aspect": 1,
                    "sliding_window_size": 3,
                    "diversity_penalty": 0.35,
                    "thermal_half_life_min": 90.0,
                    "min_thermal_decay_factor": 0.2,
                    "category_weights": {
                        "ridge_soaring": 0.35,
                        "thermal_bowl": 0.30,
                        "coastal_cliff": 0.20,
                        "alpine_launch": 0.15,
                    },
                    "category_min_quotas": {
                        "ridge_soaring": 1,
                        "thermal_bowl": 1,
                        "coastal_cliff": 0,
                        "alpine_launch": 0,
                    },
                }
            )
        self._sync_non_cached_configs(rev.payload)

    def _sync_non_cached_configs(self, payload: dict[str, Any]) -> None:
        wing_limits = payload.get("wing_wind_limits_ms")
        if isinstance(wing_limits, dict):
            self.pilot_service.update_limits(wing_limits)
        mix_cfg = AspectMixConfig(
            max_consecutive_aspect=int(payload.get("max_consecutive_aspect", 1)),
            sliding_window_size=int(payload.get("sliding_window_size", 3)),
            diversity_penalty=float(payload.get("diversity_penalty", 0.35)),
            category_weights={k: float(v) for k, v in dict(payload.get("category_weights", {})).items()},
            category_min_quotas={k: int(v) for k, v in dict(payload.get("category_min_quotas", {})).items()},
        )
        self.aspect_mixer.update_config(mix_cfg)

    def default_sites(self) -> list[dict[str, Any]]:
        return [dict(s) for s in self._seed_sites_cache.get("sites", [])]

    def _build_dispatch_payload(
        self,
        pilot_ctx: Any,
        active_rev: Any,
        site_list: Sequence[dict[str, Any]],
        valid_mask: Sequence[int] | None,
    ) -> dict[str, Any]:
        """Run the deterministic ranking stages for one pilot's candidate set."""

        stage_key = self._stage_fingerprint(pilot_ctx, site_list, valid_mask, active_rev.config_hash)
        cached_stage = self._stage_cache.get(stage_key)
        if cached_stage is not None:
            return cached_stage

        suitability_map = {}
        for idx, site in enumerate(site_list):
            if valid_mask is not None and valid_mask[idx] == 0:
                continue
            sid = str(site.get("site_id", f"SITE-{idx}"))
            suitability_map[sid] = self.pilot_service.check_site_envelope(pilot_ctx, site)

        # Welford stats are fit on this pilot's valid sites only, keeping
        # batch=1 and padded/shuffled batches numerically identical.
        welford_report = self.welford_service.fit_transform(site_list, valid_mask=valid_mask)
        rank_result = self.ranker_service.score_batch(
            pilot=pilot_ctx,
            sites=site_list,
            norm_features=welford_report.site_features,
            suitability_map=suitability_map,
            valid_mask=valid_mask,
            config_hash=active_rev.config_hash,
        )
        mix_result = self.aspect_mixer.mix(rank_result.candidates, top_k=pilot_ctx.top_k)
        shear_result = self.shear_reranker.rerank(
            candidates=mix_result.selected,
            launch_time_utc=pilot_ctx.launch_time_utc,
            config_hash=active_rev.config_hash,
        )
        stage = {
            "pilot_context": pilot_ctx,
            "welford_report": welford_report,
            "rank_result": rank_result,
            "mix_result": mix_result,
            "shear_result": shear_result,
        }
        self._stage_cache.set(stage_key, stage)
        return stage

    def _assemble_response(
        self,
        pilot_ctx: Any,
        active_rev: Any,
        stage: dict[str, Any],
        journal_entry: JournalEntry | None,
    ) -> dict[str, Any]:
        welford_report = stage["welford_report"]
        rank_result = stage["rank_result"]
        mix_result = stage["mix_result"]
        shear_result = stage["shear_result"]
        return {
            "request_id": pilot_ctx.request_id,
            "policy_version": active_rev.version,
            "config_hash": active_rev.config_hash,
            "db_status": self.store.status_snapshot(),
            "pilot_context": pilot_ctx.to_dict(),
            "welford_summary": {
                "valid_count": welford_report.valid_count,
                "reason_codes": list(welford_report.reason_codes),
            },
            "safety_ranking": rank_result.to_dict(),
            "aspect_mixing": mix_result.to_dict(),
            "final_dispatch": shear_result.to_dict(),
            "journal_entry": journal_entry.to_dict() if journal_entry is not None else None,
        }

    def run_rerank(
        self,
        pilot_request: dict[str, Any],
        sites: Sequence[dict[str, Any]] | None = None,
        valid_mask: Sequence[int] | None = None,
        persist_journal: bool = True,
    ) -> dict[str, Any]:
        active_rev = self.policy_vault.get_active()
        self._sync_non_cached_configs(active_rev.payload)

        pilot_ctx = self._prepare_pilot_cached(pilot_request)
        site_list = list(sites) if sites is not None else self.default_sites()
        if valid_mask is not None and len(valid_mask) != len(site_list):
            raise ValueError("valid_mask length must match sites length")

        stage = self._build_dispatch_payload(pilot_ctx, active_rev, site_list, valid_mask)
        mix_result = stage["mix_result"]
        shear_result = stage["shear_result"]

        journal_entry: JournalEntry | None = None
        if persist_journal:
            with self._dispatch_lock:
                # Re-check under the lock: a rollback landing after ranking
                # but before emission invalidates this dispatch.  The stale
                # result is neither sent nor journaled; unaffected hashes
                # pass straight through.
                current_rev = self.policy_vault.assert_dispatch_current(active_rev.config_hash)
                journal_entry = self.journal_service.record_rerank(
                    request_id=pilot_ctx.request_id,
                    config_hash=current_rev.config_hash,
                    rerank_result=shear_result,
                    extra_meta={
                        "wing_rating": pilot_ctx.wing_rating,
                        "policy_version": current_rev.version,
                        "max_consecutive_aspect_run": mix_result.max_consecutive_aspect_run,
                    },
                )
            active_rev = current_rev

        return self._assemble_response(pilot_ctx, active_rev, stage, journal_entry)

    def run_mixed_batch(
        self,
        pilot_requests: Sequence[dict[str, Any]],
        sites: Sequence[dict[str, Any]],
        pilot_assignments: Sequence[int],
        valid_mask: Sequence[int] | None = None,
        persist_journal: bool = True,
    ) -> dict[str, Any]:
        """Rank several pilots' shuffled/partially-padded candidates in one batch.

        Rows may arrive in any order, interleaved across wing ratings, with
        padding slots (``pilot_assignments[i] == -1`` or ``valid_mask[i] == 0``).
        Each pilot is ranked on its own valid candidate subset with its own
        Welford statistics, so every pilot's safety scores and final ranking
        match a standalone ("整算") computation exactly.

        Emission is gated per pilot: dispatches whose policy revision was
        rolled back mid-flight are reported as stale and never journaled,
        while unaffected dispatches are emitted and audited on time.
        Retried request_ids are deduplicated by the journal.
        """

        if len(pilot_assignments) != len(sites):
            raise ValueError("pilot_assignments length must match sites length")
        if valid_mask is not None and len(valid_mask) != len(sites):
            raise ValueError("valid_mask length must match sites length")
        if not pilot_requests:
            return {"results": {}, "stale_requests": {}, "order": []}

        active_rev = self.policy_vault.get_active()
        self._sync_non_cached_configs(active_rev.payload)

        pilots = [self._prepare_pilot_cached(req) for req in pilot_requests]
        grouped_rows: dict[int, list[int]] = {}
        for row_idx, owner in enumerate(pilot_assignments):
            if owner is None or owner < 0:
                continue
            if valid_mask is not None and valid_mask[row_idx] == 0:
                continue
            if owner >= len(pilots):
                raise ValueError(f"pilot assignment index {owner} out of range for {len(pilots)} pilots")
            grouped_rows.setdefault(owner, []).append(row_idx)

        results: dict[str, Any] = {}
        stale: dict[str, Any] = {}
        order: list[str] = []

        for owner, row_indices in grouped_rows.items():
            pilot_ctx = pilots[owner]
            order.append(pilot_ctx.request_id)
            group_sites = [sites[i] for i in row_indices]
            group_mask = [1] * len(row_indices)
            stage = self._build_dispatch_payload(pilot_ctx, active_rev, group_sites, group_mask)

            entry: JournalEntry | None = None
            if persist_journal:
                try:
                    with self._dispatch_lock:
                        current_rev = self.policy_vault.assert_dispatch_current(active_rev.config_hash)
                        entry = self.journal_service.record_rerank(
                            request_id=pilot_ctx.request_id,
                            config_hash=current_rev.config_hash,
                            rerank_result=stage["shear_result"],
                            extra_meta={
                                "wing_rating": pilot_ctx.wing_rating,
                                "policy_version": current_rev.version,
                                "max_consecutive_aspect_run": stage["mix_result"].max_consecutive_aspect_run,
                                "batch_mode": "mixed",
                            },
                        )
                except StaleDispatchError as exc:
                    stale[pilot_ctx.request_id] = {
                        "request_id": pilot_ctx.request_id,
                        "reason_code": exc.reason_code,
                        "stale_config_hash": exc.stale_config_hash,
                        "active_config_hash": exc.active_config_hash,
                        "journaled": False,
                    }
                    continue
                rev_for_response = current_rev
            else:
                rev_for_response = active_rev

            results[pilot_ctx.request_id] = self._assemble_response(
                pilot_ctx, rev_for_response, stage, entry
            )

        return {"results": results, "stale_requests": stale, "order": order}

    def publish_policy(
        self,
        expected_version: int,
        updates: dict[str, Any],
        actor: str = "dispatcher",
        note: str = "policy update",
    ) -> dict[str, Any]:
        receipt = self.policy_vault.publish(
            expected_version=expected_version,
            updates=updates,
            actor=actor,
            note=note,
        )
        self._sync_non_cached_configs(receipt.revision.payload)
        self._stage_cache.clear()
        self._pilot_cache.clear()
        return receipt.to_dict()

    def rollback_policy(
        self,
        expected_version: int,
        target_version: int,
        actor: str = "dispatcher",
        note: str = "",
    ) -> dict[str, Any]:
        receipt = self.policy_vault.rollback(
            expected_version=expected_version,
            target_version=target_version,
            actor=actor,
            note=note,
        )
        self._sync_non_cached_configs(receipt.revision.payload)
        self._stage_cache.clear()
        self._pilot_cache.clear()
        return receipt.to_dict()

    def evaluate_benchmarks(self, queries: Sequence[dict[str, Any]] | None = None) -> dict[str, Any]:
        if queries is None:
            sample_eval = _project_root() / "sample_data" / "ridge_eval_cases.json"
            if sample_eval.is_file():
                queries = json.loads(sample_eval.read_text(encoding="utf-8"))
            else:
                queries = []
        summary = self.eval_service.evaluate_batch(queries)
        return summary.to_dict()

    def close(self) -> None:
        self.store.close()
