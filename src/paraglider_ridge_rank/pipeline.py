from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence

from paraglider_ridge_rank.aspect_div_mixer import AspectDivMixerService, AspectMixConfig
from paraglider_ridge_rank.glider_rank_journal import GliderRankJournalService
from paraglider_ridge_rank.launch_safety_ranker import LaunchSafetyRankerService, SafetyRankerConfig
from paraglider_ridge_rank.pilot_ctx_prep import PilotContextService
from paraglider_ridge_rank.ridge_policy_vault import RidgePolicyVaultService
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

        self._seed_sites_cache: dict[str, Any] = self._load_sites_seed()
        self._bootstrap_policy()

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

    def run_rerank(
        self,
        pilot_request: dict[str, Any],
        sites: Sequence[dict[str, Any]] | None = None,
        valid_mask: Sequence[int] | None = None,
        persist_journal: bool = True,
    ) -> dict[str, Any]:
        active_rev = self.policy_vault.get_active()
        self._sync_non_cached_configs(active_rev.payload)

        pilot_ctx = self.pilot_service.prepare(pilot_request)
        site_list = list(sites) if sites is not None else self.default_sites()
        if valid_mask is not None and len(valid_mask) != len(site_list):
            raise ValueError("valid_mask length must match sites length")

        suitability_map = {}
        for idx, site in enumerate(site_list):
            if valid_mask is not None and valid_mask[idx] == 0:
                continue
            sid = str(site.get("site_id", f"SITE-{idx}"))
            suitability_map[sid] = self.pilot_service.check_site_envelope(pilot_ctx, site)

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

        journal_dict: dict[str, Any] | None = None
        if persist_journal:
            entry = self.journal_service.record_rerank(
                request_id=pilot_ctx.request_id,
                config_hash=active_rev.config_hash,
                rerank_result=shear_result,
                extra_meta={
                    "wing_rating": pilot_ctx.wing_rating,
                    "policy_version": active_rev.version,
                    "max_consecutive_aspect_run": mix_result.max_consecutive_aspect_run,
                },
            )
            journal_dict = entry.to_dict()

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
            "journal_entry": journal_dict,
        }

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
