from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Sequence

from paraglider_ridge_rank.common_caches import BoundedLruCache, DEFAULT_CACHE_CAPACITY

from .contracts import (
    METEO_FEATURE_KEYS,
    NormalizedSiteFeatures,
    WelfordBatchReport,
    WelfordFeatureStats,
)


class WelfordAccumulator:
    """Online single-pass Welford mean and M2 accumulator."""

    def __init__(self, feature_name: str, eps: float = 1e-12, var_floor: float = 1e-15) -> None:
        self.feature_name = feature_name
        self.eps = eps
        self.var_floor = var_floor
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def update(self, value: float) -> None:
        if not math.isfinite(value):
            raise ValueError(f"non-finite value for feature {self.feature_name}: {value!r}")
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    def finalize(self) -> WelfordFeatureStats:
        if self.count == 0:
            return WelfordFeatureStats(
                feature_name=self.feature_name,
                count=0,
                mean=0.0,
                m2=0.0,
                variance=0.0,
                std_dev=0.0,
                is_constant=True,
            )
        variance = max(0.0, self.m2 / self.count)
        is_constant = variance <= self.var_floor or self.count < 2
        std_dev = 0.0 if is_constant else math.sqrt(variance + self.eps)
        return WelfordFeatureStats(
            feature_name=self.feature_name,
            count=self.count,
            mean=self.mean,
            m2=self.m2,
            variance=variance,
            std_dev=std_dev,
            is_constant=is_constant,
        )


class ThermalWelfordNormService:
    """Single-pass Welford meteo normalizer resilient to 1e5 offsets and constant vectors."""

    def __init__(
        self,
        feature_keys: Sequence[str] = METEO_FEATURE_KEYS,
        eps: float = 1e-12,
        var_floor: float = 1e-15,
        cache_capacity: int = DEFAULT_CACHE_CAPACITY,
    ) -> None:
        self.feature_keys = tuple(feature_keys)
        self.eps = eps
        self.var_floor = var_floor
        # Fit stats are a pure function of (valid rows, feature keys); retried
        # or replayed requests with identical sites reuse the Welford summary
        # instead of re-running the single-pass accumulation.
        self._stats_cache: BoundedLruCache[str, dict[str, WelfordFeatureStats]] = BoundedLruCache(cache_capacity)

    @property
    def cache_stats(self) -> dict[str, Any]:
        return self._stats_cache.stats()

    def _stats_fingerprint(
        self,
        sites: Sequence[dict[str, Any]],
        valid_mask: Sequence[int] | None,
    ) -> str:
        payload = {
            "keys": self.feature_keys,
            "mask": list(valid_mask) if valid_mask is not None else [1] * len(sites),
            "rows": [[site.get(key, 0.0) for key in self.feature_keys] for site in sites],
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def fit_stats(
        self,
        sites: Sequence[dict[str, Any]],
        valid_mask: Sequence[int] | None = None,
        use_cache: bool = True,
    ) -> dict[str, WelfordFeatureStats]:
        if valid_mask is not None and len(valid_mask) != len(sites):
            raise ValueError("valid_mask length must match sites length")
        if use_cache:
            fingerprint = self._stats_fingerprint(sites, valid_mask)
            cached = self._stats_cache.get(fingerprint)
            if cached is not None:
                return cached
        accumulators = {
            key: WelfordAccumulator(key, eps=self.eps, var_floor=self.var_floor)
            for key in self.feature_keys
        }
        for idx, site in enumerate(sites):
            if valid_mask is not None and valid_mask[idx] == 0:
                continue
            for key in self.feature_keys:
                raw_val = float(site.get(key, 0.0))
                accumulators[key].update(raw_val)
        stats = {key: acc.finalize() for key, acc in accumulators.items()}
        if use_cache:
            self._stats_cache.set(fingerprint, stats)
        return stats

    def transform_with_stats(
        self,
        sites: Sequence[dict[str, Any]],
        stats: dict[str, WelfordFeatureStats],
        valid_mask: Sequence[int] | None = None,
    ) -> WelfordBatchReport:
        if valid_mask is not None and len(valid_mask) != len(sites):
            raise ValueError("valid_mask length must match sites length")
        results: list[NormalizedSiteFeatures] = []
        batch_reasons: set[str] = set()
        valid_count = 0

        for idx, site in enumerate(sites):
            is_valid = True if valid_mask is None else bool(valid_mask[idx])
            site_id = str(site.get("site_id", f"PAD-{idx}"))
            if not is_valid:
                zeros = tuple(0.0 for _ in self.feature_keys)
                results.append(
                    NormalizedSiteFeatures(
                        site_id=site_id,
                        raw_values=zeros,
                        z_scores=zeros,
                        max_abs_z=0.0,
                        constant_features=(),
                        valid=False,
                        reason_codes=("MASKED_PADDING",),
                    )
                )
                continue

            valid_count += 1
            raw_vals: list[float] = []
            z_vals: list[float] = []
            const_feats: list[str] = []
            site_reasons: list[str] = []

            for key in self.feature_keys:
                val = float(site.get(key, 0.0))
                if not math.isfinite(val):
                    raise ValueError(f"non-finite meteo value at {site_id}.{key}: {val!r}")
                raw_vals.append(val)
                st = stats.get(key)
                if st is None or st.is_constant or st.std_dev <= 0.0:
                    z_vals.append(0.0)
                    const_feats.append(key)
                else:
                    z = (val - st.mean) / st.std_dev
                    z_vals.append(z)

            if const_feats:
                site_reasons.append("CONSTANT_FEATURE_GUARD")
                batch_reasons.add("CONSTANT_FEATURE_GUARD")
            max_abs = max((abs(v) for v in z_vals), default=0.0)
            results.append(
                NormalizedSiteFeatures(
                    site_id=site_id,
                    raw_values=tuple(raw_vals),
                    z_scores=tuple(round(v, 10) for v in z_vals),
                    max_abs_z=round(max_abs, 10),
                    constant_features=tuple(const_feats),
                    valid=True,
                    reason_codes=tuple(site_reasons) if site_reasons else ("OK",),
                )
            )

        if valid_count == 0:
            batch_reasons.add("EMPTY_VALID_BATCH")
        elif not batch_reasons:
            batch_reasons.add("OK")

        return WelfordBatchReport(
            feature_keys=self.feature_keys,
            stats=stats,
            site_features=tuple(results),
            valid_count=valid_count,
            reason_codes=tuple(sorted(batch_reasons)),
        )

    def fit_transform(
        self,
        sites: Sequence[dict[str, Any]],
        valid_mask: Sequence[int] | None = None,
    ) -> WelfordBatchReport:
        stats = self.fit_stats(sites, valid_mask=valid_mask)
        return self.transform_with_stats(sites, stats, valid_mask=valid_mask)

    def normalize_vector(self, values: Sequence[float]) -> tuple[WelfordFeatureStats, tuple[float, ...]]:
        acc = WelfordAccumulator("vector", eps=self.eps, var_floor=self.var_floor)
        for v in values:
            acc.update(float(v))
        st = acc.finalize()
        if st.is_constant or st.std_dev <= 0.0:
            return st, tuple(0.0 for _ in values)
        return st, tuple((float(v) - st.mean) / st.std_dev for v in values)
