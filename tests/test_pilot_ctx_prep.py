import unittest

from paraglider_ridge_rank.pilot_ctx_prep import (
    PilotContextService,
    PilotInputError,
    PilotRawInput,
)


class TestPilotCtxPrep(unittest.TestCase):
    def setUp(self) -> None:
        self.service = PilotContextService()

    def test_wing_rating_unicode_and_casing(self) -> None:
        ctx = self.service.prepare(
            PilotRawInput(
                request_id="REQ-1",
                wing_rating=" ｅｎ－ｃ ",
                orientation="NE",
                wind_speed="5.5",
                launch_time_utc="2026-06-15T06:30:00Z",
            )
        )
        self.assertEqual(ctx.wing_rating, "EN-C")
        self.assertEqual(ctx.rating_rank, 3)

        ctx_short = self.service.prepare(
            {
                "wing_rating": "b",
                "orientation": "E",
                "wind_speed": 4.2,
                "launch_time_utc": "2026-06-15T06:30:00Z",
            }
        )
        self.assertEqual(ctx_short.wing_rating, "EN-B")
        self.assertEqual(ctx_short.rating_rank, 2)

    def test_wind_speed_unit_conversions(self) -> None:
        ctx_kmh = self.service.prepare(
            {
                "wing_rating": "EN-B",
                "orientation": "E",
                "wind_speed": "21.6 km/h",
                "launch_time_utc": "2026-06-15T06:30:00Z",
            }
        )
        self.assertAlmostEqual(ctx_kmh.preferred_wind_ms, 6.0, places=4)

        ctx_kt = self.service.prepare(
            {
                "wing_rating": "EN-C",
                "orientation": "E",
                "wind_speed": "10 kt",
                "launch_time_utc": "2026-06-15T06:30:00Z",
            }
        )
        self.assertAlmostEqual(ctx_kt.preferred_wind_ms, 5.1444, places=3)

    def test_orientation_cardinal_and_wrap(self) -> None:
        ctx = self.service.prepare(
            {
                "wing_rating": "EN-A",
                "orientation": "WSW",
                "wind_speed": "4.0",
                "launch_time_utc": "2026-06-15T06:30:00Z",
            }
        )
        self.assertAlmostEqual(ctx.target_azimuth_deg, 247.5, places=2)
        self.assertEqual(ctx.aspect_bucket, "W")

        ctx_wrap = self.service.prepare(
            {
                "wing_rating": "EN-A",
                "orientation": 405.0,
                "wind_speed": 4.0,
                "launch_time_utc": "2026-06-15T06:30:00Z",
            }
        )
        self.assertAlmostEqual(ctx_wrap.target_azimuth_deg, 45.0, places=2)
        self.assertEqual(ctx_wrap.aspect_bucket, "NE")

    def test_utc_timestamp_offset_normalization(self) -> None:
        ctx = self.service.prepare(
            {
                "wing_rating": "EN-B",
                "orientation": "S",
                "wind_speed": 5.0,
                "launch_time_utc": "2026-06-15T14:30:00+08:00",
            }
        )
        self.assertEqual(ctx.launch_time_utc, "2026-06-15T06:30:00Z")

    def test_site_envelope_headwind_crosswind_and_rating(self) -> None:
        pilot = self.service.prepare(
            {
                "wing_rating": "EN-A",
                "orientation": "E",
                "wind_speed": 5.0,
                "launch_time_utc": "2026-06-15T06:30:00Z",
            }
        )
        good_site = {
            "site_id": "S-OK",
            "min_wing_rating": "EN-A",
            "wind_speed_ms": 5.2,
            "wind_dir_deg": 90.0,
            "launch_azimuth_deg": 85.0,
            "turbulence_idx": 0.22,
        }
        res_ok = self.service.check_site_envelope(pilot, good_site)
        self.assertTrue(res_ok.eligible)
        self.assertEqual(res_ok.reason_codes, ("OK",))

        bad_site = {
            "site_id": "S-BAD",
            "min_wing_rating": "EN-C",
            "wind_speed_ms": 8.0,
            "wind_dir_deg": 180.0,
            "launch_azimuth_deg": 90.0,
            "turbulence_idx": 0.55,
        }
        res_bad = self.service.check_site_envelope(pilot, bad_site)
        self.assertFalse(res_bad.eligible)
        self.assertIn("WING_RATING_BELOW_SITE_MIN", res_bad.reason_codes)
        self.assertIn("CROSSWIND_LIMIT_EXCEEDED", res_bad.reason_codes)
        self.assertIn("TURBULENCE_ABOVE_RATING", res_bad.reason_codes)

    def test_invalid_inputs_raise_structured_errors(self) -> None:
        with self.assertRaises(PilotInputError) as ctx_err:
            self.service.prepare(
                {
                    "wing_rating": "EN-Z",
                    "orientation": "E",
                    "wind_speed": 4.0,
                    "launch_time_utc": "2026-06-15T06:30:00Z",
                }
            )
        self.assertEqual(ctx_err.exception.reason_code, "INVALID_WING_RATING")

        with self.assertRaises(PilotInputError) as wind_err:
            self.service.prepare(
                {
                    "wing_rating": "EN-B",
                    "orientation": "E",
                    "wind_speed": "-3.5 m/s",
                    "launch_time_utc": "2026-06-15T06:30:00Z",
                }
            )
        self.assertEqual(wind_err.exception.reason_code, "INVALID_WIND_SPEED")


if __name__ == "__main__":
    unittest.main()
