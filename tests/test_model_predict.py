"""End-to-end backend prediction, using the real local geo models."""
import numpy as np
import pytest

import backend.model as model
from backend.schemas import TOWNS


class TestPredictNormalCase:
    def test_response_shape(self, predict_request):
        out = model.predict(predict_request)
        assert set(out) == {
            "predicted_price", "lower_bound", "upper_bound", "shap_values",
            "quantile_crossing", "feature_values", "nearest_amenities", "inferred_town",
        }
        assert len(out["shap_values"]) == len(model.FEATURE_NAMES) == 69
        assert set(out["feature_values"]) == {"dist_nearest_mrt", "dist_to_cbd"}
        assert out["inferred_town"] in TOWNS

    def test_bounds_are_ordered_and_plausible(self, predict_request):
        out = model.predict(predict_request)
        assert out["lower_bound"] <= out["predicted_price"] <= out["upper_bound"]
        assert 100_000 < out["predicted_price"] < 2_000_000
        assert out["upper_bound"] - out["lower_bound"] > 0

    def test_deterministic(self, predict_request):
        assert model.predict(predict_request) == model.predict(predict_request)

    def test_does_not_mutate_request(self, predict_request):
        snapshot = dict(predict_request)
        model.predict(predict_request)
        assert predict_request == snapshot

    def test_shap_sums_to_baseline_prediction(self, predict_request, monkeypatch):
        # TreeExplainer additivity: expected_value + sum(shap) == baseline model output.
        captured = {}
        real_shap_values = model.explainer.shap_values

        def spy(values):
            captured["values"] = values
            return real_shap_values(values)

        monkeypatch.setattr(model.explainer, "shap_values", spy)
        out = model.predict(predict_request)

        import xgboost as xgb
        dmat = xgb.DMatrix(captured["values"], feature_names=model.FEATURE_NAMES)
        baseline_pred = float(model.model_baseline.predict(dmat)[0])
        shap_total = float(model.explainer.expected_value) + sum(out["shap_values"].values())
        # shap 0.52's TreeExplainer drifts ~0.03% (~$150) from the model output
        # here, whereas xgboost's own pred_contribs is within ~$2. Allow 0.1%.
        assert shap_total == pytest.approx(baseline_pred, rel=1e-3)

    def test_bigger_flat_costs_more(self, predict_request):
        small = model.predict({**predict_request, "floor_area_sqm": 70.0, "flat_type": "3 ROOM"})
        large = model.predict({**predict_request, "floor_area_sqm": 120.0, "flat_type": "5 ROOM"})
        assert large["predicted_price"] > small["predicted_price"]

    def test_central_location_costs_more_than_far_location(self, predict_request):
        # Queenstown (near CBD) vs Woodlands (far north), same flat.
        central = model.predict({**predict_request, "lat": 1.2946, "lon": 103.8060})
        far = model.predict({**predict_request, "lat": 1.4382, "lon": 103.7890})
        assert central["inferred_town"] == "QUEENSTOWN"
        assert far["inferred_town"] == "WOODLANDS"
        assert central["predicted_price"] > far["predicted_price"]


class TestLease:
    def test_price_never_decreases_with_more_lease(self, predict_request):
        prices = [
            model.predict({**predict_request, "remaining_lease_years": float(y)})["predicted_price"]
            for y in range(40, 96, 5)
        ]
        assert all(b >= a for a, b in zip(prices, prices[1:])), prices

    @pytest.mark.parametrize("quantile_model", ["model_q10", "model_q50", "model_q90"])
    def test_isotonic_correction_is_monotone_per_quantile(self, predict_request, quantile_model):
        req = {**predict_request, "town": "ANG MO KIO", "is_mature_estate": 1}
        geo, _ = model._compute_geo_features(req["lat"], req["lon"], 2026, 3)
        base = {
            "floor_area_sqm": 92.0, "year": 2026, "transaction_month": 3,
            "storey_midpoint": 8.0, "flat_type_encoded": 4, "is_mature_estate": 1,
            "town": "ANG MO KIO", "flat_model": "New Generation", **geo,
        }
        booster = getattr(model, quantile_model)
        preds = []
        for lease in np.arange(1, 100, 3):
            feats = model._expand_categoricals({**base, "remaining_lease_years": float(lease)})
            preds.append(model._monotonic_lease_predict(booster, feats))
        assert np.all(np.diff(preds) >= -1e-6)

    def test_lease_defaults_from_commencement_year(self, predict_request):
        implicit = model.predict(predict_request)  # 99 - (2026 - 1980) = 53
        explicit = model.predict({**predict_request, "remaining_lease_years": 53.0})
        assert implicit["predicted_price"] == explicit["predicted_price"]

    def test_lease_outside_grid_is_clamped(self, predict_request):
        # np.interp clamps to the grid ends (1 and 99 years).
        at_99 = model.predict({**predict_request, "remaining_lease_years": 99.0})
        beyond = model.predict({**predict_request, "remaining_lease_years": 120.0})
        assert beyond["predicted_price"] == at_99["predicted_price"]

    def test_zero_remaining_lease_falls_back_to_commencement_year(self, predict_request):
        # `req.get("remaining_lease_years") or ...` treats 0 as missing.
        zero = model.predict({**predict_request, "remaining_lease_years": 0})
        implicit = model.predict(predict_request)
        assert zero["predicted_price"] == implicit["predicted_price"]


class TestOverrides:
    def test_override_changes_prediction(self, predict_request):
        base = model.predict(predict_request)
        far_mrt = model.predict({**predict_request, "feature_overrides": {"dist_nearest_mrt": 3.0}})
        assert far_mrt["feature_values"]["dist_nearest_mrt"] == 3.0
        assert far_mrt["predicted_price"] != base["predicted_price"]
        assert far_mrt["shap_values"]["dist_nearest_mrt"] != base["shap_values"]["dist_nearest_mrt"]

    def test_override_does_not_move_map_amenities(self, predict_request):
        base = model.predict(predict_request)
        over = model.predict({**predict_request, "feature_overrides": {"dist_to_cbd": 1.0}})
        assert over["nearest_amenities"] == base["nearest_amenities"]
        assert over["feature_values"]["dist_to_cbd"] == 1.0

    @pytest.mark.parametrize("overrides", [None, {}])
    def test_empty_overrides_are_noop(self, predict_request, overrides):
        assert (model.predict({**predict_request, "feature_overrides": overrides})
                == model.predict(predict_request))


class TestInvalidInput:
    def test_unknown_flat_type_raises(self, predict_request):
        with pytest.raises(KeyError):
            model.predict({**predict_request, "flat_type": "PENTHOUSE"})

    def test_unknown_flat_model_still_predicts(self, predict_request):
        out = model.predict({**predict_request, "flat_model": "Shophouse"})
        # All flat_model_* dummies are 0, which the model has seen for none of
        # its training rows, but it must still return a well-formed interval.
        assert out["lower_bound"] <= out["predicted_price"] <= out["upper_bound"]
