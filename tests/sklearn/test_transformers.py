import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.impute import SimpleImputer

from reddwarf.sklearn.pipeline import PatchedPipeline
from reddwarf.sklearn.transformers import (
    SparsityAwareCapturer,
    SparsityAwareScaler,
    calculate_scaling_factors,
)

nan = np.nan

# 3 participants x 4 statements, voting on 4, 2 and 0 statements respectively.
X_SPARSE = np.array(
    [
        [1, -1, 1, 0],
        [1, nan, nan, -1],
        [nan, nan, nan, nan],
    ]
)
# sqrt(n_statements / max(1, n_votes))
EXPECTED_FACTORS = np.sqrt([4 / 4, 4 / 2, 4 / 1])


def test_calculate_scaling_factors_2d():
    assert_allclose(calculate_scaling_factors(X_SPARSE), EXPECTED_FACTORS)


def test_calculate_scaling_factors_1d_treated_as_single_participant():
    assert_allclose(calculate_scaling_factors(X_SPARSE[1]), [EXPECTED_FACTORS[1]])


class TestSparsityAwareScaler:
    @pytest.fixture
    def X(self):
        # Projected coordinates, one row per participant.
        return np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    def test_transform_with_x_sparse(self, X):
        scaler = SparsityAwareScaler(X_sparse=X_SPARSE)
        assert_allclose(scaler.fit_transform(X), X * EXPECTED_FACTORS[:, np.newaxis])

    def test_inverse_transform_round_trips(self, X):
        scaler = SparsityAwareScaler(X_sparse=X_SPARSE)
        assert_allclose(scaler.inverse_transform(scaler.transform(X)), X)

    @pytest.mark.parametrize("capture_step", ["capture", 0])
    def test_capture_step_reads_matrix_from_pipeline(self, capture_step):
        pipeline = PatchedPipeline(
            [
                ("capture", SparsityAwareCapturer()),
                ("impute", SimpleImputer(strategy="constant", fill_value=0)),
                ("scale", SparsityAwareScaler(capture_step=capture_step)),
            ]
        )
        result = pipeline.fit_transform(X_SPARSE)

        imputed = np.nan_to_num(X_SPARSE, nan=0)
        assert_allclose(result, imputed * EXPECTED_FACTORS[:, np.newaxis])

    def test_capture_step_outside_patched_pipeline_raises(self, X):
        scaler = SparsityAwareScaler(capture_step="capture")
        with pytest.raises(RuntimeError, match="not being used inside a"):
            scaler.transform(X)

    def test_capture_step_of_wrong_type_raises(self, X):
        scaler = SparsityAwareScaler(capture_step=1.5)  # ty: ignore[invalid-argument-type]
        PatchedPipeline([("scale", scaler)])
        with pytest.raises(ValueError, match="must be a string"):
            scaler.transform(X)

    def test_capture_step_before_capture_runs_raises(self, X):
        scaler = SparsityAwareScaler(capture_step="capture")
        PatchedPipeline([("capture", SparsityAwareCapturer()), ("scale", scaler)])
        with pytest.raises(AttributeError, match="does not contain `.X_captured_`"):
            scaler.transform(X)


def test_capturer_passes_input_through_and_stores_it():
    capturer = SparsityAwareCapturer()
    result = capturer.fit_transform(X_SPARSE)

    assert result is X_SPARSE
    assert_array_equal(capturer.X_captured_, X_SPARSE)
