import pytest
import torch

from chemprop.uncertainty.calibrator import (
    AdaptiveMulticlassConformalCalibrator,
    IsotonicCalibrator,
    IsotonicMulticlassCalibrator,
    MulticlassConformalCalibrator,
    MultilabelConformalCalibrator,
    MVEWeightingCalibrator,
    PlattCalibrator,
    RegressionConformalCalibrator,
    ZelikmanCalibrator,
    ZScalingCalibrator,
)


@pytest.mark.parametrize(
    "cal_uncs,cal_targets,cal_mask,test_uncs,cal_test_uncs",
    [
        (
            torch.tensor(
                [
                    [0.1, 0.2, 0.3],
                    [0.4, 0.5, 0.6],
                    [0.7, 0.8, 0.9],
                    [0.1, 0.2, 0.3],
                    [0.4, 0.5, 0.6],
                    [0.7, 0.8, 0.9],
                ]
            ),
            torch.tensor([[0, 1, 0], [0, 0, 1], [0, 1, 1], [1, 1, 0], [1, 0, 0], [1, 1, 0]]),
            torch.tensor(
                [[1, 1, 1], [1, 0, 1], [1, 1, 1], [1, 1, 1], [0, 1, 1], [1, 1, 1]], dtype=torch.bool
            ),
            torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]),
            torch.tensor([[1 / 3, 2 / 3, 0.0], [1 / 3, 2 / 3, 0.5]]),
        )
    ],
)
def test_IsotonicCalibrator(cal_uncs, cal_targets, cal_mask, test_uncs, cal_test_uncs):
    """
    Testing the IsotonicCalibrator
    """
    calibrator = IsotonicCalibrator()
    calibrator.fit(cal_uncs, cal_targets, cal_mask)
    uncs = calibrator.apply(test_uncs)

    torch.testing.assert_close(uncs, cal_test_uncs)


@pytest.mark.parametrize(
    "cal_uncs,cal_targets,cal_mask,test_uncs,cal_test_uncs,training_targets,cal_test_uncs_with_training_targets",
    [
        (
            torch.tensor(
                [
                    [0.1, 0.2, 0.3],
                    [0.4, 0.5, 0.6],
                    [0.7, 0.8, 0.9],
                    [0.1, 0.2, 0.3],
                    [0.4, 0.5, 0.6],
                    [0.7, 0.8, 0.9],
                ]
            ),
            torch.tensor([[0, 1, 0], [0, 0, 1], [0, 1, 1], [1, 1, 0], [1, 0, 0], [1, 1, 0]]),
            torch.tensor(
                [[1, 1, 1], [1, 0, 1], [1, 1, 1], [1, 1, 1], [0, 1, 1], [1, 1, 1]], dtype=torch.bool
            ),
            torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]),
            torch.tensor(
                [[0.4182101, 0.8000248, 0.1312900], [0.3973791, 0.7999378, 0.2770228]],
                dtype=torch.float64,
            ),
            torch.tensor([[0, 0, 0], [1, 1, 1], [1, 1, 0], [1, 0, 1]]),
            torch.tensor(
                [[0.5285367, 0.6499191, 0.3089508], [0.5188822, 0.6499544, 0.3998689]],
                dtype=torch.float64,
            ),
        )
    ],
)
def test_PlattCalibrator(
    cal_uncs,
    cal_targets,
    cal_mask,
    test_uncs,
    cal_test_uncs,
    training_targets,
    cal_test_uncs_with_training_targets,
):
    """
    Testing the PlattCalibrator
    """
    calibrator1 = PlattCalibrator()
    calibrator1.fit(cal_uncs, cal_targets, cal_mask)
    uncs1 = calibrator1.apply(test_uncs)

    calibrator2 = PlattCalibrator()
    calibrator2.fit(cal_uncs, cal_targets, cal_mask, training_targets)
    uncs2 = calibrator2.apply(test_uncs)

    torch.testing.assert_close(uncs1, cal_test_uncs, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(uncs2, cal_test_uncs_with_training_targets, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "cal_preds,cal_uncs,cal_targets,cal_mask,test_uncs,cal_test_uncs",
    [
        (
            torch.zeros(100, 1, dtype=float),
            torch.arange(1, 101, dtype=float).unsqueeze(1).pow(2),
            torch.arange(1, 101, dtype=float).unsqueeze(1),
            torch.ones(100, 1, dtype=bool),
            torch.arange(1, 101, dtype=float).unsqueeze(1),
            torch.arange(1, 101, dtype=float).unsqueeze(1),
        ),
        (
            torch.zeros(100, 1, dtype=float),
            torch.arange(2, 201, step=2, dtype=float).unsqueeze(1).pow(2),
            torch.arange(1, 101, dtype=float).unsqueeze(1),
            torch.ones(100, 1, dtype=bool),
            torch.arange(1, 101, dtype=float).unsqueeze(1),
            torch.arange(1, 101, dtype=float).unsqueeze(1) / 4,
        ),
        (
            torch.zeros(5, 2, dtype=float),
            torch.ones(5, 2, dtype=float),
            torch.tensor(
                [[1.0, 3.0], [-1.0, 100.0], [2.0, -3.0], [-2.0, 1.0], [100.0, -1.0]], dtype=float
            ),
            torch.tensor([[1, 1], [1, 0], [1, 1], [1, 1], [0, 1]], dtype=bool),
            torch.tensor([[1.0, 1.0], [2.0, 2.0]], dtype=float),
            # the fitted variance scaling is mean(z ** 2) over the unmasked entries: 2.5 and 5
            torch.tensor([[2.5, 5.0], [5.0, 10.0]], dtype=float),
        ),
    ],
)
def test_ZScalingCalibrator(cal_preds, cal_uncs, cal_targets, cal_mask, test_uncs, cal_test_uncs):
    """
    Testing the ZScalingCalibrator
    """
    calibrator = ZScalingCalibrator()
    calibrator.fit(cal_preds, cal_uncs, cal_targets, cal_mask)
    uncs = calibrator.apply(test_uncs)

    torch.testing.assert_close(uncs, cal_test_uncs)


@pytest.mark.parametrize(
    "cal_preds,cal_uncs,cal_targets,cal_mask,test_uncs,cal_test_uncs",
    [
        (
            torch.zeros(100, 1, dtype=float),
            torch.arange(1, 101, dtype=float).unsqueeze(1).pow(2),
            torch.arange(1, 101, dtype=float).unsqueeze(1),
            torch.ones(100, 1, dtype=bool),
            torch.arange(1, 101, dtype=float).unsqueeze(1),
            torch.arange(1, 101, dtype=float).unsqueeze(1),
        ),
        (
            torch.zeros(100, 1, dtype=float),
            torch.ones(100, 1, dtype=bool),
            torch.arange(1, 101, dtype=float).unsqueeze(1),
            torch.ones(100, 1, dtype=bool),
            torch.arange(1, 101, dtype=float).unsqueeze(1),
            torch.arange(1, 101, dtype=float).unsqueeze(1) * 8100,
        ),
        (
            torch.zeros(5, 2, dtype=float),
            torch.ones(5, 2, dtype=float),
            torch.tensor(
                [[1.0, 1.0], [2.0, 100.0], [3.0, 2.0], [4.0, 5.0], [100.0, 6.0]], dtype=float
            ),
            torch.tensor([[1, 1], [1, 0], [1, 1], [1, 1], [0, 1]], dtype=bool),
            torch.tensor([[1.0, 1.0], [2.0, 2.0]], dtype=float),
            # the 0.9 "lower" quantiles of the unmasked |z| ([1, 2, 3, 4] and [1, 2, 5, 6]) are 3 and 5
            torch.tensor([[9.0, 25.0], [18.0, 50.0]], dtype=float),
        ),
    ],
)
def test_ZelikmanCalibrator(cal_preds, cal_uncs, cal_targets, cal_mask, test_uncs, cal_test_uncs):
    """
    Testing the ZelikmanCalibrator
    """
    calibrator = ZelikmanCalibrator(p=0.9)
    calibrator.fit(cal_preds, cal_uncs, cal_targets, cal_mask)
    uncs = calibrator.apply(test_uncs)

    torch.testing.assert_close(uncs, cal_test_uncs)


@pytest.mark.parametrize(
    "cal_preds,cal_uncs,cal_targets,cal_mask,test_uncs,cal_test_uncs",
    [
        (
            torch.zeros(100, 1, dtype=float),
            torch.arange(1, 101, dtype=float).unsqueeze(1).repeat(5, 1, 1),
            torch.arange(1, 101, dtype=float).unsqueeze(1),
            torch.ones(100, 1, dtype=bool),
            torch.arange(1, 101, dtype=float).unsqueeze(1).repeat(5, 1, 1),
            torch.arange(1, 101, dtype=float).unsqueeze(1),
        ),
        (
            torch.zeros(4, 2, dtype=float),
            torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=float).repeat(
                3, 1, 1
            ),
            torch.tensor([[1.0, 100.0], [-1.0, 2.0], [100.0, -2.0], [2.0, 1.0]], dtype=float),
            torch.tensor([[1, 0], [1, 1], [0, 1], [1, 1]], dtype=bool),
            # identical models, so any weighting returns the per-model variances
            torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=float).repeat(
                3, 1, 1
            ),
            torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=float),
        ),
    ],
)
def test_MVEWeightingCalibrator(
    cal_preds, cal_uncs, cal_targets, cal_mask, test_uncs, cal_test_uncs
):
    """
    Testing the MVEWeightingCalibrator
    """
    calibrator = MVEWeightingCalibrator()
    calibrator.fit(cal_preds, cal_uncs, cal_targets, cal_mask)
    uncs = calibrator.apply(test_uncs)

    torch.testing.assert_close(uncs, cal_test_uncs)


@pytest.mark.parametrize(
    "cal_uncs,cal_targets,cal_mask,test_uncs,cal_test_uncs",
    [
        (
            torch.tensor(
                [
                    [[0.2, 0.3, 0.5], [0.1, 0.6, 0.3]],
                    [[0.1, 0.6, 0.3], [0.4, 0.4, 0.2]],
                    [[0.4, 0.4, 0.2], [0.2, 0.3, 0.5]],
                ]
            ),
            torch.tensor([[2, 1], [1, 0], [0, 2]]).long(),
            torch.ones([3, 2], dtype=torch.bool),
            torch.tensor(
                [
                    [[0.3, 0.4, 0.3], [0.5, 0.2, 0.3]],
                    [[0.5, 0.2, 0.3], [0.6, 0.3, 0.1]],
                    [[0.6, 0.3, 0.1], [0.3, 0.4, 0.3]],
                ]
            ),
            torch.tensor(
                [[[0, 1, 0], [1, 0, 0]], [[1, 0, 0], [1, 0, 0]], [[1, 0, 0], [0, 1, 0]]]
            ).int(),
        ),
        (
            torch.tensor(
                [
                    [[0.2, 0.3, 0.5], [0.1, 0.6, 0.3]],
                    [[0.1, 0.6, 0.3], [0.45, 0.35, 0.2]],
                    [[0.45, 0.35, 0.2], [0.15, 0.25, 0.6]],
                    [[0.7, 0.2, 0.1], [0.3, 0.25, 0.45]],
                    [[0.3, 0.5, 0.2], [0.6, 0.1, 0.3]],
                ]
            ),
            torch.tensor([[2, 1], [1, 0], [0, 2], [2, 0], [1, 2]]).long(),
            torch.tensor([[1, 1], [1, 0], [1, 1], [0, 1], [1, 1]], dtype=torch.bool),
            torch.tensor(
                [
                    [[0.35, 0.47, 0.18], [0.55, 0.2, 0.25]],
                    [[0.5, 0.15, 0.35], [0.6, 0.35, 0.05]],
                    [[0.1, 0.25, 0.65], [0.33, 0.42, 0.25]],
                ]
            ),
            torch.tensor(
                [[[0, 1, 0], [1, 0, 1]], [[1, 0, 0], [1, 0, 0]], [[0, 0, 0], [1, 1, 0]]]
            ).int(),
        ),
        pytest.param(
            torch.tensor(
                [
                    [[0.2, 0.3, 0.5], [0.1, 0.6, 0.3]],
                    [[0.1, 0.6, 0.3], [0.45, 0.35, 0.2]],
                    [[0.45, 0.35, 0.2], [0.15, 0.25, 0.6]],
                    [[0.7, 0.2, 0.1], [0.3, 0.25, 0.45]],
                    [[0.3, 0.5, 0.2], [0.6, 0.1, 0.3]],
                ]
            ),
            torch.tensor([[2, 1], [1, 0], [0, 2], [2, 0], [1, 2]], dtype=torch.float64),
            torch.tensor([[1, 1], [1, 0], [1, 1], [0, 1], [1, 1]], dtype=torch.bool),
            torch.tensor(
                [
                    [[0.35, 0.47, 0.18], [0.55, 0.2, 0.25]],
                    [[0.5, 0.15, 0.35], [0.6, 0.35, 0.05]],
                    [[0.1, 0.25, 0.65], [0.33, 0.42, 0.25]],
                ]
            ),
            torch.tensor(
                [[[0, 1, 0], [1, 0, 1]], [[1, 0, 0], [1, 0, 0]], [[0, 0, 0], [1, 1, 0]]]
            ).int(),
            marks=pytest.mark.xfail(
                strict=True,
                reason="fixed by KnathanM/chemprop#17 (fix-multiclass-conformal-targets)",
            ),
        ),
    ],
)
def test_AdaptiveMulticlassConformalCalibrator(
    cal_uncs, cal_targets, cal_mask, test_uncs, cal_test_uncs
):
    """
    Testing the AdaptiveMulticlassConformalCalibrator
    """
    calibrator = AdaptiveMulticlassConformalCalibrator(alpha=0.5)
    calibrator.fit(cal_uncs, cal_targets, cal_mask)
    uncs = calibrator.apply(test_uncs)

    torch.testing.assert_close(uncs, cal_test_uncs)


@pytest.mark.parametrize(
    "cal_uncs,cal_targets,cal_mask,test_uncs,cal_test_uncs",
    [
        (
            torch.tensor(
                [
                    [[0.2, 0.3, 0.5], [0.1, 0.6, 0.3]],
                    [[0.1, 0.6, 0.3], [0.4, 0.4, 0.2]],
                    [[0.4, 0.4, 0.2], [0.2, 0.3, 0.5]],
                ]
            ),
            torch.tensor([[2, 2], [1, 0], [0, 2]]).long(),
            torch.ones([3, 2], dtype=torch.bool),
            torch.tensor(
                [
                    [[0.3, 0.4, 0.3], [0.5, 0.2, 0.3]],
                    [[0.5, 0.2, 0.3], [0.6, 0.3, 0.1]],
                    [[0.6, 0.3, 0.1], [0.3, 0.4, 0.3]],
                ]
            ),
            torch.tensor(
                [[[0, 1, 0], [1, 0, 1]], [[1, 0, 0], [1, 1, 0]], [[1, 0, 0], [1, 1, 1]]]
            ).int(),
        ),
        (
            torch.tensor(
                [
                    [[0.2, 0.3, 0.5], [0.1, 0.6, 0.3]],
                    [[0.1, 0.6, 0.3], [0.45, 0.35, 0.2]],
                    [[0.45, 0.35, 0.2], [0.15, 0.25, 0.6]],
                    [[0.7, 0.2, 0.1], [0.3, 0.25, 0.45]],
                    [[0.3, 0.5, 0.2], [0.6, 0.1, 0.3]],
                ]
            ),
            torch.tensor([[2, 1], [1, 0], [0, 2], [2, 0], [1, 2]]).long(),
            torch.tensor([[1, 1], [1, 0], [1, 1], [0, 1], [1, 1]], dtype=torch.bool),
            torch.tensor(
                [
                    [[0.35, 0.47, 0.18], [0.55, 0.2, 0.25]],
                    [[0.5, 0.15, 0.35], [0.6, 0.35, 0.05]],
                    [[0.1, 0.25, 0.65], [0.33, 0.42, 0.25]],
                ]
            ),
            torch.tensor(
                [[[0, 1, 0], [1, 0, 0]], [[1, 0, 0], [1, 1, 0]], [[0, 0, 1], [1, 1, 0]]]
            ).int(),
        ),
        pytest.param(
            torch.tensor(
                [
                    [[0.2, 0.3, 0.5], [0.1, 0.6, 0.3]],
                    [[0.1, 0.6, 0.3], [0.45, 0.35, 0.2]],
                    [[0.45, 0.35, 0.2], [0.15, 0.25, 0.6]],
                    [[0.7, 0.2, 0.1], [0.3, 0.25, 0.45]],
                    [[0.3, 0.5, 0.2], [0.6, 0.1, 0.3]],
                ]
            ),
            torch.tensor([[2, 1], [1, 0], [0, 2], [2, 0], [1, 2]], dtype=torch.float64),
            torch.tensor([[1, 1], [1, 0], [1, 1], [0, 1], [1, 1]], dtype=torch.bool),
            torch.tensor(
                [
                    [[0.35, 0.47, 0.18], [0.55, 0.2, 0.25]],
                    [[0.5, 0.15, 0.35], [0.6, 0.35, 0.05]],
                    [[0.1, 0.25, 0.65], [0.33, 0.42, 0.25]],
                ]
            ),
            torch.tensor(
                [[[0, 1, 0], [1, 0, 0]], [[1, 0, 0], [1, 1, 0]], [[0, 0, 1], [1, 1, 0]]]
            ).int(),
            marks=pytest.mark.xfail(
                strict=True,
                reason="fixed by KnathanM/chemprop#17 (fix-multiclass-conformal-targets)",
            ),
        ),
    ],
)
def test_MulticlassConformalCalibrator(cal_uncs, cal_targets, cal_mask, test_uncs, cal_test_uncs):
    """
    Testing the MulticlassConformalCalibrator
    """
    calibrator = MulticlassConformalCalibrator(alpha=0.5)
    calibrator.fit(cal_uncs, cal_targets, cal_mask)
    uncs = calibrator.apply(test_uncs)

    torch.testing.assert_close(uncs, cal_test_uncs)


@pytest.mark.parametrize(
    "cal_uncs,cal_targets,cal_mask,test_uncs,cal_test_uncs",
    [
        (
            torch.tensor([[0, 1, 0], [1, 0, 0], [0, 0, 1]]),
            torch.tensor([[0, 1, 0], [1, 0, 0], [0, 0, 1]]),
            torch.ones([3, 3], dtype=torch.bool),
            torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
            torch.tensor(
                [[[1, 1], [1, 0], [1, 0]], [[1, 0], [1, 1], [1, 0]], [[1, 0], [1, 0], [1, 1]]],
                dtype=torch.int,
            ),
        ),
        pytest.param(
            torch.tensor(
                [
                    [0.9, 0.2, 0.6],
                    [0.3, 0.8, 0.45],
                    [0.7, 0.6, 0.9],
                    [0.1, 0.3, 0.2],
                    [0.5, 0.4, 0.8],
                ]
            ),
            # row 2 has no 0 and row 3 has no 1
            torch.tensor([[1, 0, 1], [0, 1, 0], [1, 1, 1], [0, 0, 0], [1, 0, 0]]),
            torch.tensor([[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 0]], dtype=torch.bool),
            torch.tensor([[0.45, 0.35, 0.55], [0.6, 0.1, 0.3]]),
            # in-set threshold -0.4 (from scores [-0.2, -0.45, -0.3, -0.4]) and out-set threshold
            # -0.5 (from scores [-0.6, -0.8, -0.6, -0.5])
            torch.tensor([[[1, 0], [0, 0], [1, 1]], [[1, 1], [0, 0], [0, 0]]], dtype=torch.int),
            marks=pytest.mark.xfail(
                strict=True, reason="fixed by KnathanM/chemprop#19 (fix-multilabel-conformal)"
            ),
        ),
    ],
)
def test_MultilabelConformalCalibrator(cal_uncs, cal_targets, cal_mask, test_uncs, cal_test_uncs):
    """
    Testing the MultilabelConformalCalibrator
    """
    calibrator = MultilabelConformalCalibrator(alpha=0.1)
    calibrator.fit(cal_uncs, cal_targets, cal_mask)
    uncs = calibrator.apply(test_uncs)

    torch.testing.assert_close(uncs, cal_test_uncs)


@pytest.mark.parametrize(
    "cal_preds,cal_uncs,cal_targets,cal_mask,test_uncs,cal_test_uncs",
    [
        (
            torch.arange(100).unsqueeze(1),
            torch.arange(100).unsqueeze(1) / 20,
            torch.arange(10, 110).unsqueeze(1),
            torch.ones([100, 1], dtype=torch.bool),
            torch.arange(100, 200).unsqueeze(1) / 20,
            torch.arange(14.6, 19.55, 0.05).unsqueeze(1),
        ),
        (
            torch.arange(100).unsqueeze(1),
            torch.zeros(100, 1),
            torch.arange(10, 110).unsqueeze(1),
            torch.ones([100, 1], dtype=torch.bool),
            torch.zeros(100, 1),
            torch.ones(100, 1) * 10,
        ),
        (
            torch.zeros(10, 2),
            torch.zeros(10, 2),
            torch.tensor(
                [
                    [1.0, 100.0],
                    [2.0, 2.0],
                    [3.0, 4.0],
                    [4.0, 6.0],
                    [5.0, 8.0],
                    [6.0, 10.0],
                    [7.0, 12.0],
                    [8.0, 14.0],
                    [9.0, 16.0],
                    [100.0, -3.0],
                ]
            ),
            torch.ones([10, 2], dtype=torch.bool).index_put(
                (torch.tensor([9, 0]), torch.tensor([0, 1])), torch.tensor(False)
            ),
            torch.tensor([[0.0, 0.0], [1.0, 1.0]]),
            # 9 unmasked scores per task, so qhat is the largest unmasked |error|: 9 and 16
            torch.tensor([[9.0, 16.0], [10.0, 17.0]]),
        ),
    ],
)
def test_RegressionConformalCalibrator(
    cal_preds, cal_uncs, cal_targets, cal_mask, test_uncs, cal_test_uncs
):
    """
    Testing the RegressionConformalCalibrator
    """
    calibrator = RegressionConformalCalibrator(alpha=0.1)
    calibrator.fit(cal_preds, cal_uncs, cal_targets, cal_mask)
    uncs = calibrator.apply(test_uncs)

    torch.testing.assert_close(uncs, cal_test_uncs)


@pytest.mark.parametrize(
    "cal_uncs,cal_targets,cal_mask,test_uncs,cal_test_uncs",
    [
        (
            torch.tensor(
                [
                    [[0.2, 0.3, 0.5], [0.1, 0.6, 0.3]],
                    [[0.1, 0.6, 0.3], [0.4, 0.4, 0.2]],
                    [[0.4, 0.4, 0.2], [0.2, 0.3, 0.5]],
                    [[0.0, 0.6, 0.4], [0.8, 0.1, 0.1]],
                    [[0.5, 0.2, 0.3], [0.4, 0.4, 0.2]],
                    [[0.4, 0.3, 0.3], [0.7, 0.3, 0.0]],
                ]
            ),
            torch.tensor([[2, 1], [1, 2], [0, 2], [1, 1], [0, 0], [2, 0]]).long(),
            torch.ones([6, 2], dtype=torch.bool),
            torch.tensor(
                [
                    [[0.0, 0.1, 0.9], [0.5, 0.2, 0.3]],
                    [[0.3, 0.4, 0.3], [0.6, 0.3, 0.1]],
                    [[0.9, 0.1, 0.0], [0.3, 0.4, 0.3]],
                ]
            ),
            torch.tensor(
                [
                    [[0.000000, 0.000000, 1.000000], [0.483871, 0.193548, 0.322581]],
                    [[0.500000, 0.000000, 0.500000], [0.714286, 0.285714, 0.000000]],
                    [[1.000000, 0.000000, 0.000000], [0.319149, 0.255319, 0.425532]],
                ]
            ),
        )
    ],
)
def test_IsotonicMulticlassCalibratorCalibrator(
    cal_uncs, cal_targets, cal_mask, test_uncs, cal_test_uncs
):
    """
    Testing the IsotonicMulticlassCalibratorCalibrator
    """
    calibrator = IsotonicMulticlassCalibrator()
    calibrator.fit(cal_uncs, cal_targets, cal_mask)
    uncs = calibrator.apply(test_uncs)

    torch.testing.assert_close(uncs, cal_test_uncs)
