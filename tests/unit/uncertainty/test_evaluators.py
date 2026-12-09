import pytest
import torch

from chemprop.uncertainty.evaluator import (
    CalibrationAreaEvaluator,
    ExpectedNormalizedErrorEvaluator,
    MulticlassConformalEvaluator,
    MultilabelConformalEvaluator,
    NLLClassEvaluator,
    NLLMulticlassEvaluator,
    NLLRegressionEvaluator,
    RegressionConformalEvaluator,
    SpearmanEvaluator,
)


@pytest.mark.parametrize(
    "uncs,targets,mask,likelihood",
    [
        (
            torch.tensor([[0.8]]),
            torch.ones([1, 1]),
            torch.ones([1, 1], dtype=bool),
            torch.tensor([0.8]),
        ),
        (
            torch.tensor([[0.8]]),
            torch.zeros([1, 1]),
            torch.ones([1, 1], dtype=bool),
            torch.tensor([0.2]),
        ),
        (
            torch.tensor([[0.8, 0.3], [0.4, 0.9], [0.6, 0.5]]),
            torch.tensor([[1, 0], [0, 1], [1, 0]]),
            torch.tensor([[1, 1], [1, 0], [0, 1]], dtype=bool),
            # geometric mean of the likelihoods of the unmasked entries: sqrt(0.8 * 0.6), sqrt(0.7 * 0.5)
            torch.tensor([0.69282032, 0.59160798]),
        ),
    ],
)
def test_NLLClassEvaluator(uncs, targets, mask, likelihood):
    """
    Testing the NLLClassEvaluator
    """
    evaluator = NLLClassEvaluator()
    nll_calc = evaluator.evaluate(uncs, targets, mask)
    likelihood_calc = torch.exp(-1 * nll_calc)
    torch.testing.assert_close(likelihood_calc, likelihood)


@pytest.mark.parametrize(
    "uncs,targets,mask,likelihood",
    [
        (
            torch.tensor(
                [
                    [[0.29, 0.22, 0.49]],
                    [[0.35, 0.19, 0.46]],
                    [[0.55, 0.38, 0.07]],
                    [[0.15, 0.29, 0.56]],
                    [[0.08, 0.68, 0.24]],
                ]
            ),
            torch.tensor([[0], [2], [2], [0], [1]]),
            torch.ones([5, 1], dtype=bool),
            torch.tensor([0.24875443]),
        ),
        (
            torch.tensor(
                [
                    [[8.7385e-01, 8.3770e-04, 3.3212e-02, 9.2103e-02]],
                    [[7.2274e-03, 1.0541e-01, 8.8703e-01, 3.2886e-04]],
                    [[1.7376e-03, 9.9478e-01, 1.4227e-03, 2.0596e-03]],
                    [[2.6487e-04, 1.3251e-03, 2.4325e-02, 9.7409e-01]],
                ]
            ),
            torch.tensor([[0], [2], [1], [3]]),
            torch.ones([4, 1], dtype=bool),
            torch.tensor([0.93094635]),
        ),
        (
            torch.tensor(
                [
                    [[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]],
                    [[0.2, 0.6, 0.2], [0.3, 0.4, 0.3]],
                    [[0.1, 0.3, 0.6], [0.5, 0.25, 0.25]],
                    [[0.5, 0.4, 0.1], [0.2, 0.2, 0.6]],
                ]
            ),
            torch.tensor([[0, 2], [1, 1], [2, 0], [0, 1]]),
            torch.tensor([[1, 1], [1, 0], [1, 1], [0, 1]], dtype=bool),
            # (0.7 * 0.6 * 0.6) ** (1 / 3), (0.8 * 0.5 * 0.2) ** (1 / 3)
            torch.tensor([0.63163596, 0.43088694]),
        ),
    ],
)
def test_NLLMulticlassEvaluator(uncs, targets, mask, likelihood):
    """
    Testing the NLLMulticlassEvaluator
    """
    evaluator = NLLMulticlassEvaluator()
    nll_calc = evaluator.evaluate(uncs, targets, mask)
    likelihood_calc = torch.exp(-1 * nll_calc)
    torch.testing.assert_close(likelihood_calc, likelihood)


@pytest.mark.parametrize(
    "preds,uncs,targets,mask,likelihood",
    [
        (
            torch.zeros([1, 1]),
            torch.ones([1, 1]),
            torch.zeros([1, 1]),
            torch.ones([1, 1], dtype=bool),
            torch.tensor([0.39894228]),
        ),
        (
            torch.zeros([2, 2]),
            torch.ones([2, 2]),
            torch.zeros([2, 2]),
            torch.ones([2, 2], dtype=bool),
            torch.tensor([0.39894228, 0.39894228]),
        ),
        (
            torch.tensor([[0.0, 1.0], [1.0, 2.0], [2.0, 0.0]]),
            torch.tensor([[1.0, 2.0], [0.5, 1.0], [2.0, 4.0]]),
            torch.tensor([[1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]),
            torch.tensor([[1, 1], [0, 1], [1, 1]], dtype=bool),
            torch.tensor([0.15846440, 0.14483230]),
        ),
    ],
)
def test_NLLRegressionEvaluator(preds, uncs, targets, mask, likelihood):
    """
    Testing the NLLRegressionEvaluator
    """
    evaluator = NLLRegressionEvaluator()
    nll_calc = evaluator.evaluate(preds, uncs, targets, mask)
    likelihood_calc = torch.exp(-1 * nll_calc)
    torch.testing.assert_close(likelihood_calc, likelihood)


@pytest.mark.parametrize(
    "preds,uncs,targets,mask,spearman_exp",
    [
        (
            torch.zeros(100, 1, dtype=float),
            torch.arange(1, 101, dtype=float).unsqueeze(1),
            torch.arange(1, 101, dtype=float).unsqueeze(1),
            torch.ones(100, 1, dtype=bool),
            torch.tensor([1.0]),
        ),
        (
            torch.zeros(100, 1, dtype=float),
            -torch.arange(1, 101, dtype=float).unsqueeze(1),
            torch.arange(1, 101, dtype=float).unsqueeze(1),
            torch.ones(100, 1, dtype=bool),
            torch.tensor([-1.0]),
        ),
        (
            torch.zeros(102, 2, dtype=float),
            torch.cat([torch.arange(1, 101, dtype=float), torch.tensor([1.0, 2.0])])
            .unsqueeze(1)
            .repeat(1, 2)
            * torch.tensor([1.0, -1.0]),
            torch.cat([torch.arange(1, 101, dtype=float), torch.tensor([100.0, 100.0])])
            .unsqueeze(1)
            .repeat(1, 2),
            torch.ones(102, 2, dtype=bool).index_fill(0, torch.tensor([100, 101]), False),
            torch.tensor([1.0, -1.0]),
        ),
    ],
)
def test_SpearmanEvaluator(preds, uncs, targets, mask, spearman_exp):
    """
    Testing the SpearmanEvaluator
    """
    evaluator = SpearmanEvaluator()
    area = evaluator.evaluate(preds, uncs, targets, mask)
    torch.testing.assert_close(area, spearman_exp)


@pytest.mark.parametrize(
    "uncs,targets,mask,coverage",
    [
        (
            torch.tensor([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[1, 0], [1, 0]]]),
            torch.tensor([[0, 0], [1, 0], [1, 1]]),
            torch.ones([3, 2], dtype=torch.bool),
            torch.tensor([0.66666, 0.33333]),
        ),
        (
            torch.tensor(
                [
                    [[1, 0, 0], [0, 1, 1]],
                    [[0, 1, 1], [1, 0, 0]],
                    [[1, 1, 0], [0, 0, 1]],
                    [[0, 0, 1], [1, 1, 0]],
                ]
            ),
            torch.tensor([[0, 2], [0, 0], [1, 2], [2, 2]]),
            torch.tensor([[1, 1], [1, 1], [1, 0], [0, 1]], dtype=torch.bool),
            torch.tensor([0.66666, 0.66666]),
        ),
        pytest.param(
            torch.tensor(
                [
                    [[1, 0, 0], [0, 1, 1]],
                    [[0, 1, 1], [1, 0, 0]],
                    [[1, 1, 0], [0, 0, 1]],
                    [[0, 0, 1], [1, 1, 0]],
                ]
            ),
            torch.tensor([[0.0, 2.0], [0.0, 0.0], [1.0, 2.0], [2.0, 2.0]], dtype=torch.float64),
            torch.tensor([[1, 1], [1, 1], [1, 0], [0, 1]], dtype=torch.bool),
            torch.tensor([0.66666, 0.66666]),
            marks=pytest.mark.xfail(
                strict=True,
                reason="fixed by KnathanM/chemprop#17 (fix-multiclass-conformal-targets)",
            ),
        ),
    ],
)
def test_MulticlassConformalEvaluator(uncs, targets, mask, coverage):
    """
    Testing the MulticlassConformalEvaluator
    """
    evaluator = MulticlassConformalEvaluator()
    coverage_cal = evaluator.evaluate(uncs, targets, mask)

    torch.testing.assert_close(coverage_cal, coverage)


@pytest.mark.parametrize(
    "uncs,targets,mask,coverage",
    [
        (
            torch.tensor([[0, 0, 0, 0], [0, 1, 1, 1], [0, 0, 0, 0]]),
            torch.tensor([[0, 0], [1, 0], [1, 1]]),
            torch.ones([3, 2], dtype=torch.bool),
            torch.tensor([0.66666, 0.33333]),
        ),
        pytest.param(
            torch.tensor(
                [
                    [[0, 1], [0, 0], [1, 1]],
                    [[1, 1], [0, 1], [0, 0]],
                    [[0, 0], [1, 1], [0, 1]],
                    [[0, 1], [1, 1], [0, 1]],
                ]
            ),
            torch.tensor([[1, 0, 1], [0, 1, 0], [1, 0, 0], [0, 1, 1]]),
            torch.tensor([[1, 1, 1], [1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=torch.bool),
            torch.tensor([0.5, 1.0, 1.0]),
            marks=pytest.mark.xfail(
                strict=True, reason="fixed by KnathanM/chemprop#19 (fix-multilabel-conformal)"
            ),
        ),
    ],
)
def test_MultilabelConformalEvaluator(uncs, targets, mask, coverage):
    """
    Testing the MultilabelConformalEvaluator
    """
    evaluator = MultilabelConformalEvaluator()
    coverage_cal = evaluator.evaluate(uncs, targets, mask)

    torch.testing.assert_close(coverage_cal, coverage)


@pytest.mark.parametrize(
    "preds,uncs,targets,mask,coverage",
    [
        (
            torch.arange(100).unsqueeze(1),
            torch.arange(100).unsqueeze(1) / 2,
            torch.arange(10, 110).unsqueeze(1),
            torch.ones([100, 1], dtype=torch.bool),
            torch.tensor([0.8]),
        ),
        (
            torch.tensor([[0, 0.3, 1]]),
            torch.tensor([[0.2, 0.3, 0.4]]),
            torch.tensor([[0.5, 0.5, 0.5]]),
            torch.ones([1, 3], dtype=torch.bool),
            torch.tensor([0.0, 1.0, 0.0]),
        ),
        (
            torch.arange(100, 0, -1).unsqueeze(1),
            torch.full((100, 1), 70),
            torch.arange(1, 101, 1).unsqueeze(1),
            torch.ones([100, 1], dtype=torch.bool),
            torch.tensor([0.7]),
        ),
        (
            torch.tensor([[0.0, 1.0], [1.0, 2.0], [2.0, 0.0], [3.0, 3.0]]),
            torch.tensor([[1.0, 0.5], [0.5, 1.0], [2.0, 1.0], [1.0, 3.0]]),
            torch.tensor([[0.5, 2.0], [2.0, 2.5], [1.0, 0.0], [3.0, 7.0]]),
            torch.tensor([[1, 1], [1, 1], [0, 1], [1, 1]], dtype=torch.bool),
            torch.tensor([0.66666, 0.5]),
        ),
    ],
)
def test_RegressionConformalEvaluator(preds, uncs, targets, mask, coverage):
    """
    Testing the RegressionConformalEvaluator
    """
    evaluator = RegressionConformalEvaluator()
    coverage_cal = evaluator.evaluate(preds, uncs, targets, mask)

    torch.testing.assert_close(coverage_cal, coverage)


@pytest.mark.parametrize(
    "preds,uncs,targets,mask,miscal_area",
    [
        (
            torch.zeros(100).unsqueeze(1),
            torch.ones(100).unsqueeze(1),
            torch.zeros(100).unsqueeze(1),
            torch.ones([100, 1], dtype=torch.bool),
            torch.tensor([0.495]),
        ),
        (
            torch.ones(100).unsqueeze(1),
            torch.ones(100).unsqueeze(1),
            torch.ones(100, 1) * 100,
            torch.ones([100, 1], dtype=torch.bool),
            torch.tensor([0.495]),
        ),
        (
            torch.zeros(102, 2),
            torch.ones(102, 2),
            torch.zeros(102, 2).index_fill(0, torch.tensor([100, 101]), 100.0),
            torch.ones([102, 2], dtype=torch.bool).index_put(
                (torch.tensor([100, 101]), torch.tensor([0, 0])), torch.tensor(False)
            ),
            # rows 100 and 101 have large errors; they are masked in task 0 but not in task 1, where
            # the observed fraction in every bin is 100 / 102: sum_k |100 / 102 - k / 100| / 100
            torch.tensor([0.495, 0.475780]),
        ),
    ],
)
def test_CalibrationAreaEvaluator(preds, uncs, targets, mask, miscal_area):
    """
    Testing the CalibrationAreaEvaluator
    """
    evaluator = CalibrationAreaEvaluator()
    miscal_area_cal = evaluator.evaluate(preds, uncs, targets, mask)

    torch.testing.assert_close(miscal_area_cal, miscal_area)


@pytest.mark.parametrize(
    "preds,uncs,targets,mask,ence",
    [
        (
            torch.zeros(100, 1),
            torch.ones(100, 1),
            torch.zeros(100, 1),
            torch.ones([100, 1], dtype=torch.bool),
            torch.tensor([1.0]),
        ),
        (
            torch.linspace(1, 100, steps=100).unsqueeze(1),
            torch.linspace(1, 10, steps=100).unsqueeze(1),
            torch.linspace(1, 100, steps=100).unsqueeze(1)
            + torch.tensor([-2, -1, 1, 2]).repeat(25).unsqueeze(1),
            torch.ones([100, 1], dtype=torch.bool),
            torch.tensor([0.392]),
        ),
        (
            torch.zeros(5, 2),
            torch.tensor([[1.0, 4.0], [4.0, 1.0], [9.0, 16.0], [16.0, 9.0], [25.0, 4.0]]),
            torch.tensor([[1.0, 1.0], [1.0, 1.0], [3.0, 2.0], [2.0, 3.0], [5.0, 0.0]]),
            torch.ones([5, 2], dtype=torch.bool),
            # one entry per bin, so ENCE = mean(|sqrt(unc) - |error|| / sqrt(unc))
            torch.tensor([0.2, 0.4]),
        ),
        pytest.param(
            torch.zeros(5, 2),
            torch.tensor([[1.0, 4.0], [4.0, 1.0], [9.0, 16.0], [16.0, 9.0], [25.0, 4.0]]),
            torch.tensor([[1.0, 1.0], [1.0, 1.0], [3.0, 2.0], [2.0, 3.0], [5.0, 0.0]]),
            torch.tensor([[1, 1], [1, 0], [1, 1], [0, 1], [1, 1]], dtype=torch.bool),
            torch.tensor([0.125, 0.5]),
            marks=pytest.mark.xfail(
                strict=True, reason="fixed by KnathanM/chemprop#18 (fix-ence-mask)"
            ),
        ),
    ],
)
def test_ExpectedNormalizedErrorEvaluator(preds, uncs, targets, mask, ence):
    """
    Testing the ExpectedNormalizedErrorEvaluator
    """
    evaluator = ExpectedNormalizedErrorEvaluator()
    ence_cal = evaluator.evaluate(preds, uncs, targets, mask)

    torch.testing.assert_close(ence_cal, ence)
