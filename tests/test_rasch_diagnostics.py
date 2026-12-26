import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from benchsight.calibration import AffineCalibration, adapted_probabilities
from benchsight.diagnostics import prediction_metrics
from benchsight.metrics import brier_score, calibration_ece


def test_diagnostics_exact_with_repeated_responses():
    p = np.array([.1, .4, .8])
    trials = [np.array([0, 0, 1]), np.array([1, 0]), np.array([1, 1, 1, 0])]
    y = np.concatenate(trials)
    repeated = np.repeat(p, [len(t) for t in trials])
    result = prediction_metrics(p, [t.mean() for t in trials],
                                [t.var() for t in trials], [len(t) for t in trials], diagnostics=True)
    assert result['brier'] == pytest.approx(brier_score(y, repeated))
    assert result['ece'] == pytest.approx(calibration_ece(y, repeated))
    assert result['decomposition_brier'] == pytest.approx(result['brier'])
    assert result['auc'] == pytest.approx(roc_auc_score(y, repeated))
    assert result['flat_brier'] == pytest.approx(brier_score(y, np.full(len(y), repeated.mean())))
    assert not prediction_metrics([.2], [0], [0], [5], diagnostics=True)['auc_defined']
    assert not prediction_metrics([.2], [.3], [0], [5], diagnostics=True)['auc_defined']


@pytest.mark.parametrize('outcomes', [[], [0], [1], [0]*31, [1]*31, [0, 1, 1]])
@pytest.mark.parametrize('sd', [.25, 1, 4])
def test_posterior_against_independent_scalar_quadrature(outcomes, sd):
    y = np.asarray(outcomes)
    base = np.linspace(-2, 2, len(y))
    targets = np.array([-4., 0., 3.])
    normalizer = np.sum(y*base-np.logaddexp(0, base))
    def density(delta):
        return np.exp(np.sum(y*(base+delta)-np.logaddexp(0, base+delta)) - .5*(delta/sd)**2-normalizer)
    mass = quad(density, -50, 50, epsabs=1e-13, epsrel=1e-11)[0]
    expected = [quad(lambda d: density(d)*expit(z+d), -50, 50, epsabs=1e-13, epsrel=1e-11)[0]/mass for z in targets]
    actual = adapted_probabilities(targets, base, y, sd, 'posterior')
    assert actual == pytest.approx(expected, abs=1e-7)
    if not len(y):
        assert adapted_probabilities(targets, base, y, sd) == pytest.approx(expit(targets))


def test_calibration_reduces_overconfidence():
    z = np.linspace(-4, 4, 100)
    y = expit(.3 + .5*z)
    fitted = AffineCalibration.fit(z, y, np.ones(100))
    assert fitted.intercept == pytest.approx(.3, abs=.01)
    assert fitted.slope == pytest.approx(.5, abs=.01)
    assert AffineCalibration().transform(z) == pytest.approx(z)


def test_invalid_statistics_rejected():
    for args in [([.2], [-.1], [0], [1]), ([.2], [.1], [-1], [1]),
                 ([[.2]], [[.1]], [[0]], [[1]])]:
        with pytest.raises(ValueError):
            prediction_metrics(*args)


def test_old_model_state_and_posterior_foreign_evidence(tmp_path):
    import joblib
    from dataclasses import replace
    from benchsight.baselines import AcquiredLabel
    from benchsight.rasch import FeatureRaschModel
    from test_feature_rasch import synthetic_dataset, SMALL_FEATURES
    model = FeatureRaschModel(feature_config=SMALL_FEATURES).fit(synthetic_dataset())
    target = synthetic_dataset().inputs.iloc[0].to_dict()
    expected = model.predict(target)
    del model.calibration_
    # Mimic old pickles whose dataclass instances predate the new fields.
    object.__delattr__(model.config, 'adaptation_method')
    object.__delattr__(model.config, 'group_penalties')
    object.__delattr__(model.feature_config, 'semantic')
    joblib.dump(model, tmp_path/'old.joblib')
    restored = joblib.load(tmp_path/'old.joblib')
    assert restored.predict(target) == pytest.approx(expected)
    restored.config = replace(restored.config, adaptation_method='posterior')
    foreign = AcquiredLabel(dict(target, benchmark_id='foreign'), 1.)
    assert restored.predict(target, [foreign]) == pytest.approx(restored.predict(target))
    same = AcquiredLabel(target, 1.)
    assert restored.predict(target, [same]) > restored.predict(target)


def test_posterior_failure_is_not_silent_map(monkeypatch):
    from types import SimpleNamespace
    import benchsight.calibration as calibration
    monkeypatch.setattr(calibration, 'quad_vec', lambda *a, **kw: (np.array([1., .5]), .01, SimpleNamespace(success=False, message='test failure')))
    with pytest.raises(RuntimeError, match='Posterior integration failed'):
        adapted_probabilities([0.], [], [], 1., 'posterior')


def test_failed_calibration_is_not_accepted_despite_finite_parameters(monkeypatch):
    from types import SimpleNamespace
    import benchsight.calibration as calibration
    monkeypatch.setattr(calibration, 'minimize', lambda *a, **kw: SimpleNamespace(
        success=False, x=np.array([-1.35, .43]), message='ABNORMAL'))
    with pytest.raises(RuntimeError, match='Calibration failed: ABNORMAL'):
        AffineCalibration.fit([-.5, .5], [0., 1.], [1., 1.])


@pytest.mark.parametrize('logit_value', [100., 1000.])
@pytest.mark.parametrize('sd', [.25, 4.])
def test_posterior_extreme_logits_have_complement_symmetry(logit_value, sd):
    targets = np.array([-logit_value, 0., logit_value])
    base = np.full(31, logit_value)
    p = adapted_probabilities(targets, base, np.zeros(31), sd, 'posterior')
    complement = adapted_probabilities(-targets, -base, np.ones(31), sd, 'posterior')
    assert np.isfinite(p).all()
    assert np.all((p >= 0) & (p <= 1))
    assert p == pytest.approx(1-complement, abs=1e-7)
    assert np.all(np.diff(p) >= 0)
