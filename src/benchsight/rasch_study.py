"""Resumable nested benchmark study; outer outcomes never select candidates.

Three levels when calibrating an inner candidate: outer test, inner validation,
and calibration cross-fit. Each fitted object records its actual training IDs.
"""
from dataclasses import asdict, dataclass, replace
import hashlib
import itertools
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit

from .baselines import BetaBinomialBaseline, ConstantBaseline
from .calibration import AffineCalibration, adapted_probabilities
from .data import CanonicalDataset
from .diagnostics import prediction_metrics
from .features import FEATURE_GROUPS, FeatureConfig, RaschFeatures
from .metrics import BUDGETS, brier_alc
from .rasch import FeatureRaschModel, RaschConfig, training_targets
from .simulator import build_protocols


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')
    temporary.replace(path)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    joblib.dump(value, temporary, compress=3)
    temporary.replace(path)


@dataclass(frozen=True)
class Candidate:
    scope: str = 'all'
    metadata: bool = True
    l2: float = .001
    multiplier: float = 1.
    calibration: str = 'identity'
    prior_sd: float = 1.
    adaptation: str = 'map'
    representation: str = 'lexical'
    removed: tuple[str, ...] = ()

    def groups(self):
        groups = [g for g in FEATURE_GROUPS if (self.metadata or g != 'item_metadata') and g not in self.removed]
        if self.representation == 'semantic':
            groups = [g for g in groups if g not in ('item_words', 'item_chars')]
        if self.representation != 'lexical' and 'item_semantic' not in self.removed:
            groups.append('item_semantic')
        return tuple(groups)

    def backbone(self):
        return {k: v for k, v in asdict(self).items() if k not in ('calibration', 'prior_sd', 'adaptation')}

    @classmethod
    def from_dict(cls, value):
        return cls(**dict(value, removed=tuple(value.get('removed', ()))))


@dataclass(frozen=True)
class StudyConfig:
    seeds: tuple[int, ...] = (0, 1, 2)
    min_items: int = 80
    l2_values: tuple[float, ...] = (.0001, .001, .01, .1)
    multipliers: tuple[float, ...] = (1., 10.)
    priors: tuple[float, ...] = (.25, .5, 1., 2., 4.)
    calibrations: tuple[str, ...] = ('identity', 'affine')
    tie_tolerance: float = .0001
    features: FeatureConfig = FeatureConfig()

    def __post_init__(self):
        if not self.seeds or len(set(self.seeds)) != len(self.seeds) or self.min_items < 2:
            raise ValueError('Distinct seeds and at least two items required')
        if any(not values or any(not np.isfinite(v) or v <= 0 for v in values)
               for values in (self.l2_values, self.multipliers, self.priors)):
            raise ValueError('Search grids must be nonempty and positive')
        if not self.calibrations or set(self.calibrations)-{'identity', 'affine'}:
            raise ValueError('Unknown calibration method')


def choose(scores, tolerance=.0001):
    valid = [s for s in scores if s.get('valid', False)]
    if not valid:
        raise RuntimeError('No valid candidates; inspect candidate failures')
    best = min(s['alc'] for s in valid)
    tied = [s for s in valid if s['alc'] <= best+tolerance]
    def order(s):
        c = s['candidate']
        return (c['adaptation'] != 'map', c['calibration'] != 'identity',
                -c['l2'], -c['multiplier'], json.dumps(c, sort_keys=True))
    return min(tied, key=order)


class RaschStudy:
    def __init__(self, dataset, output, config=StudyConfig(), *, resume=False, progress=print):
        self.dataset, self.output, self.config, self.progress = dataset, Path(output), config, progress
        self.categorical = tuple(sorted(dataset.benchmarks.loc[dataset.benchmarks.categorical, 'benchmark_id']))
        self.all_ids = dataset.benchmark_ids
        self.fingerprints = {}
        for benchmark in self.all_ids:
            h = hashlib.sha256()
            for frame in (dataset.inputs, dataset.responses, dataset.benchmarks):
                selected = frame[frame.benchmark_id.eq(benchmark)]
                h.update(pd.util.hash_pandas_object(selected, index=False).values.tobytes())
            self.fingerprints[benchmark] = h.hexdigest()
        source = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))}
        self.code_hash = digest(source)
        self.manifest = {'config': asdict(config), 'source': source, 'data': self.fingerprints,
                         'revision': dataset.stats.get('revision'), 'schema': 1,
                         'versions': {module.__name__: module.__version__ for module in (np, pd, joblib)}}
        path = self.output/'manifest.json'
        if path.exists():
            if not resume:
                raise ValueError('Study exists: use --resume or a new output directory')
            previous = json.loads(path.read_text())
            if digest(previous) != digest(self.manifest):
                # One permitted extension: prepare the encoder after an inner gate
                # triggers. Lexical keys exclude encoder configuration entirely.
                upgraded = json.loads(json.dumps(previous))
                if upgraded['config']['features'].get('semantic') is None:
                    upgraded['config']['features']['semantic'] = asdict(config.features).get('semantic')
                if digest(upgraded) != digest(self.manifest):
                    raise ValueError('Incompatible study manifest: source, configuration, or data changed')
                write_json(self.output/'manifest.before_encoder.json', previous)
                write_json(path, self.manifest)
        else:
            write_json(path, self.manifest)
        self._features_key = self._features_value = None
        self._protocols = {}
        self._logits = {}
        self._calibrations = {}

    def subset(self, ids):
        # Whole benchmark filtering cannot change any input's response aggregates.
        return CanonicalDataset(*(frame[frame.benchmark_id.isin(ids)].reset_index(drop=True)
                                  for frame in (self.dataset.inputs, self.dataset.responses, self.dataset.benchmarks)),
                                stats=self.dataset.stats)

    def training_ids(self, ids, candidate):
        return tuple(sorted(b for b in ids if candidate.scope == 'all' or b in self.categorical))

    def provenance(self, ids):
        return {'source': self.code_hash, 'training_data': {b: self.fingerprints[b] for b in sorted(ids)}}

    def key(self, ids, candidate, kind):
        return digest({'kind': kind, **self.provenance(ids), 'backbone': candidate.backbone(),
                       'features': self.feature_config(candidate)})

    def feature_config(self, candidate):
        value = asdict(self.config.features)
        if candidate.representation == 'lexical':
            value['semantic'] = None
        return value

    def features(self, ids, candidate):
        # Share encoders across group removals, penalties and L2 values.
        kind = replace(candidate, metadata=True, l2=.001, multiplier=1., removed=())
        key = self.key(ids, kind, 'features')
        if key != self._features_key:
            path = self.output/'cache/features'/f'{key}.joblib'
            if path.exists():
                value = joblib.load(path)
            else:
                features = RaschFeatures(kind.groups(), self.config.features)
                encoded = features.fit_transform(self.subset(ids).inputs.to_dict('records'))
                value = (features, encoded)
                dump(path, value)
            self._features_key, self._features_value = key, value
        return self._features_value

    def model(self, ids, candidate):
        ids = self.training_ids(ids, candidate)
        if not ids:
            raise ValueError('No benchmarks remain for model fitting')
        key = self.key(ids, candidate, 'model')
        path = self.output/'cache/models'/f'{key}.joblib'
        if path.exists():
            return joblib.load(path)
        start = perf_counter()
        self.progress(f'fit {ids} {candidate.scope} meta={candidate.metadata} L2={candidate.l2} penalty={candidate.multiplier} {candidate.representation}')
        features, encoded = self.features(ids, candidate)
        cfg = RaschConfig(l2=candidate.l2, group_penalties=(('subject_identity', candidate.multiplier), ('item_metadata', candidate.multiplier)))
        model = FeatureRaschModel(groups=candidate.groups(), config=cfg, feature_config=self.config.features)
        training = self.subset(ids)
        model.fit_encoded(training, features, encoded)
        if not model.fit_diagnostics_['converged']:
            model.config = replace(cfg, max_iter=1200)
            model.fit_encoded(training, features, encoded)
        if not model.fit_diagnostics_['converged']:
            raise RuntimeError(f'Nonconverged fit: {key}')
        model.study_training_ids_ = ids
        dump(path, model)
        write_json(path.with_suffix('.json'), {'training_ids': ids, **self.provenance(ids),
                   'candidate': candidate.backbone(), 'fit': model.fit_diagnostics_, 'seconds': perf_counter()-start})
        return model

    def logits(self, ids, candidate, heldout):
        ids = self.training_ids(ids, candidate)
        if heldout in ids:
            raise ValueError('Evaluation benchmark leaked into model training')
        key = digest({'model': self.key(ids, candidate, 'model'), 'evaluation': self.fingerprints[heldout]})
        if key not in self._logits:
            path = self.output/'cache/logits'/f'{key}.joblib'
            if path.exists():
                value = joblib.load(path)
            else:
                model = self.model(ids, candidate)
                records = self.subset([heldout]).inputs.to_dict('records')
                kind = replace(candidate, metadata=True, l2=.001, multiplier=1., removed=())
                encoding_key = digest({'features': self.key(ids, kind, 'features'), 'evaluation': self.fingerprints[heldout]})
                encoding_path = self.output/'cache/evaluation_features'/f'{encoding_key}.joblib'
                if encoding_path.exists():
                    encoded = joblib.load(encoding_path)
                else:
                    encoded = model.features.transform(records)
                    dump(encoding_path, encoded)
                value = model.logits_encoded(encoded, len(records))
                dump(path, value)
            if len(self._logits) >= 64:
                self._logits.pop(next(iter(self._logits)))
            self._logits[key] = value
        return self._logits[key]

    def calibration(self, ids, candidate):
        if candidate.calibration == 'identity':
            return AffineCalibration()
        ids = self.training_ids(ids, candidate)
        key = self.key(ids, candidate, 'affine-calibration')
        if key in self._calibrations:
            return self._calibrations[key]
        path = self.output/'cache/calibration'/f'{key}.json'
        if path.exists():
            result = AffineCalibration(**json.loads(path.read_text())['calibration'])
        else:
            z, y, w, provenance = [], [], [], []
            for calfold in (b for b in ids if b in self.categorical):
                train = tuple(b for b in ids if b != calfold)
                values = self.logits(train, candidate, calfold)
                evaluation = self.subset([calfold])
                targets, weights = training_targets(evaluation)
                # training_targets normalizes per fold: undo that to equalize PAIRS globally.
                pairs = evaluation.inputs[['benchmark_id', 'subject_id']].drop_duplicates().shape[0]
                z.extend(values); y.extend(targets); w.extend(weights*pairs)
                provenance.append({'heldout': calfold, 'training_ids': self.training_ids(train, candidate)})
            result = AffineCalibration.fit(z, y, w)
            write_json(path, {'calibration': asdict(result), 'crossfits': provenance, **self.provenance(ids)})
        self._calibrations[key] = result
        return result

    def protocols(self, benchmark):
        if benchmark not in self._protocols:
            evaluation = self.subset([benchmark])
            lookup = {value: i for i, value in enumerate(evaluation.inputs.input_id)}
            prepared = []
            for seed in self.config.seeds:
                for protocol in build_protocols(evaluation, seed=seed, min_items=self.config.min_items):
                    input_ids = [r['input_id'] for r in protocol.evaluation_inputs]
                    grouped = protocol.evaluation_responses.groupby('input_id').response
                    stats = grouped.agg(['mean', 'count']).loc[input_ids]
                    variance = grouped.var(ddof=0).loc[input_ids].to_numpy()
                    prepared.append({'protocol': protocol, 'indices': np.array([lookup[i] for i in input_ids]),
                                     'label_indices': np.array([lookup[a.input['input_id']] for a in protocol.acquisition_labels], dtype=int),
                                     'mean': stats['mean'].to_numpy(), 'count': stats['count'].to_numpy(), 'variance': variance,
                                     'outcomes': np.array([a.outcome for a in protocol.acquisition_labels])})
            self._protocols[benchmark] = prepared
        return self._protocols[benchmark]

    def evaluate(self, ids, candidate, benchmark, *, export=None, control=None, predictions=False):
        if benchmark in ids:
            raise ValueError('Held-out benchmark must be excluded before evaluation')
        evaluation_key = digest({'training': self.provenance(self.training_ids(ids, candidate)),
                                 'candidate': asdict(candidate), 'evaluation': self.fingerprints[benchmark],
                                 'seeds': self.config.seeds, 'min_items': self.config.min_items,
                                 'features': self.feature_config(candidate)})
        score_path = self.output/'cache/evaluations'/f'{evaluation_key}.json'
        if export is None and control is None and not predictions and score_path.exists():
            return json.loads(score_path.read_text())
        raw = None if control is not None else self.logits(ids, candidate, benchmark)
        calibrated = None if raw is None else self.calibration(ids, candidate).transform(raw)
        budget_rows, pair_rows, prediction_rows = [], [], []
        for prepared in self.protocols(benchmark):
            protocol = prepared['protocol']
            identity = {'fold_benchmark': benchmark, 'benchmark_id': benchmark, 'subject_id': protocol.subject_id, 'seed': protocol.seed}
            scores, eces = {}, {}
            for budget in BUDGETS:
                if control is None:
                    p = adapted_probabilities(calibrated[prepared['indices']], calibrated[prepared['label_indices'][:budget]],
                                              prepared['outcomes'][:budget], candidate.prior_sd, candidate.adaptation)
                else:
                    p = np.asarray(control.predict_many(protocol.evaluation_inputs, list(protocol.acquisition_labels[:budget])))
                metrics = prediction_metrics(p, prepared['mean'], prepared['variance'], prepared['count'], diagnostics=export is not None)
                scores[budget], eces[budget] = metrics['brier'], metrics['ece']
                budget_rows.append({**identity, 'budget': budget, 'labels_acquired': min(budget, len(protocol.acquisition_labels)), **metrics})
                if predictions:
                    for i, target in enumerate(protocol.evaluation_inputs):
                        prediction_rows.append({**identity, 'budget': budget, 'input_id': target['input_id'],
                            'raw_logit': float(raw[prepared['indices'][i]]) if raw is not None else None,
                            'calibrated_logit': float(calibrated[prepared['indices'][i]]) if raw is not None else None,
                            'probability': float(p[i]), 'response_mean': float(prepared['mean'][i]),
                            'response_variance': float(prepared['variance'][i]), 'response_count': int(prepared['count'][i])})
            pair_rows.append({**identity, 'brier_alc': brier_alc(scores), 'ece_alc': brier_alc(eces)})
        if not pair_rows:
            raise ValueError(f'No eligible pairs in {benchmark}')
        budgets, pairs = pd.DataFrame(budget_rows), pd.DataFrame(pair_rows)
        if export is not None:
            destination = self.output/'evaluations'/export/benchmark
            destination.mkdir(parents=True, exist_ok=True)
            budgets.to_parquet(destination/'budgets.parquet', index=False)
            pairs.to_parquet(destination/'pairs.parquet', index=False)
            if predictions:
                pd.DataFrame(prediction_rows).to_parquet(destination/'predictions.parquet', index=False)
            write_json(destination/'configuration.json', {'candidate': asdict(candidate) if control is None else None,
                       'control': control.name if control else None, 'training_ids': sorted(ids)})
        result = {'alc': float(pairs.brier_alc.mean()), 'curves': len(pairs),
                  'b31_gain': float(budgets.loc[budgets.budget.eq(31), 'item_gain'].mean())}
        if control is None:
            write_json(score_path, result)
        return result

    def score(self, parent_ids, candidate):
        cfg = asdict(self.config)
        cfg['features'] = self.feature_config(candidate)
        key = digest({'candidate': asdict(candidate), **self.provenance(parent_ids), 'config': cfg})
        path = self.output/'cache/scores'/f'{key}.json'
        if path.exists():
            return json.loads(path.read_text())
        result = {'candidate': asdict(candidate), 'parent_ids': sorted(parent_ids), 'valid': False}
        try:
            folds = {}
            for benchmark in (b for b in parent_ids if b in self.categorical):
                folds[benchmark] = self.evaluate(tuple(b for b in parent_ids if b != benchmark), candidate, benchmark)
            if not folds:
                raise ValueError('No inner validation benchmarks')
            result.update(valid=True, folds=folds, alc=sum(f['alc']*f['curves'] for f in folds.values())/sum(f['curves'] for f in folds.values()))
        except (ValueError, RuntimeError, FloatingPointError) as error:
            result['failure'] = f'{type(error).__name__}: {error}'
            self.progress(f"candidate invalid: {result['failure']}")
        write_json(path, result)
        return result

    def select(self, parent_ids, *, stage='semantic'):
        parent_ids = tuple(sorted(parent_ids))
        checkpoint = self.output/'selections'/digest(self.provenance(parent_ids))
        checkpoint.mkdir(parents=True, exist_ok=True)
        def save(name, value):
            write_json(checkpoint/f'{name}.json', value)
        map_path = checkpoint/'tune.json'
        if map_path.exists():
            tuning = json.loads(map_path.read_text())
        else:
            scores = []
            for scope, metadata, l2, penalty in itertools.product(('all', 'categorical'), (True, False), self.config.l2_values, self.config.multipliers):
                for calibration, prior in itertools.product(self.config.calibrations, self.config.priors):
                    scores.append(self.score(parent_ids, Candidate(scope, metadata, l2, penalty, calibration, prior)))
            remaining, top = list(scores), []
            for _ in range(3):
                if not any(s['valid'] for s in remaining):
                    break
                selected = choose(remaining, self.config.tie_tolerance)
                top.append(selected)
                def backbone_cal(s):
                    c = Candidate.from_dict(s['candidate'])
                    return (c.backbone(), c.calibration)
                remaining = [s for s in remaining if backbone_cal(s) != backbone_cal(selected)]
            tuning = {'selected': top[0], 'top': top, 'candidates': scores, 'parent_ids': parent_ids}
            save('tune', tuning)
        if stage == 'tune':
            return tuning['selected']
        adapt_path = checkpoint/'adapt.json'
        if adapt_path.exists():
            adaptation = json.loads(adapt_path.read_text())
        else:
            scores = [self.score(parent_ids, replace(Candidate.from_dict(s['candidate']), prior_sd=prior, adaptation=method))
                      for s in tuning['top'] for prior, method in itertools.product(self.config.priors, ('map', 'posterior'))]
            adaptation = {'selected': choose(scores, self.config.tie_tolerance), 'candidates': scores, 'parent_ids': parent_ids}
            save('adapt', adaptation)
        if stage == 'adapt':
            return adaptation['selected']
        semantic_path = checkpoint/'semantic.json'
        if semantic_path.exists():
            return json.loads(semantic_path.read_text())['selected']
        selected = adaptation['selected']
        gains = [f['b31_gain'] for f in selected['folds'].values()]
        useful = np.mean(gains) >= .001 and sum(g > 0 for g in gains)*2 >= len(gains)
        gate = {'triggered': not bool(useful), 'benchmark_gains': gains, 'parent_ids': parent_ids}
        save('semantic_gate', gate)
        candidates = [selected]
        if not useful:
            if self.config.features.semantic is None:
                raise RuntimeError(f'Semantic gate triggered for {parent_ids}; prepare the local encoder and start a compatible semantic study')
            base = Candidate.from_dict(selected['candidate'])
            for representation, l2, calibration, prior in itertools.product(('plus_semantic', 'semantic'), self.config.l2_values, self.config.calibrations, self.config.priors):
                candidates.append(self.score(parent_ids, replace(base, representation=representation, l2=l2, calibration=calibration, prior_sd=prior)))
        winner = choose(candidates, self.config.tie_tolerance)
        save('semantic', {'selected': winner, 'candidates': candidates, 'gate': gate})
        return winner

    def fixed(self, *, measurements=False, predictions=False):
        for benchmark in self.categorical:
            train = tuple(b for b in self.all_ids if b != benchmark)
            for control in (ConstantBaseline(), BetaBinomialBaseline()):
                self.evaluate(train, Candidate(), benchmark, export=control.name,
                              control=control.fit(self.subset(train)), predictions=predictions)
            for scope, metadata in itertools.product(('all', 'categorical') if measurements else ('all',), (True, False)):
                name = f'fixed_{scope}_metadata_{metadata}'
                result = self.evaluate(train, Candidate(scope=scope, metadata=metadata), benchmark, export=name, predictions=predictions)
                self.progress(f'{benchmark} {name}: ALC={result["alc"]:.6f}')
        self.report()

    def nested(self, stage='semantic', *, predictions=False):
        for benchmark in self.categorical:
            train = tuple(b for b in self.all_ids if b != benchmark)
            self.progress(f'Selecting {stage}; outer holdout={benchmark}')
            selected = self.select(train, stage=stage)
            # Selection checkpoint is durably written BEFORE any outer outcomes are scored.
            self.evaluate(train, Candidate.from_dict(selected['candidate']), benchmark,
                          export=f'selected_{stage}', predictions=predictions)
            if stage == 'semantic':
                candidate = Candidate.from_dict(selected['candidate'])
                for group in candidate.groups():
                    self.evaluate(train, replace(candidate, removed=(group,)), benchmark,
                                  export=f'selected_without_{group}', predictions=False)
            self.report()
        if stage == 'semantic':
            selected = self.select(self.all_ids, stage=stage)
            candidate = Candidate.from_dict(selected['candidate'])
            model = self.model(self.all_ids, candidate)
            model.calibration_ = self.calibration(self.all_ids, candidate)
            model.config = replace(model.config, prior_sd=candidate.prior_sd, adaptation_method=candidate.adaptation)
            dump(self.output/'final_model.joblib', model)
            write_json(self.output/'final_model_manifest.json', {'selection': selected, 'scope': 'all-public-data final fit; selection score is not outer performance',
                       'artifact_sha256': hashlib.sha256((self.output/'final_model.joblib').read_bytes()).hexdigest(), **self.manifest})

    def report(self):
        pairs, budgets = [], []
        for path in sorted((self.output/'evaluations').glob('*/*/pairs.parquet')):
            name = path.parent.parent.name
            pairs.append(pd.read_parquet(path).assign(model=name))
            budgets.append(pd.read_parquet(path.with_name('budgets.parquet')).assign(model=name))
        if not pairs:
            return
        p, b = pd.concat(pairs, ignore_index=True), pd.concat(budgets, ignore_index=True)
        p.to_parquet(self.output/'pair_alc.parquet', index=False)
        b.to_parquet(self.output/'budget_metrics.parquet', index=False)
        summary = p.groupby('model').agg(alc=('brier_alc', 'mean'), curves=('brier_alc', 'size'), folds=('fold_benchmark', 'nunique'))
        for budget in BUDGETS:
            summary[f'b{budget}'] = b[b.budget.eq(budget)].groupby('model').brier.mean()
        summary.sort_values('alc').to_csv(self.output/'aggregate.csv')
        p.groupby(['model', 'fold_benchmark']).brier_alc.mean().to_csv(self.output/'benchmark_alc.csv')
        b.groupby(['model', 'fold_benchmark', 'budget']).mean(numeric_only=True).to_csv(self.output/'benchmark_metrics.csv')
        lines = ['# Rasch improvement study', '', 'Pair-equal development results. Only four previously examined benchmark domains; seeds are not independent domains.', '',
                 '| Model | ALC | B0 | B31 | Folds |', '|---|---:|---:|---:|---:|']
        for name, row in summary.sort_values('alc').iterrows():
            lines.append(f'| {name} | {row.alc:.6f} | {row.b0:.6f} | {row.b31:.6f} | {int(row.folds)} |')
        lines += ['', 'Oracle rate correction is diagnostic-only and is not Brier-optimal calibration. Undefined within-pair AUC is reported explicitly. Final all-data selection scores are not outer performance estimates.', '']
        (self.output/'summary.md').write_text('\n'.join(lines))
