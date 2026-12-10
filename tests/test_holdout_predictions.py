import os

import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

HOLDOUT_PATH = os.path.join('models', 'holdout_predictions.csv')
RESULTS_PATH = os.path.join('models', 'model_results.csv')


@pytest.fixture(scope='module')
def holdout():
    if not os.path.exists(HOLDOUT_PATH):
        pytest.skip('Run `python -m src.export_holdout_predictions` first')
    return pd.read_csv(HOLDOUT_PATH)


def test_holdout_has_expected_columns_and_values(holdout):
    assert list(holdout.columns) == ['Model', 'True_Label', 'Probability']
    assert holdout['Probability'].between(0.0, 1.0).all()
    assert set(holdout['True_Label'].unique()) <= {0, 1}
    assert holdout.notna().all().all()


def test_all_models_share_the_same_holdout_rows(holdout):
    sizes = holdout.groupby('Model').size()
    assert sizes.nunique() == 1, f'Models have different holdout sizes: {sizes.to_dict()}'

    label_sequences = {
        name: tuple(group['True_Label']) for name, group in holdout.groupby('Model')
    }
    assert len(set(label_sequences.values())) == 1, 'True labels differ between models'


def test_holdout_models_match_model_results(holdout):
    if not os.path.exists(RESULTS_PATH):
        pytest.skip('model_results.csv not found')
    results = pd.read_csv(RESULTS_PATH)
    assert set(holdout['Model'].unique()) == set(results['Model'])


def test_holdout_roc_auc_matches_model_results(holdout):
    if not os.path.exists(RESULTS_PATH):
        pytest.skip('model_results.csv not found')
    results = pd.read_csv(RESULTS_PATH).set_index('Model')
    for name, group in holdout.groupby('Model'):
        auc = roc_auc_score(group['True_Label'], group['Probability'])
        assert auc == pytest.approx(results.loc[name, 'roc_auc'], abs=1e-3), name
