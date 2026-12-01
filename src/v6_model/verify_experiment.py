"""Rebuild a promoted Kaggle submission from raw actions on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from action_model import ActionModel
from experiments import CLASSES, COLS, read_workbook


def verify(root, output):
    metrics = json.loads((output / 'metrics.json').read_text())
    candidate = metrics['chosen']
    if candidate is None:
        return
    torch.set_num_threads(2)
    model = ActionModel(output)
    actions = {}
    for path in sorted((root / 'test').glob('*.xlsx')):
        for action, frame in read_workbook(path).groupby('action_id'):
            if action in actions:
                raise ValueError(f'Duplicate action {action}')
            actions[action] = (frame.t.to_numpy(), frame[COLS].to_numpy(),
                               frame[['emg_new', 'imu_new']].to_numpy())
    sample = pd.read_csv(root / 'sample_submission.csv', dtype={'action_id': str})
    if len(actions) != 348 or set(actions) != set(sample.action_id) or not sample.action_id.is_unique:
        raise ValueError('Action IDs differ from the official sample')
    reference = pd.read_csv(output / f'probabilities_{candidate}.csv').set_index('action_id')
    timings = []
    predictions = {}
    for action in reversed(sample.action_id.tolist()):
        start = perf_counter()
        probabilities = model.predict_proba_action(*actions[action])
        timings.append(perf_counter() - start)
        np.testing.assert_allclose(probabilities, reference.loc[action, CLASSES], atol=1e-5, rtol=0)
        predictions[action] = CLASSES[int(probabilities.argmax())]
    submission = sample[['action_id']].assign(gesture=sample.action_id.map(predictions))
    expected = pd.read_csv(output / f'submission_{candidate}.csv')
    pd.testing.assert_frame_equal(submission, expected)
    final = output / 'verified_submission.csv'
    submission.to_csv(final, index=False)
    (output / 'verification.json').write_text(json.dumps({
        'candidate': candidate, 'rows': len(submission),
        'sha256': hashlib.sha256(final.read_bytes()).hexdigest(),
        'median_cpu_ms': 1000 * float(np.median(timings)),
        'p95_cpu_ms': 1000 * float(np.quantile(timings, .95)),
    }, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    verify(args.data, args.output)
