"""CPU inference for a promoted experiment bundle."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from experiments import CLASSES, COLS, DualEncoder, Net, encode, encode_action, neural_predict


class ActionModel:
    def __init__(self, directory, candidate=None):
        root = Path(directory)
        config = json.loads((root / 'metrics.json').read_text())
        self.candidate = candidate or config['chosen']
        if self.candidate not in config['scores']:
            raise ValueError('Specify a trained candidate or supply a promoted bundle')
        self.models = []
        for seed in config['seeds']:
            for fold in range(5):
                state = joblib.load(root / f'model_{seed}_{fold}.joblib')
                models = {}
                for key, value in state.items():
                    if key in ('legacy', 'dual', 'transfer'):
                        model = Net() if key == 'legacy' else DualEncoder()
                        model.load_state_dict(value)
                        models[key] = model.eval()
                    else:
                        models[key] = value
                self.models.append(models)

    def predict_proba_action(self, t, signals, fresh):
        timed, extra, emg, imu, rms = encode_action(t, signals, fresh)
        frame = pd.DataFrame(signals, columns=COLS)
        frame[['emg_new', 'imu_new']] = fresh
        legacy, raw = encode(frame)
        selected = self.candidate
        stage = selected if selected in ('baseline', 'timing') else 'envelopes'
        vector = {'baseline': list(raw.values()), 'timing': timed,
                  'envelopes': np.r_[timed, extra]}[stage]
        x = np.asarray(vector, dtype='float32')[None]
        probabilities = []
        for models in self.models:
            if selected in ('dual', 'transfer'):
                probabilities.append(neural_predict(models[selected], (emg[None], imu[None], rms[None]))[0])
                continue
            tree = .45 * models[f'{stage}_cat'].predict_proba(x)[0] + .35 * models[f'{stage}_extra'].predict_proba(x)[0]
            if selected == 'trees':
                probabilities.append(tree / .8)
                continue
            network = 'dual' if selected == 'blend' else 'transfer' if selected == 'transfer_blend' else 'legacy'
            seq = (legacy[None],) if network == 'legacy' else (emg[None], imu[None], rms[None])
            probabilities.append(tree + .2 * neural_predict(models[network], seq)[0])
        return np.mean(probabilities, axis=0)

    def predict_action(self, t, signals, fresh):
        return CLASSES[int(self.predict_proba_action(t, signals, fresh).argmax())]
