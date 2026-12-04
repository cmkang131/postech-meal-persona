from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path=None):
    path = Path(path) if path else ROOT / 'config.yaml'
    with open(path, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg['choice']['current_prices'] = {int(q): int(p) for q, p in cfg['choice']['current_prices'].items()}
    for k, v in cfg['paths'].items():
        cfg['paths'][k] = ROOT / v if not Path(v).is_absolute() else Path(v)
    return cfg
