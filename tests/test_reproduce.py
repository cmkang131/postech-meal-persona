"""보고서에 쓴 숫자가 그대로 나오는지 확인."""
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from mealpersona import persona, choice
from mealpersona.config import load_config, ROOT

cfg = load_config()
rows, n0, a = persona.load_csv(cfg['paths']['personas'])
NOW = cfg['choice']['current_prices']


def test_population():
    assert len(rows) == 4296
    assert round(n0.mean(), 1) == 24.0
    assert round(a.mean()) == 6314


def test_current_price_choice():
    picks, _ = choice.choose(a, n0, NOW, cfg['choice']['single_price'])
    assert Counter(picks) == {'20식권': 2287, '미구매': 1324, '단품': 685}


def test_residence_table():
    picks, _ = choice.choose(a, n0, NOW, cfg['choice']['single_price'])
    t = choice.share_table(rows, picks, '거주', ['RC', '기숙사', '자취', '기혼'])
    expect = {'RC': (75.0, 1.4, 23.6), '기숙사': (74.3, 7.3, 18.4),
              '자취': (11.9, 36.0, 52.1), '기혼': (1.7, 37.8, 60.5)}
    for g, (t20, single, none) in expect.items():
        assert round(t[g].get('20식권', 0), 1) == t20
        assert round(t[g].get('단품', 0), 1) == single
        assert round(t[g].get('미구매', 0), 1) == none


def test_price_up_buyers_down():
    # 식권이 비싸지면 그 식권 사는 사람이 늘면 안 됨
    p1, _ = choice.choose(a, n0, {20: 70000})
    p2, _ = choice.choose(a, n0, {20: 80000})
    assert p2.count('20식권') <= p1.count('20식권')


EXCEL = ROOT / 'data' / 'meal_plan_pricing_model_v3.xlsx'


@pytest.mark.skipif(not EXCEL.exists(), reason='팀 엑셀을 data/에 넣으면 돌아감')
def test_build_matches_csv():
    students, coef, dept = persona.read_excel(EXCEL)
    n0b, ab = persona.make_n0_a(students, coef, dept, **cfg['persona'])
    assert np.array_equal(n0b, n0.astype(int))
    assert np.array_equal(ab, a.astype(int))
