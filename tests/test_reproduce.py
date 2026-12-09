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
BUDGET = persona.make_budget(rows, cfg['budget'])
SINGLE = cfg['choice']['single_price']


def test_population():
    assert len(rows) == 4296
    assert round(n0.mean(), 1) == 24.0
    assert round(a.mean()) == 6314


def test_current_price_choice_no_budget():
    picks, _ = choice.choose(a, n0, NOW, SINGLE)
    assert Counter(picks) == {'단품': 2165, '20식권': 1977, '미구매': 154}


def test_current_price_choice_with_budget():
    picks, _ = choice.choose(a, n0, NOW, SINGLE, BUDGET)
    assert Counter(picks) == {'단품': 2166, '20식권': 1976, '미구매': 154}


def test_budget():
    assert np.median(BUDGET) == 346000
    # 식권 가격이 예산보다 큰 학생 수
    assert [(BUDGET < p).sum() for p in (70000, 121500, 171900)] == [2, 94, 401]


def test_never_over_budget():
    picks, eat = choice.choose(a, n0, {20: 70000, 30: 121500, 45: 171900}, SINGLE, BUDGET)
    cost = np.array([NOW[int(p[:-2])] if p.endswith('식권') else (SINGLE * m if p == '단품' else 0)
                     for p, m in zip(picks, eat)])
    assert (cost <= BUDGET).all()


def test_residence_table():
    picks, _ = choice.choose(a, n0, NOW, SINGLE, BUDGET)
    t = choice.share_table(rows, picks, '거주', ['RC', '기숙사', '자취', '기혼'])
    expect = {'RC': (70.0, 26.0, 4.0), '기숙사': (65.0, 33.6, 1.4),
              '자취': (6.1, 87.9, 6.1), '기혼': (0.0, 90.7, 9.3)}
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


def test_demand_elasticity():
    (pl, bl, ml), (ph, bh, mh) = choice.demand(a, n0, NOW, 20, (69300, 70700), SINGLE, BUDGET)
    assert (bl, bh) == (2035, 1917)
    assert round(choice.arc_elasticity(bl, bh, pl, ph), 2) == -2.99
    assert round(choice.arc_elasticity(ml, mh, pl, ph), 2) == -1.61


def test_elasticity_zero_buyers():
    assert np.isnan(choice.arc_elasticity(0, 0, 100, 110))
