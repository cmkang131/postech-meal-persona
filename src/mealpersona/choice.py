"""가격이 주어졌을 때 학생마다 미구매 / 단품 / 식권 중 무엇을 고르는지 계산.

한 달에 n끼 먹을 때의 가치 (n <= n0, 끼니가 늘수록 한 끼 가치가 줄어듦):
    V(n) = a*n - (a/n0) * n^2 / 2

선택지별 소비자 잉여:
    미구매 : 0
    단품   : 한 끼 가치가 단품 가격 이상인 동안만 사 먹음 -> V(k) - 단품가격*k
    q식권  : V(min(q, n0)) - 가격   (n0보다 많은 끼니는 버림)
잉여가 가장 큰 것을 고름. 같으면 미구매 > 단품 > 작은 식권 순.

예산(budget)을 주면
    식권: 가격이 한 달 식비 예산보다 크면 고를 수 없음
    단품: 예산으로 살 수 있는 끼니까지만 먹음
"""
import numpy as np


def choose(a, n0, prices, single_price=4500, budget=None):
    """학생별 선택 이름 리스트와 학식으로 먹는 끼니 수를 돌려줌. budget은 학생별 월 식비(원)."""
    a = np.asarray(a, float)
    n0 = np.asarray(n0, float)
    b = a / n0

    def V(n):
        n = np.minimum(n, n0)
        return a * n - b * n * n / 2

    k = np.clip(np.floor((a - single_price) / b + 0.5), 0, n0)  # 단품으로 먹는 끼니 수
    if budget is not None:
        budget = np.asarray(budget, float)
        k = np.minimum(k, np.floor(budget / single_price))

    names = ['미구매', '단품']
    surplus = [np.zeros_like(a), V(k) - single_price * k]
    meals = [np.zeros_like(a), k]
    for q, p in sorted(prices.items()):
        names.append(f'{q}식권')
        cs = V(q) - p
        if budget is not None:
            cs = np.where(p <= budget, cs, -np.inf)   # 예산 넘으면 못 삼
        surplus.append(cs)
        meals.append(np.minimum(q, n0))

    best = np.argmax(np.stack(surplus), axis=0)
    eat = np.stack(meals)[best, np.arange(len(a))]
    return [names[i] for i in best], eat


def share_table(rows, picks, key, groups):
    """그룹별 선택 비율(%) 표. {그룹: {선택: 비율}}"""
    out = {}
    for g in groups:
        sub = [p for r, p in zip(rows, picks) if r[key] == g]
        out[g] = {c: 100 * sub.count(c) / len(sub) for c in sorted(set(sub))}
    return out


def demand(a, n0, prices, q, grid, single_price=4500, budget=None):
    """q식권 가격만 grid 값으로 바꿔 가며 q식권 구매자 수와 학식 끼니 합계를 센다. 시장 수요곡선."""
    out = []
    for p in grid:
        pr = dict(prices)
        pr[q] = int(round(p))
        picks, eat = choose(a, n0, pr, single_price, budget)
        out.append((pr[q], sum(1 for c in picks if c == f'{q}식권'), int(eat.sum())))
    return out


def arc_elasticity(q_lo, q_hi, p_lo, p_hi):
    """중간점(호) 탄력성: 수량 변화율 / 가격 변화율, 둘 다 두 점의 평균 대비.
    두 점 모두 수량이 0이면 계산할 수 없으니 nan을 돌려준다."""
    if q_hi + q_lo == 0:
        return float('nan')
    return ((q_hi - q_lo) / ((q_hi + q_lo) / 2)) / ((p_hi - p_lo) / ((p_hi + p_lo) / 2))
