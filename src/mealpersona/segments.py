"""세그먼트(거주, 과정)별 요약과 특성별 효과 회귀."""
import numpy as np

RESIDENCE = ['RC', '기숙사', '자취', '기혼']
COURSE = ['학부1', '학부2', '학부3', '학부4', '석사', '박사·통합']
TRAITS = ['외국인', '분반식사', '공연동아리', '운동동아리', '학술동아리', '학생회', '준비위원회',
          '포카전선수', '랩점심', '아침습관', '맛민감', '배달선호', '식단관리', '가격민감', '요리']


def group_summary(rows, n0, a, key, groups, budget=None):
    """그룹별 인원, 평균 n0, 평균 a, n0<20 비율, (예산 주면) 예산 중앙값."""
    out = {}
    for g in groups:
        i = np.array([r[key] == g for r in rows])
        out[g] = dict(n=int(i.sum()), n0=float(n0[i].mean()), a=float(a[i].mean()),
                      under20=float(100 * (n0[i] < 20).mean()))
        if budget is not None:
            out[g]['budget'] = float(np.median(budget[i]))
    return out


def regression(rows, y):
    """y를 거주(자취 기준)·대학원·바쁨·특성·학과 더미로 회귀. (계수 dict, R2)"""
    depts = sorted({r['학과'] for r in rows})[1:]
    names = ['상수', 'RC', '기숙사', '기혼', '대학원', '바쁨'] + TRAITS
    X = np.array([[1, r['거주'] == 'RC', r['거주'] == '기숙사', r['거주'] == '기혼',
                   r['과정'] in ('석사', '박사·통합'), int(r['바쁨점수']) - 3]
                  + [int(r[t]) for t in TRAITS] + [r['학과'] == d for d in depts] for r in rows], float)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    r2 = 1 - e @ e / ((y - y.mean()) @ (y - y.mean()))
    return dict(zip(names[1:], b[1:len(names)])), float(r2)
