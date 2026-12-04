"""팀 엑셀(v3)에서 학생 특성과 생성규칙 계수를 읽어 n0, a를 계산.

n0: 한 달에 학식으로 먹고 싶은 끼니 수
a : 첫 끼에 낼 수 있는 최대 금액 (지불의향)
"""
import csv
import numpy as np
import openpyxl

# 학생집단 시트의 0/1 특성 열 (H열부터 순서대로)
TRAITS = ['RC', '기숙사', '자취', '기혼', '외국인', '대학원', '분반식사', '공연동아리', '운동동아리',
          '학술동아리', '학생회', '준비위원회', '포카전선수', '바쁨', '랩점심', '아침습관', '맛민감',
          '배달선호', '식단관리', '가격민감', '요리']

# CSV에 남기는 열
COLS = ['ID', '과정', '학과', '거주', '분반', '동아리수', '바쁨점수', '외국인', '분반식사', '공연동아리',
        '운동동아리', '학술동아리', '학생회', '준비위원회', '포카전선수', '랩점심', '아침습관', '맛민감',
        '배달선호', '식단관리', '가격민감', '요리']


def read_excel(path):
    """학생 목록, 끼니별 계수, 학과 보정을 돌려줌."""
    wb = openpyxl.load_workbook(path, data_only=True)

    students = []
    for r in wb['학생집단'].iter_rows(min_row=5, values_only=True):
        if not r[0]:
            continue
        s = {'ID': r[0], '과정': r[1], '학과': r[2], '거주': r[3], '분반': r[4] or '',
             '동아리수': r[5], '바쁨점수': r[6]}
        for j, t in enumerate(TRAITS):
            # 바쁨은 (점수 - 3) 값이 들어 있음, 나머지는 0/1
            s[t] = int(r[7 + j]) if t == '바쁨' else int(bool(r[7 + j]))
        # 개인차 항. 엑셀에 고정된 난수를 그대로 씀
        s['e점심'], s['e저녁'], s['e아침'], s['e지불'] = r[28], r[29], r[30], r[31]
        students.append(s)

    rule = wb['생성규칙']
    coef = {}
    for row in range(6, 10):  # 점심, 저녁, 아침, 지불의향
        coef[rule.cell(row, 2).value] = [rule.cell(row, 3).value] + \
            [rule.cell(row, 4 + j).value for j in range(len(TRAITS))]
    dept = {rule.cell(row, 2).value: (rule.cell(row, 5).value, rule.cell(row, 6).value)
            for row in range(14, 27)}
    return students, coef, dept


def make_n0_a(students, coef, dept, days=22, a_min=4000, a_max=9500):
    """끼니마다 로지스틱으로 학식 확률을 구해 n0를 만들고, 지불의향은 선형식 후 상하한으로 자름."""
    X = np.array([[1] + [s[t] for t in TRAITS] for s in students], float)
    lunch_off = np.array([dept[s['학과']][0] for s in students])
    dinner_off = np.array([dept[s['학과']][1] for s in students])

    def prob(meal, off):
        z = X @ np.array(coef[meal]) + off + np.array([s['e' + meal] for s in students])
        return 1 / (1 + np.exp(-z))

    p = prob('점심', lunch_off) + prob('저녁', dinner_off) + prob('아침', 0)
    n0 = np.maximum(1, np.floor(days * p + 0.5))
    a = X @ np.array(coef['지불의향']) + np.array([s['e지불'] for s in students])
    a = np.clip(a, a_min, a_max)
    return n0.astype(int), np.round(a).astype(int)


def budget_noise(n, seed):
    """예산 개인차용 표준정규 난수. CSV에 저장해 두고 예산 계산할 때 씀."""
    return np.random.default_rng(seed).standard_normal(n)


def make_budget(rows, cfg):
    """한 달 식비 예산(원). 가정값은 config.yaml의 budget 항목."""
    out = []
    for r in rows:
        grade = '학부' if str(r['과정']).startswith('학부') else r['과정']
        b = cfg['median'][grade] * cfg['residence'][r['거주']]
        if int(r['가격민감']):
            b *= cfg['price_sensitive']
        b *= np.exp(cfg['spread'] * float(r['z예산']))
        out.append(round(b, -3))   # 천 원 단위
    return np.array(out)


def save_csv(path, students, n0, a, z):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(COLS + ['n0', 'a', 'z예산'])
        for s, x, y, e in zip(students, n0, a, z):
            w.writerow([s[c] for c in COLS] + [int(x), int(y), f'{e:.4f}'])


def load_csv(path):
    with open(path, encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    n0 = np.array([float(r['n0']) for r in rows])
    a = np.array([float(r['a']) for r in rows])
    return rows, n0, a
