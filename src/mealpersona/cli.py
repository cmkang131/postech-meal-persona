"""실행 명령.

    mealpersona build 엑셀경로        # 엑셀 -> data/personas.csv
    mealpersona choice [20=70000 ...] # 가격 넣고 학생별 선택 계산
    mealpersona segments              # 세그먼트 요약 + 회귀
    mealpersona demand [20]           # q식권 시장 수요곡선 + 가격탄력성
"""
import argparse
import csv
from collections import Counter

import numpy as np

from .config import load_config, ROOT
from . import persona, choice, segments


def rel(path):
    try:
        return path.relative_to(ROOT)
    except ValueError:
        return path


def parse_prices(items):
    prices = {}
    for s in items:
        q, p = s.split('=')
        prices[int(q)] = int(p.replace(',', ''))
    return prices


def cmd_build(args, cfg):
    students, coef, dept = persona.read_excel(args.excel)
    n0, a = persona.make_n0_a(students, coef, dept, **cfg['persona'])
    z = persona.budget_noise(len(students), cfg['budget']['seed'])
    out = cfg['paths']['personas']
    persona.save_csv(out, students, n0, a, z)
    print(f'{len(students)}명 저장 -> {rel(out)}')
    print(f'평균 n0 {n0.mean():.1f}끼, 평균 a {a.mean():,.0f}원')


def cmd_choice(args, cfg):
    prices = parse_prices(args.prices) if args.prices else cfg['choice']['current_prices']
    rows, n0, a = persona.load_csv(cfg['paths']['personas'])
    budget = persona.make_budget(rows, cfg['budget']) if cfg['budget']['use'] else None
    picks, eat = choice.choose(a, n0, prices, cfg['choice']['single_price'], budget)

    out = cfg['paths']['choice_result']
    with open(out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['ID', '과정', '거주', 'n0', 'a', '월식비예산', '선택', '학식끼니'])
        for i, (r, c, m) in enumerate(zip(rows, picks, eat)):
            b = int(budget[i]) if budget is not None else ''
            w.writerow([r['ID'], r['과정'], r['거주'], r['n0'], r['a'], b, c, int(m)])

    print('가격:', ', '.join(f'{q}식 {p:,}원' for q, p in sorted(prices.items())),
          f'/ 단품 {cfg["choice"]["single_price"]:,}원', '/ 예산 제약 ' + ('있음' if budget is not None else '없음'))
    print(f'전체 {len(picks)}명')
    for name, c in Counter(picks).most_common():
        print(f'  {name}: {c}명 ({100 * c / len(picks):.1f}%)')
    print('거주별')
    for g, t in choice.share_table(rows, picks, '거주', segments.RESIDENCE).items():
        print(f'  {g}: ' + ', '.join(f'{k} {v:.1f}%' for k, v in sorted(t.items(), key=lambda x: -x[1])))
    print(f'학생별 결과 -> {rel(out)}')


def cmd_segments(args, cfg):
    rows, n0, a = persona.load_csv(cfg['paths']['personas'])
    budget = persona.make_budget(rows, cfg['budget'])
    for key, groups in (('거주', segments.RESIDENCE), ('과정', segments.COURSE)):
        print(f'[{key}별] 인원 / 평균 n0 / 평균 a / n0<20 비율 / 월 식비 예산 중앙값')
        for g, s in segments.group_summary(rows, n0, a, key, groups, budget).items():
            print(f"  {g}: {s['n']}명, {s['n0']:.1f}끼, {s['a']:,.0f}원, {s['under20']:.1f}%, {s['budget']:,.0f}원")
    print(f'  전체: {len(rows)}명, {n0.mean():.1f}끼, {a.mean():,.0f}원, {100 * (n0 < 20).mean():.1f}%, '
          f'{np.median(budget):,.0f}원')
    for label, y, fmt in (('n0 (끼)', n0, '{:+.1f}'), ('a (원)', a, '{:+.0f}')):
        coef, r2 = segments.regression(rows, y)
        print(f'\n[회귀 {label}] R2 = {r2:.3f}  (거주는 자취 기준, 학과 더미 포함)')
        for k, v in coef.items():
            print(f'  {k}: ' + fmt.format(v))


def cmd_demand(args, cfg):
    prices = cfg['choice']['current_prices']
    q = args.q
    p0 = prices[q]
    rows, n0, a = persona.load_csv(cfg['paths']['personas'])
    budget = persona.make_budget(rows, cfg['budget']) if cfg['budget']['use'] else None
    single = cfg['choice']['single_price']
    print(f'{q}식권 가격만 바꾸고 나머지는 현재 가격 그대로 / 예산 제약 ' + ('있음' if budget is not None else '없음'))
    print('[수요곡선] 가격 / 구매자 / 학식 끼니 합계')
    for p, buyers, meals in choice.demand(a, n0, prices, q, range(50000, 100001, 10000), single, budget):
        print(f'  {p:,}원: {buyers}명, {meals:,}끼')
    print(f'[가격탄력성] 현재 가격 {p0:,}원 기준, 중간점 방식')
    for d in (0.01, 0.05, 0.10):
        (pl, bl, ml), (ph, bh, mh) = choice.demand(a, n0, prices, q, (p0 * (1 - d), p0 * (1 + d)), single, budget)
        print(f'  ±{d:.0%} ({pl:,}~{ph:,}원): 구매자 {bl}->{bh}명 탄력성 {choice.arc_elasticity(bl, bh, pl, ph):.2f}, '
              f'학식 끼니 {ml:,}->{mh:,}끼 탄력성 {choice.arc_elasticity(ml, mh, pl, ph):.2f}')


def main():
    p = argparse.ArgumentParser(prog='mealpersona')
    p.add_argument('--config', help='설정 파일 (기본: config.yaml)')
    sub = p.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build', help='엑셀에서 페르소나 CSV 만들기')
    b.add_argument('excel')
    c = sub.add_parser('choice', help='가격 넣고 학생별 선택 계산')
    c.add_argument('prices', nargs='*', help='식수=가격, 예: 20=70000 30=121500')
    sub.add_parser('segments', help='세그먼트 요약과 회귀')
    d = sub.add_parser('demand', help='q식권 수요곡선과 가격탄력성')
    d.add_argument('q', nargs='?', type=int, default=20, help='식권 식수 (기본 20)')
    args = p.parse_args()
    cfg = load_config(args.config)
    {'build': cmd_build, 'choice': cmd_choice, 'segments': cmd_segments, 'demand': cmd_demand}[args.cmd](args, cfg)


if __name__ == '__main__':
    main()
