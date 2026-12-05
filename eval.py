import json
import subprocess
import math
import os

cids = ['ex1', 'p01', 'p02', 'p03', 'p04', 'p05', 'p06', 'p07', 'p08', 'p09', 'p10', 'p11', 'p12']
base_dir = '/root/makefun/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit/examples'
ev_dir = '/tmp/ev'

os.makedirs(ev_dir, exist_ok=True)

total_score = 0.0

for cid in cids:
    input_path = os.path.join(base_dir, 'input', f'{cid}.in')
    ref_path = os.path.join(base_dir, 'reference', f'{cid}.out')
    out_path = os.path.join(ev_dir, f'{cid}.out')

    subprocess.run(['python3', 'main.py', input_path, out_path], check=True)

    with open(ref_path) as f:
        ref = json.load(f)
    breakouts = ref.get('breakouts', ref.get('ranked', []))

    with open(out_path) as f:
        out = json.load(f)
    picks = out['ranked']

    with open(input_path) as f:
        data = json.load(f)
    games = data['games']
    eligible = {g['id']: g['visits'] < 25000 for g in games}

    all_eligible = all(pick in eligible and eligible[pick] for pick in picks)
    if not all_eligible:
        score = 0.0
    elif not picks:
        score = 1.0 if not breakouts else 0.0
    else:
        numerator = sum(1.0 / math.log2(i + 1) for i, pick in enumerate(picks, 1) if pick in breakouts)
        denom_cap = min(max(len(picks), len(breakouts)), 10)
        denominator = sum(1.0 / math.log2(i + 1) for i in range(1, denom_cap + 1))
        score = numerator / denominator if denominator != 0 else 0.0

    print(f'{cid}: {score}')
    total_score += score

mean_score = total_score / len(cids)
print(f'mean: {mean_score}')
