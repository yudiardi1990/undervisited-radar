"""Undervisited Radar: Ranks games by under-visitation risk using weekly feature patterns and a logistic regression model."""
import json
import sys
import math
import statistics

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

def game_features(g):
    d = g['daily_visits']
    visits = g['visits']
    favorites = g['favorites']
    avg_session_min = g['avg_session_min']
    days_since_release = g['days_since_release']

    log1p_m3 = math.log(1 + sum(d[-3:]) / 3)

    sum_d7 = sum(d[7:]) if len(d) > 7 else 0
    log_r7 = math.log(1 + sum_d7)

    grow = (sum_d7 / max(1, sum(d[:7]))) if len(d) > 7 else 0

    log_visits = math.log(1 + visits)

    favratio = favorites / max(1, visits)

    sess = avg_session_min

    days = days_since_release

    if len(d) > 7:
        last7 = d[7:]
    else:
        last7 = d
    if not last7:
        last7 = [0]

    cons = statistics.pstdev(last7) / max(0.01, statistics.mean(last7))

    spike = math.log(1 + max(d) / max(0.01, sum(d[-3:]) / 3))

    newd = d[-1] / max(0.01, statistics.mean(last7))

    return [log1p_m3, log_r7, grow, log_visits, favratio, sess, days, cons, spike, newd]

def main():
    input_path = sys.argv[1]
    output_path = sys.argv[2]

    with open(input_path) as f:
        data = json.load(f)

    games = data['games']

    eligible = [g for g in games if g['visits'] < 25000]

    if not eligible:
        with open(output_path, 'w') as f:
            json.dump({"ranked": []}, f)
        return

    # week detection median: ratio of later-week visits to first-week visits
    ratios = []
    for g in eligible:
        d = g['daily_visits']
        if len(d) > 7:
            ratio = sum(d[7:]) / max(1, sum(d[:7]))
            ratios.append(ratio)

    if not ratios:
        median_ratio = 1.2
    else:
        median_ratio = statistics.median(ratios)

    # if median weekly growth is very low (<5%), treat as insufficient data
    if median_ratio < 1.05:
        with open(output_path, 'w') as f:
            json.dump({"ranked": []}, f)
        return

    # logistic model: compute probability via standardized linear combination followed by sigmoid
    B = -8.638141245955186
    MU = [4.713145, 6.541162, 322.984873, 8.06071, 0.052476, 13.89669, 97.682717, 0.474028, 1.025945, 1.36978]
    SD = [1.546411, 1.54502, 1199.116078, 1.314863, 0.029843, 7.747082, 130.039874, 0.527977, 0.382706, 1.192177]
    W = [6.434129, -5.642497, -0.609322, -0.241713, -0.046389, 0.269734, -2.668356, -2.967029, -2.176793, 2.515791]

    probs = []
    for g in eligible:
        x = game_features(g)
        # z = bias + sum(weight * (feature - mean) / std) for each feature
        z = B + sum(w * (xi - mu) / si for w, xi, mu, si in zip(W, x, MU, SD))
        prob = sigmoid(z)
        probs.append((g['id'], prob))

    # rank by prob descending, pick top 10
    probs.sort(key=lambda t: t[1], reverse=True)
    top10_ids = [gid for gid, _ in probs[:10]]

    with open(output_path, 'w') as f:
        json.dump({"ranked": top10_ids}, f)

if __name__ == '__main__':
    main()
