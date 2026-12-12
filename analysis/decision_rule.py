"""Applies PLAN.md's v5 decision rule across models, from the summary.json files of analyze_main.py.

    python analysis/decision_rule.py <out.json> <summary.json> [<summary.json> ...]

Written 2026-12-12 before any Gemma, SmolLM3 or scratch main score was read. It computes nothing new: every
per-model number is the one analyze_main.py wrote. Readings fixed here:

  - Gate (PLAN: "IID accuracy and Atomic accuracy on the 27 composed primitives, each at least 95%, in every
    arm, per model"): read as the mean over seeds in each arm. The every-single-seed version is printed next to
    it, and a model where the two disagree is flagged.
  - Per-model criteria: analyze_main's `criteria_exact` (closure >= 10 with its interval above zero; relative
    Pair error reduction X to U >= 25%; wiring interval excluding zero; wiring share >= 2/3), unchanged.
  - "Clears the bar but the wiring share does not": closure >= 10 with its interval above zero and share < 2/3;
    "vocabulary load, not composition" when the share is <= 1/3, "mixed" in between.
  - Null shape: |closure| < 5 and the interval inside (-10, +10) (analyze_main's reading).
  - Open pretrained models: Qwen, Gemma, SmolLM3. Scratch never counts. Inkling has not run.
      support       all 3 open models pass the gate and meet every support criterion;
      null          at least 3 pretrained models pass the gate and every gated one has the null shape;
      inconclusive  otherwise (including fewer than 3 gated).
    The verdict is provisional while Inkling is outstanding: PLAN allows "3 of 4 if Inkling runs", and a null
    needs every gated pretrained model.
"""
import json
import os
import sys

OPEN = ['qwen3.5-2b-base', 'gemma-4-e2b', 'smollm3-3b-base']


def main():
    out = sys.argv[1]
    S = {}
    for p in sys.argv[2:]:
        s = json.load(open(p, encoding='utf-8'))
        assert s['model'] not in S
        s['_path'] = p
        S[s['model']] = s
    rows = {}
    for m, s in S.items():
        c = s['criteria_exact']
        clo = s['contrasts']['exact']['closure (gap X - gap U)']
        wir = s['contrasts']['exact']['wiring (gap X - gap L)']
        voc = s['contrasts']['exact']['vocabulary (gap L - gap U)']
        bre = s['contrasts']['exact']['brevity (gap P - gap U)']
        bar = c['closure_at_least_10_and_ci_excludes_0']
        label = None
        if bar and not c['wiring_share_at_least_two_thirds']:
            label = 'vocabulary load, not composition' if c['wiring_share'] <= 1 / 3 else 'mixed'
        rows[m] = {'summary': s['_path'], 'n_seeds': len(s['seeds']), 'integrity_problems': s['problems'],
                   'gate_arm_means': s['gate_passes_on_arm_means_95'], 'gate_every_seed': s['gate_passes_on_every_seed_95'],
                   'gate_readings_disagree': s['gate_passes_on_arm_means_95'] != s['gate_passes_on_every_seed_95'],
                   'atomic_only_gate_failed_seeds': {a: g['atomic_only_gate_failed_seeds'] for a, g in s['gate'].items()},
                   'gap_pp': {a: s['contrasts']['exact']['gap_pp'][a]['mean'] for a in s['contrasts']['exact']['gap_pp']},
                   'closure': clo, 'wiring': wir, 'vocabulary': voc, 'brevity': bre,
                   'pair_error_pct': c['pair_error_pct'],
                   'relative_pair_error_reduction_X_to_U': c['relative_pair_error_reduction_X_to_U'],
                   'wiring_share': c['wiring_share'], 'closure_clears_bar': bar,
                   'support_this_model': bool(s['gate_passes_on_arm_means_95'] and c['support_criteria_all_met_this_model']),
                   'null_shape': c['null_shape_closure_under_5_and_ci_inside_pm10'],
                   'bar_without_share_label': label}
    have = [m for m in OPEN if m in rows]
    gated = [m for m in have if rows[m]['gate_arm_means']]
    if len(have) < 3:
        verdict = f'not all open models analysed yet ({have})'
    elif len(gated) == 3 and all(rows[m]['support_this_model'] for m in gated):
        verdict = 'substantial support'
    elif len(gated) >= 3 and all(rows[m]['null_shape'] for m in gated):
        verdict = 'null'
    else:
        verdict = 'inconclusive'
    res = {'verdict_three_open_models_provisional_on_inkling': verdict, 'open_models_analysed': have,
           'open_models_gated': gated, 'models': rows}
    with open(out + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1)
    os.replace(out + '.tmp', out)

    def fm(st):
        return (f"{st['mean']:+.2f} [{st['ci95'][0]:+.2f}, {st['ci95'][1]:+.2f}] p={st['signflip_p']:.4f} "
                f"(+{st['n_pos']}/-{st['n_neg']}/0:{st['n_zero']})")
    for m, r in rows.items():
        print(f"\n== {m} ({r['n_seeds']} seeds){'' if m in OPEN else '  [reported separately; does not count]'}")
        print(f"   integrity problems: {r['integrity_problems'] or 'none'}")
        print(f"   gate, arm means >= 95%: {r['gate_arm_means']}; every seed >= 95%: {r['gate_every_seed']}"
              f"{'   <-- READINGS DISAGREE' if r['gate_readings_disagree'] else ''}")
        print(f"   atomic-only gate failed (seeds by arm): {r['atomic_only_gate_failed_seeds']}")
        print('   gap (IID - Pair, points): ' + ', '.join(f'{a} {v:+.2f}' for a, v in r['gap_pp'].items()))
        for k in ('closure', 'wiring', 'vocabulary', 'brevity'):
            print(f'   {k:<10} {fm(r[k])}')
        print('   Pair error %: ' + ', '.join(f'{a} {v:.2f}' for a, v in r['pair_error_pct'].items())
              + f"; relative reduction X to U: {r['relative_pair_error_reduction_X_to_U']}")
        print(f"   wiring share: {r['wiring_share']}; closure clears the 10-point bar: {r['closure_clears_bar']}"
              f"; support criteria met: {r['support_this_model']}; null shape: {r['null_shape']}"
              + (f"; label: {r['bar_without_share_label']}" if r['bar_without_share_label'] else ''))
    print(f'\nVERDICT (three open pretrained models; provisional while Inkling is outstanding): {verdict}')
    print(f'gated open models: {gated}')


if __name__ == '__main__':
    main()
