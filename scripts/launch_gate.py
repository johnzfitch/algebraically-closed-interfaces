"""Launch gate (AGENTS.md): before a job list runs, train one job of every distinct trainer/flag signature for a
few steps with the real trainer and flags, check each folder against the retention contract, and record the
sha256 of every source file the trainers imported. run_queue.py refuses to start without a passing record for
the exact job list and the current hashes.

    python scripts/launch_gate.py configs/jobs/calib_n1000.json [--steps 3]

Gate runs go to runs/<study>/gate/...; the record to gate/records/<jobs-name>_<timestamp>.json.
"""
import argparse
import datetime
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from jobs_common import (EXTRA_SOURCES, GATE_DIR, ROOT, attempts, command, current_hashes, jobs_sha,  # noqa: E402
                         run_dir, run_logged, signature)

from algenv.contracts import check_attempt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('jobs')
    ap.add_argument('--steps', type=int, default=3)
    a = ap.parse_args()
    jobs = json.load(open(a.jobs, encoding='utf-8'))
    name = os.path.splitext(os.path.basename(a.jobs))[0]
    sigs = {}
    for j in jobs:
        sigs.setdefault(signature(j), j)
    os.makedirs(GATE_DIR, exist_ok=True)
    tag = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    log = os.path.join(GATE_DIR, f'{name}_{tag}.log')
    results, sources = [], {}
    for sig, j in sigs.items():
        over = {'phase': 'gate', 'max-steps': a.steps}
        rd = run_dir(j, phase='gate')
        before = set(attempts(rd))
        rc = run_logged(command(j, over), log)
        new = sorted(set(attempts(rd)) - before)
        att = new[-1] if new else None
        problems = [f'trainer exit code {rc}'] if rc else []
        if att is None:
            problems.append('no attempt folder created')
        else:
            problems += check_attempt(att)
            prov = json.load(open(os.path.join(att, 'provenance.json'), encoding='utf-8'))
            for k, v in prov['source_sha256'].items():
                if sources.get(k, v) != v:
                    problems.append(f'source {k} changed during the gate')
                sources[k] = v
        results.append({'signature': json.loads(sig), 'attempt': att, 'problems': problems})
        print(('PASS ' if not problems else 'FAIL ') + sig[:150], flush=True)
        for p in problems[:10]:
            print('   ', p, flush=True)
    extra = current_hashes(EXTRA_SOURCES)
    rec = {'jobs_file': os.path.relpath(a.jobs, ROOT).replace(os.sep, '/'), 'jobs_sha256': jobs_sha(jobs),
           'n_jobs': len(jobs), 'n_signatures': len(sigs), 'gate_steps': a.steps, 'created': tag,
           'source_sha256': {**sources, **extra}, 'results': results,
           'passed': all(not r['problems'] for r in results)}
    out = os.path.join(GATE_DIR, f'{name}_{tag}.json')
    with open(out + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(rec, f, indent=1)
    os.replace(out + '.tmp', out)
    print('gate', 'PASSED' if rec['passed'] else 'FAILED', out)
    sys.exit(0 if rec['passed'] else 1)


if __name__ == '__main__':
    main()
