"""Run a job list, refusing to start without a passing launch-gate record for this exact job list and the current
source hashes (AGENTS.md). Hashes are re-checked before every job, so an edit mid-queue stops the queue.

    python scripts/run_queue.py configs/jobs/calib_n1000.json

Finished jobs (an attempt with done.json) are skipped. Every launch, exit code and contract result is appended to
runs/<study>/queue_logs/<jobs-name>.jsonl; trainer output goes to <jobs-name>.console.log next to it.
"""
import argparse
import datetime
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from jobs_common import (GATE_DIR, ROOT, attempts, command, current_hashes, finished_attempt, jobs_sha,  # noqa: E402
                         run_dir, run_logged)

from algenv.contracts import check_attempt  # noqa: E402


MAX_CONSECUTIVE_FAILURES = 3


def passing_record(jobs):
    want = jobs_sha(jobs)
    recs = []
    for p in sorted(glob.glob(os.path.join(GATE_DIR, '*.json'))):
        r = json.load(open(p, encoding='utf-8'))
        if r.get('passed') and r.get('jobs_sha256') == want:
            recs.append((p, r))
    return recs[-1] if recs else (None, None)


def hashes_ok(rec):
    cur = current_hashes(rec['source_sha256'].keys())
    return [k for k, v in rec['source_sha256'].items() if cur.get(k) != v]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('jobs')
    a = ap.parse_args()
    jobs = json.load(open(a.jobs, encoding='utf-8'))
    name = os.path.splitext(os.path.basename(a.jobs))[0]
    path, rec = passing_record(jobs)
    if rec is None:
        sys.exit(f'refusing: no passing gate record for {a.jobs}; run scripts/launch_gate.py {a.jobs}')
    changed = hashes_ok(rec)
    if changed:
        sys.exit(f'refusing: sources changed since gate {os.path.basename(path)}: {changed[:8]}; re-run the gate')
    study = jobs[0]['args'].get('study', 'exp1')
    qdir = os.path.join(ROOT, 'runs', study, 'queue_logs')
    os.makedirs(qdir, exist_ok=True)
    log = open(os.path.join(qdir, f'{name}.jsonl'), 'a', encoding='utf-8')
    console = os.path.join(qdir, f'{name}.console.log')

    def note(**kw):
        log.write(json.dumps({'time': datetime.datetime.now().isoformat(), **kw}) + '\n')
        log.flush()
    note(event='queue_start', jobs=a.jobs, gate_record=os.path.relpath(path, ROOT), n_jobs=len(jobs))
    consecutive_bad = 0
    for i, j in enumerate(jobs):
        if consecutive_bad >= MAX_CONSECUTIVE_FAILURES:
            note(event='queue_stop', reason=f'{consecutive_bad} consecutive failed jobs')
            sys.exit(f'stopping before job {i}: {consecutive_bad} consecutive failed jobs')
        rd = run_dir(j)
        if finished_attempt(rd):
            continue
        changed = hashes_ok(rec)
        if changed:
            note(event='queue_stop', reason='sources changed', files=changed)
            sys.exit(f'stopping before job {i}: sources changed: {changed[:8]}')
        before = set(attempts(rd))
        note(event='job_start', index=i, job=j)
        rc = run_logged(command(j), console)
        new = sorted(set(attempts(rd)) - before)
        att = new[-1] if new else None
        problems = check_attempt(att) if (att and rc == 0) else []
        note(event='job_end', index=i, rc=rc, attempt=os.path.relpath(att, ROOT) if att else None,
             contract_problems=problems)
        print(f'[{i + 1}/{len(jobs)}] rc={rc} problems={len(problems)} {os.path.relpath(rd, ROOT)}', flush=True)
        consecutive_bad = consecutive_bad + 1 if (rc != 0 or problems or att is None) else 0
    note(event='queue_end')


if __name__ == '__main__':
    main()
