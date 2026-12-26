"""Run five folds, one seed, two LSTM samplers to one million draws each.

Each evaluation saves its own state, so rerunning this script resumes the last
completed milestone. A status file lets the experiment be monitored safely.
"""
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'work' / 'large_sampling'
MILESTONES = (8_000, 50_000, 100_000, 200_000, 500_000, 1_000_000)
PROFILES = ('migration', 'constrained')


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write_status(**fields):
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / 'status.json'
    temp = dest.with_suffix('.tmp')
    temp.write_text(json.dumps({'updated_utc': stamp(), **fields}, indent=2), encoding='utf-8')
    temp.replace(dest)


def summarize(milestone):
    groups = {}
    for profile in PROFILES:
        results = []
        for fold in range(5):
            path = OUT / profile / f'f{fold}_s17' / 'state.json'
            if not path.exists():
                continue
            state = json.loads(path.read_text(encoding='utf-8'))
            entry = next((m for m in state['milestones'] if m['n_sampled'] == milestone), None)
            if entry:
                results.append({'fold': fold, **{k: entry[k] for k in
                    ('n_sampled', 'n_parsed', 'n_free_sh', 'n_unique', 'n_unique_novel',
                     'hits', 'targets', 'recall_micro', 'recall_macro')}})
        if results:
            groups[profile] = {'folds_completed': len(results), 'folds': results,
                               'micro_pooled': sum(x['hits'] for x in results) /
                                               sum(x['targets'] for x in results),
                               'macro_mean': sum(x['recall_macro'] for x in results) /
                                             len(results)}
    (OUT / f'summary_{milestone}.json').write_text(
        json.dumps({'n_per_fold_and_profile': milestone, 'groups': groups},
                   ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    write_status(state='running', total_requested=10_000_000,
                 design='5 folds x 1 seed x 2 profiles x 1,000,000 samples')
    try:
        for milestone in MILESTONES:
            for fold in range(5):
                for profile in PROFILES:
                    job = f'{profile}/f{fold}_s17'
                    state_path = OUT / profile / f'f{fold}_s17' / 'state.json'
                    done = 0
                    if state_path.exists():
                        done = json.loads(state_path.read_text(encoding='utf-8'))['sampled']
                    if done >= milestone:
                        continue
                    write_status(state='running', milestone=milestone, job=job,
                                 total_requested=10_000_000)
                    print(f'START {job} to {milestone}', flush=True)
                    subprocess.run([sys.executable, '-B', str(ROOT / 'scripts' /
                                    'evaluate_sampling_budget.py'), '--fold', str(fold),
                                    '--profile', profile, '--seed', '17', '--n', str(milestone),
                                    '--chunk', '1024'], cwd=ROOT, check=True)
                    print(f'DONE {job} to {milestone}', flush=True)
            summarize(milestone)
            write_status(state='running', milestone_completed=milestone,
                         total_requested=10_000_000)
            print(f'MILESTONE {milestone} complete', flush=True)
        write_status(state='completed', milestone_completed=1_000_000,
                     total_requested=10_000_000)
    except Exception as error:
        write_status(state='failed', error=str(error), total_requested=10_000_000)
        raise


if __name__ == '__main__':
    main()
