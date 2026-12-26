"""Train the frozen five-fold LSTM protocol in sequence, one model seed."""
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'work' / 'retraining_vocab_train_only'
WEIGHTS = ROOT / 'weights'
MODEL_SEED = 17


def status(**fields):
    WORK.mkdir(parents=True, exist_ok=True)
    dest = WORK / 'status.json'
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps({'updated_utc': datetime.now(timezone.utc).isoformat(),
                               **fields}, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(dest)


def main():
    subprocess.run([sys.executable, '-B', str(ROOT / 'scripts' /
                    'audit_strict_inputs.py')], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    try:
        for fold in range(5):
            run = WORK / f'f{fold}_s{MODEL_SEED}'
            checkpoint = run / 'finetune.pt'
            final = WEIGHTS / f'LSTM_f{fold}_s{MODEL_SEED}.pt'
            if not checkpoint.exists():
                status(state='running', phase='train', fold=fold, model_seed=MODEL_SEED)
                print(f'START fold {fold}', flush=True)
                subprocess.run([sys.executable, '-B', str(ROOT / 'scripts' /
                                'deepmet_lstm.py'), 'train', '--fold', str(fold),
                                '--seed', str(MODEL_SEED), '--out', str(run)],
                               cwd=ROOT, check=True)
            shutil.copy2(checkpoint, final)
            print(f'DONE fold {fold}: {final}', flush=True)
        status(state='complete', folds_trained=5, model_seed=MODEL_SEED)
    except BaseException as exc:
        status(state='failed', error=str(exc))
        raise


if __name__ == '__main__':
    main()
