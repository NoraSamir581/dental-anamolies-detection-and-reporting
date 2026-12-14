@echo off
REM Verify the delivered CV checkpoints load, report their status and score the
REM bundled real COde photographs. Does not retrain anything.
setlocal
cd /d "%~dp0.."
python -m cv.training --verify
python -c "from pathlib import Path; from cv.cv_adapter import get_cv_service; s=get_cv_service().status(); print('image-level:', s['image_level']['available'], '| visit-level:', s['visit_level']['available']); imgs=[p.read_bytes() for p in sorted(Path('tests/assets').glob('code_photo_*.jpg'))]; r=get_cv_service().analyze(imgs, explain=False); print('status:', r['status'], '| unit:', r['unit'], '| findings:', [(f['label'], f['score']) for f in r['findings']])"
endlocal
