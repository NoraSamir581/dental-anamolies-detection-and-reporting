@echo off
REM Reproduce the BiomedBERT training/export run.
REM Pass extra flags through, e.g.: scripts\train_nlp.cmd --epochs 10 --force
setlocal
cd /d "%~dp0.."
python -m nlp.training --epochs 10 --batch-size 8 --grad-accum 2 --force %*
endlocal
