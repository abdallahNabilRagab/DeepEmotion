"""DeepEmotion command-line manager. Run from the project root."""
import argparse
import subprocess
import sys
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description='DeepEmotion project manager')
    subs=parser.add_subparsers(dest='command',required=True)
    for name in ['all','prepare','train','evaluate','eda']:
        p=subs.add_parser(name)
        if name in ('all','prepare'):p.add_argument('--refresh',action='store_true',help='Refresh cached dataset')
        if name in ('all','train'):p.add_argument('--force',action='store_true',help='Retrain even completed experiments')
    predict=subs.add_parser('predict');predict.add_argument('text')
    subs.add_parser('app');subs.add_parser('test');subs.add_parser('report')
    transfer=subs.add_parser('import-run',help='Copy existing trained artifacts and results from V1')
    transfer.add_argument('--source',required=True,help='Original DeepEmotion project folder')
    args=parser.parse_args();cmd=args.command
    if cmd=='import-run':
        from src.migration import import_run
        try: import_run(args.source)
        except (OSError,ValueError) as exc:
            print(f'Import stopped: {exc}',file=sys.stderr);return 1
        return 0
    if cmd=='app':
        return subprocess.call([sys.executable,'-m','streamlit','run',str(Path(__file__).with_name('app.py'))])
    if cmd=='test':
        return subprocess.call([sys.executable,'-m','unittest','discover','-s',str(Path(__file__).parent/'tests'),'-v'],cwd=Path(__file__).parent)
    if cmd=='report':
        from src.report import generate_notebook
        generate_notebook();return 0
    if cmd=='predict':
        from src.inference import EmotionPredictor
        for label,p in EmotionPredictor().predict(args.text): print(f'{label:10}: {p:.2%}')
        return 0
    from src.data import load_data
    frames,manifest=load_data(refresh=getattr(args,'refresh',False));print('Dataset audit:',manifest['audit'])
    if cmd in ('all','eda'):
        from src.eda import explore
        print('Training EDA:',explore(frames,manifest))
    if cmd in ('all','train'):
        from src.training import train_project
        train_project(frames,manifest,force=args.force)
        if cmd=='all':
            from src.report import generate_notebook
            generate_notebook()
    if cmd=='evaluate':
        from src.training import evaluate_selected
        evaluate_selected(frames,manifest)
    return 0

if __name__=='__main__': raise SystemExit(main())
