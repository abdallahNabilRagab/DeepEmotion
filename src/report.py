"""Execute the academic notebook against the completed production run."""
import os, sys, tempfile, json
from pathlib import Path
from jupyter_client.kernelspec import KernelSpecManager
from jupyter_client.manager import KernelManager
from .config import ROOT

def generate_notebook():
    import nbformat
    from nbclient import NotebookClient
    path=ROOT/'notebooks'/'DeepEmotion_Final_Project.ipynb'
    nb=nbformat.read(path,as_version=4)
    previous=os.environ.get('DEEPEMOTION_REPORT_ONLY');os.environ['DEEPEMOTION_REPORT_ONLY']='1'
    try:
        with tempfile.TemporaryDirectory() as tmp:
            spec=Path(tmp)/'deepemotion';spec.mkdir()
            (spec/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'DeepEmotion','language':'python'}),encoding='utf-8')
            manager=KernelManager(kernel_name='deepemotion',kernel_spec_manager=KernelSpecManager(kernel_dirs=[tmp]))
            NotebookClient(nb,timeout=1800,kernel_name='deepemotion',km=manager,resources={'metadata':{'path':str(ROOT)}}).execute()
        nbformat.write(nb,path)
    finally:
        if previous is None:os.environ.pop('DEEPEMOTION_REPORT_ONLY',None)
        else:os.environ['DEEPEMOTION_REPORT_ONLY']=previous
    print('Executed submission notebook:',path)
