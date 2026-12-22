"""Execute trusted notebook cells sequentially without a TCP kernel dependency."""
import os,io,base64,contextlib
from pathlib import Path
import nbformat
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.common import ROOT

def run():
    path=ROOT/'notebooks/SHAP_Analysis.ipynb';nb=nbformat.read(path,as_version=4)
    os.chdir(ROOT);namespace={'__name__':'__main__'};current=[]
    def display(obj):
        data={'text/plain':str(obj)}
        if hasattr(obj,'_repr_html_'):data['text/html']=obj._repr_html_()
        current.append(nbformat.v4.new_output('display_data',data=data))
    namespace['display']=display;number=0
    for cell in nb.cells:
        if cell.cell_type!='code':continue
        number+=1;current.clear();stdout=io.StringIO()
        with contextlib.redirect_stdout(stdout):exec(compile(cell.source,str(path),'exec'),namespace)
        outputs=[]
        if stdout.getvalue():outputs.append(nbformat.v4.new_output('stream',name='stdout',text=stdout.getvalue()))
        outputs.extend(current)
        for no in plt.get_fignums():
            fig=plt.figure(no);buf=io.BytesIO();fig.savefig(buf,format='png',dpi=130,bbox_inches='tight');outputs.append(nbformat.v4.new_output('display_data',data={'image/png':base64.b64encode(buf.getvalue()).decode(),'text/plain':'<Executed matplotlib figure>'}));plt.close(fig)
        cell.execution_count=number;cell.outputs=outputs
    nb.metadata['execution_method']='Sequential Python execution with actual stdout/display/figure capture; TCP kernel unavailable.'
    nbformat.write(nb,path);print(f'Executed {number} code cells')
if __name__=='__main__':run()
