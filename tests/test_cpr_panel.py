"""Exercise the panel contract without starting a browser or Streamlit."""
from eonmedimage.cpr_panel import render
from test_cpr_preview import archive


class UI:
    def __init__(self,path,reviewed=True,label=''):
        self.path=str(path);self.reviewed=reviewed;self.label=label
        self.images=[];self.errors=[];self.details=[]

    def subheader(self,*a): pass
    def caption(self,*a): pass
    def warning(self,*a): pass
    def text_input(self,name,key): return self.path if key=='cpr_source' else self.label
    def checkbox(self,name,key): return self.reviewed
    def selectbox(self,name,options,format_func): return options[0]
    def number_input(self,name,value,key): return value
    def slider(self,name,lo,hi,value,key): return value
    def error(self,message): self.errors.append(message)
    def image(self,value,caption): self.images.append(value)
    def json(self,value): self.details.append(value)


def test_preview_panel(tmp_path):
    path,_,data=archive(tmp_path)
    ui=UI(path,label=str(2**63+7));render(ui)
    assert not ui.errors and len(ui.images)==len(ui.details)==1
    assert ui.images[0].shape==(*data['valid'][0].shape,3)
    assert ui.details[0]['valid'] is True


def test_review_required(tmp_path):
    ui=UI(tmp_path/'missing.npz',reviewed=False);render(ui)
    assert not ui.errors and not ui.images


def test_bad_archive(tmp_path):
    p=tmp_path/'bad.npz';p.write_bytes(b'not a zip')
    ui=UI(p);render(ui)
    assert ui.errors and not ui.images


def test_invalid_label(tmp_path):
    path,_,_=archive(tmp_path)
    ui=UI(path,label='-1');render(ui)
    assert ui.errors and not ui.images
