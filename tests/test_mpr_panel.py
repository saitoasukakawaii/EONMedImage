"""Mocked local MPR workbench contract; actual browser qualification separate."""
from eonmedimage.io.volume import write_volume
from eonmedimage.mpr_panel import render
from test_mpr import phantom


class UI:
    def __init__(self,source,overlay="",review=True,center="",label=""):
        self.fields={"mpr_source":str(source),"mpr_overlay":str(overlay),
                     "mpr_center":center,"mpr_angles":"","mpr_label":label}
        self.review=review
        self.images=[]; self.errors=[]; self.details=[]
    def subheader(self,*a): pass
    def caption(self,*a): pass
    def warning(self,*a): pass
    def text_input(self,name,key): return self.fields[key]
    def checkbox(self,name,key):
        if key == "mpr_reviewed": return self.review
        assert key == "mpr3d_show"
        return False  # 3D is a separate opt-in, exercised by AppTest.
    def number_input(self,name,value,key):
        return {"mpr_width":2.,"mpr_step":.5}.get(key,value)
    def columns(self,n): return [self]*n
    def image(self,value,caption): self.images.append(value)
    def json(self,value): self.details.append(value)
    def error(self,message): self.errors.append(message)
    def selectbox(self,name,options,format_func): return options[0]
    def radio(self,name,options,**kwargs): return options[0]
    def slider(self,name,lo,hi,value,key): return value


def test_three_views_share_center(tmp_path):
    image,labels,_=phantom()
    src=tmp_path/"image.npz"; lab=tmp_path/"labels.npz"
    write_volume(image,src);write_volume(labels,lab)
    ui=UI(src,lab,label=str(2**63+7))
    render(ui)
    assert not ui.errors and len(ui.images)==3 and len(ui.details)==2
    assert all(x.shape==(9,9,3) for x in ui.images)
    assert ui.details[1]["valid"] is True and ui.details[1]["label"]==str(2**63+7)


def test_unreviewed_or_bad_inputs(tmp_path):
    ui=UI(tmp_path/"missing.npz",review=False)
    render(ui)
    assert not ui.errors and not ui.images
    ui=UI(tmp_path/"missing.npz")
    render(ui)
    assert ui.errors and not ui.images
