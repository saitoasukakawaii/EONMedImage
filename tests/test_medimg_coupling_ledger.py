import copy
from eonmedimage.exchange.coupling_ledger import audit_ledger

def test_independent_three_domain_ledger_and_cancelled_errors():
    # Three domains connected in a loop, held pressure at each junction.
    def port(i,v,p):return {'id':i,'inward_volume_m3':v,'pressure_pa':p,'inward_work_j':v*p}
    row={'t0':0.,'t1':.001,'domains':{}}
    for name,ports in [('0D',[port(0,-1e-8,1e4),port(1,1e-8,9000.)]),
                       ('1D',[port(0,1e-8,1e4),port(1,-1e-8,9500.)]),
                       ('3D',[port(0,1e-8,9500.),port(1,-1e-8,9000.)])]:
        row['domains'][name]={'volume_before_m3':1e-6,'volume_after_m3':1e-6,'ports':ports}
    kw={'domain_ports':{'0D':[0,1],'1D':[0,1],'3D':[0,1]},
        'junctions':[[['0D',0],['1D',0]],[['1D',1],['3D',0]],[['3D',1],['0D',1]]],
        'abs_volume_m3':1e-16,'abs_pressure_pa':1e-6,'abs_work_j':1e-12}
    assert audit_ledger([row],**kw)['passed']
    bad=copy.deepcopy(row)
    for p,sign in zip(bad['domains']['3D']['ports'],[1,-1]):
        p['inward_volume_m3']+=sign*1e-9;p['inward_work_j']=p['inward_volume_m3']*p['pressure_pa']
    out=audit_ledger([bad],**kw)
    assert not out['passed'] and sum(f['kind']=='junction_volume_m3' for f in out['failures'])==2
