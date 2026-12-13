"""Real VMTK centerline backend; never replace it with an image-path fallback."""
import os
import numpy as np
import pytest

@pytest.mark.skipif(os.environ.get('EONMEDIMAGE_VMTK')!='1',reason='requires pinned real VMTK runtime')
def test_vmtk_straight_tube():
    from vmtk import vmtkscripts  # noqa: F401
    from eonmedimage.reconstruction import Surface
    from eonmedimage.vascular.paths import vmtk_paths
    # Near-circular closed tapered tube; explicit cap center seed IDs.
    # Small deterministic radius variation avoids fully cospherical samples.
    n=48; z=np.linspace(0,20,21); theta=np.arange(n)*2*np.pi/n
    points=np.array([[ (2+.002*np.sin(3*t+k))*np.cos(t), (2+.002*np.sin(3*t+k))*np.sin(t), x]
                     for k,x in enumerate(z) for t in theta])
    faces=[]
    for k in range(len(z)-1):
        for i in range(n):
            j=(i+1)%n; a=k*n+i; b=k*n+j; c=(k+1)*n+j; d=(k+1)*n+i
            faces.extend(((a,b,c),(a,c,d)))
    start=len(points); end=start+1
    points=np.vstack((points,[0,0,0],[0,0,20]))
    for i in range(n):
        j=(i+1)%n
        faces.extend(((start,j,i),(end,(len(z)-1)*n+i,(len(z)-1)*n+j)))
    path=vmtk_paths(Surface(points,np.array(faces)),[start],[end])
    assert len(path)==1
    p=path[0]; mid=(p.points[:,2]>3)&(p.points[:,2]<17)
    assert mid.any() and p.arc_length[-1]>12
    assert np.max(np.linalg.norm(p.points[mid,:2],axis=1))<.6
    np.testing.assert_allclose(np.median(p.radii[mid]),2.,rtol=.15)
    print('VMTK analytic radius mm:',float(np.median(p.radii[mid])),'length mm:',float(p.arc_length[-1]))
