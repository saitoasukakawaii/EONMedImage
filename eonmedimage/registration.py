"""Physical fixed-to-moving registration convention; SimpleITK optional backend."""
import numpy as np
from scipy.ndimage import affine_transform
from .core.image import ImageVolume


def resample_affine(moving,fixed,fixed_to_moving):
    a=np.asarray(fixed_to_moving,float)
    if a.shape!=(4,4) or not np.isfinite(a).all() or not np.allclose(a[3],[0,0,0,1]) or abs(np.linalg.det(a[:3,:3]))<1e-12: raise ValueError('invertible fixed-to-moving LPS affine required')
    x=np.linalg.inv(moving.spatial.affine)@a@fixed.spatial.affine
    order=1 if moving.kind=='intensity' else 0
    data=affine_transform(moving.data.astype(float) if order else moving.data,x[:3,:3],x[:3,3],output_shape=fixed.shape,order=order,mode='constant',cval=0,prefilter=False)
    return ImageVolume(data,fixed.spatial,moving.kind)


def _image(v):
    import SimpleITK as s
    x=s.GetImageFromArray(v.data.astype(np.float32).transpose(2,1,0)); x.SetOrigin(tuple(v.spatial.origin)); x.SetSpacing(tuple(v.spatial.spacing)); x.SetDirection(tuple(v.spatial.direction.ravel())); return x


def register(fixed,moving,*,mode='rigid',iterations=100,control_spacing_mm=30.):
    """Return warped moving intensity and transform mapping fixed LPS to moving LPS.
    Nonrigid B-spline result is experimental; caller must assess deformation/Jacobian.
    """
    import SimpleITK as s
    if fixed.kind!='intensity' or moving.kind!='intensity' or mode not in ('rigid','bspline') or type(iterations)!=int or iterations<1 or not np.isfinite(control_spacing_mm) or control_spacing_mm<=0: raise ValueError('invalid registration parameters')
    f,m=_image(fixed),_image(moving); reg=s.ImageRegistrationMethod(); reg.SetMetricAsMattesMutualInformation(32); reg.SetInterpolator(s.sitkLinear)
    if mode=='rigid':
        init=s.CenteredTransformInitializer(f,m,s.Euler3DTransform(),s.CenteredTransformInitializerFilter.GEOMETRY)
        reg.SetOptimizerAsRegularStepGradientDescent(1.,1e-4,iterations); reg.SetOptimizerScalesFromPhysicalShift()
    else:
        size=np.maximum(1,np.rint((np.asarray(f.GetSize())-1)*fixed.spatial.spacing/control_spacing_mm)).astype(int)
        init=s.BSplineTransformInitializer(f,size.tolist()); reg.SetOptimizerAsLBFGSB(numberOfIterations=iterations)
    reg.SetInitialTransform(init,inPlace=False); reg.SetShrinkFactorsPerLevel([2,1]); reg.SetSmoothingSigmasPerLevel([1,0]); reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    transform=reg.Execute(f,m); out=s.Resample(m,f,transform,s.sitkLinear,0.,s.sitkFloat32)
    return ImageVolume(s.GetArrayFromImage(out).transpose(2,1,0),fixed.spatial),transform,{'metric':float(reg.GetMetricValue()),'stop':reg.GetOptimizerStopConditionDescription(),'mode':mode,'acceptance':'requires independent landmark and deformation checks'}


def displacement_at(points_lps,transform):
    """Displacement from fixed physical coordinates to moving; not a solver load until reviewed."""
    p=np.asarray(points_lps,float)
    if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all(): raise ValueError('finite LPS points required')
    q=np.array([transform.TransformPoint(tuple(x)) for x in p],float)
    if q.shape!=p.shape or not np.isfinite(q).all(): raise ValueError('invalid transformed points')
    return q-p
