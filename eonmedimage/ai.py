"""Opt-in local model adapters. No implicit downloading or clinical label inference."""
import numpy as np
from .core.image import ImageVolume


def monai_infer(volume,model,roi_size,*,mean,std,device='cpu',overlap=.25):
    import torch
    from monai.inferers import sliding_window_inference
    if volume.kind!='intensity' or not np.isfinite([mean,std,overlap]).all() or std<=0 or not 0<=overlap<1 or len(roi_size)!=3 or any(type(x)!=int or x<=0 for x in roi_size): raise ValueError('explicit model preprocessing and positive ROI required')
    model=model.to(device).eval(); x=torch.from_numpy(((volume.data.astype(np.float32)-mean)/std)[None,None]).to(device)
    with torch.inference_mode(): logits=sliding_window_inference(x,roi_size,1,model,overlap=overlap)
    if not isinstance(logits,torch.Tensor) or logits.ndim!=5 or logits.shape[0]!=1 or logits.shape[1]<2 or tuple(logits.shape[2:])!=volume.shape or not torch.isfinite(logits).all(): raise ValueError('expected finite multiclass logits on the input grid')
    labels=logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint32)
    return ImageVolume(labels,volume.spatial,'label')


def nnunet_predict(volume,model_folder,*,folds,checkpoint_name='checkpoint_final.pth',device='cpu'):
    """Run an installed nnU-Net v2 predictor on a local model, using NIfTI geometry.
    Only trusted checkpoint files should be used; PyTorch checkpoint loading can execute code.
    """
    from pathlib import Path
    import tempfile
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from .io.volume import read_volume,write_volume
    folder=Path(model_folder)
    if not folder.is_dir() or volume.kind!='intensity' or not folds: raise ValueError('local model folder and explicit folds required')
    predictor=nnUNetPredictor(device=torch.device(device),perform_everything_on_device=device.startswith('cuda'),allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(str(folder),use_folds=tuple(folds),checkpoint_name=checkpoint_name)
    with tempfile.TemporaryDirectory() as temp:
        p=Path(temp); src=p/'case_0000.nii.gz'; dest=p/'prediction.nii.gz'; write_volume(volume,src)
        predictor.predict_from_files([[str(src)]],[str(dest)[:-7]],save_probabilities=False,overwrite=False,num_processes_preprocessing=1,num_processes_segmentation_export=1)
        label=read_volume(dest,'label')
    if label.shape!=volume.shape or not label.spatial.same(volume.spatial): raise ValueError('model prediction grid differs from source')
    return label
