# 3D electromagnetic brain imaging — research prototype

An exploratory extension of Michael Emeagi's 2D MRI thesis to reconstructed electromagnetic volumes. Not affiliated with EMTensor; not a medical device or validated diagnostic system.

## Run
Python 3.10+; `pip install -r requirements.txt`, then `python smoke_test.py`.
The smoke test creates artificial spherical lesions and verifies loading, output shapes, one optimizer step and inference for each model. It does not simulate electromagnetic physics or measure diagnostic performance.

## Data contract
Request de-identified reconstructed volumes, voxel spacing, orientation, reconstruction units, acquisition metadata, registered CT/MRI reference masks and confirmed diagnoses. Two channels (permittivity and conductivity) are a working assumption, not a confirmed vendor format. Contrast maps or other channels may require adaptation. Raw complex S-parameters require an inverse reconstruction stage, not reshaping into voxels.

Convert registered arrays to float32 NumPy files in D,H,W order, with identical physical grids; preserve affine and spacing separately. Each record contains `patient_id`, `channels` (ordered list of paths), `mask` (binary lesion array path), `label` (0=no stroke, 1=ischemic, 2=hemorrhagic). Example: `VolumeDataset([{'patient_id':'P001','channels':['epsilon.npy','sigma.npy'],'mask':'mask.npy','label':1}], mean=[...], std=[...])`. Fit normalization on training patients only. Split by patient before extracting patches. Do not assign patient diagnosis to arbitrary lesion-free patches for classifier training.

## Models
- UNet3D: three downsampling levels, skip connections, one output logit per voxel; BCE + Dice loss. Apply sigmoid for inference.
- Classifier3D: convolutional encoder, global average pooling, three logits; cross entropy. Apply softmax for inference. Use whole-brain volumes or validated patient-level aggregation.
- Input tensor B,C,D,H,W; segmentation dimensions divisible by 8. Start with 32 or 64 voxel patches if appropriate for physical resolution.

## Next steps
Implement vendor-specific conversion and registration, patient-level splits, patch sampling, mixed precision and overlapping sliding-window inference. Train and validate on real data; report Dice, lesion sensitivity, false positives, classification sensitivity/specificity and uncertainty. Compare against simple baselines and existing methods. No trained weights, full training pipeline or clinical results are supplied. Do not upload patient data or proprietary files to public GitHub.
