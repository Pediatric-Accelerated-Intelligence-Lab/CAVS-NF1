import nibabel as nib
from nibabel.processing import resample_from_to

def main(input_nifti_path, target_nifti_path, output_nifti_path):
    """
    Resample an input NIfTI file to match the resolution and orientation of a target NIfTI file.
    
    Parameters:
    input_nifti_path (str): Path to the input NIfTI file.
    target_nifti_path (str): Path to the target NIfTI file.
    output_nifti_path (str): Path to save the resampled NIfTI file.
    
    Returns:
    str: Path to the saved resampled NIfTI file.
    """
    # Load the input and target NIfTI images
    input_nifti = nib.load(input_nifti_path)
    target_nifti = nib.load(target_nifti_path)
    
    # Resample input image to match target image
    resampled_nifti = resample_from_to(input_nifti, target_nifti, order=0)
    
    # Save the resampled image
    nib.save(resampled_nifti, output_nifti_path)
    
    return output_nifti_path