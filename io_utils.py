import logging
from typing import Tuple
import numpy as np
import SimpleITK as sitk
import nibabel as nib
import gradio as gr
import base64

def update_slider_limits(img_data):
    
    
    # Get the dimensions of the mask
    max_axial = img_data.shape[2] - 1  # Axial slices
    max_coronal = img_data.shape[1] - 1  # Coronal slices
    max_sagittal = img_data.shape[0] - 1  # Sagittal slices

    # Find nonzero slices along each axis
    nonzero_axial = np.where(img_data.any(axis=(0, 1)))[0]
    nonzero_coronal = np.where(img_data.any(axis=(0, 2)))[0]
    nonzero_sagittal = np.where(img_data.any(axis=(1, 2)))[0]

    # Compute median slice index
    median_axial = int(np.median(nonzero_axial)) if len(nonzero_axial) > 0 else 0
    median_coronal = int(np.median(nonzero_coronal)) if len(nonzero_coronal) > 0 else 0
    median_sagittal = int(np.median(nonzero_sagittal)) if len(nonzero_sagittal) > 0 else 0

    return gr.update(maximum=max_axial, value=median_axial), gr.update(maximum=max_coronal, value=median_coronal), gr.update(maximum=max_sagittal, value=median_sagittal)

def image_to_base64(image_path:str)-> str:
    """Convert a image to the base64 encoding for display of banner.

    Args:
        image_path (str): path to image.

    Returns:
        str: base64 encoded image
    """

    with open(image_path, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read()).decode('utf-8')

    return 'data:image/jpeg;base64,'+encoded_string

def pad_crop_to_nearest_cube(image, mask):
    # mask get the largest bounding box of non-zero values
    non_zero_indices = np.argwhere(image > 0)
    if non_zero_indices.size == 0:
        return image, mask  # No cropping needed if mask is empty
    
    # get max length of bounding box
    min_coords = non_zero_indices.min(axis=0)
    max_coords = non_zero_indices.max(axis=0)
    bbox_size = max_coords - min_coords + 1
    max_dim = bbox_size.max()
    # calculate padding/cropping needed to make it a cube
    pad_before = (max_dim - bbox_size) // 2
    pad_after = max_dim - bbox_size - pad_before
    # apply padding/cropping to image, mask, and landmark
    print(f"Padding/Cropping - Before: {bbox_size}, Pad before: {pad_before}, Pad after: {pad_after}")
    def pad_crop(arr):
        print(f"Original shape: {arr.shape}")
        padded = np.pad(arr, [(pad_before[i], pad_after[i]) for i in range(3)], mode='constant')
        print(f"Padded shape: {padded.shape}", f"Min coords: {min_coords}", f"Max dim: {max_dim}")
        return padded[min_coords[0]:min_coords[0]+max_dim, min_coords[1]:min_coords[1]+max_dim, min_coords[2]:min_coords[2]+max_dim]
    return pad_crop(image), pad_crop(mask)

def get_img_mask(
    image_path: str, mask_path: str
) -> Tuple[np.ndarray, sitk.Image, np.ndarray]:
    """Retrieve and normalize image and mask data from file paths.

    This function reads the MRI image and corresponding mask from the provided file paths,
    converts them to NumPy arrays, and normalizes the image data.

    Args:
        image_path (str): Path to the MRI image file.
        mask_path (str): Path to the segmentation mask file.

    Returns:
        Tuple[np.ndarray, sitk.Image, np.ndarray]: 
            - Normalized image array.
            - SimpleITK image object for the MRI image.
            - Mask array.

    Raises:
        Exception: If there is an error reading the image or mask files.
    """
    try:
        img_obj, mask_obj = sitk.ReadImage(image_path), sitk.ReadImage(mask_path)
        img, mask = sitk.GetArrayFromImage(img_obj), sitk.GetArrayFromImage(mask_obj)
        img, mask = pad_crop_to_nearest_cube(img, mask)
        img = ((img - img.min()) / (img.max() - img.min())).clip(0, 1) * 255
        return img, img_obj, mask
    except Exception as e:
        logging.error(f"Error processing image and mask: {e}")
        raise

def format_status(vol_dict: dict, label: str) -> str:
    return (
        f"{label} IMAGE:\n"
        f"Total Anterior Visual Pathway: {vol_dict['vol_total']:.3f} ml;\n"
        f"Chiasm: {vol_dict.get('vol_lbl5', 0):.3f} ml;\n"
        f"Left Optic Nerve: {vol_dict.get('vol_lbl4', 0):.3f} ml;\n"
        f"Right Optic Nerve: {vol_dict.get('vol_lbl3', 0):.3f} ml;\n" 
        f"Right Tract: {vol_dict.get('vol_lbl1', 0):.3f} ml;\n"
        f"Left Tract: {vol_dict.get('vol_lbl2', 0):.3f} ml."
    )

def make_view_widgets(label_prefix):
    height = "20vw"
    if label_prefix == "":
        visible = True
    else:
        visible = False
    axial = gr.AnnotatedImage(label=f"Axial View {label_prefix}", height=height, visible=visible)
    coronal = gr.AnnotatedImage(label=f"Coronal View {label_prefix}", height=height, visible=visible)
    sagittal = gr.AnnotatedImage(label=f"Sagittal View {label_prefix}", height=height, visible=visible)

    axial_slider = gr.Slider(0, 300, step=1, label="Axial Slice {label_prefix}", visible=visible)
    coronal_slider = gr.Slider(0, 300, step=1, label="Coronal Slice {label_prefix}", visible=visible)
    sagittal_slider = gr.Slider(0, 300, step=1, label="Sagittal Slice {label_prefix}", visible=visible)

    return (axial, coronal, sagittal, axial_slider, coronal_slider, sagittal_slider)
