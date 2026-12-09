import nibabel as nib
from nibabel import processing
import numpy as np

def read_nifti(filepath, to_canonical_bool=False):
    """
    Read a NIfTI file and return its data array and affine matrix.
    
    Args:
        filepath (str or Path): Path to the NIfTI file.
        to_canonical_bool (bool, optional): If True, re-orient the image 
            to the canonical orientation. Defaults to False.
    
    Returns:
        tuple: A tuple (img, affine) where 'img' is the image data as a NumPy array 
               and 'affine' is the affine transformation matrix.
    """
    # Load the NIfTI file
    img_obj = nib.load(filepath)
    # Re-orient the image to canonical orientation if requested
    if to_canonical_bool:
        img_obj = nib.as_closest_canonical(img_obj)
    # Extract the data array and affine matrix
    img = img_obj.get_fdata()
    affine = img_obj.affine
    return img, affine


def flip_nifti(inpath, outpath, axis=0):
    """
    Flip the image data along the specified axis and save as a new NIfTI file.
    
    Args:
        inpath (str or Path): Path to the input NIfTI file.
        outpath (str or Path): Path to the output NIfTI file.
        axis (int, optional): The axis along which to flip; must be 0, 1, or 2.
                              Defaults to 0.
    
    Returns:
        None
    """
    # Ensure the flip axis is valid
    assert axis in [0, 1, 2], 'flip axis not in [0, 1, 2]'
    img_obj = nib.load(inpath)
    img = img_obj.get_fdata()
    # Flip the image data
    img_flip = nib.orientations.flip_axis(img, axis)
    # Create a new NIfTI image with the flipped data
    img_obj = nib.Nifti1Image(img_flip, affine=img_obj.affine)
    nib.save(img_obj, outpath)


def save_nifti(img, affine, outpath):
    """
    Save a NumPy array and its affine matrix as a NIfTI file.
    
    Args:
        img (np.ndarray): Image data array.
        affine (np.ndarray): Affine transformation matrix.
        outpath (str or Path): File path to save the NIfTI image.
    
    Returns:
        None
    """
    img_obj = nib.Nifti1Image(img, affine=affine)
    nib.save(img_obj, outpath)


def to_canonical(inpath, outpath):
    """
    Re-orient an image to the canonical orientation and save it, returning 
    bit-depth and datatype information before/after the re-orientation.
    
    Args:
        inpath (str or Path): Path to the input NIfTI file.
        outpath (str or Path): Path to the output NIfTI file.
    
    Returns:
        tuple: A tuple (bpix1, dtype1, bpix2, dtype2) representing the bit 
               depth and datatype of the original header and the canonical 
               header, respectively.
    """
    img_obj = nib.load(inpath)
    canonical_img_obj = nib.as_closest_canonical(img_obj)
    nib.save(canonical_img_obj, outpath)
    
    # Get header info before and after re-orientation
    bpix1 = img_obj.header['bitpix']
    dtype1 = img_obj.header['datatype']
    bpix2 = canonical_img_obj.header['bitpix']
    dtype2 = canonical_img_obj.header['datatype']
    return int(bpix1), int(dtype1), int(bpix2), int(dtype2)


def correct_orientation(inpath):
    """
    Correct the orientation of the specified image by resetting its sform 
    and qform to the current affine, and save it back in place.
    
    Args:
        inpath (str or Path): Path to the NIfTI file.
    
    Returns:
        None
    """
    img_obj = nib.load(inpath)
    hdr = img_obj.header
    aff = img_obj.affine
    data = img_obj.get_fdata()

    # Reset the sform and qform codes to None, preserving the affine
    hdr.set_sform(aff, code=None)
    hdr.set_qform(aff, code=None)

    new_img = nib.Nifti1Image(data, aff, hdr)
    nib.save(new_img, inpath)


def find_resolution(filepath):
    """
    Find the resolution of the image in the x, y, z directions and verify 
    consistency with the header zooms.
    
    Args:
        filepath (str or Path): Path to the NIfTI file.
    
    Returns:
        tuple: A tuple (dx, dy, dz) of the voxel resolutions along each axis.
    """
    img_obj = nib.load(filepath)
    hdr = img_obj.header
    dims = hdr.get_zooms()
    
    # Extract absolute affine diagonal for resolution verification
    affine_m = hdr.get_base_affine()
    x = np.abs(affine_m[0][0])
    y = np.abs(affine_m[1][1])
    z = np.abs(affine_m[2][2])

    # Verify that the resolution in the header matches the affine matrix
    assert (x == dims[0]) and (y == dims[1]) and (z == dims[2]), 'header res error'
    return dims


def create_allones_img(infilepath, outfilepath):
    """
    Create and save a NIfTI image filled with ones, using the shape and 
    affine matrix of an existing NIfTI file.
    
    Args:
        infilepath (str or Path): Path to the reference NIfTI file.
        outfilepath (str or Path): Path to save the output NIfTI file of ones.
    
    Returns:
        None
    """
    # Read the reference image but keep orientation
    img, affine = read_nifti(infilepath, to_canonical_bool=False)
    # Create a NumPy array of ones matching the reference shape
    img = np.ones(shape=img.shape)
    img_obj = nib.Nifti1Image(img, affine=affine)
    nib.save(img_obj, outfilepath)


def save_nifti_scale(data, output_filename, ref_file):
    """
    Save a NIfTI file using 'data' but scaled to match the reference file's 
    shape or voxel sizes (if they differ), preserving the same header and 
    affine as much as possible.
    
    Args:
        data (np.ndarray): Data array to be saved.
        output_filename (str or Path): Output filename for the new NIfTI file.
        ref_file (str or Path): Path to the reference NIfTI file whose 
                                header/affine are used.
    
    Returns:
        None
    """
    image_obj = nib.load(ref_file)
    ref_data = image_obj.get_fdata()
    hdr = image_obj.header
    new_affine = image_obj.affine
    
    # Compute scaling factors for each axis to match the reference
    scale_l = [ref_data.shape[i] / data.shape[i] for i in range(3)]
    # Adjust the affine if scaling is needed
    if scale_l != [1, 1, 1]:
        print('Original affine matrix:')
        print(image_obj.affine)
        new_affine = np.matmul(new_affine, np.diag(scale_l + [1]))
        print('Current affine matrix:')
        print(new_affine)
    synth_obj = nib.Nifti1Image(data, new_affine, hdr)
    synth_obj.to_filename(output_filename)


def crop_nifti(inputpath, outputpath, crop_shape, origin_pos):
    """
    Crop a NIfTI volume to a specified shape starting from an origin position.
    
    Args:
        inputpath (str or Path): Path to the input NIfTI file.
        outputpath (str or Path): Path to the output NIfTI file.
        crop_shape (tuple): Desired shape (x, y, z) after cropping.
        origin_pos (tuple): The (x, y, z) offset at which to begin cropping.
    
    Returns:
        int: Returns 0 upon successful completion.
    """
    in_img = nib.load(inputpath)
    mat = np.eye(4)
    # Translate the image affine by the given origin position
    for i in range(3):
        mat[i, 3] += origin_pos[i]
    target_affine = np.dot(in_img.affine, mat)
    # Resample (crop) the input image to the specified shape
    out_img = processing.resample_from_to(in_img, to_vox_map=(crop_shape, target_affine))
    nib.save(out_img, outputpath)
    return 0


def resample_nifti(inputpath, outputpath, voxel_sizes, order=3):
    """
    Resample a NIfTI image to new voxel sizes with a specified interpolation order.
    
    Args:
        inputpath (str or Path): Path to the input NIfTI file.
        outputpath (str or Path): Path to the output NIfTI file.
        voxel_sizes (tuple): Desired voxel sizes (x, y, z).
        order (int, optional): The interpolation order. Defaults to 3.
    
    Returns:
        int: Returns 0 upon successful completion.
    """
    in_img = nib.load(inputpath)

    # Calculate new shape based on desired voxel sizes and round up to even numbers
    length = [a * b for (a, b) in zip(in_img.header.get_zooms(), in_img.shape)]
    shape_l = [l / vs for (l, vs) in zip(length, voxel_sizes)]
    out_shape = [int(i + i % 2) for i in shape_l]  # ensure even dimensions

    out_img = processing.conform(in_img, out_shape=out_shape, voxel_size=voxel_sizes, order=order)
    nib.save(out_img, outputpath)
    return 0