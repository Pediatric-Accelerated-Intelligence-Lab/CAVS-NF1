import os
import time
from pathlib import Path
import json
import numpy as np
import nibabel as nib
import shutil
from tqdm import tqdm
import argparse 

import analysis.utils.nifti as unif
from analysis.utils.io import maybe_make_dir

seqs = ['t1', 't2', 'flair', 'seg']


def print_dtype(in_path, out_path):
    """
    Print the bit-depth and datatype of two NIfTI files for comparison.

    Args:
        in_path (Path or str): Path to the first NIfTI file.
        out_path (Path or str): Path to the second NIfTI file.

    Returns:
        dict: A dictionary with the bitpix and datatype of both files.
    """
    obj1 = nib.load(in_path)
    obj2 = nib.load(out_path)
    dict_ = {
        'bpix1': int(obj1.header['bitpix']),
        'bpix2': int(obj2.header['bitpix']),
        'dtype1': int(obj1.header['datatype']),
        'dtype2': int(obj2.header['datatype'])
    }
    return dict_


def search_seq(in_dir, ind, suffix='', seqs=['t1', 't2', 'flair', 'seg'], ending='.nii.gz'):
    """
    Search for a NIfTI file within a directory matching a sequence name and suffix.

    Args:
        in_dir (Path): Directory to search.
        ind (int): Index for seqs list (0=t1, 1=t2, 2=flair, 3=seg).
        suffix (str, optional): Suffix to match. Defaults to ''.
        seqs (list, optional): List of sequence identifiers. Defaults to ['t1','t2','flair','seg'].
        ending (str, optional): File extension to match. Defaults to '.nii.gz'.

    Returns:
        Path or int: The matching file path if found, otherwise 0.
    """
    for f in in_dir.iterdir():
        if (f"_{seqs[ind]}" in f.name) and (f.name.endswith(f"{suffix}{ending}")):
            return f
    return 0




def to_ras_1case(in_paths, out_dir):
    """
    Reorient a list of NIfTI files to RAS orientation, converting any segmentation
    to binary if necessary.

    Args:
        in_paths (list of Path): NIfTI files to be reoriented.
        out_dir (Path): Output directory.

    Returns:
        list: A list of dictionaries with file name and header info before/after reorientation.
    """
    dtype_list = []
    for i, img in enumerate(in_paths):
        n0 = img.name.split('.')[0]
        outimg = out_dir / f"{n0}_ras.nii.gz"

        if outimg.exists():
            print(f"{n0} already canonical")
        else:
            bpix1, dtype1, bpix2, dtype2 = unif.to_canonical(img, outimg)
            dict_ = {
                'fname': n0,
                'bpix1': bpix1,
                'dtype1': dtype1,
                'bpix2': bpix2,
                'dtyp2': dtype2
            }
            dtype_list.append(dict_)
            print(f"{n0} to_canonical")
            # Convert segmentation data to binary if needed
            if '_seg' in outimg.name:
                out_obj = nib.load(outimg)
                out_data = out_obj.get_fdata()
                new_dt = np.where(out_data > 0, 1, 0)
                new_obj = nib.Nifti1Image(new_dt.astype(np.uint8), out_obj.affine)
                nib.save(new_obj, outimg)

    return dtype_list


def n4_bias_allcase(in_dir, out_dir):
    """
    Perform N4 bias field correction on all subdirectories.

    Args:
        in_dir (Path): Directory containing subdirectories of NIfTI files.
        out_dir (Path): Output directory for N4-corrected images.

    Returns:
        None
    """
    subdirs = [f for f in in_dir.iterdir() if f.is_dir()]
    subdirs.sort()
    out_dir = maybe_make_dir(out_dir / 'RAS_N4')

    for i, case in tqdm(enumerate(subdirs)):
        fcase = maybe_make_dir(out_dir / case.name)
        input_paths = [img for img in case.iterdir() if (('_t1' in img.name)
                       or ('_t2' in img.name) or ('_flair' in img.name)) and img.exists()]
        for input_path in input_paths:
            input_file = input_path.name
            output_file = input_file.replace('.nii.gz', '_n4.nii.gz')

            cmd = f"docker run \
                -v {input_path.parent}:/data/ \
                -v {out_dir/ case.name}:/data_out/ \
                antsx/ants N4BiasFieldCorrection -d 3 -s 2 -c [50x50x50x50,0.001] \
                    -i /data/{input_file} -o /data_out/{output_file}"
            print(cmd)
            os.system(cmd)

        # Copy segmentation if present
        seg_exist = False
        for seg in case.iterdir():
            if '_seg' in seg.name:
                seg_out = fcase / f"{seg.name.split('.')[0]}_n4.nii.gz"
                if seg_out.exists():
                    print(f"{case.name} Segmentation already copied")
                else:
                    shutil.copy(seg, seg_out)
                    print(f"{case.name} Segmentation copied")
                seg_exist = True

        if not seg_exist:
            print(f"{case.name} Segmentation not exists")


def to_ras_allcase(in_dir):
    """
    Reorient all sequences under subdirectories of in_dir to RAS,
    and save results in out_dir.

    Args:
        in_dir (Path): Directory containing subdirectories with NIfTI files.
        out_dir (Path): Output directory for RAS-oriented files.

    Returns:
        None
    """
    print(in_dir)
    subdirs = [f for f in in_dir.iterdir() if f.is_dir()]
    subdirs.sort()
    out_dir = maybe_make_dir(in_dir / 'RAS')
    summary_file = out_dir / 'summary_dtype.json'
    for _, case in tqdm(enumerate(subdirs)):
        fcase = maybe_make_dir(out_dir / case.name)
        
        tmp_paths = [case / f"{case.name}_{s}.nii.gz" for s in seqs]
        input_paths = [x for x in tmp_paths if x.exists()]
        print(input_paths)
        alist = to_ras_1case(input_paths, fcase)
        with open(summary_file, 'a') as fp:
            for adict in alist:
                json.dump(adict, fp, indent=4)
                fp.write(',\n')


def rigid_allt1(in_dir, out_dir, suffix, ref_name):
    """
    Perform rigid registration of T1 sequences in all subdirectories
    to a specified reference.
    
    Args:
        in_dir (Path): Directory containing subdirectories of images.
        out_dir (Path): Output directory for registered images.
        suffix (str): Suffix to find in T1 file names.
        ref_name (str): Reference image path.

    Returns:
        None
    """
    subdirs = [f for f in in_dir.iterdir() if f.is_dir()]
    subdirs.sort()
    t0 = time.time()
    for i, case in enumerate(subdirs):
        fcase = out_dir / case.name
        if not fcase.exists():
            fcase.mkdir()

        rig_moving = search_seq(case, 0, suffix=suffix)
        if rig_moving is None or rig_moving == 0:
            print(f"{case.name} T1 not found for registration.")
            continue

        n0 = rig_moving.name.split('.')[0]
        out_img = fcase / f"{n0}_rig.nii.gz"
        out_prefix = fcase / f"{n0}_rig"
        out_mat = fcase / f"{n0}_rig0GenericAffine.mat"

        if out_mat.exists():
            print(f"{case.name} already registered")
        else:
            try:
                rigid_ants(rig_moving, ref_name, out_img, out_prefix, 'Linear')
                print(f"{case.name} registration processed")
                print(print_dtype(rig_moving, out_img))
            except Exception as rig_inst:
                print(f"ERROR {rig_moving} --> {rig_inst}")
                unif.correct_orientation(rig_moving)
                print(f"CORRECT {rig_moving}")

        t1 = (time.time() - t0) / 60.0
        print(f"{case.name} Registration Time: {t1:.1f} min")


def coreg_allcase(in_dir, out_dir, suffix):
    """
    Perform rigid co-registration for T2 and Flair (optionally seg) to a T1 reference
    for all subdirectories in in_dir.

    Args:
        in_dir (Path): Directory with subdirectories.
        out_dir (Path): Directory to save co-registered images.
        suffix (str): Suffix to identify the T1 image and others.

    Returns:
        None
    """
    subdirs = [f for f in in_dir.iterdir() if f.is_dir()]
    subdirs.sort()
    for i, case in tqdm(enumerate(subdirs)):
        fcase = maybe_make_dir(out_dir / case.name)
        ref_name = search_seq(case, 0, suffix=suffix)
        t2_moving = search_seq(case, 1, suffix=suffix)
        flair_moving = search_seq(case, 2, suffix=suffix)

        # T2 registration
        if t2_moving and ref_name:
            out_t2 = fcase / f"{t2_moving.name.split('.')[0]}_rig2t1.nii.gz"
            out_t2_prefix = fcase / f"{t2_moving.name.split('.')[0]}_rig2t1_"
            if out_t2.exists():
                print(f"{case.name} T2 already registered")
            else:
                try:
                    rigid_ants(t2_moving, ref_name, out_t2, out_t2_prefix, 'Linear')
                    print(f"{case.name} T2 registration processed")
                except Exception as rig_inst:
                    print(f"ERROR {t2_moving} --> {rig_inst}")
                    unif.correct_orientation(t2_moving)
                    print(f"CORRECT {t2_moving}")
        else:
            print(f"{case.name} T2 not existing or no reference")

        # Flair registration
        if flair_moving and ref_name:
            out_flair = fcase / f"{flair_moving.name.split('.')[0]}_rig2t1.nii.gz"
            out_flair_prefix = fcase / f"{flair_moving.name.split('.')[0]}_rig2t1_"
            if out_flair.exists():
                print(f"{case.name} Flair already registered")
            else:
                try:
                    rigid_ants(flair_moving, ref_name, out_flair, out_flair_prefix, 'Linear')
                    print(f"{case.name} Flair registration processed")
                except Exception as rig_inst:
                    print(f"ERROR {flair_moving} --> {rig_inst}")
                    unif.correct_orientation(flair_moving)
                    print(f"CORRECT {flair_moving}")
        else:
            print(f"{case.name} Flair not existing or no reference")


def transform_all(in_dir_t1, in_dir_t2, in_dir_seg, out_dir, ref_name):
    """
    Apply rigid transformations (or other transforms) to T2, Flair, and Seg
    using the T1 registration matrix, copying the outputs to a new directory.

    Args:
        in_dir_t1 (Path): Directory with T1-registered files.
        in_dir_t2 (Path): Directory with T2/Flair-registered files.
        in_dir_seg (Path): Directory with segmentation files.
        out_dir (Path): Output directory for transformed data.
        ref_name (Path or str): Reference image path used for registration.

    Returns:
        None
    """
    subdirs = [f for f in in_dir_t1.iterdir() if f.is_dir()]
    subdirs.sort()
    t0 = time.time()
    for i, case in enumerate(subdirs):
        fcase = out_dir / case.name
        if not fcase.exists():
            fcase.mkdir()

        # Copy the registered T1
        t1_in = search_seq(case, 0)
        t1_out = fcase / f"{case.name}_{seqs[0]}_n4_rig.nii.gz"
        if t1_out.exists():
            print(f"{case.name} T1 already copied")
        else:
            shutil.copy(t1_in, t1_out)
            t1_in.unlink()
            print(f"{case.name} T1 registration copied")

        # Apply transform to T2
        mat = search_seq(case, 0, ending='.mat')
        t2_in = search_seq(in_dir_t2 / f"{case.name}", 1)
        t2_out = fcase / f"{case.name}_{seqs[1]}_n4_rig.nii.gz"
        if t2_out.exists():
            print(f"{case.name} T2 already transformed")
        else:
            try:
                apply_transform_ants(t2_in, ref_name, t2_out, mat, interp='Linear')
                print(f"{case.name} T2 transform applied")
                print(print_dtype(t2_in, t2_out))
            except Exception as rig_inst:
                print(f"ERROR {t2_in} --> {rig_inst}")
                unif.correct_orientation(t2_in)
                print(f"CORRECT {t2_in}")

        # Apply transform to Flair
        flair_in = search_seq(in_dir_t2 / f"{case.name}", 2)
        flair_out = fcase / f"{case.name}_{seqs[2]}_n4_rig.nii.gz"
        if flair_out.exists():
            print(f"{case.name} Flair already transformed")
        else:
            try:
                apply_transform_ants(flair_in, ref_name, flair_out, mat, interp='Linear')
                print(f"{case.name} Flair transform applied")
                print(print_dtype(flair_in, flair_out))
            except Exception as rig_inst:
                print(f"ERROR {flair_in} --> {rig_inst}")
                unif.correct_orientation(flair_in)
                print(f"CORRECT {flair_in}")

        # Apply transform to Seg
        seg_in = search_seq(in_dir_seg / f"{case.name}", 3)
        seg_out = fcase / f"{case.name}_{seqs[3]}_n4_rig.nii.gz"
        if seg_out.exists():
            print(f"{case.name} Segmentation already transformed")
        else:
            try:
                apply_transform_ants(seg_in, ref_name, seg_out, mat, interp='NearestNeighbor')
                print(f"{case.name} Segmentation transform applied")
                print(print_dtype(seg_in, seg_out))

                # Quick check for segmentation value
                img_obj = nib.load(seg_out)
                img = img_obj.get_fdata().max()
                if img > 1:
                    print(f"Seg max value: {img}")
            except Exception as rig_inst:
                print(f"ERROR {seg_in} --> {rig_inst}")
                unif.correct_orientation(seg_in)
                print(f"CORRECT {seg_in}")

        t1 = (time.time() - t0) / 60.0
        print(f"{case.name} Registration Time: {t1:.1f} min")


def copy_all(in_dir_t1, in_dir_t2, out_dir):
    """
    Copy T1, T2, Flair, and Seg files from two directories into an output directory.

    Args:
        in_dir_t1 (Path): Directory with T1 (and possibly segmentation).
        in_dir_t2 (Path): Directory with T2/Flair images.
        out_dir (Path): Destination directory.

    Returns:
        None
    """
    subdirs = [f for f in in_dir_t1.iterdir() if f.is_dir()]
    subdirs.sort()
    for _, case in tqdm(enumerate(subdirs)):
        fcase = maybe_make_dir(out_dir / case.name)
        # copy T1
        t1_in = search_seq(case, 0, suffix='n4')
        if t1_in:
            t1_out = fcase / f"{case.name}_t1_n4.nii.gz"
            if t1_out.exists():
                print(f"{case.name} T1 already copied")
            else:
                shutil.copy(t1_in, t1_out)
                print(f"{case.name} T1 copied")
        else:
            print(f"{case.name} T1 not existing")

        # copy Seg
        seg_in = search_seq(case, 3, suffix='n4')
        if seg_in:
            seg_out = fcase / f"{case.name}_seg_n4.nii.gz"
            if seg_out.exists():
                print(f"{case.name} Segmentation already copied")
            else:
                shutil.copy(seg_in, seg_out)
                print(f"{case.name} Segmentation copied")
        else:
            print(f"{case.name} Segmentation not existing")

        # copy T2
        t2_in = search_seq(in_dir_t2 / f"{case.name}", 1)
        t2_out = fcase / f"{case.name}_t2_n4.nii.gz"
        if t2_out.exists():
            print(f"{case.name} T2 already copied")
        elif t2_in:
            shutil.copy(t2_in, t2_out)
            print(f"{case.name} co-registered T2 copied")
        else:
            print(f"{case.name} T2 not existing")

        # copy Flair
        flair_in = search_seq(in_dir_t2 / f"{case.name}", 2)
        flair_out = fcase / f"{case.name}_flair_n4.nii.gz"
        if flair_out.exists():
            print(f"{case.name} FLAIR already copied")
        elif flair_in:
            shutil.copy(flair_in, flair_out)
            print(f"{case.name} co-registered FLAIR copied")
        else:
            print(f"{case.name} FLAIR not existing")


def to_float_allcase(in_dir, out_dir):
    """
    Convert T1, T2, Flair images to float (keeping seg as is), across subdirectories.

    Args:
        in_dir (Path): Directory with subdirectories containing T1, T2, Flair, Seg.
        out_dir (Path): Output directory for float images.

    Returns:
        None
    """
    subdirs = [f for f in in_dir.iterdir() if f.is_dir()]
    subdirs.sort()
    t0 = time.time()
    for i, case in enumerate(subdirs):
        fcase = out_dir / case.name
        if not fcase.exists():
            fcase.mkdir()

        # T1
        t1_in = case / f"{case.name}_{seqs[0]}_n4_rig.nii.gz"
        t1_out = fcase / f"{case.name}_{seqs[0]}_n4_rig.nii.gz"
        if t1_out.exists():
            print(f"{case.name} T1 already copied")
        else:
            img_obj = nib.load(t1_in)
            img = nib.Nifti1Image(img_obj.get_fdata().astype(np.float), img_obj.affine)
            nib.save(img, t1_out)
            print(f"{case.name} T1 reduced")

        # T2
        t2_in = case / f"{case.name}_{seqs[1]}_n4_rig.nii.gz"
        t2_out = fcase / f"{case.name}_{seqs[1]}_n4_rig.nii.gz"
        if t2_out.exists():
            print(f"{case.name} T2 already copied")
        else:
            img_obj = nib.load(t2_in)
            img = nib.Nifti1Image(img_obj.get_fdata().astype(np.float), img_obj.affine)
            nib.save(img, t2_out)
            print(f"{case.name} T2 reduced")

        # Flair
        flair_in = case / f"{case.name}_{seqs[2]}_n4_rig.nii.gz"
        flair_out = fcase / f"{case.name}_{seqs[2]}_n4_rig.nii.gz"
        if flair_out.exists():
            print(f"{case.name} Flair already copied")
        else:
            img_obj = nib.load(flair_in)
            img = nib.Nifti1Image(img_obj.get_fdata().astype(np.float), img_obj.affine)
            nib.save(img, flair_out)
            print(f"{case.name} Flair reduced")

        # Seg
        seg_in = case / f"{case.name}_{seqs[3]}_n4_rig.nii.gz"
        seg_out = fcase / f"{case.name}_{seqs[3]}_n4_rig.nii.gz"
        if seg_out.exists():
            print(f"{case.name} Segmentation already copied")
        else:
            shutil.copy(seg_in, seg_out)
            print(f"{case.name} Segmentation reduced")

        t1 = (time.time() - t0) / 60.0
        print(f"{case.name} Registration Time: {t1:.1f} min")


def rigid_ants(moving, fixed, outimg, outprefix, interp, antsbin='antsRegistration'):
    """
    Run a rigid registration between 'moving' and 'fixed' using ANTs.

    Args:
        moving (Path or str): The moving image.
        fixed (Path or str): The fixed (reference) image.
        outimg (Path or str): Path to the registered output image.
        outprefix (Path or str): Prefix for registration outputs (e.g. transform matrix).
        interp (str): Interpolation option ('Linear' or 'NearestNeighbor').
        antsbin (str, optional): Name or path for antsRegistration. Defaults to 'antsRegistration'.

    Returns:
        None
    """
    cmd = [antsbin]
    cmd += ['--dimensionality 3 --float 1']
    cmd += [f"--output [{outprefix}, {outimg}]"]
    cmd += [f"--interpolation {interp}"]
    cmd += ['--winsorize-image-intensities [0.005, 0.995]']
    cmd += ['--use-histogram-matching 0']
    cmd += [f"--initial-moving-transform [{fixed},{moving},1]"]
    cmd += ["--transform Rigid[0.1]"]
    cmd += [f"--metric MI[{fixed},{moving},1,32,Regular,0.25]"]
    cmd += ["--convergence [1000x500x250x100,1e-6,10]"]
    cmd += ["--shrink-factors 8x4x2x1"]
    cmd += ["--smoothing-sigmas 3x2x1x0vox"]
    cmd = ' '.join(cmd)
    os.system(cmd)


def apply_transform_ants(moving, fixed, outimg, xform, interp, antsbin='antsApplyTransforms'):
    """
    Apply a transform to 'moving' image to match 'fixed', using a specific interpolation.

    Args:
        moving (Path or str): The moving image to be transformed.
        fixed (Path or str): The fixed (reference) image.
        outimg (Path or str): Output image path.
        xform (Path or str): Transform matrix (.mat) or warp field.
        interp (str): Interpolation method ('Linear', 'NearestNeighbor', etc.).
        antsbin (str, optional): Name/path of antsApplyTransforms. Defaults to 'antsApplyTransforms'.

    Returns:
        None
    """
    cmd = [antsbin]
    cmd += ['--dimensionality 3']
    cmd += ['--input-image-type 0']
    cmd += [f"-i {moving} -r {fixed} -o {outimg}"]
    cmd += [f"--interpolation {interp}"]
    cmd += [f"-t {xform}"]
    cmd += ["--float 1"]
    cmd = ' '.join(cmd)
    os.system(cmd)


def resample_all(inpath, outpath, voxel_sizes):
    """
    Resample T1, T2, Flair, and Seg images found in inpath to specified voxel sizes,
    and save results to outpath.

    Args:
        inpath (Path): Directory containing subdirectories with images.
        outpath (Path): Directory to save resampled outputs.
        voxel_sizes (list or tuple): Desired voxel size, e.g. [0.84, 0.84, 0.84].

    Returns:
        None
    """
    subdirs = [f for f in inpath.iterdir() if f.is_dir()]
    subdirs.sort()
    outpath = maybe_make_dir(outpath / 'Preprocessed')
    for _, case in tqdm(enumerate(subdirs)):
        fcase = maybe_make_dir(outpath / case.name)
        for mod in [0, 1, 2]:
            img_in = search_seq(case, mod)
            if img_in:
                img_nm = img_in.name.split('.nii.gz')[0]
                img_out = fcase / f'{img_nm}_res.nii.gz'
                unif.resample_nifti(img_in, img_out, voxel_sizes, order=3)
            else:
                print(f"{case.name} {mod} (0-T1 1-T2 2-Flair 3-Seg) not existing")

        # Seg with nearest neighbor interpolation
        for mod in [3]:
            img_in = search_seq(case, mod)
            if img_in:
                img_nm = img_in.name.split('.nii.gz')[0]
                img_out = fcase / f'{img_nm}_res.nii.gz'
                unif.resample_nifti(img_in, img_out, voxel_sizes, order=0)
            else:
                print(f"{case.name} {mod} (0-T1 1-T2 2-Flair 3-Seg) not existing")


def main(data_dir, voxel_sizes=[0.84, 0.84, 0.84]):
    """
    Main processing pipeline that:
      1) Reorients images to RAS
      2) Performs N4 bias field correction
      3) Co-registers T2/Flair to T1
      4) Copies and organizes data
      5) Resamples all images to specified voxel sizes
    """
    
    # Convert string path to a Path object
    dt_dir = Path(data_dir)

    # Step 1: Reorient to RAS
    print('Step 1: RAS')
    in_dir = dt_dir 
    to_ras_allcase(in_dir)

    # Step 2: N4 bias correction
    print('Step 2: N4')
    in_dir = dt_dir / 'RAS'
    n4_bias_allcase(in_dir, dt_dir)

    # Step 3: Co-registration to T1
    # print('Step 3: Co-registration to T1')
    # in_dir = dt_dir / 'RAS_N4'
    # out_dir = maybe_make_dir(dt_dir / 'Coreg')
    # coreg_allcase(in_dir, out_dir, '_n4')
    # coreg_allcase(in_dir, out_dir, '_n4')

    # Copy co-registered images into a new folder
    # out_dir2 = maybe_make_dir(dt_dir / 'N4_Coreg')
    # copy_all(in_dir, out_dir, out_dir2)

    # Step 4: Resampling (using voxel_sizes from argparse)
    print('Step 3: Co-registration to T1 skipped')
    print('Step 4: Resampling')
    # in_dir = dt_dir / 'N4_Coreg'
    # out_dir = maybe_make_dir(dt_dir / 'N4_Cor_Res')
    in_dir = dt_dir / 'RAS_N4'
    resample_all(in_dir, dt_dir, voxel_sizes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='NIfTI processing pipeline.')
    # Make dt_dir and voxel_sizes configurable from the command line
    parser.add_argument('--data_dir', type=str, default='',
                        help='Path to the main data directory.')
    parser.add_argument('--voxel_sizes', type=float, nargs=3, default=[0.84, 0.84, 0.84],
                        help='Three floats specifying voxel size, e.g. 0.84 0.84 0.84')
    args = parser.parse_args()
    main(args.data_dir, args.voxel_size)
