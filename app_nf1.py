import logging
import stat
import subprocess
import glob
import time
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from threading import Lock, Thread
import numpy as np
import nibabel as nib
import PIL
import gradio as gr
import os
from typing import Tuple, List
import shutil

from io_utils import image_to_base64, format_status, make_view_widgets
from analysis_utils import calculate_volumes, compare_volumes
from analysis import preprocess, postprocess


# Example usage
image_path = "./app_assets/nf1_banner.png"
logo = image_to_base64(image_path)

# Configure the logger for the module
logger = logging.getLogger(__file__)

# Constants
DUMMY_DIR = "BraTS-PED-00019-000"
DUMMY_FILE_NAMES = {
    modality: f"{DUMMY_DIR}_{modality}.nii.gz"
    for modality in ["t1", "t2", "flair", "seg"]
}

# Docker image for inference
docker = "aparida12/cavs-segmenter:v20260722"


@dataclass
class SessionFiles:
    uploads: set[Path] = field(default_factory=set)
    masks: TemporaryDirectory | None = None
    active_runs: int = 0
    closed: bool = False


sessions: dict[str, SessionFiles] = {}
sessions_lock = Lock()


def open_session(request: gr.Request):
    with sessions_lock:
        sessions.setdefault(request.session_hash, SessionFiles())


def remember_upload(session: SessionFiles, filename):
    if filename:
        path = Path(filename)
        # Gradio also passes example files through the File components.
        if (
            (str(path) in demo.upload_file_set or path in demo.upload_file_set)
            and path.resolve().is_relative_to(Path(mask_file.GRADIO_CACHE).resolve())
            and all(str(path) not in component.keep_in_cache for component in demo.blocks.values())
        ):
            session.uploads.add(path)


def track_upload(filename, request: gr.Request):
    with sessions_lock:
        session = sessions.get(request.session_hash)
        if session and not session.closed:
            remember_upload(session, filename)


def delete_session_files(session_id: str, session: SessionFiles):
    # Called with sessions_lock held. Gradio can share an identical upload.
    if session.masks:
        session.masks.cleanup()
    for path in session.uploads:
        if not any(path in other.uploads for key, other in sessions.items() if key != session_id):
            path.unlink(missing_ok=True)
            demo.upload_file_set.discard(str(path))
            demo.upload_file_set.discard(path)
    del sessions[session_id]


def close_session(request: gr.Request):
    with sessions_lock:
        session = sessions.get(request.session_hash)
        if session:
            session.closed = True
            if not session.active_runs:
                delete_session_files(request.session_hash, session)


def sweep_partial_uploads(directory: Path, lsof: str):
    cutoff = time.time() - 3600
    for path in directory.glob("tmp*"):
        try:
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_mtime >= cutoff:
                continue
            opened = subprocess.run(
                [lsof, "-Fp", "--", str(path)], capture_output=True, timeout=5
            )
            if opened.returncode == 1 and not (opened.stdout or opened.stderr):
                # Gradio keeps the temp file open for the duration of the upload.
                if path.lstat() == info:
                    path.unlink()
        except FileNotFoundError:
            continue
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("Could not check for an abandoned upload: %s", exc)


def clean_upload_directory(directory: Path):
    lsof = shutil.which("lsof")
    if lsof is None:
        logger.warning("Install lsof to enable partial-upload cleanup.")
        return
    while True:
        sweep_partial_uploads(directory, lsof)
        time.sleep(60)


def run_inference(image_t1c: Path, output_folder: Path) -> dict[str, str]:
    """Run segmentation and keep the final mask available for download."""
    output_folder.mkdir(parents=True, exist_ok=True)
    output_path = output_folder / f"seg_{Path(image_t1c).name}"
    
    with TemporaryDirectory(prefix="peds-avp-", dir="/tmp") as work_dir:
        base_path = Path(work_dir)
        input_dir = base_path / DUMMY_DIR
        input_dir.mkdir()
        input_t1 = input_dir / DUMMY_FILE_NAMES["t1"]
        shutil.copyfile(image_t1c, input_t1)

        preprocess.main(base_path)
        preprocessed = base_path / "Preprocessed"
        subprocess.run(
            ["docker", "run", "--shm-size=2gb", "--gpus=all", "-v",
             f"{preprocessed}:/data/", docker],
            check=True,
        )
        raw_mask = preprocessed / DUMMY_DIR / f"{DUMMY_DIR}_t1_ras_n4_res_seg_avp5_v2.nii.gz"
        postprocess.main(raw_mask, input_t1, output_path)

    return {"raw_t1": str(image_t1c), "post_proc_seg": str(output_path)}





def main_func(image_t1c_1: Path, image_t1c_2: Path, compare_timepoints: bool, request: gr.Request):
    session_id = request.session_hash
    with sessions_lock:
        session = sessions.get(session_id)
        if session is None or session.closed:
            raise gr.Error("This session has ended. Reload the page to start again.")
        remember_upload(session, image_t1c_1)
        remember_upload(session, image_t1c_2)
        if session.masks is None:
            cache = Path(mask_file.GRADIO_CACHE).resolve()
            cache.mkdir(parents=True, exist_ok=True)
            # Gradio serves files already in this cache without making a copy.
            session.masks = TemporaryDirectory(prefix="cavs-masks-", dir=cache)
        output_folder = Path(mkdtemp(dir=session.masks.name))
        session.active_runs += 1

    try:
        result = analyze(image_t1c_1, image_t1c_2, compare_timepoints, output_folder)
    finally:
        with sessions_lock:
            session.active_runs -= 1
            if session.closed and not session.active_runs:
                delete_session_files(session_id, session)

    return (gr.skip(), gr.skip()) if session.closed else result


def analyze(image_t1c_1: Path, image_t1c_2: Path, compare_timepoints: bool, output_folder: Path):
    """Main function to handle segmentation workflow and longitudinal comparison."""

    global my_array_dict, my_array_dict_2
    my_array_dict = {}
    my_array_dict_2 = {}


    mydict_1 = run_inference(image_t1c_1, output_folder / "reference")
    vol_dict = calculate_volumes(mydict_1)
    my_array_dict = vol_dict


    status_message = "CAVS-NF1 analysis done!\n\n" + format_status(vol_dict, "REFERENCE")
        
    down_mask = [vol_dict['post_proc_seg']]

    if compare_timepoints:
        # check if both images are from the same patient by comparing f_data of the nifti files
        nii1 = nib.load(image_t1c_1)
        nii2 = nib.load(image_t1c_2)
        if np.array_equal(nii1.get_fdata(), nii2.get_fdata()):
            vol_dict_2 = vol_dict
        else:
            # If comparing two timepoints, process both images
            mydict_2 = run_inference(image_t1c_2, output_folder / "follow-up")
            vol_dict_2 = calculate_volumes(mydict_2)
        
        my_array_dict_2 = vol_dict_2

        # Compare volumes
        volume_changes = compare_volumes(vol_dict, vol_dict_2)

        status_message += "\n\n" + format_status(vol_dict_2, "FOLLOW-UP")
        status_message += f"\n\nVOLUME CHANGES %:\nTotal Anterior Visual Pathway: {volume_changes.get('vol_total', 0):.3f} %;\n" + \
            f"Chiasm: {volume_changes.get('vol_lbl5', 0):.3f} %;\n" + \
            f"Left Optic Nerve: {volume_changes.get('vol_lbl4', 0):.3f} %;\n" + \
            f"Right Optic Nerve: {volume_changes.get('vol_lbl3', 0):.3f} %. " + \
            f"Right Tract: {volume_changes.get('vol_lbl1', 0):.3f} %. "+ \
            f"Left Tract: {volume_changes.get('vol_lbl2', 0):.3f} %. "
        
        down_mask.append( vol_dict_2['post_proc_seg'])

        
    return gr.update(value=down_mask, visible=True), status_message

def toggle_views(mask_list):
    n = len(mask_list) if mask_list else 0
    show_row1 = n >= 1
    show_row2 = n >= 2
    show1 = gr.update(visible=show_row1)
    show2 = gr.update(visible=show_row2)
    # Return updates for: axial, coronal, sagittal, axial_1, coronal_1, sagittal_1
    return show2, show2, show2, show2, show2, show2

def largest_segmentation_slice(mask: np.ndarray, axis: int) -> int:
    """Return the slice index with the most non-background segmentation voxels."""
    reduce_axes = tuple(ax for ax in range(mask.ndim) if ax != axis)
    slice_counts = np.sum(mask > 0, axis=reduce_axes)
    if slice_counts.size == 0:
        return 0
    return int(np.argmax(slice_counts))


def init_views_after_segmentation(mask_file):
    """Set sliders to the largest-segmentation slice and render the initial views."""
    slider_updates = [gr.update()] * 6
    image_renders = [None] * 6

    if not mask_file:
        return (*slider_updates, *image_renders)

    mask_count = len(mask_file) if isinstance(mask_file, list) else 1
    timepoint_dicts = [
        globals().get("my_array_dict", {}),
        globals().get("my_array_dict_2", {}),
    ]
    view_axes = {"axial": 0, "coronal": 1, "sagittal": 2}

    for i, mydict in enumerate(timepoint_dicts[:mask_count]):
        mask = mydict.get("mask")
        if mask is None:
            continue

        for j, (view, axis) in enumerate(view_axes.items()):
            best_slice = largest_segmentation_slice(mask, axis)
            output_index = i * 3 + j
            slider_updates[output_index] = gr.update(
                maximum=mask.shape[axis] - 1,
                value=best_slice,
            )
            image_renders[output_index] = render_view(
                "native T1",
                best_slice,
                view,
                i,
            )

    return (*slider_updates, *image_renders)
        
def render_slice(
    img: np.ndarray, mask: np.ndarray, x: int, view: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Render a specific slice of the image and mask based on the view.

    Args:
        img (np.ndarray): Normalized image array.
        mask (np.ndarray): Mask array.
        x (int): Slice index.
        view (str): View type ('axial', 'coronal', 'sagittal').

    Returns:
        Tuple[np.ndarray, np.ndarray]: 
            - Slice of the image.
            - Slice of the mask.
    """
    if view == "axial":
        x = min(x, img.shape[0])
        slice_img, slice_mask = img[x, :, :], mask[x, :, :]
    elif view == "coronal":
        x = min(x, img.shape[1])
        slice_img, slice_mask = img[:, x, :], mask[:, x, :]
    elif view == "sagittal":
        x = min(x, img.shape[2])
        slice_img, slice_mask = img[:, :, x], mask[:, :, x]
    else:
        raise ValueError(f"Invalid view type: {view}")

    return np.fliplr(np.flipud(slice_img)), np.fliplr(np.flipud(slice_mask))


def render_view(file_to_render: str, x: int, view: str, timepoint: int = 0):
    """Generalized renderer for any view and timepoint."""
    suffix = str(timepoint) if timepoint > 0 else ""

    view = f"{view}{suffix}"

    if '1' in view:
        mydict = my_array_dict_2
        view = view.replace('1','')
    else:
        mydict = my_array_dict

    if "img" in mydict:
        img = mydict["img"]
        mask = mydict["mask"]
        # Ensure the slice index is within valid range
        max_index = (
            img.shape[0] - 1
            if view == "axial"
            else (img.shape[1] - 1 if view == "coronal" else img.shape[2] - 1)
        )
        x = max(0, min(x, max_index))

        # Render the specific slice
        slice_img, slice_mask = render_slice(img, mask, x, view)

        # Convert the slice to a PIL Image for display
        im = PIL.Image.fromarray(slice_img.astype(np.uint8))

        # Create annotations based on mask labels
        annotations = [
            (slice_mask == 3, f"R. Optic Nerve: {mydict.get('vol_lbl3', 0):.3f} ml"),
            (slice_mask == 4, f"L. Optic Nerve: {mydict.get('vol_lbl4', 0):.3f} ml"),
            (slice_mask == 5, f"Chiasm: {mydict.get('vol_lbl5', 0):.3f} ml"),
            (slice_mask == 1, f"R. Tracts: {mydict.get('vol_lbl1', 0):.3f} ml"),
            (slice_mask == 2, f"L. Tracts: {mydict.get('vol_lbl2', 0):.3f} ml"),
        ]

        return im, annotations
    else:
        # Return an empty image and no annotations if paths are not available
        return PIL.Image.fromarray(np.zeros((10, 10), dtype=np.uint8)), []
    


# Gradio UI Setup
with gr.Blocks(title="NF1-OPG Segmenter", delete_cache=(60, 3600)) as demo:
    demo.load(open_session, queue=False, api_name=False)
    demo.unload(close_session)
    # Header
    gr.HTML(
        value=f"<center><font size='6'><bold>CAVS-NF1: Central AI-enabled Volumetric Service for NF1</bold></font></center>"
    )
    gr.HTML(
        value=f"<p style='margin-top: 1rem; margin-bottom: 1rem'> <img src='{logo}' alt='Childrens National Logo' style='display: inline-block'/></p>"
    )
    gr.HTML(
        value=f"<justify><font size='4'> Welcome to the optic pathway gliomas associated with neurofibromatosis type 1 (NF1-OPG) segmenter and volumetrics web tool.  Partial support for this work is provided by the NIH- National Cancer Institute grant UG3-UH3 CA236536 and grants from the Gilbert Family Foundation. </font></justify>"
    )

    with gr.Row():
        gr.Column(scale=1)   # left spacer
        with gr.Column(scale=1):
            enable_checkbox = gr.Checkbox(
                label="I have read the instructions and accept the terms.", 
                value=False, 
                info="<span style='font-size: 1.5em;'>Please read the [instructions](https://docs.hope4kids.io/HOPE-Segmenter-Kids/nf1) before using the app.</span>", 
                container=False)
        gr.Column(scale=1)

    with gr.Row():
        gr.Column(scale=1)   # left spacer
        with gr.Column(scale=1):
            image_t1c_1 = gr.File(
                label="Upload T1 Image:",
                file_types=[".gz"],
                interactive = True
            )
        gr.Column(scale=1)

    with gr.Row():
        gr.Column(scale=1)   # left spacer
        with gr.Column(scale=1):
            # Yes/No question to allow for two T1 image uploads
            compare_timepoints_checkbox = gr.Checkbox(
        label="Enable longitudinal comparison.",
        value=False,  # Default is No (False)
        info="<span style='font-size: 1.5em;'>Longitudnal analysis </span>",
        container=False,
        interactive=True,
    )
        gr.Column(scale=1)
    
    # File Uploads
    with gr.Row():
        gr.Column(scale=1)   # left spacer
        with gr.Column(scale=1):
            image_t1c_2 = gr.File(
                label="Upload a follow-up T1 Image:",
                file_types=[".gz"],
                interactive = True,
                 visible=False,
            )
        gr.Column(scale=1)

    # Segmentation Button
    gr.HTML(
        value=f"<center><font size='4'> To stay informed about updates, report issues or provide feedback, please fill out the online form <a href='https://forms.gle/kjMni6tpN1whA4RNA'>here</a> or contact <bold>Prof. Marius George Linguraru</bold> <a href='mailto:contact@hope4kids.io'>contact@hope4kids.io</a>.</font></center>"
    )
    with gr.Row():
        gr.Column(scale=1)   # left spacer
        with gr.Column(scale=1):
            btn = gr.Button("Start Analysis", interactive=False)
        gr.Column(scale=1)

    # Enable segmentation button when checkbox is checked
    enable_checkbox.change(
        lambda checked: gr.update(interactive=checked),
        inputs=[enable_checkbox],
        outputs=[btn],
    )

    # # Enable button when the checkbox is checked
    compare_timepoints_checkbox.change(
    lambda checked: gr.update(visible=checked),
    inputs=[compare_timepoints_checkbox],
    outputs=[image_t1c_2],
    )

    # Status Output
    out_text = gr.Textbox(
        label="Status", placeholder="Volumetrics will be updated here."
    )

    with gr.Row():
        height = "20vw"
        myimage_axial = gr.AnnotatedImage(label="Axial View", height=height, visible=True)
        myimage_coronal = gr.AnnotatedImage(label="Coronal View", height=height, visible=True)
        myimage_sagittal = gr.AnnotatedImage(label="Sagittal View", height=height, visible=True)
    with gr.Row():
        slider_axial = gr.Slider(
            0, 300, step=1, label="Axial Slice", info="Adjust the axial slice.", visible=True
        )  # Max val needs to be updated by user.
        state_axial = gr.State(value=75)
        slider_coronal = gr.Slider(
            0, 300, step=1, label="Coronal Slice", info="Adjust the coronal slice.", visible=True
        )  # Max val needs to be updated by user.
        state_coronal = gr.State(value=75)
        slider_sagittal = gr.Slider(
            0, 300, step=1, label="Sagittal Slice", info="Adjust the sagittal slice.", visible=True
        )  # Max val needs to be updated by user.
        state_sagittal = gr.State(value=75)
    with gr.Row():
        height = "20vw"
        myimage_axial_1 = gr.AnnotatedImage(label="Axial View follow up image", height=height, visible=False)
        myimage_coronal_1 = gr.AnnotatedImage(label="Coronal View follow up image", height=height, visible=False)
        myimage_sagittal_1 = gr.AnnotatedImage(label="Sagittal View follow up image", height=height, visible=False)
    with gr.Row():
        slider_axial_1 = gr.Slider(
            0, 300, step=1, label="Axial Slice", info="Adjust the axial slice.", visible=False
        )  # Max val needs to be updated by user.
        state_axial_1 = gr.State(value=75)
        slider_coronal_1 = gr.Slider(
            0, 300, step=1, label="Coronal Slice", info="Adjust the coronal slice.", visible=False
        )  # Max val needs to be updated by user.
        state_coronal_1 = gr.State(value=75)
        slider_sagittal_1 = gr.Slider(
            0, 300, step=1, label="Sagittal Slice", info="Adjust the sagittal slice.", visible=False
        )  # Max val needs to be updated by user.
        state_sagittal_1 = gr.State(value=75)
    with gr.Row():
        mask_file = gr.File(label="Download Segmentation File", 
                            height="vw", 
                            file_count="multiple",
                            visible=False)

    for upload_field in (image_t1c_1, image_t1c_2):
        upload_field.upload(track_upload, inputs=[upload_field], queue=False, api_name=False)

    # Button Click Event for Multiple Time Points
    btn.click(
        fn=main_func,
        inputs=[image_t1c_1, image_t1c_2, compare_timepoints_checkbox],
        outputs=[mask_file, out_text],
    )

    mask_file.change(
    fn=toggle_views,
    inputs=[mask_file],
    outputs=[
             myimage_axial_1, myimage_coronal_1, myimage_sagittal_1,
             slider_axial_1, slider_coronal_1, slider_sagittal_1],
    )


    mask_file.change(
        init_views_after_segmentation,
        inputs=[mask_file],
        outputs=[
            slider_axial, slider_coronal, slider_sagittal,
            slider_axial_1, slider_coronal_1, slider_sagittal_1,
            myimage_axial, myimage_coronal, myimage_sagittal,
            myimage_axial_1, myimage_coronal_1, myimage_sagittal_1,
        ],
    )


    dropdown_modality = ["native T1"]
    file_to_render = gr.Dropdown(
        dropdown_modality,
        value =  dropdown_modality[0],
        label='Choose the scan to overlay the segmentation on',
        visible=False
    )
    # Dropdown Selection Events
    file_to_render.select(
    lambda f, x: render_view(f, x, "coronal", 0),
    inputs=[file_to_render, state_coronal],
    outputs=[myimage_coronal],
    )

    file_to_render.select(
        lambda f, x: render_view(f, x, "sagittal", 0),
        inputs=[file_to_render, state_sagittal],
        outputs=[myimage_sagittal],
    )

    file_to_render.select(
        lambda f, x: render_view(f, x, "axial", 1),
        inputs=[file_to_render, state_axial_1],
        outputs=[myimage_axial_1],
    )

    file_to_render.select(
        lambda f, x: render_view(f, x, "coronal", 1),
        inputs=[file_to_render, state_coronal_1],
        outputs=[myimage_coronal_1],
    )

    file_to_render.select(
        lambda f, x: render_view(f, x, "sagittal", 1),
        inputs=[file_to_render, state_sagittal_1],
        outputs=[myimage_sagittal_1],
    )

    example_dir = "./examples/AVP"
    generate_examples =  [names for names in sorted(glob.glob(os.path.join(example_dir, "*")))]
    order_list = ["_t1.nii.gz"]
    example_list = [
        [os.path.join(path, f"{Path(path).name}{ending}") for ending in order_list]
        for path in generate_examples
    ]

    example_list = [
        ["Non NF Patient", example_list[2][0], None, False], 
        ["NF Patient; No Tracts", example_list[0][0], None, False],
        ["NF Patient; With Tracts", example_list[1][0], None, False],
        ["NF Patient; Longitudinal", example_list[1][0], example_list[1][0], True],
    ]
    example_label = gr.Textbox(
    label="Example",
    interactive=False,
    visible=False
)

    gr.Examples(
    label="Preloaded OPG Examples",
    examples=example_list,
    inputs=[
        example_label,
        image_t1c_1,
        image_t1c_2,
        compare_timepoints_checkbox,
    ],
    cache_examples=False,
)

    # Slider Change Events
    slider_axial.change(
    lambda f, x: render_view(f, x, "axial", 0),
    inputs=[file_to_render, slider_axial],
    outputs=[myimage_axial],
    )
    slider_coronal.change(
    lambda f, x: render_view(f, x, "coronal", 0),
    inputs=[file_to_render, slider_coronal],
    outputs=[myimage_coronal],
    )
    slider_sagittal.change(
        lambda f, x: render_view(f, x, "sagittal", 0),
        inputs=[file_to_render, slider_sagittal],
        outputs=[myimage_sagittal],
        api_name="sagittal_slider",
    )

    slider_axial_1.change(
    lambda f, x: render_view(f, x, "axial", 1),
    inputs=[file_to_render, slider_axial_1],
    outputs=[myimage_axial_1],
    )
    slider_coronal_1.change(
    lambda f, x: render_view(f, x, "coronal", 1),
    inputs=[file_to_render, slider_coronal_1],
    outputs=[myimage_coronal_1],
    )
    
    slider_sagittal_1.change(
        lambda f, x: render_view(f, x, "sagittal", 1),
        inputs=[file_to_render, slider_sagittal_1],
        outputs=[myimage_sagittal_1],
        api_name="sagittal_slider",
    )
    
    demo.css = "footer {display: none !important;}"
    gr.Markdown("<center>Built with ❤️ at <a href='https://www.childrensnational.org/'>Children's National</a></center>")

if __name__ == "__main__":
    if upload_temp := os.environ.get("CAVS_NF1_UPLOAD_TMP"):
        Thread(target=clean_upload_directory, args=(Path(upload_temp),), daemon=True).start()
    demo.queue().launch(server_name="0.0.0.0", server_port=7862, show_api=False, favicon_path='./app_assets/favicon.ico')
