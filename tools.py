import numpy as np
from skimage import morphology
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Car Part Mapping
CLASS_MAP = {
    0: "BACKGROUND", 1: "FUEL_DOOR", 2: "WINDOW", 3: "SIDE_PANEL",
    4: "ROOF_RAILS", 5: "SPOILER", 6: "BUMPER", 7: "PILLAR_A",
    8: "MIRROR", 9: "DOOR", 10: "WHEEL", 11: "BONNET",
    12: "DOOR_HANDLE", 13: "SILL", 14: "ROOF", 15: "HEAD_LIGHT",
    16: "FENDER", 17: "TAIL_LIGHT", 18: "TRUNK"
}

def load_mask(npz_path):
    """
    Load mask from npz file.
    """
    with np.load(npz_path) as data:
        masks = data[data.files[0]]
    return masks

def collapse_mask(masks):
    """
    Collapses multi-channel instance masks into a single 2D semantic mask.
    """
    collapsed = np.zeros(masks.shape[1:], dtype=np.float32)
    for channel in masks:
        class_id = np.max(channel)
        if class_id > 0:
            collapsed[channel > 0] = class_id
    return collapsed

def create_binary_mask(mask):
    """
    turn a mask with anytype of mask to binary mask.
    """
    binary_mask = np.zeros(mask.shape)
    binary_mask[mask > 0] = 1
    return binary_mask

def dilation(mask, kernel_size=3):
    """
    perform dilation using skimage.morphology.
    """
    mask_bool = mask > 0
    kernel = morphology.square(kernel_size)
    dilated = morphology.dilation(mask_bool, kernel)
    return dilated.astype(np.uint8)

def erosion(mask, kernel_size=3):
    """
    perform erosion using skimage.morphology.
    """
    mask_bool = mask > 0
    kernel = morphology.square(kernel_size)
    eroded = morphology.erosion(mask_bool, kernel)
    return eroded.astype(np.uint8)

def opening(mask, kernel_size=3):
    """
    perform morphological opening: erosion followed by dilation.
    """
    mask_bool = mask > 0
    kernel = morphology.square(kernel_size)
    opened = morphology.opening(mask_bool, kernel)
    return opened.astype(np.uint8)

def closing(mask, kernel_size=3):
    """
    perform morphological closing: dilation followed by erosion.
    """
    mask_bool = mask > 0
    kernel = morphology.square(kernel_size)
    closed = morphology.closing(mask_bool, kernel)
    return closed.astype(np.uint8)

def fill_holes(mask, area_threshold=None):
    """
    fill holes in a binary mask using skimage.morphology.
    """
    mask_bool = mask > 0
    # If area_threshold is None, fill all holes
    if area_threshold is None:
        area_threshold = 10000  

    filled = morphology.remove_small_holes(mask_bool, max_size=area_threshold)
    return filled.astype(np.uint8)

# visualize collapsed mask
def visualize_mask(mask_2d):
    """Displays the 2D mask with a legend, treating 0 as transparent."""
    display_mask = mask_2d.copy()
    display_mask[display_mask == 0] = np.nan  # Hide background

    plt.figure(figsize=(10, 6))
    cmap = plt.get_cmap('tab20', 20)
    plt.imshow(display_mask, cmap=cmap, interpolation='nearest', vmin=0, vmax=19)

    # Legend for present parts only
    present_ids = np.unique(mask_2d[mask_2d > 0]).astype(int)
    legend_elements = [Patch(facecolor=cmap(i / 20), label=CLASS_MAP[i]) for i in present_ids]

    plt.legend(handles=legend_elements, bbox_to_anchor=(1, 1), loc='upper left')
    plt.axis('off')
    plt.show() 

# visualize binary mask
def show_binary_mask(mask):
    """
    display a binary mask.
    """

    mask = np.asarray(mask)
    # if mask has channels (C,H,W) or (H,W,C), display the first channel
    if mask.ndim == 3:
        # assume first channel
        mask = mask[0]

    plt.figure()
    plt.imshow(mask, cmap='gray')
    plt.title("Binary Mask")
    plt.axis("off")
    plt.show()