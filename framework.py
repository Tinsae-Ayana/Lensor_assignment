import numpy as np
from multiprocessing import Pool
from skimage import measure
import tools

from abc import ABC, abstractmethod

class RefinementLogic(ABC):
    """
    Base class for a single post-processing step applied to a multi class segmentation mask. Subclasses implement the specific refinement logic in `refine`.
    """

    @abstractmethod
    def refine(self, mask):
        """Apply refinement to the mask."""
        pass
    
    # enforce validation
    def apply_refine(self, mask):
        """Validate input and output of the refinement logic."""
        
        if mask.ndim != 3:
            raise ValueError(f"Mask must have 3 dimensions, got shape {mask.shape}")

        refined = self.refine(mask=mask)

        if refined.shape != mask.shape:
            raise ValueError(f"Refinement logic changed mask shape from {mask.shape} to {refined.shape}")

        return refined

class RemoveBackgroundNoise(RefinementLogic):
    """
    Remove small background noise from a segmentation mask.

    The `refine` method processes the mask by collapsing it to a 2D mask,
    creating a binary mask, filling holes, applying morphological closing,
    and keeping only the largest connected component. The result is then
    applied back to the original mask dimensions.
    """
    def keep_largest_component(self, mask):
        "Keep only the largest connected component in a binary mask."
        labels = measure.label(mask)
        if labels.max() == 0:   # no foreground
            return mask

        largest = 1 + np.argmax(np.bincount(labels.flat)[1:])
        cleaned = (labels == largest)

        return cleaned.astype(mask.dtype)

    def refine(self, mask):
        collapsed_mask = tools.collapse_mask(mask)
        binary_mask = tools.create_binary_mask(collapsed_mask)
        binary_mask = tools.fill_holes(binary_mask)
        binary_mask = tools.closing(binary_mask)
        cleaned_bin = self.keep_largest_component(binary_mask)
        
        # apply to original multi-dimensional mask
        cleaned_masked = mask * cleaned_bin[np.newaxis, ...]  # broadcasting
        
        return cleaned_masked

class ClosingInternalHoles(RefinementLogic):
    """
    Fill internal holes in each channel of a multi-channel mask.

    The refine method processes each channel independently:
    - Converts it to a binary mask
    - Fills internal holes
    - Restores the original label to the filled areas
    """

    def __init__(self, max_hole_size=None):
        super().__init__()
        self.max_hole_size = max_hole_size
    def refine(self, mask):
        # mask shape: (C, H, W)
        for c in range(mask.shape[0]):
            channel = mask[c]
            foreground_label = np.max(channel)

            if foreground_label > 0: # pass if the current channel doesn't have foreground 
                binary = tools.create_binary_mask(channel)
                filled = tools.fill_holes(binary, area_threshold=self.max_hole_size)
               
                # assign label back to filled areas
                channel = foreground_label * filled
               
                mask[c] = channel
        
        return mask

# this one is problematic and needs tuning
class SmoothLabelDiscontinuities(RefinementLogic):
    """
    Fill small gaps between labels in each channel of a multi-class segmentation mask.

    The `refine` method converts each channel to a binary mask, applies 
    morphological closing and dilation to fill gaps, and restores the original label.
    Only channels with foreground are processed; empty channels are skipped.
    """
    def refine(self, mask):
        for c in range(mask.shape[0]):
            channel = mask[c]
            foreground_label = np.max(channel)

            if foreground_label == 0:
                # skip empty channel
                continue

            binary = tools.create_binary_mask(channel)
            closed = tools.closing(binary)
            closed = tools.dilation(closed)
            channel = closed * foreground_label
            mask[c] = channel

        return mask

class PostProcessor:
    """A class that wrappes around all refinment steps and apply a sequence of mask refinement operations."""

    def __init__(self, refinements):
        """
        Args: refinements (list[RefinementLogic]): Refinement steps applied in order.
        """
        # ensure all refinements inherit from RefinementLogic
        assert all(isinstance(r, RefinementLogic) for r in refinements), "All objects must be RefinementLogic instances"
        self.refinements = refinements

    def run(self, mask):
        """
        apply all refinements sequentially to the mask.
        """
        for refinement in self.refinements:
            mask = refinement.apply_refine(mask)
        return mask

class MaskRefinementPipeline(ABC):
    """
    Base class for pipelines that apply post-processing to a batch of segmentation masks.
    """
    def __init__(self, postprocessor):
        """accepts the Postprocessor class"""
        super().__init__()
        # ensure arg is Postprocessor object
        assert isinstance(postprocessor, PostProcessor), "postprocessor must be an instance of PostProcessor"
        self.postprocessor = postprocessor

    @abstractmethod
    def pipeline(self, masks):
        pass

class MaskRefinementPipelineParallel(MaskRefinementPipeline):
    """
    Pipeline that processes masks in parallel using multiple worker processes to speed up post-processing of large batches of masks.
    """
    def __init__(self, postprocessor, num_workers=2):
        super().__init__(postprocessor=postprocessor)
        self.num_workers = num_workers

    def pipeline(self, masks):
        # ensure each mask is processed independently
        masks_list = [masks[i] for i in range(masks.shape[0])] 
        with Pool(self.num_workers) as p: # apply refinments on mask in parallel
            results = p.map(self.postprocessor.run, masks_list)

        return np.array(results) 
    
class MaskRefinementPipelineSequential(MaskRefinementPipeline):
    """Pipeline that processes masks sequentially, applying the postprocessor to each mask one after another."""
    def __init__(self, postprocessor):
        super().__init__(postprocessor)

    def pipeline(self, masks):
        masks_list = [masks[i] for i in range(masks.shape[0])]
        for i, mask in enumerate(masks_list): # apply refinments on mask one after another
            masks_list[i] = self.postprocessor.run(mask)
        return np.array(masks_list)


def execute_pipeline(mask_batch, list_refinement_steps, pipeline_cls=None, **pipeline_kwargs):
    """
    Apply a list of refinement steps to a batch of masks using a specified pipeline class.
    """

    if not list_refinement_steps:
        raise ValueError("list_refinement_steps cannot be empty")

    if pipeline_cls is None:
        pipeline_cls = MaskRefinementPipelineParallel

    if not issubclass(pipeline_cls, MaskRefinementPipeline):
        raise TypeError(f"pipeline_cls must be a subclass of MaskRefinementPipeline, got {pipeline_cls}")

    postprocessors = PostProcessor(list_refinement_steps)

    # Pass postprocessors plus any extra kwargs
    pipeline = pipeline_cls(postprocessors, **pipeline_kwargs)
    return pipeline.pipeline(mask_batch)