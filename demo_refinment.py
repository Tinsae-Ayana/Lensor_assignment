import numpy as np
import tools
import framework


if __name__ == "__main__":

    # load a mask
    mask_npz_path = "masks/mask_1.npz"
    mask = tools.load_mask(mask_npz_path)

    # create a batch of size 2 by duplicating the mask
    mask_batch = np.stack([mask, mask], axis=0)

    # create a chain of refinement steps
    refinement_chain = [
        framework.SmoothLabelDiscontinuities(),
        framework.RemoveBackgroundNoise(),
        framework.ClosingInternalHoles()
    ]

    # Option 1: Use the parallel pipeline
    postprocessor = framework.PostProcessor(refinement_chain)
    pipeline = framework.MaskRefinementPipelineParallel(postprocessor)

    result = pipeline.pipeline(mask_batch)

    # Option 2 (alternative API)
    # result = framework.execute_pipeline(mask_batch, refinement_chain)

    # Display result
    collapsed_result = tools.collapse_mask(result[0])
    tools.visualize_mask(collapsed_result)