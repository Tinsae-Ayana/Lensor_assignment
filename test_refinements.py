import pytest
import numpy as np
from skimage import measure
import framework  
import tools      


@pytest.fixture
def empty_mask():
    """returns an empty mask of shape [3, 200, 200]"""
    return np.zeros((3, 200, 200), dtype=int)

@pytest.fixture
def noisy_mask():
    """returns a mask with some noise in the background"""
    mask = tools.load_mask("masks/mask_4.npz")
    return mask

def test_closing_internal_holes_refinement(empty_mask):
    """test ClosingInternalHoles on valid empty mask and invalid shapes."""
    refinement = framework.ClosingInternalHoles()

    # valid 3D empty mask ---
    refined = refinement.apply_refine(empty_mask.copy())
    assert refined.shape == empty_mask.shape
    assert np.all(refined == 0)
    assert refined.dtype == empty_mask.dtype

    # invalid 2D mask should raise ValueError ---
    mask_2d = np.zeros((200, 200), dtype=int)
    with pytest.raises(ValueError) as exc_info:
        refinement.apply_refine(mask_2d)
    assert "Mask must have 3 dimensions" in str(exc_info.value)

def test_remove_background_noise_single_component_and_shape(noisy_mask):

    mask = noisy_mask

    refinement = framework.RemoveBackgroundNoise()

    # apply refinement
    refined_mask = refinement.apply_refine(mask)

    # ---- verify shape is unchanged ----
    assert refined_mask.shape == mask.shape

    # collapse to single channel
    collapsed = tools.collapse_mask(refined_mask)
    collapsed = tools.create_binary_mask(collapsed)
    # compute connected components
    labels = measure.label(collapsed)


    # verify only one connected component remains
    assert labels.max() == 1

def test_execute_pipeline_batch_output(noisy_mask):
    """test that execute_pipeline handles a batch correctly and preserves shape"""
    mask_batch = np.stack([noisy_mask] * 3, axis=0)
    refinement_chain = [
        framework.RemoveBackgroundNoise(),
        framework.SmoothLabelDiscontinuities()
    ]

    result = framework.execute_pipeline(mask_batch, refinement_chain)

    # verify batch shape
    assert result.shape == mask_batch.shape

    # verify batch size preserved
    assert result.shape[0] == mask_batch.shape[0]



def test_execute_pipeline_empty_mask(empty_mask):
    """test that pipeline handles empty masks correctly."""
    mask_batch = np.stack([empty_mask, empty_mask], axis=0)
    refinement_chain = [
        framework.RemoveBackgroundNoise(),
        framework.SmoothLabelDiscontinuities()
    ]

    result = framework.execute_pipeline(mask_batch, refinement_chain)

    # shape should remain the same
    assert result.shape == mask_batch.shape
    # empty masks should remain empty
    assert result.sum() == 0


def test_execute_pipeline_empty_refinement_list(noisy_mask):
    """test that execute_pipeline raises error when refinement steps are empty."""
    mask_batch = np.stack([noisy_mask] * 2, axis=0)
    with pytest.raises(ValueError):
        framework.execute_pipeline(mask_batch, [])


def test_execute_pipeline_output_single_component(noisy_mask):
    """verify that RemoveBackgroundNoise in execute_pipeline keeps only one connected component per mask."""
    mask_batch = np.stack([noisy_mask] * 2, axis=0)
    refinement_chain = [framework.RemoveBackgroundNoise()]

    result = framework.execute_pipeline(mask_batch, refinement_chain)

    # collapse each mask to single channel and check connected components
    for i in range(result.shape[0]):
        collapsed = tools.collapse_mask(result[i])
        collapsed = tools.create_binary_mask(collapsed)
        labels = measure.label(collapsed)
        assert labels.max() == 1, f"Mask {i} should have only one connected component"