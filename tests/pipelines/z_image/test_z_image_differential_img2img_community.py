import importlib.util
import os
import random

import torch

from ...testing_utils import floats_tensor, torch_device
from .test_z_image_img2img import ZImageImg2ImgPipelineTesterConfig


COMMUNITY_PIPELINE_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "examples", "community", "pipeline_z_image_differential_img2img.py"
)


def load_community_pipeline_class():
    spec = importlib.util.spec_from_file_location("pipeline_z_image_differential_img2img", COMMUNITY_PIPELINE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ZImageDifferentialImg2ImgPipeline


class TestZImageDifferentialImg2ImgCommunityPipeline:
    def get_pipeline(self):
        pipeline_class = load_community_pipeline_class()
        components = ZImageImg2ImgPipelineTesterConfig().get_dummy_components()
        pipe = pipeline_class(**components).to(torch_device)
        pipe.set_progress_bar_config(disable=None)
        return pipe

    def run_batched(self, pipe, mask_images, num_inference_steps):
        generator = torch.Generator(device="cpu").manual_seed(0)
        return pipe(
            prompt=["dance monkey", "dance monkey"],
            image=floats_tensor((1, 3, 32, 32), rng=random.Random(0)).to(torch_device),
            mask_image=mask_images,
            strength=1.0,
            height=32,
            width=32,
            num_inference_steps=num_inference_steps,
            guidance_scale=0.0,
            generator=generator,
            output_type="pt",
        ).images

    def test_per_sample_masks_with_batch_size_greater_than_one(self):
        # Each sample of a batch must be denoised with its own mask. The per-step masks used to broadcast the
        # step axis against the batch axis: a size mismatch when the batch size differs from the number of
        # steps, and every sample using the mask of sample `i` at step `i` when they are equal.
        pipe = self.get_pipeline()
        zeros = torch.zeros(1, 1, 32, 32)
        ones = torch.ones(1, 1, 32, 32)

        for num_inference_steps in (2, 3):
            reference = self.run_batched(pipe, [zeros, zeros], num_inference_steps)
            mixed = self.run_batched(pipe, [zeros, ones], num_inference_steps)

            assert mixed.shape[0] == 2
            # Sample 0 has the same mask in both calls, so the mask of sample 1 must not change it.
            assert (reference[0] - mixed[0]).abs().max().item() < 1e-4
            # Sample 1's mask is used for sample 1.
            assert (reference[1] - mixed[1]).abs().max().item() > 1e-3
