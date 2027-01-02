"""Depth control for Krea 2, as a ComfyUI node. Part of Clarity TagFlow, which
writes this file into ComfyUI's custom_nodes folder; changes made there are
overwritten.

A Krea 2 depth control file holds two things, both trained together:

- a LoRA on the 28 blocks (``blocks.N.<layer>.A`` and ``.B``), which goes on
  the model as any other LoRA does;
- a wider input layer (``first.weight`` and ``first.bias``). Krea 2 reads a
  picture as patches of 64 numbers; this layer reads 128: the patch of the
  picture being made, and behind it the same patch of the depth map.

The second part is done while the model runs: the input layer's answer is
replaced by the wider layer's, so the model's own weights aren't touched and
it makes no difference how they are stored (fp8, int8, GGUF).
"""

import torch

import comfy.ldm.common_dit
import comfy.lora
import comfy.patcher_extension
import comfy.utils
import folder_paths


def patches_of(latent, size):
    """A latent (batch, channels, [time,] height, width) as Krea 2's own row of patches."""
    if latent.ndim == 5:
        latent = latent.movedim(2, 1).flatten(0, 1)
    latent = comfy.ldm.common_dit.pad_to_patch_size(latent, (size, size))
    batch, channels, height, width = latent.shape
    rows, columns = height // size, width // size
    latent = latent.reshape(batch, channels, rows, size, columns, size)
    return latent.permute(0, 2, 4, 1, 3, 5).reshape(batch, rows * columns, channels * size * size)


class DepthInput:
    """Runs the model with the wider input layer in front of it."""

    def __init__(self, depth, weight, bias, strength):
        self.depth = depth
        self.weight = weight
        self.bias = bias
        self.strength = strength

    def __call__(self, executor, x, *args, **kwargs):
        model = executor.class_obj
        depth = self.depth
        if depth.shape[-2:] != x.shape[-2:]:
            # (The app draws the map at the picture's own size: for whoever
            # puts the node in a workflow of their own.)
            flat = depth.movedim(2, 1).flatten(0, 1) if depth.ndim == 5 else depth
            depth = torch.nn.functional.interpolate(flat, size=x.shape[-2:], mode="bilinear", align_corners=False)
        depth = patches_of(depth, model.patch)
        count = depth.shape[1]

        def wider(_layer, given, answer):
            picture = given[0]
            to = {"device": answer.device, "dtype": answer.dtype}
            both = torch.cat((picture[:, :count].to(**to), depth[:1].expand(picture.shape[0], -1, -1).to(**to)), dim=-1)
            own = torch.nn.functional.linear(both, self.weight.to(**to), self.bias.to(**to))
            # Past the picture's own patches come those of reference pictures,
            # which have no depth.
            answer = answer.clone()
            answer[:, :count] = torch.lerp(answer[:, :count], own, self.strength)
            return answer

        hook = model.first.register_forward_hook(wider)
        try:
            return executor(x, *args, **kwargs)
        finally:
            hook.remove()


class ClarityKrea2Depth:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "vae": ("VAE",),
                "image": ("IMAGE", {"tooltip": "The depth map: near is white, far is black"}),
                "control_name": (folder_paths.get_filename_list("controlnet"),),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "Clarity TagFlow"
    DESCRIPTION = "Makes Krea 2 follow a depth map: the same pose, shapes and camera, with a new look."

    def apply(self, model, vae, image, control_name, strength):
        network = model.model.diffusion_model
        if not hasattr(network, "txtfusion") or not hasattr(network, "first"):
            raise ValueError("Depth control is for Krea 2 models")
        file = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("controlnet", control_name), safe_load=True)
        weight, bias = file.pop("first.weight", None), file.pop("first.bias", None)
        if weight is None or bias is None or weight.shape[1] != 2 * network.channels * network.patch**2:
            raise ValueError(f"{control_name} isn't a depth control file for Krea 2")

        lora = {}
        for name, values in file.items():
            layer, part = name.rsplit(".", 1)
            lora[f"diffusion_model.{layer}.lora_{part}.weight"] = values.to(torch.bfloat16)
        controlled = model.clone()
        found = comfy.lora.load_lora(lora, comfy.lora.model_lora_keys_unet(controlled.model, {}))
        taken = controlled.add_patches(found, strength)
        if len(taken) * 2 != len(lora):
            raise ValueError(f"Only {len(taken)} of {control_name}'s {len(lora) // 2} layers fit this model")

        depth = controlled.model.process_latent_in(vae.encode(image[:1, :, :, :3]))
        controlled.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
            "clarity_krea2_depth",
            DepthInput(depth, weight, bias, strength),
        )
        return (controlled,)


NODE_CLASS_MAPPINGS = {"ClarityKrea2Depth": ClarityKrea2Depth}
NODE_DISPLAY_NAME_MAPPINGS = {"ClarityKrea2Depth": "Krea 2 Depth Control (Clarity TagFlow)"}
