#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from typing import NamedTuple
import torch.nn as nn
import torch
from . import _C


def cpu_deep_copy_tuple(input_tuple):
    copied_tensors = [
        item.cpu().clone() if isinstance(item, torch.Tensor) else item
        for item in input_tuple
    ]
    return tuple(copied_tensors)


def rasterize_gaussians(
    means3D,
    means2D,
    opacities,
    scales,
    rotations,
    cov3Ds_precomp,
    raster_settings,
    focus=False,
):
    return _RasterizeGaussians.apply(
        means3D,
        means2D,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings,
        focus,
    )


class _RasterizeGaussians(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means3D,
        means2D,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings,
        focus,
    ):

        # Restructure arguments the way that the C++ lib expects them
        args = (
            means3D,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.image_height,
            raster_settings.image_width,
            raster_settings.campos,
            raster_settings.prefiltered,
            raster_settings.mode,
            focus,
            raster_settings.debug,
        )

        # Invoke C++/CUDA rasterizer
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(
                args
            )  # Copy them before they can be corrupted
            try:
                num_rendered, color, radii, geomBuffer, binningBuffer, imgBuffer = (
                    _C.rasterize_gaussians(*args)
                )
            except Exception as ex:
                torch.save(cpu_args, "snapshot_fw.dump")
                print(
                    "\nAn error occured in forward. Please forward snapshot_fw.dump for debugging."
                )
                raise ex
        else:
            num_rendered, color, radii, geomBuffer, binningBuffer, imgBuffer = (
                _C.rasterize_gaussians(*args)
            )

        # Keep relevant tensors for backward
        ctx.raster_settings = raster_settings
        ctx.num_rendered = num_rendered
        ctx.mode = raster_settings.mode
        ctx.focus = focus
        ctx.save_for_backward(
            means3D,
            scales,
            rotations,
            cov3Ds_precomp,
            radii,
            geomBuffer,
            binningBuffer,
            imgBuffer,
        )
        return color, radii

    @staticmethod
    def backward(ctx, grad_out_color, _):

        # Restore necessary values from context
        num_rendered = ctx.num_rendered
        raster_settings = ctx.raster_settings
        mode = ctx.mode
        (
            means3D,
            scales,
            rotations,
            cov3Ds_precomp,
            radii,
            geomBuffer,
            binningBuffer,
            imgBuffer,
        ) = ctx.saved_tensors

        # Restructure args as C++ method expects them
        args = (
            means3D,
            radii,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            grad_out_color,
            raster_settings.campos,
            geomBuffer,
            num_rendered,
            binningBuffer,
            imgBuffer,
            mode,
            ctx.focus,
            raster_settings.debug,
        )

        # Compute gradients for relevant tensors by invoking backward method
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(
                args
            )  # Copy them before they can be corrupted
            try:
                (
                    grad_means2D,
                    grad_opacities,
                    _,  # grad_mu
                    grad_means3D,
                    grad_cov3Ds_precomp,
                    grad_scales,
                    grad_rotations,
                ) = _C.rasterize_gaussians_backward(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_bw.dump")
                print(
                    "\nAn error occured in backward. Writing snapshot_bw.dump for debugging.\n"
                )
                raise ex
        else:
            (
                grad_means2D,
                grad_opacities,
                _,
                grad_means3D,
                grad_cov3Ds_precomp,
                grad_scales,
                grad_rotations,
            ) = _C.rasterize_gaussians_backward(*args)
        grads = (
            grad_means3D,
            grad_means2D,
            grad_opacities,
            grad_scales,
            grad_rotations,
            grad_cov3Ds_precomp,
            None,
            None,
        )

        return grads


# Change according to line 45 gaussian_renderer/__init__.py
class GaussianRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int
    tanfovx: float
    tanfovy: float
    scale_modifier: float
    viewmatrix: torch.Tensor
    projmatrix: torch.Tensor
    campos: torch.Tensor
    prefiltered: bool
    mode: int
    debug: bool
    # Camera-space focal-plane depths.  When provided, the rasterizer returns
    # a stack shaped (num_slices, channels, height, width).
    zstack: torch.Tensor = None
    # Axial standard deviation of the GaussianPile sensitivity function.
    # If omitted, the median slice spacing is used (GaussianPile's Nyquist estimate).
    focus_sigma: float = None


def _unpack_covariance(covariance):
    """Convert the compact (xx, xy, xz, yy, yz, zz) form to matrices."""
    covariance_matrix = covariance.new_empty((covariance.shape[0], 3, 3))
    covariance_matrix[:, 0, 0] = covariance[:, 0]
    covariance_matrix[:, 0, 1] = covariance_matrix[:, 1, 0] = covariance[:, 1]
    covariance_matrix[:, 0, 2] = covariance_matrix[:, 2, 0] = covariance[:, 2]
    covariance_matrix[:, 1, 1] = covariance[:, 3]
    covariance_matrix[:, 1, 2] = covariance_matrix[:, 2, 1] = covariance[:, 4]
    covariance_matrix[:, 2, 2] = covariance[:, 5]
    return covariance_matrix


def _pack_covariance(covariance):
    return torch.stack(
        (
            covariance[:, 0, 0],
            covariance[:, 0, 1],
            covariance[:, 0, 2],
            covariance[:, 1, 1],
            covariance[:, 1, 2],
            covariance[:, 2, 2],
        ),
        dim=-1,
    )


def _focus_gaussians(means3D, opacities, covariance, viewmatrix, z, sigma):
    """GaussianPile axial re-parameterization for one camera-space slice.

    This uses the Woodbury form of Sigma_e^{-1} = Sigma_c^{-1} +
    e_z e_z^T / sigma^2.  Keeping these operations in PyTorch makes the
    complete focus transform differentiable.  Opacity remains a peak density,
    matching the voxelizer, rather than becoming a normalized 2D density.
    """
    rotation = viewmatrix[:3, :3]
    translation = viewmatrix[3, :3]
    covariance_world = _unpack_covariance(covariance)
    means_camera = means3D @ rotation + translation
    covariance_camera = rotation.transpose(0, 1) @ covariance_world @ rotation

    axial_covariance = covariance_camera[:, :, 2]
    denominator = covariance_camera[:, 2, 2] + sigma * sigma
    denominator = denominator.clamp_min(torch.finfo(covariance.dtype).tiny)
    axial_offset = means_camera[:, 2] - z

    means_focus_camera = means_camera - (
        axial_covariance * (axial_offset / denominator).unsqueeze(-1)
    )
    covariance_focus_camera = covariance_camera - (
        axial_covariance.unsqueeze(-1) * axial_covariance.unsqueeze(-2)
        / denominator[:, None, None]
    )
    opacity_ratio = torch.exp(-0.5 * axial_offset.square() / denominator)

    # Integrating a peak-density 3D Gaussian against a unit-integral axial PSF
    # attenuates its peak by sqrt(v_cond / (v_cond + sigma^2)).  Here v_cond is
    # Var(z | x, y), not the marginal z variance when covariance is rotated.
    covariance_xy = covariance_camera[:, :2, :2]
    covariance_xy_z = covariance_camera[:, :2, 2:3]
    conditional_variance = covariance_camera[:, 2, 2] - (
        covariance_xy_z.transpose(1, 2)
        @ torch.linalg.solve(covariance_xy, covariance_xy_z)
    ).flatten()
    conditional_variance = conditional_variance.clamp_min(
        torch.finfo(covariance.dtype).tiny
    )
    axial_integral_ratio = torch.sqrt(
        conditional_variance / (conditional_variance + sigma.square())
    )

    # Convert back to world coordinates; the existing EWA code applies the
    # camera transform once more during projection.
    means_focus_world = (means_focus_camera - translation) @ rotation.transpose(0, 1)
    covariance_focus_world = (
        rotation @ covariance_focus_camera @ rotation.transpose(0, 1)
    )
    return (
        means_focus_world,
        opacities
        * opacity_ratio.unsqueeze(-1)
        * axial_integral_ratio.unsqueeze(-1),
        _pack_covariance(covariance_focus_world),
    )


class GaussianRasterizer(nn.Module):
    def __init__(self, raster_settings):
        super().__init__()
        self.raster_settings = raster_settings

    def markVisible(self, positions):
        # Mark visible points (based on frustum culling for camera) with a boolean
        with torch.no_grad():
            raster_settings = self.raster_settings
            visible = _C.mark_visible(
                positions, raster_settings.viewmatrix, raster_settings.projmatrix
            )

        return visible

    def forward(
        self,
        means3D,
        means2D,
        opacities,
        scales=None,
        rotations=None,
        cov3D_precomp=None,
    ):

        raster_settings = self.raster_settings
        zstack = raster_settings.zstack

        if zstack is not None:
            if raster_settings.mode != 0:
                raise ValueError("Focus z-stack rendering currently requires parallel mode")
            if cov3D_precomp is None:
                raise ValueError(
                    "Focus z-stack rendering requires cov3D_precomp so the "
                    "GaussianPile covariance re-parameterization remains differentiable"
                )
            zstack = torch.as_tensor(
                zstack, dtype=means3D.dtype, device=means3D.device
            ).flatten()
            if zstack.numel() == 0:
                raise ValueError("zstack must contain at least one focal depth")

            sigma = raster_settings.focus_sigma
            if sigma is None:
                if zstack.numel() < 2:
                    raise ValueError(
                        "focus_sigma is required when zstack contains one slice"
                    )
                sigma = torch.diff(zstack).abs().median()
            sigma = torch.as_tensor(
                sigma, dtype=means3D.dtype, device=means3D.device
            )
            if sigma.numel() != 1 or not bool((sigma > 0).item()):
                raise ValueError("focus_sigma must be a positive scalar")

            images = []
            slice_radii = []
            empty_scales = means3D.new_empty((0,))
            empty_rotations = means3D.new_empty((0,))
            for z in zstack.unbind():
                focused_means, focused_opacities, focused_covariance = (
                    _focus_gaussians(
                        means3D,
                        opacities,
                        cov3D_precomp,
                        raster_settings.viewmatrix,
                        z,
                        sigma,
                    )
                )
                image, radii = rasterize_gaussians(
                    focused_means,
                    means2D,
                    focused_opacities,
                    empty_scales,
                    empty_rotations,
                    focused_covariance,
                    raster_settings,
                    focus=True,
                )
                images.append(image)
                slice_radii.append(radii)
            return torch.stack(images, dim=0), torch.stack(slice_radii, dim=0)

        if ((scales is None or rotations is None) and cov3D_precomp is None) or (
            (scales is not None or rotations is not None) and cov3D_precomp is not None
        ):
            raise Exception(
                "Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!"
            )

        if scales is None:
            scales = means3D.new_empty((0,))
        if rotations is None:
            rotations = means3D.new_empty((0,))
        if cov3D_precomp is None:
            cov3D_precomp = means3D.new_empty((0,))

        # Invoke C++/CUDA rasterization routine
        return rasterize_gaussians(
            means3D,
            means2D,
            opacities,
            scales,
            rotations,
            cov3D_precomp,
            raster_settings,
        )
