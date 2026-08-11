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
import sys
import torch
import math
from xray_gaussian_rasterization_voxelization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
    GaussianVoxelizationSettings,
    GaussianVoxelizer,
)

sys.path.append("./")
from r2_gaussian.gaussian.gaussian_model import GaussianModel
from r2_gaussian.dataset.cameras import Camera
from r2_gaussian.arguments import PipelineParams


def query(
    pc: GaussianModel,
    center,
    nVoxel,
    sVoxel,
    pipe: PipelineParams,
    scaling_modifier=1.0,
):
    """
    Query a volume with voxelization.
    """
    voxel_settings = GaussianVoxelizationSettings(
        scale_modifier=scaling_modifier,
        nVoxel_x=int(nVoxel[0]),
        nVoxel_y=int(nVoxel[1]),
        nVoxel_z=int(nVoxel[2]),
        sVoxel_x=float(sVoxel[0]),
        sVoxel_y=float(sVoxel[1]),
        sVoxel_z=float(sVoxel[2]),
        center_x=float(center[0]),
        center_y=float(center[1]),
        center_z=float(center[2]),
        prefiltered=False,
        debug=pipe.debug,
    )
    voxelizer = GaussianVoxelizer(voxel_settings=voxel_settings)

    means3D = pc.get_xyz
    density = pc.get_density

    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    vol_pred, radii = voxelizer(
        means3D=means3D,
        opacities=density,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp,
    )

    return {
        "vol": vol_pred,
        "radii": radii,
    }


def query_chunked(
    pc: GaussianModel,
    center,
    nVoxel,
    sVoxel,
    pipe: PipelineParams,
    scaling_modifier=1.0,
    chunk_size=(128, 128, 32),
):
    """Voxelize a large volume in spatial chunks to bound CUDA binning memory.

    The voxelizer's temporary point/tile list can be much larger than the
    output volume when many broad Gaussians overlap it.  Chunking preserves
    the exact global voxel centers while keeping that list bounded.
    """
    n_voxel = tuple(int(value) for value in nVoxel)
    chunk_size = tuple(int(value) for value in chunk_size)
    if len(chunk_size) != 3 or any(value <= 0 for value in chunk_size):
        raise ValueError("chunk_size must contain three positive integers")

    device = pc.get_xyz.device
    dtype = pc.get_xyz.dtype
    center_tensor = torch.as_tensor(center, dtype=dtype, device=device)
    size_tensor = torch.as_tensor(sVoxel, dtype=dtype, device=device)
    voxel_size = size_tensor / torch.tensor(n_voxel, dtype=dtype, device=device)
    volume_min = center_tensor - size_tensor / 2
    volume = torch.empty(n_voxel, dtype=dtype, device=device)

    for x0 in range(0, n_voxel[0], chunk_size[0]):
        for y0 in range(0, n_voxel[1], chunk_size[1]):
            for z0 in range(0, n_voxel[2], chunk_size[2]):
                start = torch.tensor([x0, y0, z0], dtype=dtype, device=device)
                patch_n = (
                    min(chunk_size[0], n_voxel[0] - x0),
                    min(chunk_size[1], n_voxel[1] - y0),
                    min(chunk_size[2], n_voxel[2] - z0),
                )
                patch_n_tensor = torch.tensor(
                    patch_n, dtype=dtype, device=device
                )
                patch_size = voxel_size * patch_n_tensor
                patch_center = volume_min + (start + patch_n_tensor / 2) * voxel_size
                patch = query(
                    pc,
                    patch_center,
                    patch_n,
                    patch_size,
                    pipe,
                    scaling_modifier,
                )["vol"]
                volume[
                    x0 : x0 + patch_n[0],
                    y0 : y0 + patch_n[1],
                    z0 : z0 + patch_n[2],
                ] = patch

    return {"vol": volume, "radii": None}


def render(
    viewpoint_camera: Camera,
    pc: GaussianModel,
    pipe: PipelineParams,
    scaling_modifier=1.0,
    zstack=None,
    focus_sigma=None,
):
    """
    Render an X-ray projection or a GaussianPile focus stack.

    ``zstack`` is a one-dimensional tensor of focal-plane depths in the
    camera coordinate system.  When supplied, the returned image has shape
    ``(len(zstack), 1, H, W)``.  The focus path is defined for parallel-beam
    cameras; the legacy X-ray path is unchanged when ``zstack`` is omitted.
    """
    implicit_camera_slice = zstack is None and getattr(
        viewpoint_camera, "is_zstack", False
    )
    if implicit_camera_slice:
        zstack = pc.get_xyz.new_tensor([viewpoint_camera.focal_depth])
        if focus_sigma is None:
            focus_sigma = viewpoint_camera.focus_sigma

    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = (
        torch.zeros_like(
            pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda"
        )
        + 0
    )
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    mode = viewpoint_camera.mode
    if mode == 0:
        tanfovx = 1.0
        tanfovy = 1.0
    elif mode == 1:
        tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
        tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    else:
        raise ValueError("Unsupported mode!")

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        mode=viewpoint_camera.mode,
        debug=pipe.debug,
        zstack=zstack,
        focus_sigma=focus_sigma,
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    density = pc.get_density

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python or zstack is not None:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    # Rasterize visible Gaussians to image, obtain their radii (on screen).
    rendered_image, radii = rasterizer(
        means3D=means3D,
        means2D=means2D,
        opacities=density,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp,
    )
    if zstack is not None:
        # A primitive is visible if it contributes to any focal slice.  Keep
        # the public render package compatible with densification code.
        radii_per_slice = radii
        radii = radii.amax(dim=0)
        if implicit_camera_slice:
            rendered_image = rendered_image[0]
    else:
        radii_per_slice = None
    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    result = {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii > 0,
        "radii": radii,
    }
    if radii_per_slice is not None:
        result["radii_per_slice"] = radii_per_slice
    return result
