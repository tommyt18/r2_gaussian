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

import os
import os.path as osp
import sys
import torch
from tqdm import tqdm, trange
import torchvision
from time import time
import numpy as np
import concurrent.futures
import yaml
from argparse import ArgumentParser
from random import randint
import SimpleITK as sitk

sys.path.append("./")
from r2_gaussian.arguments import (
    ModelParams,
    PipelineParams,
    get_combined_args,
)
from r2_gaussian.dataset import Scene
from r2_gaussian.gaussian import (
    GaussianModel,
    render,
    query_chunked,
    initialize_gaussian,
)
from r2_gaussian.utils.general_utils import safe_state, t2a
from r2_gaussian.utils.image_utils import metric_vol, metric_proj


def testing(
    dataset: ModelParams,
    pipeline: PipelineParams,
    iteration: int,
    skip_render_train: bool,
    skip_render_test: bool,
    skip_recon: bool,
):
    # Set up dataset
    scene = Scene(
        dataset,
        shuffle=False,
    )

    # Set up Gaussians
    gaussians = GaussianModel(None)  # scale_bound will be loaded later
    loaded_iter = initialize_gaussian(gaussians, dataset, iteration)
    scene.gaussians = gaussians

    save_path = osp.join(
        dataset.model_path,
        "test",
        "iter_{}".format(loaded_iter),
    )

    # Evaluate projection train
    if not skip_render_train:
        evaluate_render(
            save_path,
            "render_train",
            scene.getTrainCameras(),
            gaussians,
            pipeline,
        )
    # Evaluate projection test
    if not skip_render_test:
        evaluate_render(
            save_path,
            "render_test",
            scene.getTestCameras(),
            gaussians,
            pipeline,
        )
    # Evaluate volume reconstruction
    if not skip_recon:
        evaluate_volume(
            save_path,
            "reconstruction",
            scene.scanner_cfg,
            gaussians,
            pipeline,
            scene.vol_gt,
            scene.heldout_slice_indices,
        )


def evaluate_volume(
    save_path,
    name,
    scanner_cfg,
    gaussians: GaussianModel,
    pipeline: PipelineParams,
    vol_gt,
    heldout_slice_indices=None,
):
    """Evaluate volume reconstruction."""
    slice_save_path = osp.join(save_path, name)
    os.makedirs(slice_save_path, exist_ok=True)

    query_pkg = query_chunked(
        gaussians,
        scanner_cfg["offOrigin"],
        scanner_cfg["nVoxel"],
        scanner_cfg["sVoxel"],
        pipeline,
    )
    vol_pred = query_pkg["vol"]

    psnr_3d, _ = metric_vol(vol_gt, vol_pred, "psnr")
    ssim_3d, ssim_3d_axis = metric_vol(vol_gt, vol_pred, "ssim")

    multithread_write(
        [vol_gt[..., i].T[None] for i in range(vol_gt.shape[2])],
        slice_save_path,
        "_gt",
    )
    multithread_write(
        [vol_pred[..., i].T[None] for i in range(vol_pred.shape[2])],
        slice_save_path,
        "_pred",
    )
    eval_dict = {
        "psnr_3d": psnr_3d,
        "ssim_3d": ssim_3d,
        "ssim_3d_x": ssim_3d_axis[0],
        "ssim_3d_y": ssim_3d_axis[1],
        "ssim_3d_z": ssim_3d_axis[2],
        "gt_min": float(vol_gt.min()),
        "gt_max": float(vol_gt.max()),
        "pred_min": float(vol_pred.min()),
        "pred_max": float(vol_pred.max()),
        "mse_3d": float(torch.mean((vol_gt - vol_pred) ** 2)),
        "pred_outside_01_fraction": float(
            ((vol_pred < 0) | (vol_pred > 1)).float().mean()
        ),
    }
    if heldout_slice_indices:
        heldout_gt = vol_gt[:, :, heldout_slice_indices]
        heldout_pred = vol_pred[:, :, heldout_slice_indices]
        heldout_psnr, _ = metric_vol(heldout_gt, heldout_pred, "psnr")
        heldout_ssim, _ = metric_vol(heldout_gt, heldout_pred, "ssim")
        eval_dict.update(
            {
                "heldout_z_indices": heldout_slice_indices,
                "psnr_3d_heldout_z": heldout_psnr,
                "ssim_3d_heldout_z": heldout_ssim,
                "pred_heldout_min": float(heldout_pred.min()),
                "pred_heldout_max": float(heldout_pred.max()),
            }
        )

    with open(osp.join(save_path, "eval3d.yml"), "w") as f:
        yaml.dump(eval_dict, f, default_flow_style=False, sort_keys=False)

    np.save(osp.join(save_path, "vol_gt.npy"), t2a(vol_gt))
    np.save(osp.join(save_path, "vol_pred.npy"), t2a(vol_pred))
    # For visualization with 3D slicer
    # SimpleITK consumes arrays as ZYX; R2-Gaussian volumes are XYZ.
    vol_gt_image = sitk.GetImageFromArray(t2a(vol_gt).transpose(2, 1, 0))
    vol_pred_image = sitk.GetImageFromArray(t2a(vol_pred).transpose(2, 1, 0))
    physical_spacing = scanner_cfg.get("voxel_size_physical")
    if physical_spacing is not None:
        spacing = tuple(float(value) for value in physical_spacing)
        vol_gt_image.SetSpacing(spacing)
        vol_pred_image.SetSpacing(spacing)
    sitk.WriteImage(vol_gt_image, os.path.join(save_path, "vol_gt.nii.gz"))
    sitk.WriteImage(vol_pred_image, os.path.join(save_path, "vol_pred.nii.gz"))

    print(f"{name} complete. psnr_3d: {psnr_3d}, ssim_3d: {ssim_3d}")


def evaluate_render(save_path, name, views, gaussians, pipeline):
    """Evaluate projection rendering."""
    proj_save_path = osp.join(save_path, name)

    # If already rendered, skip.
    eval_path = osp.join(save_path, f"eval2d_{name}.yml")
    if osp.exists(eval_path):
        print("{} in {} already rendered. Skip.".format(name, save_path))
        return
    os.makedirs(proj_save_path, exist_ok=True)

    gt_list = []
    render_list = []
    for view in tqdm(views, desc="render {}".format(name), leave=False):
        rendering = render(view, gaussians, pipeline)["render"]
        gt = view.original_image[0:3, :, :]
        gt_list.append(gt)
        render_list.append(rendering)
    multithread_write(gt_list, proj_save_path, "_gt")
    multithread_write(render_list, proj_save_path, "_pred")

    images = torch.concat(render_list, 0).permute(1, 2, 0)
    gt_images = torch.concat(gt_list, 0).permute(1, 2, 0)
    normalize_slices = not any(
        getattr(view, "is_zstack", False) for view in views
    )
    psnr_2d, psnr_2d_projs = metric_proj(
        gt_images, images, "psnr", normalize=normalize_slices
    )
    ssim_2d, ssim_2d_projs = metric_proj(
        gt_images, images, "ssim", normalize=normalize_slices
    )
    eval_dict = {
        "psnr_2d": psnr_2d,
        "ssim_2d": ssim_2d,
        "psnr_2d_projs": psnr_2d_projs,
        "ssim_2d_projs": ssim_2d_projs,
        "gt_min": float(gt_images.min()),
        "gt_max": float(gt_images.max()),
        "pred_min": float(images.min()),
        "pred_max": float(images.max()),
        "normalized_per_slice": normalize_slices,
    }
    with open(eval_path, "w") as f:
        yaml.dump(eval_dict, f, default_flow_style=False, sort_keys=False)
    print(
        f"{name} complete. psnr_2d: {eval_dict['psnr_2d']}, ssim_2d: {eval_dict['ssim_2d']}."
    )


def multithread_write(image_list, path, suffix):
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=None)

    def write_image(image, count, path):
        # PNG is display-ready in the normalized data range; NPY preserves
        # the raw prediction, including diagnostically useful outliers.
        torchvision.utils.save_image(
            image.clamp(0, 1),
            osp.join(path, "{0:05d}".format(count) + "{}.png".format(suffix)),
        )
        np.save(
            osp.join(path, "{0:05d}".format(count) + "{}.npy".format(suffix)),
            image.numpy()[0],
        )

    tasks = []
    for index, image in enumerate(image_list):
        image_cpu = image.detach().cpu()
        tasks.append(executor.submit(write_image, image_cpu, index, path))
    executor.shutdown()
    for task in tasks:
        task.result()


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)

    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_render_train", action="store_true", default=False)
    parser.add_argument("--skip_render_test", action="store_true", default=False)
    parser.add_argument("--skip_recon", action="store_true", default=False)
    args = get_combined_args(parser)

    safe_state(args.quiet)

    with torch.no_grad():
        testing(
            model.extract(args),
            pipeline.extract(args),
            args.iteration,
            args.skip_render_train,
            args.skip_render_test,
            args.skip_recon,
        )
