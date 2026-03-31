"""
Generate surgical instrument detection dataset from SurRoL simulator.
v2: Uses task's own camera matrix (fixes camera positioning bug in v1).
"""
import os, sys
import numpy as np
import pybullet as p
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'SurRoL'))

from surrol.tasks.needle_pick import NeedlePick
from surrol.tasks.peg_transfer import PegTransfer
from surrol.tasks.gauze_retrieve import GauzeRetrieve

BASE_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'surrol_images_v2')
IMG_W, IMG_H = 640, 480


def world_to_pixel(world_pos, view_mat, proj_mat, width, height):
    """Project 3D world position to 2D pixel coordinates."""
    view_mat = np.array(view_mat).reshape(4, 4, order='F')
    proj_mat = np.array(proj_mat).reshape(4, 4, order='F')

    pos = np.array([*world_pos, 1.0])
    cam_pos = view_mat @ pos
    clip_pos = proj_mat @ cam_pos

    if clip_pos[3] == 0:
        return None

    ndc = clip_pos[:3] / clip_pos[3]
    px = int((ndc[0] + 1) / 2 * width)
    py = int((1 - ndc[1]) / 2 * height)

    if 0 <= px < width and 0 <= py < height:
        return (px, py)
    return None


def get_object_bbox(body_id, view_mat, proj_mat, pad=25):
    """Get bounding box of a PyBullet body by projecting its AABB."""
    aabb_min, aabb_max = p.getAABB(body_id)

    corners = []
    for x in [aabb_min[0], aabb_max[0]]:
        for y in [aabb_min[1], aabb_max[1]]:
            for z in [aabb_min[2], aabb_max[2]]:
                px = world_to_pixel((x, y, z), view_mat, proj_mat, IMG_W, IMG_H)
                if px is not None:
                    corners.append(px)

    if len(corners) < 2:
        return None

    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]

    x_min = max(0, min(xs) - pad)
    x_max = min(IMG_W - 1, max(xs) + pad)
    y_min = max(0, min(ys) - pad)
    y_max = min(IMG_H - 1, max(ys) + pad)

    w = (x_max - x_min) / IMG_W
    h = (y_max - y_min) / IMG_H
    cx = (x_min + x_max) / 2.0 / IMG_W
    cy = (y_min + y_max) / 2.0 / IMG_H

    if w > 0.02 and h > 0.02 and w < 0.9 and h < 0.9:
        return (cx, cy, w, h)
    return None


def get_camera_with_jitter(env, yaw_off=0, pitch_off=0):
    """Get task's own camera matrix with optional jitter for augmentation."""
    scaling = env.SCALING
    view_mat = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=(-0.05 * scaling, 0, 0.375 * scaling),
        distance=0.81 * scaling,
        yaw=90 + yaw_off,
        pitch=-30 + pitch_off,
        roll=0,
        upAxisIndex=2
    )
    proj_mat = p.computeProjectionMatrixFOV(
        fov=45, aspect=IMG_W / IMG_H, nearVal=0.1, farVal=100.0
    )
    return view_mat, proj_mat


def generate_dataset(n_train=200, n_val=50):
    """Generate training and validation images with YOLO annotations."""
    task_classes = [NeedlePick, PegTransfer, GauzeRetrieve]
    task_names = ['NeedlePick', 'PegTransfer', 'GauzeRetrieve']

    for split, n_images in [('train', n_train), ('val', n_val)]:
        print(f"\nGenerating {split} set: {n_images} images...")
        img_dir = os.path.join(BASE_DIR, 'images', split)
        lbl_dir = os.path.join(BASE_DIR, 'labels', split)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

        count = 0
        for task_idx, (TaskClass, task_name) in enumerate(zip(task_classes, task_names)):
            n_per_task = n_images // len(task_classes) + 1
            env = TaskClass()

            for ep in range(n_per_task // 5 + 2):
                obs = env.reset()

                for step_i in range(8):
                    if count >= n_images:
                        break

                    action = env.get_oracle_action(obs)
                    obs, reward, done, info = env.step(action)

                    # Use task's own camera with small jitter
                    yaw_off = np.random.uniform(-10, 10)
                    pitch_off = np.random.uniform(-5, 5)
                    view_mat, proj_mat = get_camera_with_jitter(env, yaw_off, pitch_off)

                    # Render
                    _, _, rgb, _, _ = p.getCameraImage(
                        IMG_W, IMG_H, view_mat, proj_mat,
                        renderer=p.ER_TINY_RENDERER
                    )
                    rgb = np.array(rgb, dtype=np.uint8).reshape(IMG_H, IMG_W, 4)[:, :, :3]

                    # Get bboxes
                    bboxes = []

                    # PSM instrument (body ID 1)
                    try:
                        psm_bbox = get_object_bbox(1, view_mat, proj_mat, pad=15)
                        if psm_bbox:
                            bboxes.append((0, *psm_bbox))
                    except:
                        pass

                    # Rigid objects
                    for obj_id in env.obj_ids.get('rigid', []):
                        obj_bbox = get_object_bbox(obj_id, view_mat, proj_mat, pad=10)
                        if obj_bbox:
                            bboxes.append((1, *obj_bbox))

                    if len(bboxes) > 0:
                        fname = f"{split}_{task_name}_{count:04d}"
                        cv2.imwrite(
                            os.path.join(img_dir, f"{fname}.jpg"),
                            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                        )

                        with open(os.path.join(lbl_dir, f"{fname}.txt"), 'w') as f:
                            for bbox in bboxes:
                                f.write(f"{bbox[0]} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f} {bbox[4]:.6f}\n")

                        count += 1
                        if count % 50 == 0:
                            print(f"  [{split}] {count}/{n_images} ({task_name})")

                    if done:
                        break

                if count >= n_images:
                    break

            env.close()
            if count >= n_images:
                break

        print(f"  [{split}] Total: {count} images")

    # Dataset YAML
    yaml_path = os.path.join(BASE_DIR, 'dataset.yaml')
    abs_base = os.path.abspath(BASE_DIR)
    with open(yaml_path, 'w') as f:
        f.write(f"""# SurRoL Surgical Instrument Detection Dataset v2
path: {abs_base}
train: images/train
val: images/val

nc: 2
names: ['instrument', 'target']
""")

    print(f"\nDataset config: {yaml_path}")
    print("Done!")


if __name__ == '__main__':
    generate_dataset(n_train=200, n_val=50)
