import random
import sys
import time
from pathlib import Path

import numpy as np
import viser
import viser.transforms as tf
import tyro
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets import DataParser
from utils.utils import init_random_seed

def main(data_parser: DataParser) -> None:
    init_random_seed(0)
    points, colors, _ = data_parser.get_point_cloud()
    train_indices = data_parser.train_indices.copy()
    test_indices = data_parser.test_indices.copy()
    random.shuffle(train_indices)
    random.shuffle(test_indices)

    server = viser.ViserServer()
    server.gui.configure_theme(titlebar_content=None, control_layout="collapsible")
    gui_reset_up = server.gui.add_button(
        "Reset up direction",
        hint="Set the camera control 'up' direction to the current camera's 'up'.",
    )

    @gui_reset_up.on_click
    def _(event: viser.GuiEvent) -> None:
        client = event.client
        assert client is not None
        client.camera.up_direction = tf.SO3(client.camera.wxyz) @ np.array(
            [0.0, -1.0, 0.0]
        )

    # Display the point cloud
    if points is not None and colors is not None:
        gui_points = server.gui.add_slider(
            label="Point Number", min=1, max=points.shape[0],
            step=1, initial_value=min(points.shape[0], 50_000),
        )
        gui_point_size = server.gui.add_slider(
            label="Point Size", min=0.01, max=0.1, step=0.001, initial_value=0.05
        )
        point_mask = np.random.choice(points.shape[0], gui_points.value, replace=False)
        point_cloud = server.scene.add_point_cloud(
            name="init_point_cloud",
            points=points[point_mask],
            colors=colors[point_mask],
            point_size=gui_point_size.value,
        )
        @gui_points.on_update
        def _(_) -> None:
            point_mask = np.random.choice(points.shape[0], gui_points.value, replace=False)
            point_cloud.points = points[point_mask]
            point_cloud.colors = colors[point_mask]
        @gui_point_size.on_update
        def _(_) -> None:
            point_cloud.point_size = gui_point_size.value

    # Display cameras and related images
    gui_frame_types = server.gui.add_button_group(
        label="Frame Type", options=list(data_parser.load_frame_data(train_indices[0]).keys())
    )
    gui_train_frames = server.gui.add_slider(
        label="Train Frame Number", min=0, max=len(train_indices),
        step=1, initial_value=min(len(train_indices), 100)
    )
    gui_test_frames = server.gui.add_slider(
        label="Test Frame Number", min=0, max=len(test_indices),
        step=1, initial_value=min(len(test_indices), 10)
    )
    train_frames: list[viser.FrameHandle] = []
    test_frames: list[viser.FrameHandle] = []
    train_frames_flag = True
    test_frames_flag = True
    @gui_frame_types.on_click
    def _(_) -> None:
        nonlocal train_frames_flag, test_frames_flag
        train_frames_flag = True
        test_frames_flag = True
    @gui_train_frames.on_update
    def _(_) -> None:
        nonlocal train_frames_flag
        train_frames_flag = True
    @gui_test_frames.on_update
    def _(_) -> None:
        nonlocal test_frames_flag
        test_frames_flag = True


    def attach_callback(
        frustum: viser.CameraFrustumHandle, frame: viser.FrameHandle
    ) -> None:
        @frustum.on_click
        def _(_) -> None:
            for client in server.get_clients().values():
                client.camera.wxyz = frame.wxyz
                client.camera.position = frame.position

    def update_frame(frame_class: str, frames: list[viser.FrameHandle], img_indices: list[int], color: tuple[int, int, int]) -> None:
        # Remove existing image frames.
        for frame in frames:
            frame.remove()
        frames.clear()

        for img_idx in tqdm(img_indices, ncols=60):
            frame_info = data_parser.frames[img_idx]
            cam_info = data_parser.cameras[frame_info.camera_id]
            img_name = f"{frame_class}/{frame_info.name}"
            T_world_camera = tf.SE3.from_matrix(frame_info.camtoworld)
            frame = server.scene.add_frame(
                name=img_name,
                wxyz=T_world_camera.rotation().wxyz,
                position=T_world_camera.translation(),
                axes_length=0.1,
                axes_radius=0.005,
            )
            frames.append(frame)

            data = data_parser.load_frame_data(img_idx)
            image = data[gui_frame_types.value] if gui_frame_types.value in data \
                    else np.ones_like(data["image"])
            if image.shape[-1] == 1:
                image = np.repeat(image, 3, -1)
            H, W = image.shape[:2]
            K = cam_info.K
            frustum = server.scene.add_camera_frustum(
                name=f"{img_name}/frustum",
                fov=2 * np.arctan2(H / 2, K[1, 1]),
                aspect=W / H,
                scale=0.15,
                color=color,
                image=image
            )
            attach_callback(frustum, frame)

    while True:
        if train_frames_flag:
            train_frames_flag = False
            update_frame("train", train_frames, train_indices[:gui_train_frames.value], (20,20,20))
        if test_frames_flag:
            test_frames_flag = False
            update_frame("test", test_frames, test_indices[:gui_test_frames.value], (255,128,0))
        time.sleep(1e-3)

if __name__ == "__main__":
    data_parser = tyro.cli(DataParser)
    main(data_parser)
