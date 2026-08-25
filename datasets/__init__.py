from typing import Optional, Literal, Union
from pathlib import Path
import json
from dataclasses import dataclass
from tqdm import tqdm
from sklearn.cluster import AgglomerativeClustering
from scipy.sparse import coo_matrix

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset
from models.feat_extractor import FeatureExtractor
from utils.image_utils import save_image
from utils.colmap_utils import read_cameras_binary, read_cameras_text, read_images_binary, read_images_text, read_points3d_binary, read_points3D_text
from utils.scene_utils import similarity_from_cameras, transform_cameras, transform_points, align_principle_axes

@dataclass
class Frame:
    origin_id: int
    camera_id: int
    name: str
    camtoworld: np.ndarray
    path_dict: dict[str, Optional[Path]]
    data_dict: dict[str, Optional[np.ndarray]]
    norm_dict: dict[str, Optional[tuple[float, float]]]

@dataclass
class Camera:
    origin_id: int
    height: int
    width: int
    K: np.ndarray
    mapx: Optional[np.ndarray]
    mapy: Optional[np.ndarray]
    roi_undist: Optional[tuple[int, int, int, int]]

def build_connectivity(height: int, width: int, connectivity_type: int, include_self: bool):
    N = height * width
    h_indices, w_indices = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
    h_indices = h_indices.reshape(-1)
    w_indices = w_indices.reshape(-1)

    if connectivity_type == 4:
        offsets = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    elif connectivity_type == 8:
        offsets = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
    else:
        raise ValueError("connectivity_type must be 4 or 8")
    if include_self:
        offsets.append((0, 0))
    offsets = np.array(offsets) # (n_offsets, 2)

    rows = []
    cols = []
    for dh, dw in offsets:
        nh_indices = h_indices + dh
        nw_indices = w_indices + dw
        valid = (nh_indices >= 0) & (nh_indices < height) & (nw_indices >= 0) & (nw_indices < width)
        src = h_indices[valid] * width + w_indices[valid]
        dst = nh_indices[valid] * width + nw_indices[valid]
        rows.append(src)
        cols.append(dst)
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    vals = np.ones(len(rows), dtype=int)

    connectivity = coo_matrix((vals, (rows, cols)), shape=(N, N), dtype=int)
    return connectivity

def hierarchical_clustering(features: np.ndarray, n_clusters: int, connectivity_type: int) -> np.ndarray:
    h, w, c = features.shape
    data = features.reshape(-1, c)
    # connectivity = grid_to_graph(h, w)
    # connectivity = kneighbors_graph(
    #     np.stack(np.meshgrid(np.arange(h), np.arange(w), indexing='ij'), axis=-1).reshape(-1, 2),
    #     connectivity_type, include_self=False
    # )
    connectivity = build_connectivity(h, w, connectivity_type=connectivity_type, include_self=False)
    model = AgglomerativeClustering(n_clusters=n_clusters, connectivity=connectivity, linkage="ward")
    label = np.array(model.fit_predict(data)).reshape(h, w)
    return label

def visualize_segmentation(image: np.ndarray, masks: list[np.ndarray], boarders: bool = True) -> np.ndarray:
    np.random.seed(0)
    if len(masks) == 0:
        return image

    sorted_masks = sorted(masks, key=lambda x: np.sum(x), reverse=True)
    mask = np.ones((*image.shape[:2], 4), dtype=np.float32)
    mask[:, :, 3] = 0
    for m in sorted_masks:
        color_mask = np.concatenate([np.random.random(3), [0.5]])
        mask[m] = color_mask
        if boarders:
            contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            # Try to smooth contours
            contours = [cv2.approxPolyDP(contour, epsilon=0.01, closed=True) for contour in contours]
            cv2.drawContours(mask, contours, -1, (0, 0, 1, 0.4), thickness=1)

    image = (1 - mask[..., -1:]) * image.copy() + mask[..., -1:] * mask[..., :-1]

    return image

def get_seed_superpixels(image: np.ndarray, num_superpixels: int) -> np.ndarray:
    new_image = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    new_image = cv2.cvtColor(new_image, cv2.COLOR_RGB2Lab)
    h, w, c = image.shape
    seeds = cv2.ximgproc.createSuperpixelSEEDS(
        image_width=w,
        image_height=h,
        image_channels=c,
        num_superpixels=num_superpixels,
        num_levels=4,
        prior=2,
        histogram_bins=5,
        double_step=False,
    )
    seeds.iterate(new_image, 10)
    label = seeds.getLabels()
    return label

class DataParser:
    def __init__(
        self,
        scene_path: str,
        scene_type: Literal["colmap"],
        extra_data: Optional[dict[str, str]] = None,
        downscale_factor: int = 1,
        llffhold: int = 8,
        preload_data: bool = True,
        undistortion: bool = True,
        normalization: bool = False,
        train_split_key: Literal["auto", "train", "clutter", "clean"] = "auto",
        test_split_key: Literal["auto", "test", "extra"] = "auto",
    ) -> None:
        self.scene_path = Path(scene_path)
        self.scene_type = scene_type
        self.extra_data = {} if extra_data is None else extra_data.copy()
        self.downscale_factor = downscale_factor
        self.llffhold = llffhold
        self.preload_data = preload_data
        self.undistortion = undistortion
        self.normalization = normalization
        self.train_split_key = train_split_key
        self.test_split_key = test_split_key

        # image-related data
        self.frames: dict[int, Frame]

        # camera-related data
        self.cameras: dict[int, Camera]

        # point-related data
        self.point_coords: Optional[np.ndarray]
        self.point_colors: Optional[np.ndarray]

        # split indices
        self.train_indices: list[int]
        self.test_indices: list[int]

        if self.scene_type != "colmap":
            raise ValueError(f"Unsupported scene type: {self.scene_type}")
        self._load_colmap()

        if self.undistortion:
            undistortion_count = 0
            for camera in self.cameras.values():
                if camera.roi_undist is not None:
                    undistortion_count += 1
            print(f"Undistortion is applied to {undistortion_count} cameras. ")
        else:
            print("Undistortion is not applied. ")
        print(f"Num of frames: total {len(self.frames)}, train {len(self.train_indices)}, test {len(self.test_indices)}")

        # Normalize the world space
        sorted_frame_ids = sorted(self.frames.keys())
        if self.normalization:
            camtoworlds = np.stack([self.frames[frame_id].camtoworld for frame_id in sorted_frame_ids], axis=0)
            T1 = similarity_from_cameras(camtoworlds)
            camtoworlds = transform_cameras(T1, camtoworlds)
            if self.point_coords is not None:
                self.point_coords = transform_points(T1, self.point_coords)

                T2 = align_principle_axes(self.point_coords)
                camtoworlds = transform_cameras(T2, camtoworlds)
                self.point_coords = transform_points(T2, self.point_coords)
                self.transform = T2 @ T1
            else:
                self.transform = T1
            for i, frame_id in enumerate(sorted_frame_ids):
                self.frames[frame_id].camtoworld = camtoworlds[i]
        else:
            self.transform = np.eye(4)

        # size of the scene measured by cameras
        camera_locations = np.stack([self.frames[frame_id].camtoworld[:3, 3] for frame_id in sorted_frame_ids], axis=0) # self.camtoworlds[:, :3, 3]
        self.camera_center: np.ndarray = np.mean(camera_locations, axis=0)
        self.camera_extent: float = 1.1 * np.max(
            np.linalg.norm(camera_locations - self.camera_center, axis=1)
        )

        # load all image data
        if self.preload_data:
            pbar = tqdm(self.train_indices + self.test_indices, desc="Loading data", ncols=100)
            for frame_id in pbar:
                self.frames[frame_id].data_dict = self.load_frame_data(frame_id=frame_id)
            pbar.close()

    def get_point_cloud(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        points = self.point_coords.copy()
        colors = self.point_colors.copy()
        opacities = np.ones_like(points[:, 0]) * 0.1

        return points, colors, opacities

    def load_frame_data(self, frame_id: int, data_keys: Union[list[str], str, None] = None) -> dict[str, np.ndarray | None]:
        frame_info = self.frames[frame_id]
        camera_info = self.cameras[frame_info.camera_id]
        if data_keys is None:
            data_keys = list(frame_info.data_dict.keys())
        elif isinstance(data_keys, str):
            data_keys = [data_keys]
        elif isinstance(data_keys, list):
            data_keys = data_keys
        else:
            raise ValueError(f"Invalid data_keys: {data_keys}")
        output = {}
        for data_key in data_keys:
            if data_key not in frame_info.data_dict:
                output[data_key] = None
                continue
            data = frame_info.data_dict[data_key]
            if data is not None:
                output[data_key] = data
                continue

            data_path = frame_info.path_dict[data_key]
            if data_path is None:
                output[data_key] = None
                continue
            elif data_path.suffix.lower() in ['.png', '.jpg', '.jpeg']:
                data = cv2.imread(str(data_path), cv2.IMREAD_UNCHANGED)
                data = data.reshape(*data.shape[:2], -1)
                if data.shape[-1] == 4:
                    data = cv2.cvtColor(data, cv2.COLOR_BGRA2RGBA)
                elif data.shape[-1] == 3:
                    data = cv2.cvtColor(data, cv2.COLOR_BGR2RGB)
                else:
                    assert data.shape[-1] == 1, f"error image shape: {data.shape}"
            elif data_path.suffix.lower() in ['.npy']:
                data = np.load(data_path)
            else:
                raise ValueError(f"Unsupported data type: {data_path}")
            # resize and undisort the data
            data = data.reshape(*data.shape[:2], -1)
            data_chunks = []
            chunk_size = 4
            interpolation = cv2.INTER_NEAREST if data_key[-4:].lower() == 'mask' else cv2.INTER_LINEAR
            for i in range(0, data.shape[-1], chunk_size):
                # seem to have some bugs when the channel number is huge (>500?)
                data_chunk = data[..., i : min(i + chunk_size, data.shape[-1])]
                if data_chunk.shape[0] != camera_info.height or data_chunk.shape[1] != camera_info.width:
                    data_chunk = cv2.resize(data_chunk, (camera_info.width, camera_info.height), interpolation=interpolation)
                    data_chunk = data_chunk.reshape(*data_chunk.shape[:2], -1)
                if self.undistortion and camera_info.roi_undist is not None:
                    data_chunk = cv2.remap(data_chunk, camera_info.mapx, camera_info.mapy, interpolation=interpolation)
                    x, y, w, h = camera_info.roi_undist
                    data_chunk = data_chunk[y : y + h, x : x + w]
                data_chunks.append(data_chunk.reshape(*data_chunk.shape[:2], -1))
            data = np.concatenate(data_chunks, axis=-1)

            if data_path.suffix.lower() in ['.png', '.jpg', '.jpeg']:
                data = data.astype(np.float32) / 255.
            if data_key == 'image' and data.shape[-1] < 4:
                # add alpha channel
                data = np.concatenate([data, np.ones_like(data[..., :1])], axis=-1)
            elif data_key[-5:].lower() == 'depth':
                data = data[..., :1] # (h, w, 1)
            else:
                pass

            if frame_info.norm_dict[data_key] is not None:
                scale, shift = frame_info.norm_dict[data_key]
                data = data * scale + shift
            output[data_key] = data
        return output

    def get_clusters(
        self,
        frame_indices: list[int],
        cluster_type: str,
        n_clusters: int,
        device: str,
        save_path: Optional[Path | str] = None,
    ) -> None:
        if cluster_type == 'seed':
            pass
        elif cluster_type == 'dift':
            from models.dift import SDFeaturizer
            feat_extractor = SDFeaturizer(device=device)
        else:
            feat_extractor = FeatureExtractor(model_type=cluster_type).eval().to(device)

        if save_path is not None:
            save_path = Path(save_path)
            data_path = save_path / "data"
            vis_path = save_path / "vis"
            data_path.mkdir(parents=True, exist_ok=True)
            vis_path.mkdir(parents=True, exist_ok=True)

        for frame_id in self.frames.keys():
            self.frames[frame_id].data_dict['instance_mask'] = None
            self.frames[frame_id].path_dict['instance_mask'] = None
            self.frames[frame_id].norm_dict['instance_mask'] = None

        with torch.no_grad():
            pbar = tqdm(frame_indices, desc="Clustering", ncols=100)
            for frame_id in pbar:
                image = self.load_frame_data(frame_id, 'image')['image'][..., :3]
                h, w = image.shape[:2]
                if cluster_type == 'seed':
                    label = get_seed_superpixels(image, n_clusters)
                elif cluster_type == 'dift':
                    img_tensor = torch.tensor(cv2.resize(image, (800, 800), interpolation=cv2.INTER_LINEAR), dtype=torch.float32, device=device)
                    img_tensor = (img_tensor.permute(2, 0, 1).unsqueeze(0).contiguous() - 0.5) * 2
                    feat, _ = feat_extractor.forward(
                        img_tensor=img_tensor, prompt='', ensemble_size=4, t = 261, up_ft_index=[1,]
                    )
                    feat = feat.clone().detach().permute(1, 2, 0).cpu().numpy()
                    label = hierarchical_clustering(feat, n_clusters=n_clusters, connectivity_type=8).astype(np.int32)
                else:
                    img_tensor = torch.tensor(image, dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0).contiguous()
                    feat = feat_extractor.forward(img_tensor)[-1].squeeze(0).permute(1, 2, 0).cpu().numpy()
                    label = hierarchical_clustering(feat, n_clusters=n_clusters, connectivity_type=8).astype(np.int32)

                if label.shape[0] != h or label.shape[1] != w:
                    label = cv2.resize(label, (w, h), interpolation=cv2.INTER_NEAREST)
                self.frames[frame_id].data_dict['instance_mask'] = label.reshape(h, w, 1)

                if save_path is not None:
                    vis = visualize_segmentation(image, [label == i for i in range(n_clusters)])
                    np.save(data_path / f"{self.frames[frame_id].name}.npy", label)
                    save_image(vis_path / f"{self.frames[frame_id].name}.png", vis)
            pbar.close()
        if cluster_type != 'seed':
            del feat_extractor
        torch.cuda.empty_cache()


    def load_split_data(self, split_path: Path) -> Optional[dict[str, list[int | str]]]:
        if not split_path.exists() and self.train_split_key == "auto" and self.test_split_key == "auto":
            return None
        with open(split_path) as fp:
            data_split = json.load(fp)

        if self.train_split_key == "auto":
            train_key = "train" if "train" in data_split else "clutter"
        else:
            train_key = self.train_split_key
        if self.test_split_key == "auto":
            test_key = "test" if "test" in data_split else "extra"
        else:
            test_key = self.test_split_key

        print(f"Using split keys: train='{train_key}', test='{test_key}'")
        return {
            "train": data_split[train_key],
            "test": data_split[test_key],
        }


    def _load_colmap(self) -> None:
        scene_path = self.scene_path / "dense"
        if not scene_path.exists():
            scene_path = self.scene_path
        sparse_path = scene_path / "sparse" / "0"
        if not sparse_path.exists():
            sparse_path = scene_path / "sparse"

        data_dirs = {
            'image': scene_path / "images",
            # 'invdepth': scene_path / "invdepths",
            # 'instance_mask': scene_path / "instance_mask",
            # 'mask': scene_path / "masks",
            # 'sam2_mask': scene_path / "sub2_sam2_mask",
        }
        for extra_key, extra_val in self.extra_data.items():
            data_dirs[extra_key] = scene_path / extra_val

        data_suffix = f'_{self.downscale_factor}' if self.downscale_factor > 1 else ''
        downscale_factor = self.downscale_factor
        for data_key, data_dir in data_dirs.items():
            new_data_dir = data_dir.parent / f'{data_dir.name}{data_suffix}'
            if new_data_dir.exists():
                data_dirs[data_key] = new_data_dir
                if data_key == 'image':
                    downscale_factor = 1
            print(f"{data_key}: {data_dirs[data_key]}")

        camdata = read_cameras_binary(sparse_path / "cameras.bin") if (sparse_path / "cameras.bin").exists() else read_cameras_text(sparse_path / "cameras.txt")
        imgdata = read_images_binary(sparse_path / "images.bin") if (sparse_path / "images.bin").exists() else read_images_text(sparse_path / "images.txt")
        ptsdata = read_points3d_binary(sparse_path / "points3D.bin") if (sparse_path / "points3D.bin").exists() else read_points3D_text(sparse_path / "points3D.txt")

        # build the new index for the images and cameras
        img_infos = {
            old_img_id: (new_img_id, img_info) for new_img_id, (old_img_id, img_info) in enumerate(
                sorted([(img_id, img_info) for img_id, img_info in imgdata.items()], key=lambda x: x[1].name)
            )
        }
        cam_infos = {
            old_cam_id: (new_cam_id, cam_info) for new_cam_id, (old_cam_id, cam_info) in enumerate(
                sorted([(cam_id, cam_info) for cam_id, cam_info in camdata.items()], key=lambda x: x[0])
            )
        }
        cam_resolutions: dict[int, tuple[int, int]] = {}
        self.frames: dict[int, Frame] = {}
        # load the image data
        for old_img_id, (new_img_id, img_info) in img_infos.items():
            new_cam_id = cam_infos[img_info.camera_id][0]
            img_stem = Path(img_info.name).stem
            path_dict, data_dict, norm_dict = {}, {}, {}
            for data_key, data_dir in data_dirs.items():
                data_paths = list(data_dir.glob(f"{img_stem}.*"))
                path_dict[data_key] = None if len(data_paths) == 0 else data_paths[0]
                data_dict[data_key] = None
                norm_dict[data_key] = None

            if new_cam_id not in cam_resolutions:
                height, width = cv2.imread(str(path_dict['image'])).shape[:2]
                if downscale_factor > 1:
                    height = height // downscale_factor
                    width = width // downscale_factor
                cam_resolutions[new_cam_id] = (height, width)

            R = img_info.qvec2rotmat().astype(np.float32)
            T = np.array(img_info.tvec).astype(np.float32)
            worldtocam = np.eye(4, dtype=np.float32)
            worldtocam[:3, :3] = R
            worldtocam[:3, -1] = T
            camtoworld = np.linalg.inv(worldtocam)

            self.frames[new_img_id] = Frame(
                origin_id=old_img_id,
                camera_id=new_cam_id,
                name=img_stem,
                camtoworld=camtoworld,
                path_dict=path_dict,
                data_dict=data_dict,
                norm_dict=norm_dict,
            )

        # load the camera data
        self.cameras: dict[int, Camera] = {}
        for old_cam_id, (new_cam_id, cam_info) in cam_infos.items():
            if cam_info.model == "SIMPLE_PINHOLE":
                fx, cx, cy = cam_info.params
                fy = fx
                distCoeffs = None
            elif cam_info.model == "PINHOLE":
                fx, fy, cx, cy = cam_info.params
                distCoeffs = None
            elif cam_info.model == "SIMPLE_RADIAL":
                fx, cx, cy, k1 = cam_info.params
                fy = fx
                distCoeffs = np.array([k1, 0, 0, 0], dtype=np.float32)
            elif cam_info.model == "RADIAL":
                fx, cx, cy, k1, k2 = cam_info.params
                fy = fx
                distCoeffs = np.array([k1, k2, 0, 0], dtype=np.float32)
            elif cam_info.model == "OPENCV":
                fx, fy, cx, cy, k1, k2, p1, p2 = cam_info.params
                distCoeffs = np.array([k1, k2, p1, p2], dtype=np.float32)
            else:
                raise ValueError(f"Camera model {cam_info.model} is not supported. ")
            height, width = cam_resolutions[new_cam_id]
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
            K[0] *= width / cam_info.width
            K[1] *= height / cam_info.height
            if self.undistortion and distCoeffs is not None:
                K_undist, roi_undist = cv2.getOptimalNewCameraMatrix(K, distCoeffs, (width, height), 0)
                # https://docs.opencv.org/3.4/d9/d0c/group__calib3d.html#ga7a6c4e032c97f03ba747966e6ad862b1
                # all the pixels in the undistorted image are valid
                roi_undist = (0, 0, width, height)
                mapx, mapy = cv2.initUndistortRectifyMap(K, distCoeffs, None, K_undist, (width, height), cv2.CV_32FC1)
            else:
                K_undist, roi_undist, mapx, mapy = K, None, None, None

            self.cameras[new_cam_id] = Camera(
                origin_id=old_cam_id,
                height=height,
                width=width,
                K=K_undist,
                mapx=mapx,
                mapy=mapy,
                roi_undist=roi_undist
            )

        # reload the norm data
        for frame_id, frame_info in self.frames.items():
            cam_info = self.cameras[frame_info.camera_id]
            if frame_info.path_dict.get('invdepth') is not None:
                pts_world = np.array([
                    ptsdata[pts_id].xyz for pts_id in imgdata[frame_info.origin_id].point3D_ids if pts_id >= 0
                ], dtype=np.float32)
                worldtocam = np.linalg.inv(frame_info.camtoworld)
                pts_cam = pts_world @ worldtocam[:3, :3].T + worldtocam[:3, 3]
                pts_img = pts_cam @ cam_info.K.T
                pts_depth = pts_img[:, 2]
                pts_img = pts_img[:, :2] / pts_img[:, 2:]
                valid = (pts_img[:, 0] >= 0) & (pts_img[:, 0] < cam_info.width) & \
                        (pts_img[:, 1] >= 0) & (pts_img[:, 1] < cam_info.height) & \
                        (pts_depth > 0)
                pts_img = pts_img[valid]
                pts_depth = pts_depth[valid]

                invdepth = self.load_frame_data(frame_id, 'invdepth')['invdepth'][..., 0] # (h, w,)
                ## Median / dev
                inv_mono_depth = cv2.remap(invdepth, pts_img[:, 0], pts_img[:, 1], interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[..., 0]
                t_mono = np.median(inv_mono_depth)
                s_mono = np.mean(np.abs(inv_mono_depth - t_mono))

                inv_colmap_depth = 1 / (pts_depth + np.finfo(pts_depth.dtype).eps)
                t_colmap = np.median(inv_colmap_depth)
                s_colmap = np.mean(np.abs(inv_colmap_depth - t_colmap))

                scale = s_colmap / s_mono
                shift = t_colmap - t_mono * scale
                frame_info.norm_dict['invdepth'] = (scale, shift)

        # split the data into train and test
        split_dict = self.load_split_data(self.scene_path / "split.json")
        self.train_indices = []
        self.test_indices = []
        for img_id, frame in self.frames.items():
            if split_dict is not None:
                if frame.name in split_dict["train"]:
                    self.train_indices.append(img_id)
                elif frame.name in split_dict["test"]:
                    self.test_indices.append(img_id)
            else:
                if self.llffhold <= 0 or img_id % self.llffhold != 0:
                    self.train_indices.append(img_id)
                else:
                    self.test_indices.append(img_id)

        # load the point data
        xyz, rgb = [], []
        for pts_id, pts_info in ptsdata.items():
            xyz.append(pts_info.xyz)
            rgb.append(pts_info.rgb)
        self.point_coords = np.stack(xyz, axis=0).astype(np.float32)
        self.point_colors = np.stack(rgb, axis=0).astype(np.float32) / 255

class SceneDataset(Dataset):
    def __init__(
        self,
        parser: DataParser,
        indices: list[int],
        patch_size: int = -1,
    ) -> None:
        super().__init__()
        self.parser = parser
        self.indices = indices.copy()
        self.patch_size = patch_size

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        frame_id = self.indices[index]
        frame_info = self.parser.frames[frame_id]
        camera_info = self.parser.cameras[frame_info.camera_id]

        h_start, w_start = 0, 0
        h_end, w_end = camera_info.height, camera_info.width
        patch_size_x = w_end - w_start
        patch_size_y = h_end - h_start
        if self.patch_size > 0:
            patch_size_x = min(self.patch_size, patch_size_x)
            patch_size_y = min(self.patch_size, patch_size_y)
        start_x = torch.randint(w_start, w_end - patch_size_x + 1, (1, )).item()
        start_y = torch.randint(h_start, h_end - patch_size_y + 1, (1, )).item()
        end_x = start_x + patch_size_x
        end_y = start_y + patch_size_y

        image_data = self.parser.load_frame_data(frame_id)
        output: dict[str, Tensor] = {
            k: torch.tensor(v[start_y:end_y, start_x:end_x]).permute(2, 0, 1).contiguous()
            for k, v in image_data.items() if v is not None
        }
        K = camera_info.K.copy()
        K[0, 2] -= start_x
        K[1, 2] -= start_y
        output["K"] = torch.tensor(K, dtype=torch.float32)
        output["camtoworld"] = torch.tensor(frame_info.camtoworld, dtype=torch.float32)
        output["img_idx"] = torch.tensor(frame_id, dtype=torch.int32)

        return output
