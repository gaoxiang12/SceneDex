"""Unified RGB-D dataset loaders (ARKitScenes, MuSHRoom, Redwood, Replica, TUM RGB-D, etc.)."""

from .arkitscenes import ARKitScenesDataset
from .base import BaseRGBDDataset, CameraIntrinsics, RGBDFrame
from .mushroom import MUSHROOM_ROOMS, MuSHRoomDataset
from .redwood import REDWOOD_SCENE_NAMES, RedwoodDataset
from .replica import REPLICA_ROOMS, ReplicaDataset
from .tum_rgbd import TUMRGBDDataset

__all__ = [
    "ARKitScenesDataset",
    "BaseRGBDDataset",
    "CameraIntrinsics",
    "MUSHROOM_ROOMS",
    "MuSHRoomDataset",
    "REDWOOD_SCENE_NAMES",
    "RedwoodDataset",
    "REPLICA_ROOMS",
    "ReplicaDataset",
    "RGBDFrame",
    "TUMRGBDDataset",
]
