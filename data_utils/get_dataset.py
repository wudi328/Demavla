from data_utils.lerobot_dataset import LeRobotDatasetMetadata, LeRobotDataset, MultiLeRobotDataset

IMAGENET_STATS = {
    "mean": [[[0.485]], [[0.456]], [[0.406]]],  # (c,1,1)
    "std": [[[0.229]], [[0.224]], [[0.225]]],  # (c,1,1)
}

OBS_STR = "observation"
OBS_PREFIX = OBS_STR + "."
ACTION = "action"
REWARD = "next.reward"
ACTION_ENDPOSE_6D = "endpose_action_6d"

def resolve_delta_timestamps(
    cfg, ds_meta: LeRobotDatasetMetadata
) -> dict[str, list] | None:
    """Resolves delta_timestamps by reading from the 'delta_indices' properties of the PreTrainedConfig.

    Args:
        cfg (PreTrainedConfig): The PreTrainedConfig to read delta_indices from.
        ds_meta (LeRobotDatasetMetadata): The dataset from which features and fps are used to build
            delta_timestamps against.

    Returns:
        dict[str, list] | None: A dictionary of delta_timestamps, e.g.:
            {
                "observation.state": [-0.04, -0.02, 0]
                "observation.action": [-0.02, 0, 0.02]
            }
            returns `None` if the resulting dict is empty.
    """
    # action_delta_indices = None
    # if cfg["type"] == "pi0" or cfg["type"] == "act":
    
    action_delta_indices = list(range(cfg["chunk_size"]))
    
    delta_timestamps = {}
    for key in ds_meta.features:
    #     if key == REWARD and cfg["reward_delta_indices"] is not None:
    #         delta_timestamps[key] = [i / ds_meta.fps for i in cfg["reward_delta_indices"]]
        if key == ACTION and action_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in action_delta_indices]
        if key == ACTION_ENDPOSE_6D and action_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in action_delta_indices]
        # if key.startswith(OBS_PREFIX) and cfg["observation_delta_indices"] is not None:
        #     delta_timestamps[key] = [i / ds_meta.fps for i in cfg["observation_delta_indices"]]

    if len(delta_timestamps) == 0:
        delta_timestamps = None

    return delta_timestamps

def make_dataset(cfg) -> LeRobotDataset | MultiLeRobotDataset:
    """Handles the logic of setting up delta timestamps and image transforms before creating a dataset.

    Args:
        cfg (TrainPipelineConfig): A TrainPipelineConfig config which contains a DatasetConfig and a PreTrainedConfig.

    Raises:
        NotImplementedError: The MultiLeRobotDataset is currently deactivated.

    Returns:
        LeRobotDataset | MultiLeRobotDataset
    """

    if not isinstance(cfg["dataset"]["root"], list):
        
        ds_meta = LeRobotDatasetMetadata(root=cfg["dataset"]["root"])
        delta_timestamps = resolve_delta_timestamps(cfg["policy"], ds_meta)
        
        dataset = LeRobotDataset(
            root=cfg["dataset"]["root"],
            episodes=cfg["dataset"]["episodes"],
            delta_timestamps=delta_timestamps,
            image_transforms=None,
            revision=None,
            video_backend=cfg["dataset"]["video_backend"],
        )
    else:

        delta_timestamps = {}
        for i in range(len(cfg["dataset"]["root"])):
            
            ds_meta = LeRobotDatasetMetadata(root=cfg["dataset"]["root"][i])
            delta_timestamps[cfg["dataset"]["root"][i]] = resolve_delta_timestamps(cfg["policy"], ds_meta)

        dataset = MultiLeRobotDataset(
                                      root=cfg["dataset"]["root"],
                                      episodes=cfg["dataset"]["episodes"],
                                      delta_timestamps=delta_timestamps,
                                      image_transforms=None,
                                      video_backend=cfg["dataset"]["video_backend"],
                                      training_stage=cfg["dataset"]["training_stage"],
                                      global_stats_json=cfg["dataset"]["global_stats_json"],
                                      normalize_mode=cfg["dataset"]["normalize_mode"]
                                      )

    return dataset
