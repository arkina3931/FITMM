"""Model-local training events and sampling; the shared dataloader is unchanged."""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def cfg(config, key, default=None):
    value = config[key] if key in config else None
    return default if value is None else value


def _time_boundaries(times, fractions):
    times = np.asarray(times, dtype=np.float64)
    if times.size == 0 or not np.isfinite(times).all():
        raise ValueError("CESIRec requires finite, nonempty timestamps")
    cuts = np.unique(np.quantile(times, fractions, method="higher"))
    # A cut is the first time of the next environment; equal times stay together.
    cuts = cuts[(cuts > times.min()) & (cuts <= times.max())]
    if cuts.size == 0:
        raise ValueError("CESIRec requires at least two distinct time environments")
    return cuts


def interaction_graph(frame, uid, iid, n_users, n_items):
    users = torch.as_tensor(frame[uid].to_numpy(dtype=np.int64, copy=True))
    items = torch.as_tensor(frame[iid].to_numpy(dtype=np.int64, copy=True)) + n_users
    indices = torch.stack((torch.cat((users, items)), torch.cat((items, users))))
    graph = torch.sparse_coo_tensor(indices, torch.ones(indices.size(1)),
                                    (n_users + n_items, n_users + n_items)).coalesce()
    # Repeated events affect environment statistics, not binary graph edge weight.
    return torch.sparse_coo_tensor(graph.indices(), torch.ones_like(graph.values()),
                                   graph.shape).coalesce()


@dataclass
class EnvironmentBundle:
    events: pd.DataFrame
    boundaries: tuple
    interaction_graphs: tuple
    full_graph: torch.Tensor
    common_users: torch.Tensor
    common_items: torch.Tensor
    fingerprint: str
    requested_count: int

    @property
    def num_environments(self):
        return len(self.interaction_graphs)

    @property
    def sizes(self):
        return self.events.cesi_env_id.value_counts().sort_index().tolist()


def build_environment_bundle(frame, uid, iid, time_field, count, n_users, n_items):
    """Fit boundaries only to the supplied TRAIN frame; never read other splits."""
    if isinstance(count, bool) or int(count) != count or count < 2:
        raise ValueError("cesi_num_environments must be an integer >= 2")
    if time_field not in frame:
        raise ValueError("CESIRec missing timestamp column: " + str(time_field))
    events = frame.copy()
    if events.empty:
        raise ValueError("CESIRec training events are empty")
    for field, size in ((uid, n_users), (iid, n_items)):
        values = events[field].to_numpy()
        if not np.isfinite(values).all() or np.any(values != values.astype(np.int64)) or np.any(values < 0) or np.any(values >= size):
            raise ValueError("CESIRec invalid node IDs in " + field)
    if "cesi_row_id" not in events:
        events["cesi_row_id"] = np.arange(len(events), dtype=np.int64)
    if events.cesi_row_id.duplicated().any():
        raise ValueError("CESIRec event row IDs must be unique")
    times = events[time_field].to_numpy(dtype=np.float64)
    cuts = _time_boundaries(times, np.arange(1, int(count)) / int(count))
    events["cesi_env_id"] = np.searchsorted(cuts, times, side="right").astype(np.int64)
    groups = [events[events.cesi_env_id == e] for e in range(len(cuts) + 1)]
    if any(group.empty for group in groups):
        raise ValueError("CESIRec encountered an empty time environment")
    common_u = set.intersection(*(set(group[uid]) for group in groups))
    common_i = set.intersection(*(set(group[iid]) for group in groups))
    digest = hashlib.sha256()
    digest.update(str((uid, iid, time_field, count, n_users, n_items, tuple(cuts))).encode())
    digest.update(events.sort_values("cesi_row_id")[["cesi_row_id", uid, iid, time_field]].to_csv(index=False).encode())
    return EnvironmentBundle(events, tuple(float(x) for x in cuts),
                             tuple(interaction_graph(g, uid, iid, n_users, n_items) for g in groups),
                             interaction_graph(events, uid, iid, n_users, n_items),
                             torch.tensor(sorted(common_u), dtype=torch.long),
                             torch.tensor(sorted(common_i), dtype=torch.long), digest.hexdigest(), int(count))


def load_environment_bundle(config, dataloader):
    """Read train timestamps locally, without changing RecDataset's columns."""
    dataset = dataloader.dataset
    uid, iid = dataset.uid_field, dataset.iid_field
    time_field, split_field = config["TIME_FIELD"], config["inter_splitting_label"]
    if not time_field:
        raise ValueError("CESIRec requires a configured TIME_FIELD")
    path = Path(dataset.dataset_path) / config["inter_file_name"]
    frame = pd.read_csv(path, sep=config["field_separator"], usecols=[uid, iid, time_field, split_field])
    frame["cesi_row_id"] = np.arange(len(frame), dtype=np.int64)
    train = frame.loc[frame[split_field] == 0].copy()
    # Compare event multiplicities, not just edge sets. A repeated pair may
    # occur in different environments; its timestamp must remain event-local.
    expected = train.groupby([uid, iid]).size().sort_index()
    actual = dataset.df.groupby([uid, iid]).size().sort_index()
    if not expected.equals(actual):
        raise ValueError("CESIRec source training records do not match the supplied training dataloader")
    return build_environment_bundle(train, uid, iid, time_field,
                                    cfg(config, "cesi_num_environments", 3),
                                    dataset.user_num, dataset.item_num)


class EnvironmentSampler:
    """Model-owned balanced events and the existing training-negative sampler."""
    def __init__(self, bundle, dataloader):
        self.dataloader = dataloader
        self.uid, self.iid = dataloader.dataset.uid_field, dataloader.dataset.iid_field
        self.groups = tuple(bundle.events.loc[bundle.events.cesi_env_id == e]
                            for e in range(bundle.num_environments))
        self.updates = 0
        if any(len(history) >= dataloader.all_item_len for history in dataloader.history_items_per_u.values()):
            raise ValueError("CESIRec cannot sample negatives for a user who consumed every training item")

    def sample(self, batch_size, device):
        count = len(self.groups)
        # The legacy loader can emit a final batch smaller than the environment
        # count. The final model update still needs at least one event per group.
        base, extra = divmod(max(batch_size, count), count)
        offset = self.updates % count
        self.updates += 1
        frames = []
        for e, rows in enumerate(self.groups):
            size = base + int((e - offset) % count < extra)
            frames.append(rows.iloc[np.random.choice(len(rows), size=size, replace=True)])
        events = pd.concat(frames, ignore_index=True)
        users = torch.as_tensor(events[self.uid].to_numpy(copy=True), dtype=torch.long, device=device)
        positive = torch.as_tensor(events[self.iid].to_numpy(copy=True), dtype=torch.long, device=device)
        negative = self.dataloader._sample_neg_ids(events[self.uid]).to(device)
        environments = torch.as_tensor(events.cesi_env_id.to_numpy(copy=True), dtype=torch.long, device=device)
        return torch.stack((users, positive, negative, environments))
