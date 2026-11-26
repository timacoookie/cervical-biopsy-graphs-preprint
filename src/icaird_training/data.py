"""Map prepared slide-local graph and image arrays to the two study address orders."""
import hashlib
import json
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import pandas as pd
import torch

from icaird_data.dataset import require_stage
from icaird_data.identity import payload
from icaird_data.graph_binding import require_graph_binding

from .schema import CLASSES, TARGETS


def config(directory, name):
    return json.loads((Path(directory) / f"training_{name}.json").read_text())


@contextmanager
def new_directory(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Output already exists: {path}")
    with TemporaryDirectory(prefix=".building-", dir=path.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        yield stage
        stage.rename(path)


def checkpoint(path, model, **metadata):
    path = Path(path)
    tmp = path.with_name(f".{uuid4().hex}.pt")
    try:
        torch.save({"model": model.state_dict(), **metadata}, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def read_matrix(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def make_matrix(path, shape):
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def prep_identity(prepared, slides, *, verify_stages=("windows", "embeddings", "pairs", "graphs", "index")):
    receipts = {"index": require_stage(prepared, "index", verify="index" in verify_stages)}
    for row in slides.itertuples(index=False):
        folder = prepared / row.split / row.slide_id
        receipts[f"{row.split}/{row.slide_id}"] = [
            require_stage(folder, stage, verify=stage in verify_stages) for stage in ("windows", "embeddings", "pairs", "graphs")
        ]
    return identity(receipts)


def receipt(root, files=None):
    """Admit content once at stage entry. A subset limits reads to the consumed arrays."""
    record = json.loads((root / "ready.json").read_text())
    if record.get("schema") != "icaird-arrays-v2":
        raise ValueError(f"Missing scientific array hashes at {root}; regenerate this output.")
    if record["identity"] != identity([record["binding"], record["files"]]):
        raise ValueError(f"Invalid data binding at {root}")
    for name in record["files"] if files is None else files:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or name not in record["files"]:
            raise ValueError(f"Unexpected file in scientific array manifest at {root}: {name}")
        if payload(root / name) != record["files"][name]:
            raise ValueError(f"Published array or table changed at {root}: {name}")
    return record


def seal(root, binding):
    files = {str(p.relative_to(root)): payload(p) for p in sorted(root.rglob("*")) if p.is_file()}
    record = {"schema": "icaird-arrays-v2", "binding": binding, "files": files,
              "identity": identity([binding, files])}
    (root / "ready.json").write_text(json.dumps(record) + "\n")
    return record


def population_receipt(cache, *, graphs=False, encoder=None):
    members = ["p.parquet", "graph_order.npy"]
    if graphs:
        members += ["nodes.bin", "arcs.bin", "edge_attr.bin", "nodes_ptr.npy", "arcs_ptr.npy"]
    if encoder:
        members.append(encoder + ".npy")
    return receipt(cache, [f"{split}/{name}" for split in ("train", "valid") for name in members])



def row_digest(rows):
    digest = hashlib.sha256()
    for key in rows:
        digest.update((json.dumps(key, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
    return digest.hexdigest()


def roster(prepared):
    frame = pd.read_csv(prepared / "slides.csv", dtype=str, keep_default_na=False)
    if frame["slide_id"].duplicated().any():
        raise ValueError("Repeated slide in the official split index")
    return frame[frame["split"].isin(["train", "valid"]) & (frame["image_status"] == "INCLUDED")]


def graph_order(frame, expected):
    order = frame.sort_values(["wsi", "patch_id"]).index.to_numpy()
    keys = frame.iloc[order][["wsi", "patch_id"]].itertuples(index=False, name=None)
    if row_digest(keys) != expected:
        raise ValueError("Graph address order differs from the study.")
    return order


def cache_split(prepared, out, split, slides, expected, scaler):
    out.mkdir()
    frames, node_sizes, edge_sizes = [], [], []
    rows = 0
    images = {e: make_matrix(out / f"{e}.npy", (expected["windows"], 1024))
              for e in ("phikon", "uni")}
    with ExitStack() as handles:
        file = {key: handles.enter_context((out / f"{key}.bin").open("wb"))
                for key in ("nodes", "arcs", "edge_attr")}
        for slide in slides.itertuples(index=False):
            folder = prepared / split / slide.slide_id
            p = pd.read_parquet(folder / "p.parquet")
            if p.empty:
                continue
            s = pd.read_parquet(folder / "s.parquet", columns=["patch_id", "ordinal", "s_index"])
            idx = p["s_index"].to_numpy(dtype=np.int64)
            if (not np.array_equal(s["s_index"], np.arange(len(s))) or
                    np.any(np.diff(idx) <= 0) or idx[0] < 0 or idx[-1] >= len(s) or
                    not np.array_equal(p[["patch_id", "ordinal"]], s.iloc[idx][["patch_id", "ordinal"]]) or
                    not p["ordinal"].is_monotonic_increasing):
                raise ValueError("P windows must identify their original S rows in ordinal order")
            p_counts = p["N_pair"].to_numpy()
            p = p[["patch_id", "s_index", "ordinal", "local_label", *TARGETS]].copy()
            p.insert(0, "wsi", slide.slide_id)
            if not np.isfinite(p[list(TARGETS)].to_numpy(dtype=np.float64)).all():
                raise ValueError("Missing or nonfinite eligible-P morphology")
            frames.append(p)
            for encoder, matrix in images.items():
                all_features = read_matrix(folder / f"{encoder}.npy")
                if all_features.shape != (len(s), 1024) or all_features.dtype != np.float32:
                    raise ValueError("Expected an FP32 [S,1024] feature matrix for each encoder")
                features = all_features[idx]
                if not np.isfinite(features).all():
                    raise ValueError("Nonfinite encoder features")
                matrix[rows:rows + len(p)] = features
            with np.load(folder / "graph.npz", allow_pickle=False) as graph:
                n, e = graph["node_ptr"], graph["edge_ptr"]
                x, ij, edge = graph["features_raw"], graph["edge_index"], graph["edge_attr"]
                if (len(n) != len(p) + 1 or len(e) != len(n) or n[0] != 0 or e[0] != 0 or (np.diff(n) < 10).any() or (np.diff(e) < 0).any() or
                        x.shape != (n[-1], 3) or ij.shape != (2, e[-1]) or edge.shape != (e[-1], 1)):
                    raise ValueError("Graph offsets or array shapes differ from the P registry")
                if (not np.array_equal(np.diff(n), p_counts) or
                        np.any(ij < 0) or np.any(ij >= np.repeat(np.diff(n), np.diff(e)))):
                    raise ValueError("Graph node counts or local arc endpoints differ from the P registry")
                require_graph_binding(graph, p["patch_id"].to_numpy(), (n, e), x, ij, edge)
                z = ((x.astype(np.float64) - scaler["mean"]) / scaler["scale"]).astype(np.float32)
                if not np.isfinite(z).all() or not np.isfinite(edge).all():
                    raise ValueError("Nonfinite graph features")
                z.tofile(file["nodes"])
                ij.T.astype(np.int64).tofile(file["arcs"])
                edge.astype(np.float32).tofile(file["edge_attr"])
                node_sizes.extend(np.diff(n))
                edge_sizes.extend(np.diff(e))
            rows += len(p)
    for matrix in images.values():
        matrix.flush()
    frame = pd.concat(frames, ignore_index=True)
    counts = frame["local_label"].value_counts().reindex(CLASSES, fill_value=0).tolist()
    if (rows != expected["windows"] or frame.wsi.nunique() != expected["wsis"] or
            counts != expected["class_counts"] or frame.duplicated(["wsi", "patch_id"]).any() or
            row_digest(frame[["wsi","ordinal"]].itertuples(index=False, name=None)) != expected["ordered_uid_sha256"]):
        raise ValueError("Eligible cohort, local labels or canonical UID order differs from the reported study")
    order = graph_order(frame, expected["ordered_wsi_patch_sha256"])
    frame.to_parquet(out / "p.parquet", index=False)
    np.save(out / "graph_order.npy", order)
    for key, sizes in [("nodes", node_sizes), ("arcs", edge_sizes)]:
        np.save(out / f"{key}_ptr.npy", np.r_[0, np.cumsum(sizes, dtype=np.int64)])


def prepare(prepared, cache, configs):
    slides = roster(prepared)
    scaler = json.loads((configs / "data_scaler.json").read_text())
    if list(scaler["features"]) != ["nucleus_area", "nucleus_perimeter", "nucleus_roundness"]:
        raise ValueError("Expected canonical node feature order")
    upstream = prep_identity(prepared, slides)
    cohort = config(configs, "cohort")
    binding = {"prepared": upstream, "cohort": cohort, "scaler": scaler,
               "reader_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if cache.exists():
        if receipt(cache)["binding"] != binding:
            raise ValueError("Prepared inputs or cache reader changed. Choose a fresh cache directory.")
        return
    with new_directory(cache) as stage:
        for split, group in slides.groupby("split"):
            cache_split(prepared, stage / split, split, group.sort_values("slide_id"),
                        cohort[split], scaler)
        if prep_identity(prepared, slides, verify_stages=()) != upstream:
            raise ValueError("Prepared inputs changed during graph and feature assembly")
        seal(stage, binding)


class Population:
    def __init__(self, cache, split, admitted):
        self.identity = admitted["identity"]
        self.ordered_uid_sha256 = admitted["binding"]["cohort"][split]["ordered_uid_sha256"]
        self.root = cache / split
        self.table = pd.read_parquet(self.root / "p.parquet")
        self.y = np.array([CLASSES.index(v) for v in self.table.local_label], dtype=np.int64)
        self.wsi = pd.factorize(self.table.wsi, sort=True)[0]
        self.morph = self.table[list(TARGETS)].to_numpy(dtype=np.float64)
        self.order = read_matrix(self.root / "graph_order.npy")

    def graphs(self):
        return Graphs(self)


class Graphs:
    def __init__(self, pop):
        root, self.pop = pop.root, pop
        self.n, self.e = (read_matrix(root / f"{key}_ptr.npy") for key in ("nodes", "arcs"))
        self.x = np.memmap(root / "nodes.bin", mode="r", dtype=np.float32, shape=(self.n[-1], 3))
        self.ij = np.memmap(root / "arcs.bin", mode="r", dtype=np.int64, shape=(self.e[-1], 2))
        self.edge = np.memmap(root / "edge_attr.bin", mode="r", dtype=np.float32, shape=(self.e[-1], 1))
        self.density = pop.table.density_per_mm2.to_numpy(dtype=np.float64)

    def batch(self, rows, device):
        n = self.n[rows + 1] - self.n[rows]
        e = self.e[rows + 1] - self.e[rows]
        pn, pe = np.r_[0, n.cumsum()], np.r_[0, e.cumsum()]
        ni = np.repeat(self.n[rows] - pn[:-1], n) + np.arange(pn[-1])
        ei = np.repeat(self.e[rows] - pe[:-1], e) + np.arange(pe[-1])
        arcs = self.ij[ei] + np.repeat(pn[:-1], e)[:, None]
        values = dict(x=self.x[ni], edge_index=np.ascontiguousarray(arcs.T), edge_attr=self.edge[ei],
                      batch=np.repeat(np.arange(len(rows)), n), ptr=pn, density=self.density[rows],
                      y=self.pop.y[rows])
        return {k: torch.from_numpy(a).to(device) for k, a in values.items()}
