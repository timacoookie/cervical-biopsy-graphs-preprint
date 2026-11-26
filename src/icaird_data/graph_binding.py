"""Bind each P window to its ordered HALO rows and final directed edges."""
import hashlib

import numpy as np


def graph_digest(patch_id, uid_prefix, ordinals, features, edges, attributes):
    digest = hashlib.sha256()
    for name in (patch_id, uid_prefix):
        key = str(name).encode("utf-8")
        digest.update(len(key).to_bytes(8, "little"))
        digest.update(key)
    for array, dtype in ((ordinals, "<u8"), (features, "<f8"),
                         (edges, "<i8"), (attributes, "<f4")):
        data = np.ascontiguousarray(array, dtype=dtype)
        digest.update(np.array([data.ndim, *data.shape], dtype="<u8").tobytes())
        digest.update(data.tobytes())
    return digest.hexdigest()


def require_graph_binding(graph, patch_ids, pointers, features, edges, attributes):
    required = {"patch_id", "node_ordinal", "node_uid_prefix", "graph_sha256"}
    if not required.issubset(graph.files):
        raise ValueError("Missing graph window/UID/content binding. Regenerate graphs from P and nodes.parquet.")
    node_ptr, edge_ptr = pointers
    keys = graph["patch_id"]
    ordinals = graph["node_ordinal"]
    signatures = graph["graph_sha256"]
    prefix = str(graph["node_uid_prefix"].item())
    if (not np.array_equal(keys, patch_ids) or ordinals.shape != (len(features),)
            or signatures.shape != keys.shape or (len(keys) and len(prefix) != 64)):
        raise ValueError("Graph identities or node ordinals differ from the ordered P rows")
    for i, patch in enumerate(keys):
        n = slice(node_ptr[i], node_ptr[i + 1])
        e = slice(edge_ptr[i], edge_ptr[i + 1])
        current = graph_digest(patch, prefix, ordinals[n], features[n], edges[:, e], attributes[e])
        if current != signatures[i]:
            raise ValueError(f"Graph contents do not match the ordered window: {patch}")
