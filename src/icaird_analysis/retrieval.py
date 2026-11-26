from collections import defaultdict
import numpy as np
from .statistics import bootstrap_weights, interval
from .io import digest as _digest

REPRESENTATIONS = tuple(f"{encoder}/{variant}" for encoder in ("phikon", "uni")
                        for variant in ("M1", "M4-GINE-L0.3", "M4-TC-L0.3"))


def _requested_rows(value, name):
    """None/auto chooses a measured-memory working block, never a data limit."""
    if value is None or value == "auto":
        return None
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer, null or 'auto'")
    return value


def _search_device(value):
    value = "cpu" if value is None else str(value)
    if value == "cpu":
        return "cpu"
    import torch

    if value == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if not value.startswith("cuda") or not torch.cuda.is_available():
        raise ValueError(f"Requested retrieval device is unavailable: {value}")
    device = torch.device(value)
    return str(device if device.index is not None else torch.device("cuda:0"))



def _working_budget(device, reserve_fraction=0.30):
    """Reuse the project's MemAvailable/cgroup accounting; reserve live headroom."""
    from .memory import host_available_bytes

    if not 0 < reserve_fraction < 1:
        raise ValueError("memory_reserve_fraction must be between zero and one")
    available = host_available_bytes()
    if device != "cpu":
        import torch

        free, _ = torch.cuda.mem_get_info(torch.device(device))
        available = min(available, int(free))
    budget = int(available * (1 - reserve_fraction))
    if budget <= 0:
        raise MemoryError("No measured retrieval working memory is available")
    return budget


def _search_blocks(runtime, n_queries, n_catalog, dimension, device, n_donors=0):
    """Bound normalized copies and score/reduction workspaces, not cohort size."""
    catalog = _requested_rows(runtime.get("chunk_rows"), "chunk_rows")
    query = _requested_rows(runtime.get("query_chunk_rows"), "query_chunk_rows")
    budget = _working_budget(device, float(runtime.get("memory_reserve_fraction", .30)))
    # FP64 queries persist on device; scores/best donors persist on the host.
    budget -= n_queries * (dimension * (24 if device != "cpu" else 16) + n_donors * 16)
    if budget <= 0:
        raise MemoryError("Live memory cannot hold normalized retrieval queries")
    # 24*D accounts for normalization temporaries and a possible device copy;
    # 16*Q accounts for similarities and per-donor reduction copies.
    if query is None:
        query = min(max(1, n_queries), max(1, int((budget / 32) ** .5)))
        if catalog is not None:
            query = min(query, max(1, (budget // min(catalog, max(1, n_catalog))
                                      - 24 * dimension) // 16))
    query = min(query, max(1, n_queries))
    if catalog is None:
        catalog = max(1, budget // (24 * dimension + 16 * query))
    catalog = min(catalog, max(1, n_catalog))
    estimate = catalog * (24 * dimension + 16 * query)
    if estimate > budget:
        raise MemoryError("Requested retrieval blocks exceed measured memory; use auto or smaller overrides")
    return catalog, query


def select_queries(rows, seed=20261114, maximum=20):
    groups = defaultdict(list)
    seen = set()
    for index, row in enumerate(rows):
        key = (str(row["wsi"]), str(row["patch_id"]))
        if key in seen:
            raise ValueError("Duplicate WSI/patch ID")
        seen.add(key)
        groups[(str(row["wsi"]), str(row["local_class"]))].append(index)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 1])))
    selected = []
    for key in sorted(groups):
        candidates = sorted(groups[key], key=lambda i: str(rows[i]["patch_id"]))
        selected.extend(sorted(rng.choice(candidates, min(maximum, len(candidates)),
                                          replace=False).tolist()))
    return np.asarray(selected, dtype=np.int64)


def frozen_queries(valid_rows, indices, reference):
    result = [{**valid_rows[i], "query_row":int(i)} for i in indices]
    keys = [[q["query_row"],q["wsi"],q["patch_id"],q["local_class"]] for q in result]
    if (len(result) != reference["queries"] or len({k[1] for k in keys}) != reference["slides"]
            or _digest(keys) != reference["ordered_keys_sha256"]):
        raise ValueError("Selected VALID window keys differ from the frozen retrieval query list")
    return result


def _validate_split(rows_by_split):
    for split, rows in rows_by_split.items():
        keys = [(r["wsi"], str(r["patch_id"])) for r in rows]
        if len(set(keys)) != len(keys) or not keys:
            raise ValueError(f"Empty or duplicate retrieval IDs in {split}")
    if ({r["wsi"] for r in rows_by_split["train"]}
            & {r["wsi"] for r in rows_by_split["valid"]}):
        raise ValueError("TRAIN/VALID WSI overlap")


def normalized(values):
    values = np.array(values, dtype=np.float64, copy=True)
    if values.ndim != 2:
        raise ValueError("Retrieval embeddings must be a two-dimensional matrix")
    norms = np.linalg.norm(values, axis=1)
    if not np.isfinite(values).all() or not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Nonfinite or zero embedding; do not silently change the common catalog")
    values /= norms[:, None]
    return values


def catalog_plan(catalog_rows, category, chunk_rows):
    wsis = sorted({str(r["wsi"]) for r in catalog_rows if r["local_class"] == category})
    columns = {wsi: i for i, wsi in enumerate(wsis)}
    blocks = []
    for start in range(0, len(catalog_rows), chunk_rows):
        end = min(len(catalog_rows), start + chunk_rows)
        groups = defaultdict(list)
        for index in range(start, end):
            row = catalog_rows[index]
            if row["local_class"] == category:
                groups[columns[str(row["wsi"])]].append(index - start)
        blocks.append((start, end, {column: np.asarray(sorted(indices,
            key=lambda i: str(catalog_rows[start + i]["patch_id"])), dtype=np.int64)
            for column, indices in groups.items()}))
    return wsis, blocks


def exact_neighbors(queries, catalog, catalog_rows, category, *, k=5, chunk_rows=8192,
                    query_chunk_rows=None, device="cpu", plan=None):
    """Best window in every donor WSI, then top k distinct WSI; exact ties stable."""
    if chunk_rows < 1 or k < 1:
        raise ValueError("Positive retrieval chunk/k required")
    q = normalized(queries)
    if catalog.ndim != 2 or catalog.shape != (len(catalog_rows), q.shape[1]):
        raise ValueError("Catalog feature dimensions / row count differ")
    query_chunk_rows = _requested_rows(query_chunk_rows, "query_chunk_rows") or max(1, len(q))
    device = _search_device(device)
    if device != "cpu":
        import torch

        q_device = torch.from_numpy(q).to(device)
    wsis, blocks = catalog_plan(catalog_rows, category, chunk_rows) if plan is None else plan
    scores = np.full((len(q), len(wsis)), -np.inf)
    best = np.full((len(q), len(wsis)), -1, dtype=np.int64)
    for start, end, groups in blocks:
        if not groups:
            continue
        # Read a contiguous mmap range before in-memory category/donor slicing.
        block = normalized(catalog[start:end])
        if device != "cpu":
            block_device = torch.from_numpy(block).to(device)
            group_device = {column: torch.from_numpy(indices).to(device)
                            for column, indices in groups.items()}
        # The catalog is the outer loop: each block is read/normalized once,
        # regardless of the number of query batches. No Q x full-catalog array.
        for begin in range(0, len(q), query_chunk_rows):
            stop = min(begin + query_chunk_rows, len(q))
            similarity = (q[begin:stop] @ block.T if device == "cpu"
                          else q_device[begin:stop] @ block_device.T)
            for column, indices in groups.items():
                if device == "cpu":
                    group_scores = similarity[:, indices]
                    local = group_scores.argmax(axis=1)
                    values = group_scores[np.arange(stop - begin), local]
                else:
                    group_scores = similarity.index_select(1, group_device[column])
                    values_device, local_device = group_scores.max(dim=1)
                    values, local = values_device.cpu().numpy(), local_device.cpu().numpy()
                candidates = start + indices[local]
                old_scores, old_best = scores[begin:stop, column], best[begin:stop, column]
                tied = values == old_scores
                # Lexical patch tie breaking is needed only at an actual tie.
                earlier = np.zeros(stop - begin, dtype=bool)
                for index in np.flatnonzero(tied):
                    old, new = old_best[index], candidates[index]
                    earlier[index] = old < 0 or str(catalog_rows[new]["patch_id"]) < str(catalog_rows[old]["patch_id"])
                improved = (values > old_scores) | (tied & earlier)
                old_best[improved], old_scores[improved] = candidates[improved], values[improved]
                del group_scores
            del similarity
        if device != "cpu":
            del block_device, group_device
    actual = min(k, len(wsis))
    order = np.argsort(-scores, axis=1, kind="stable")[:, :actual]
    return (np.take_along_axis(best, order, axis=1),
            np.take_along_axis(scores, order, axis=1))


def random_neighbors(catalog_rows, query_rows, *, k=5, repeats=20, seed=20261114):
    grouped = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(catalog_rows):
        grouped[row["local_class"]][row["wsi"]].append(i)
    for groups in grouped.values():
        for wsi, indices in groups.items():
            groups[wsi] = np.asarray(sorted(indices,
                key=lambda j: str(catalog_rows[j]["patch_id"])), dtype=np.int64)
    result = []
    for row in query_rows:
        # Query identity rather than iteration order drives its independent stream.
        token = int(_digest([str(row["wsi"]), str(row["patch_id"])])[:16], 16)
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 2, token])))
        groups = grouped[row["local_class"]]
        donors = sorted(groups)
        count = min(k, len(donors))
        draws = []
        for _ in range(repeats):
            chosen = rng.choice(len(donors), count, replace=False)
            draws.append([int(rng.choice(groups[donors[i]])) for i in chosen])
        result.append(np.asarray(draws, dtype=np.int64).reshape(repeats, count))
    return result


def descriptor_distance(query, neighbors, scale, targets):
    """Neighbor mean, then within-family mean, then equal families (no imputation)."""
    if len(neighbors) == 0:
        return np.full(15, np.nan), {family: np.nan for family in
                                   dict.fromkeys(t["family"] for t in targets)}, np.nan
    if len(query) != 15 or neighbors.shape[1] != 15:
        raise ValueError("Expected the original 15 targets")
    if not np.isfinite(query).all() or not np.isfinite(neighbors).all():
        raise ValueError("Native complete-target contract violated")
    difference = np.abs(neighbors - query).mean(axis=0) / np.asarray(scale)
    families = {family: float(np.mean([difference[i] for i, target in enumerate(targets)
                                     if target["family"] == family]))
                for family in dict.fromkeys(target["family"] for target in targets)}
    return difference, families, float(np.mean(list(families.values())))


def weighted_summary(values, rows, classes, multiplicity=None):
    """Query -> WSI/category -> WSI within category -> equal fixed categories."""
    values = np.asarray(values, dtype=np.float64)
    cells = defaultdict(list)
    for index, row in enumerate(rows):
        cells[(row["wsi"], row["local_class"])].append(index)
    categories = []
    for category in classes:
        numerator = np.zeros(values.shape[1:], dtype=np.float64)
        denominator = 0
        for (wsi, local), indices in cells.items():
            if local != category:
                continue
            weight = 1 if multiplicity is None else multiplicity.get(wsi, 0)
            if not weight:
                continue
            point = values[indices].mean(axis=0)
            if not np.isfinite(point).all():
                continue
            numerator += weight * point
            denominator += weight
        if not denominator:
            return np.full(values.shape[1:], np.nan)
        categories.append(numerator / denominator)
    return np.mean(categories, axis=0)


def cluster_bootstrap(values, rows, classes, *, replicates=5000, seed=20261114):
    cells = defaultdict(list)
    for index, row in enumerate(rows):
        cells[(row["wsi"], row["local_class"])].append(index)
    cell_rows = [rows[indices[0]] for indices in cells.values()]
    cell_values = np.asarray([np.mean(values[indices], axis=0) for indices in cells.values()])
    cluster_ids = ["patient:" + row["patient_id"] if row.get("patient_id")
                   else "wsi:" + row["wsi"] for row in cell_rows]
    clusters = len(set(cluster_ids))
    point = weighted_summary(values, rows, classes)
    draws = np.full((replicates, *point.shape), np.nan)
    if clusters < 2:
        return point, draws, clusters
    categories = {category: np.asarray([i for i, r in enumerate(cell_rows)
                                       if r["local_class"] == category], dtype=np.int64)
                  for category in classes}
    eligible = np.isfinite(cell_values).all(axis=tuple(range(1, cell_values.ndim)))
    for b, weights in enumerate(bootstrap_weights(cluster_ids, repeats=replicates, seed=seed)):
        means = []
        for indices in categories.values():
            active = indices[eligible[indices]]
            denominator = weights[active].sum()
            if not denominator:
                break
            shape = (-1, *([1] * (cell_values.ndim - 1)))
            means.append((cell_values[active] * weights[active].reshape(shape)).sum(axis=0)
                         / denominator)
        if len(means) == len(classes):
            draws[b] = np.mean(means, axis=0)
    return point, draws, clusters


def _interval(draws, clusters):
    result = interval(draws, n_clusters=clusters)
    return {**result, "undefined": result["requested"] - result["defined"],
            "clusters": clusters}


def neighbor_rows(query_rows, catalog, random, all_selections):
    for qi in range(len(query_rows)):
        choices = [("random", repeat, indices, None) for repeat, indices in enumerate(random[qi])]
        choices.extend((name, "", selections[qi]["indices"], selections[qi]["cosine"])
                       for name, selections in all_selections.items())
        for name, repeat, indices, cosine in choices:
            for rank, index in enumerate(indices):
                yield {"query_row": query_rows[qi]["query_row"], "representation": name,
                    "repeat": repeat, "rank": rank + 1, "donor_row": int(index),
                    "donor_wsi": catalog[index]["wsi"],
                    "donor_patch_id": catalog[index]["patch_id"],
                    "cosine": "" if cosine is None else cosine[rank]}


def run(config, output):
    from .cohort import development, development_binding, features as read_features
    from .probe_math import fit_scaler
    from .io import read_json, write_csv, write_json

    population, reps = development_binding(config, REPRESENTATIONS)
    write_json(output/"inputs.json",{"population":population,"representations":reps})
    data = development(config)
    rows = {s: [dict(wsi=w, patch_id=p, local_class=c) for w,p,c in
                zip(d["wsi"],d["patch"],d["classes"],strict=True)] for s,d in data.items()}
    _validate_split(rows)
    qids = select_queries(rows["valid"])
    ref = read_json(config["analysis_reference"])["query_selection"]
    query_rows = frozen_queries(rows["valid"], qids, ref)
    targets = config["targets"]
    y = {s:d["y"] for s,d in data.items()}
    scale = np.asarray(fit_scaler(y["train"])["scale"])
    write_csv(output / "queries.csv", query_rows)
    write_csv(output / "catalog.csv", rows["train"])
    random = random_neighbors(rows["train"], query_rows)
    methods = [*REPRESENTATIONS, "random"]
    families = list(dict.fromkeys(t["family"] for t in targets))
    scores = np.full((len(query_rows), len(methods), 1 + len(families)), np.nan)
    per_target = np.full((len(query_rows), len(methods), 15), np.nan)
    for qi, (query, draws) in enumerate(zip(query_rows, random, strict=True)):
        measures = [descriptor_distance(y["valid"][qids[qi]], y["train"][indices], scale, targets)
                    for indices in draws]
        per_target[qi, -1] = np.mean([v[0] for v in measures], axis=0)
        scores[qi, -1] = np.mean([[v[2], *v[1].values()] for v in measures], axis=0)
    runtime = config.get("retrieval_runtime", {})
    search_device = _search_device(runtime.get("search_device", "auto"))
    query_by_class = {c: np.asarray([i for i, r in enumerate(query_rows) if r["local_class"] == c], dtype=np.int64)
                      for c in config["classes"]}
    chunk, query_chunk = _search_blocks(runtime, max(map(len, query_by_class.values())),
        len(rows["train"]), 1024, search_device, len({row["wsi"] for row in rows["train"]}))
    plans = {c: catalog_plan(rows["train"], c, chunk) for c in config["classes"]}
    all_selections = {}
    for mi, name in enumerate(REPRESENTATIONS):
        features = {s:read_features(config,data,name,s) for s in data}
        selections = [None] * len(query_rows)
        for category, positions in query_by_class.items():
            if not len(positions):
                continue
            indices, similarities = exact_neighbors(features["valid"][qids[positions]],
                features["train"], rows["train"], category, chunk_rows=chunk,
                query_chunk_rows=query_chunk, device=search_device, plan=plans[category])
            for local, qi in enumerate(positions):
                selections[qi] = {"indices": indices[local].tolist(),
                                  "cosine": similarities[local].tolist()}
            print(f"retrieval {name} {category} {len(positions)}/{len(positions)}", flush=True)
        if len(selections) != len(query_rows):
            raise ValueError("Cached neighbors do not cover all fixed queries")
        all_selections[name] = selections
        for qi, selection in enumerate(selections):
            indices = np.asarray(selection["indices"], dtype=np.int64)
            cosine = np.asarray(selection["cosine"], dtype=np.float64)
            if (indices.ndim != 1 or len(indices) != random[qi].shape[1]
                    or cosine.shape != indices.shape or not np.isfinite(cosine).all()
                    or np.any(indices < 0) or np.any(indices >= len(rows["train"]))):
                raise ValueError("Model/random actual k differs")
            donors = [rows["train"][index] for index in indices]
            if (len({r["wsi"] for r in donors}) != len(donors)
                    or any(r["local_class"] != query_rows[qi]["local_class"] for r in donors)):
                raise ValueError("Cached neighbors violate unique WSI / category contract")
            distances, grouped, overall = descriptor_distance(
                y["valid"][qids[qi]], y["train"][indices], scale, targets)
            per_target[qi, mi] = distances
            scores[qi, mi] = [overall, *grouped.values()]
        for values in features.values():
            values._mmap.close()

    write_csv(output / "retrieval_neighbors.csv", neighbor_rows(query_rows,rows["train"],random,all_selections),
              fieldnames=("query_row", "representation", "repeat", "rank", "donor_row",
                          "donor_wsi", "donor_patch_id", "cosine"))

    def target_rows():
        for qi, query in enumerate(query_rows):
            for mi, name in enumerate(methods):
                for ti, target in enumerate(targets):
                    standardized = per_target[qi, mi, ti]
                    yield {"wsi": query["wsi"], "patch_id": query["patch_id"],
                    "category": query["local_class"], "representation": name,
                    "target": target["name"], "family": target["family"], "unit": target["unit"],
                    "mean_absolute_difference": "" if not np.isfinite(standardized) else float(standardized * scale[ti]),
                    "mean_standardized_difference": "" if not np.isfinite(standardized) else float(standardized),
                    "actual_k": random[qi].shape[1],
                    "reason": "NO_DONORS" if random[qi].shape[1] == 0 else ""}

    write_csv(output / "retrieval_target_long.csv", target_rows(),
              fieldnames=("wsi", "patch_id", "category", "representation", "target", "family",
                          "unit", "mean_absolute_difference", "mean_standardized_difference",
                          "actual_k", "reason"))
    point, draws, clusters = cluster_bootstrap(scores, query_rows, config["classes"])
    np.save(output / "retrieval_bootstrap.npy", draws)
    summaries = []
    for mi, name in enumerate(methods):
        for fi, family in enumerate(["all", *families]):
            value = point[mi, fi]
            summaries.append({"representation": name, "family": family,
                "mean": None if not np.isfinite(value) else float(value),
                **_interval(draws[:, mi, fi], clusters), "query_count": len(query_rows),
                "defined_queries": int(np.isfinite(scores[:, mi, fi]).sum()),
                "direction": "lower is more similar"})
    write_csv(output / "retrieval_summary.csv", summaries)
    contrasts = []
    for mi, name in enumerate(methods[:-1]):
        baseline = methods.index(name.split("/")[0] + "/M1")
        for bi in sorted({baseline, len(methods) - 1} - {mi}):
            delta = point[mi, 0] - point[bi, 0]
            contrasts.append({"lhs": name, "rhs": methods[bi],
                "difference": None if not np.isfinite(delta) else float(delta),
                **_interval(draws[:, mi, 0] - draws[:, bi, 0], clusters)})
    write_csv(output / "retrieval_contrasts.csv", contrasts)
    categories = []
    for category in config["classes"]:
        selected = [i for i, r in enumerate(query_rows) if r["local_class"] == category]
        values = weighted_summary(scores[selected], [query_rows[i] for i in selected], [category])
        for mi, name in enumerate(methods):
            for fi, family in enumerate(["all", *families]):
                categories.append({"category": category, "representation": name,
                    "family": family, "mean": None if not np.isfinite(values[mi, fi]) else float(values[mi, fi]),
                    "queries": len(selected), "WSI": len({query_rows[i]["wsi"] for i in selected})})
    write_csv(output / "retrieval_categories.csv", categories)
    # Freeze the already selected illustration rows now. Render later consumes
    # only these small metadata records, never feature arrays or a new search.
    gallery_queries = []
    for qi, query in enumerate(query_rows[:3]):
        neighbors = {}
        for name in REPRESENTATIONS:
            selection = all_selections[name][qi]
            indices = selection["indices"]
            neighbors[name] = {
                "actual_k": len(indices), "rank": 1 if indices else None,
                "row": dict(rows["train"][indices[0]]) if indices else None,
                "cosine": selection["cosine"][0] if indices else None,
            }
        gallery_queries.append({"query": dict(query), "neighbors": neighbors})
    write_json(output / "RETRIEVAL_GALLERY.json", {
        "schema": "paper-retrieval-gallery-v1", "status": "READY",
        "representations": list(REPRESENTATIONS), "queries": gallery_queries,
        "selection": "first three deterministic pre-result query IDs; descriptive only",
        "display": "nearest one of five neighbors; full k is used quantitatively",
    })
