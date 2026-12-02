"""IJB-C 1:1 scoring and media/template aggregation, adapted from the reference MIT evaluator."""

from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from ..preprocessing.alignment import face_align_landmark


def ijb_progress(iterable, desc, total=None, show_progress=True):
    if not show_progress:
        return iterable
    from tqdm import tqdm

    return tqdm(iterable, desc=desc, total=total, dynamic_ncols=True, leave=True)


def _load_aligned_image(args):
    img_path, landmark, target_size = args
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")
    return face_align_landmark(img, landmark, image_size=target_size)


def _load_aligned_batch(batch_imgs, batch_landmarks, target_size, preprocess_workers=0):
    items = [(img, landmark, target_size) for img, landmark in zip(batch_imgs, batch_landmarks)]
    if preprocess_workers is not None and preprocess_workers > 1:
        with ThreadPoolExecutor(max_workers=preprocess_workers) as executor:
            ndimages = list(executor.map(_load_aligned_image, items))
    else:
        ndimages = [_load_aligned_image(item) for item in items]
    return np.stack(ndimages)


def process_embeddings(embs, embs_f=None, use_flip_test=True, use_norm_score=False, use_detector_score=True, face_scores=None):
    # Promote before fusion: a cast after FP16 addition cannot recover precision.
    embs = np.asarray(embs, dtype=np.float32)
    if use_flip_test and embs_f is not None and len(embs_f) != 0:
        embs = embs + np.asarray(embs_f, dtype=np.float32)
    if use_norm_score:
        embs = normalize(embs)
    if use_detector_score and face_scores is not None:
        embs = embs * np.expand_dims(np.asarray(face_scores, dtype=np.float32), -1)
    return embs


def _invalid_template(template_id, counts, reason):
    media_count, face_count = counts.get(int(template_id), ("unknown", "unknown")) if counts is not None else ("unknown", "unknown")
    raise ValueError(
        f"Invalid template: template_id={template_id}, media_count={media_count}, " f"face_count={face_count}, reason={reason}"
    )


def template_observation_counts(templates, medias):
    groups = pd.DataFrame({"template": templates, "media": medias}).groupby("template")["media"]
    return {int(t): (int(row["nunique"]), int(row["size"])) for t, row in groups.agg(["nunique", "size"]).iterrows()}


def validate_template_embeddings(features, ids, counts=None, require_unit=False):
    """Reject invalid vectors without modifying a single feature coordinate."""
    if features.ndim != 2 or len(features) != len(ids):
        raise ValueError("Template IDs/features must be nonempty and aligned")
    for template_id, feature in zip(ids, features):
        if not feature.size:
            _invalid_template(template_id, counts, "empty embedding")
        if np.isnan(feature).any():
            _invalid_template(template_id, counts, "NaN embedding")
        if np.isinf(feature).any():
            _invalid_template(template_id, counts, "Inf embedding")
        norm = np.linalg.norm(feature)
        if not np.isfinite(norm):
            _invalid_template(template_id, counts, "non-finite norm")
        if norm == 0:
            _invalid_template(template_id, counts, "zero norm")
        if require_unit and not np.isclose(norm, 1.0, rtol=0, atol=1e-5):
            _invalid_template(template_id, counts, "template is not L2-normalized")


def image2template_feature(img_feats, templates, medias, show_progress=True):
    if (
        img_feats.ndim != 2
        or templates.ndim != 1
        or len(img_feats) != len(templates)
        or medias.shape != templates.shape
        or not len(templates)
    ):
        raise ValueError("Image features, templates and media IDs must be nonempty and aligned")
    order = np.argsort(templates, kind="stable")
    unique_templates, starts = np.unique(templates[order], return_index=True)
    stops = np.append(starts[1:], len(order))
    template_feats = np.zeros((len(unique_templates), img_feats.shape[1]), dtype=np.float32)
    for count_template, uqt in ijb_progress(
        enumerate(unique_templates), "Extract template feature", total=len(unique_templates), show_progress=show_progress
    ):
        ind_t = order[starts[count_template] : stops[count_template]]
        face_norm_feats = img_feats[ind_t]
        face_medias = medias[ind_t]
        counts = {int(uqt): (len(np.unique(face_medias)), len(ind_t))}
        if not len(ind_t):
            _invalid_template(uqt, counts, "missing template")
        if not face_norm_feats.shape[-1]:
            _invalid_template(uqt, counts, "empty embedding")
        if np.isnan(face_norm_feats).any():
            _invalid_template(uqt, counts, "NaN embedding")
        if np.isinf(face_norm_feats).any():
            _invalid_template(uqt, counts, "Inf embedding")
        unique_medias, unique_media_counts = np.unique(face_medias, return_counts=True)
        media_norm_feats = []
        for u, ct in zip(unique_medias, unique_media_counts):
            (ind_m,) = np.where(face_medias == u)
            if ct == 1:
                media_norm_feats += [face_norm_feats[ind_m]]
            else:  # image features from the same video will be aggregated into one feature
                media_norm_feats += [np.mean(face_norm_feats[ind_m], 0, keepdims=True)]
        media_norm_feats = np.array(media_norm_feats)
        template_feats[count_template] = np.sum(media_norm_feats, 0)
        validate_template_embeddings(template_feats[count_template : count_template + 1], np.array([uqt]), counts)
    template_norm_feats = normalize(template_feats)
    return template_norm_feats, unique_templates, None


def verification_11(
    template_norm_feats=None, unique_templates=None, p1=None, p2=None, batch_size=10000, show_progress=True, template_counts=None
):
    features = np.asarray(template_norm_feats)
    ids = np.asarray(unique_templates)
    p1, p2 = np.asarray(p1), np.asarray(p2)
    if ids.ndim == 1 and not len(ids) and p1.ndim == 1 and p1.size:
        missing_id = int(p1.flat[0])
        counts = dict(template_counts or {})
        counts.setdefault(missing_id, (0, 0))
        _invalid_template(missing_id, counts, "missing template referenced by pair")
    if ids.ndim == 1 and len(ids) and features.size == 0:
        _invalid_template(ids[0], template_counts, "empty embedding")
    if features.ndim == 2 and ids.ndim == 1 and len(features) < len(ids):
        _invalid_template(ids[len(features)], template_counts, "missing embedding row")
    if features.ndim != 2 or ids.ndim != 1 or len(features) != len(ids) or not len(ids):
        raise ValueError("Template IDs/features must be nonempty and aligned")
    validate_template_embeddings(features, ids, template_counts, require_unit=True)
    if p1.ndim != 1 or p2.shape != p1.shape or batch_size < 1:
        raise ValueError("Invalid IJB pair arrays or batch size")
    if any(not np.issubdtype(v.dtype, np.integer) or np.any(v < 0) for v in (ids, p1, p2)):
        raise ValueError("IJB template IDs must be non-negative integers")
    order = np.argsort(ids)
    sorted_ids = ids[order]
    if np.any(sorted_ids[1:] == sorted_ids[:-1]):
        raise ValueError("Duplicate template IDs")

    def lookup(requested):
        positions = np.searchsorted(sorted_ids, requested)
        missing = (positions >= len(ids)) | (sorted_ids[np.minimum(positions, len(ids) - 1)] != requested)
        if np.any(missing):
            template_id = int(requested[np.flatnonzero(missing)[0]])
            counts = dict(template_counts or {})
            counts.setdefault(template_id, (0, 0))
            _invalid_template(template_id, counts, "missing template referenced by pair")
        return order[positions]

    # Lookup per block avoids an allocation proportional to the maximum ID
    # or two full index arrays for multi-million-pair protocols.
    steps = int(np.ceil(len(p1) / batch_size))
    score = np.empty(len(p1), dtype=features.dtype)
    for id in ijb_progress(range(steps), "Verification", total=steps, show_progress=show_progress):
        feat1 = features[lookup(p1[id * batch_size : (id + 1) * batch_size])]
        feat2 = features[lookup(p2[id * batch_size : (id + 1) * batch_size])]
        score[id * batch_size : (id + 1) * batch_size] = np.sum(feat1 * feat2, axis=-1)
    return score
