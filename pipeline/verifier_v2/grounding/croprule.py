"""Deterministic crop rule from cached detections (shared by eval_dev.py and make_detector_crops.py).

detector_crop(nouns, dets_by_noun, tau, pair_rule, w, h) -> dict(crop=(x0,y0,x1,y1), boxes=[box or None per noun],
                                                             scores=[...], flags=[...])
  * dets_by_noun[noun] = list of (x0, y0, x1, y1, score) sorted by score desc (rank order of the cache).
  * single-object query: best box with score >= tau -> oracle padding rule (gcommon.pad_box).
  * two-object query (item, container): pair_rule
        top1    : best box per noun;
        contain : best container box, then the best item box whose centre lies inside it (fallback best item box);
    crop = padding rule applied to the union of the selected boxes.
  * missing objects: flag `no_detection` if nothing was found; `no_detection_item` / `no_detection_container` if one
    of a pair is missing (the crop then covers the found object only). No object found -> full frame (0, 0, w, h).
"""
from gcommon import W_HEAD, center_in, pad_box, union_box


def _best(dets, tau, inside=None):
    for b in dets:
        if b[4] < tau:
            break
        if inside is None or center_in(b, inside):
            return b
    return None


def detector_crop(nouns, dets_by_noun, tau, pair_rule="top1", w=W_HEAD, h=W_HEAD):
    flags = []
    if len(nouns) == 1:
        boxes = [_best(dets_by_noun.get(nouns[0], []), tau)]
    elif len(nouns) == 2:
        item_d, cont_d = dets_by_noun.get(nouns[0], []), dets_by_noun.get(nouns[1], [])
        cont = _best(cont_d, tau)
        item = None
        if pair_rule == "contain" and cont is not None:
            item = _best(item_d, tau, inside=cont)
        if item is None:
            item = _best(item_d, tau)
        boxes = [item, cont]
        if item is None and cont is not None:
            flags.append("no_detection_item")
        if cont is None and item is not None:
            flags.append("no_detection_container")
    else:
        raise ValueError(f"unsupported arity {nouns}")
    found = [b for b in boxes if b is not None]
    if not found:
        flags = ["no_detection"]
        crop = (0, 0, w, h)
    else:
        u = found[0][:4]
        for b in found[1:]:
            u = union_box(u, b[:4])
        crop = pad_box(u, w, h)
        if crop[2] - crop[0] < 1 or crop[3] - crop[1] < 1:   # degenerate box at the border -> fallback
            flags.append("degenerate_detection")
            crop = (0, 0, w, h)
    return {"crop": crop, "boxes": [None if b is None else tuple(b[:4]) for b in boxes],
            "scores": [None if b is None else float(b[4]) for b in boxes], "flags": flags}
