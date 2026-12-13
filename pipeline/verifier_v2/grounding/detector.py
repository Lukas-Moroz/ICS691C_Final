"""Open-vocabulary detector wrapper with one interface for OWLv2 and Grounding DINO (transformers 4.53.2).

Detector(snapshot, device).detect(frames, prompts) -> per frame: {prompt: [(x0, y0, x1, y1, score), ...]}
  * frames: list of HxWx3 uint8 RGB (native resolution, e.g. 720x720 head camera)
  * prompts: ONE fixed list of noun phrases used for every frame of a run (so a row's detections never depend on
    which other rows share its frame). Boxes are in native pixel coordinates, per prompt, after per-prompt NMS
    (IoU 0.5), score >= SCORE_FLOOR, at most TOP_K per prompt, sorted by score (desc), ties broken by box coords.
  * OWLv2: per-prompt score = sigmoid(class logit) of each of the 3600 patch boxes; prompts are scored
    independently of each other (text only enters through per-query class embeddings).
  * Grounding DINO: text "p1 . p2 . ..." conditions the whole model; per-prompt score of each of the 900 query boxes
    = max sigmoid over that prompt's tokens. (Prompts interact; the fixed prompt list keeps it deterministic.)
Only depends on torch / torchvision / transformers / numpy, so it runs on CPU (dev node) and CUDA (sbatch).
"""
import json
from pathlib import Path

import numpy as np

SCORE_FLOOR = 0.01
TOP_K = 10
NMS_IOU = 0.5
OWL_TEMPLATE = "a photo of a {}"


def noun_phrase_prompt(kind, noun):
    return OWL_TEMPLATE.format(noun) if kind == "owlv2" else noun


class Detector:
    def __init__(self, snapshot, device="cpu", fp16=False, load_model=True):
        import torch
        snapshot = Path(snapshot)
        cfg = json.loads((snapshot / "config.json").read_text())
        self.model_type = cfg.get("model_type")
        self.device = device
        self.dtype = torch.float16 if (fp16 and device != "cpu") else torch.float32
        if self.model_type == "owlv2":
            from transformers import Owlv2ForObjectDetection, Owlv2Processor
            self.kind = "owlv2"
            self.processor = Owlv2Processor.from_pretrained(snapshot, local_files_only=True)
            if load_model:
                self.model = Owlv2ForObjectDetection.from_pretrained(snapshot, local_files_only=True)
        elif self.model_type == "grounding-dino":
            from transformers import AutoProcessor, GroundingDinoForObjectDetection
            self.kind = "grounding_dino"
            self.processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
            if load_model:
                self.model = GroundingDinoForObjectDetection.from_pretrained(snapshot, local_files_only=True)
        else:
            raise ValueError(f"unsupported detector model_type {self.model_type}")
        if load_model:
            self.model.to(device=device, dtype=self.dtype).eval()

    # ----------------------------------------------------------------------------------------------------------
    def detect(self, frames, prompts):
        return self.run(self.prepare(frames, prompts), prompts)

    def prepare(self, frames, prompts):
        """CPU-only preprocessing (safe in DataLoader workers) -> dict of CPU tensors + frame sizes."""
        prompts = list(prompts)
        if self.kind == "owlv2":
            text = [[noun_phrase_prompt("owlv2", p) for p in prompts]] * len(frames)
            inputs = dict(self.processor(text=text, images=list(frames), return_tensors="pt"))
        else:
            text = " . ".join(p.lower() for p in prompts) + " ."
            inputs = dict(self.processor(images=list(frames), text=[text] * len(frames), return_tensors="pt"))
        inputs["_hw"] = [tuple(int(v) for v in f.shape[:2]) for f in frames]
        return inputs

    def run(self, prepared, prompts):
        import torch
        prompts = list(prompts)
        hw = prepared["_hw"]
        inputs = {k: v.to(self.device) for k, v in prepared.items() if k != "_hw"}
        inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        with torch.inference_mode():
            if self.kind == "owlv2":
                scores, boxes = self._owlv2(inputs, hw, prompts)
            else:
                scores, boxes = self._gdino(inputs, hw, prompts)
        return [self._select(scores[i], boxes[i], prompts) for i in range(len(hw))]

    def _owlv2(self, inputs, hw, prompts):
        import torch
        out = self.model(**inputs)
        scores = torch.sigmoid(out.logits.float())[:, :, :len(prompts)]            # B x P x Q
        # pred_boxes: (cx, cy, w, h) normalised to the zero-padded square input; frames are square here, and the
        # scale is max(h, w) in general (Owlv2 pads bottom/right).
        side = torch.tensor([max(h, w) for h, w in hw], dtype=torch.float32, device=scores.device)
        return scores, self._cxcywh_to_xyxy(out.pred_boxes.float()) * side[:, None, None]

    def _gdino(self, inputs, hw, prompts):
        import torch
        out = self.model(**inputs)
        ids = inputs["input_ids"][0].tolist()
        dot = self.processor.tokenizer.convert_tokens_to_ids(".")
        special = set(self.processor.tokenizer.all_special_ids)
        phrase_of_token, k = [], 0
        for t in ids:
            if t == dot:
                phrase_of_token.append(-1); k += 1
            elif t in special:
                phrase_of_token.append(-1)
            else:
                phrase_of_token.append(k)
        assert k == len(prompts), (k, prompts)
        tok_scores = torch.sigmoid(out.logits.float())[:, :, :len(ids)]               # B x 900 x T
        cols = []
        for j in range(len(prompts)):
            idx = [i for i, ph in enumerate(phrase_of_token) if ph == j]
            cols.append(tok_scores[:, :, idx].max(dim=2).values)
        scores = torch.stack(cols, dim=2)
        whwh = torch.tensor([[w, h, w, h] for h, w in hw], dtype=torch.float32, device=scores.device)
        return scores, self._cxcywh_to_xyxy(out.pred_boxes.float()) * whwh[:, None, :]

    @staticmethod
    def _cxcywh_to_xyxy(b):
        cx, cy, w, h = b.unbind(-1)
        import torch
        return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)

    @staticmethod
    def _select(scores, boxes, prompts):
        """scores P x Q, boxes P x 4 (same boxes for every prompt) -> {prompt: [(x0,y0,x1,y1,score), ...]}."""
        import torch
        from torchvision.ops import nms
        res = {}
        boxes = boxes.cpu()
        for j, p in enumerate(prompts):
            s = scores[:, j].cpu()
            keep = torch.nonzero(s >= SCORE_FLOOR).flatten()
            if len(keep) == 0:
                res[p] = []
                continue
            kb, ks = boxes[keep], s[keep]
            kept = nms(kb, ks, NMS_IOU)[:TOP_K]
            rows = [tuple(round(float(v), 2) for v in kb[i]) + (round(float(ks[i]), 5),) for i in kept.tolist()]
            rows.sort(key=lambda r: (-r[4], r[0], r[1], r[2], r[3]))
            res[p] = rows
        return res
