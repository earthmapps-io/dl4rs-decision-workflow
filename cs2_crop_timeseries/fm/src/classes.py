"""Classes: Crop_Label_lv2 (configs/base.yaml class_level), numbered as upstream SwissCrop25 and case study 2.

crop_classes.csv groups the LNF codes (the values of the label rasters) into classes. The rows marked
Exclude are dropped, and the remaining lv2 classes are numbered 1, 2, ... in order of first appearance,
exactly as upstream (and so case study 2's TSViT) numbers them. Values of label and prediction rasters
(uint8):

  BACKGROUND (0)   no label: no class covers the pixel, or the winning share belongs to codes marked
                   Exclude, to an excluded class (labels.excluded_classes: Rice) or to codes not in the
                   sheet (src/label_rule.py). Never trained, never scored; a *prediction* of 0 is an error.
  1 .. K           a class. An excluded class keeps its id but never occurs as a label. A class without
                   pixels in the train years stays a class: the model cannot learn it, and it scores 0.
  NO_DATA (255)    predictions only: no prediction (no embedding, or outside the region); an error.

Models output K + 1 channels, one per value 0 .. K, as upstream; the argmax is the class id directly.
"""
import numpy as np
import pandas as pd

from config import BASE, DATA_DIR

CLASS_LEVEL = BASE["class_level"]
EXCLUDED_CLASSES = tuple(BASE["labels"]["excluded_classes"])
BACKGROUND = 0
NO_DATA = 255
CLASS_SHEET = DATA_DIR / "swisscrop25" / "metadata" / "crop_classes.csv"


def kept_rows(sheet: pd.DataFrame) -> pd.DataFrame:
    """The rows of crop_classes.csv that upstream keeps (not marked Exclude)."""
    return sheet[sheet["Exclude"] != True]  # noqa: E712 (NaN = not excluded, as upstream)


def class_table(sheet: pd.DataFrame) -> pd.DataFrame:
    """One row per class, by id 1..K: class_id, name, group (Crop_Label_lv3, for figures), excluded."""
    kept = kept_rows(sheet)
    assert kept[CLASS_LEVEL].notna().all(), "a kept row has no class: upstream would number it as a class"
    names = list(kept[CLASS_LEVEL].unique())
    group = kept.groupby(CLASS_LEVEL, sort=False)["Crop_Label_lv3"].first()
    return pd.DataFrame({"class_id": np.arange(1, len(names) + 1), "name": names,
                         "group": group.reindex(names).to_numpy(), "excluded": [n in EXCLUDED_CLASSES for n in names]})


def code_targets(sheet: pd.DataFrame) -> dict[int, int]:
    """{LNF code: class id} of the codes that count for a class. Codes not in it (marked Exclude, of an
    excluded class, not in the sheet, the no-label code 0) count for BACKGROUND."""
    ids = dict(zip(class_table(sheet).name, class_table(sheet).class_id))
    kept = kept_rows(sheet)
    kept = kept[~kept[CLASS_LEVEL].isin(EXCLUDED_CLASSES)]
    return {int(code): int(ids[name]) for code, name in zip(kept.LNF_code, kept[CLASS_LEVEL])}


def load_class_table() -> pd.DataFrame:
    """class_table of the case study's crop_classes.csv."""
    return class_table(pd.read_csv(CLASS_SHEET))
