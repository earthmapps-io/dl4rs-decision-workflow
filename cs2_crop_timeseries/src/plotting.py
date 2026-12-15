"""Class colours of the maps (scripts/make_map.py): fixed by class id (lv2), so a class has the same colour in
every map."""
import matplotlib.pyplot as plt
import numpy as np

from src.common import load_config

N_CLASSES = load_config("configs/base.yaml")["labels"]["num_classes"]  # lv2 classes + background (id 0)

# one colour per class id; id 0 (background) is never drawn as a class
CLASS_COLOURS = np.vstack([[1, 1, 1, 1], plt.cm.tab20(np.arange(20)), plt.cm.Set1([0])])[:N_CLASSES]
