# Mini-Project 05 - IHC quantification
# pip install numpy scipy scikit-image matplotlib
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage import data, color, filters, measure, morphology, segmentation, feature, exposure

img = data.immunohistochemistry()
hed = color.rgb2hed(img)
H, D = hed[..., 0], hed[..., 2]

def show(images, titles, name):
    fig, ax = plt.subplots(1, len(images), figsize=(5 * len(images), 5))
    for a, im, t in zip(ax, images, titles):
        a.imshow(im, cmap="gray"); a.set_title(t); a.axis("off")
    plt.tight_layout(); plt.savefig(name, dpi=200); plt.close()

def stats(labels, name):
    areas = np.array([r.area for r in measure.regionprops(labels)])
    print(f"{name}: coverage={(labels > 0).mean()*100:.1f}%  objects={len(areas)}  "
          f"largest={areas.max():.0f}  median={np.median(areas):.0f}")

# ---------- Task 1: stain separation ----------
def rescale(x):
    lo, hi = np.percentile(x, [1, 99])
    return exposure.rescale_intensity(x, in_range=(lo, hi), out_range=(0, 1))
show([img, rescale(H), rescale(D)], ["RGB", "Hematoxylin", "DAB"], "task1_stains.png")

# ---------- Task 2: nuclei ----------
otsu_mask = H > filters.threshold_otsu(H)
stats(measure.label(otsu_mask), "Two-class Otsu")

t = filters.threshold_multiotsu(H, classes=3)
mask = H > t[1]                                   # darkest class only
mask = ndi.binary_opening(mask, structure=morphology.disk(2))
mask = morphology.remove_small_objects(mask, min_size=50)
mask = ndi.binary_fill_holes(mask)
before = measure.label(mask)
stats(before, "Three-class, before splitting")

dist = ndi.distance_transform_edt(mask)
peaks = feature.peak_local_max(dist, min_distance=7, labels=before, exclude_border=False)
markers = np.zeros(mask.shape, int)
for i, (r, c) in enumerate(peaks, 1):
    markers[r, c] = i
nuclei = segmentation.watershed(-dist, markers, mask=mask)
stats(nuclei, "After watershed")

show([segmentation.mark_boundaries(img, measure.label(otsu_mask)),
      segmentation.mark_boundaries(img, nuclei)],
     ["Two-class Otsu", "Three-class + watershed"], "task2_overlays.png")

# ---------- Task 3: where to measure DAB ----------
ids = np.unique(nuclei); ids = ids[ids > 0]
ring = segmentation.expand_labels(nuclei, distance=4)
ring[nuclei > 0] = 0
nuc_val = ndi.mean(D, nuclei, ids)
ring_val = ndi.mean(D, ring, ids)
T = filters.threshold_otsu(D)
print(f"\nDAB Otsu threshold={T:.4f}  positive area={(D > T).mean()*100:.1f}%")
print(f"Positive cells: nucleus={(nuc_val > T).mean()*100:.1f}%  ring={(ring_val > T).mean()*100:.1f}%")

# ---------- Task 4: threshold sensitivity ----------
factors = np.linspace(0.7, 1.3, 13)
ring_curve = [(ring_val > f * T).mean() * 100 for f in factors]
nuc_curve = [(nuc_val > f * T).mean() * 100 for f in factors]
print()
for f, r, n in zip(factors, ring_curve, nuc_curve):
    print(f"{f:.2f} x Otsu: ring={r:.1f}%  nucleus={n:.1f}%")
plt.figure(figsize=(7, 5))
plt.plot(factors, ring_curve, "o-", label="Ring (cytoplasm)")
plt.plot(factors, nuc_curve, "s-", label="Nucleus")
plt.axhline(50, color="red", linestyle="--", label="50% cut-off")
plt.xlabel("Threshold (x Otsu)"); plt.ylabel("Positive cells (%)")
plt.legend(); plt.tight_layout(); plt.savefig("task4_sensitivity.png", dpi=200); plt.close()

# ---------- Task 5: H-score (ring) ----------
e = np.linspace(T, 1, 4)
weak = ((ring_val > e[0]) & (ring_val <= e[1])).mean() * 100
moderate = ((ring_val > e[1]) & (ring_val <= e[2])).mean() * 100
strong = (ring_val > e[2]).mean() * 100
print(f"\nBins={np.round(e, 3)}  highest cell value={ring_val.max():.3f}")
print(f"weak={weak:.1f}%  moderate={moderate:.1f}%  strong={strong:.1f}%  "
      f"H-score={weak + 2*moderate + 3*strong:.1f}")
