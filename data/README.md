# Dataset Placement

The Oxford-IIIT Pet dataset is not included in this repository because the local coursework copy is large.

The training script can download and extract the dataset automatically from the official Oxford VGG URLs. After download/extraction, the expected local layout is:

```text
data/
  images/
  annotations/
    trimaps/
  downloads/
    images.tar.gz
    annotations.tar.gz
```

Only this `README.md` file should be committed from the `data/` directory. The images, annotations, and downloaded archives should stay untracked.
