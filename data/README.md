# Data

UCI HAR (Human Activity Recognition Using Smartphones), CC BY 4.0:
https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

`python src/main.py ...` downloads and unpacks it here automatically. To do it by hand, download the zip from the link above, unzip it, then unzip the inner `UCI HAR Dataset.zip` here:

```
data/UCI HAR Dataset/train/Inertial Signals/...
data/UCI HAR Dataset/test/...
```

On first load the arrays are cached as `data/har_cache.npz` so later runs start fast. The demo does not need this folder: it uses `demo/samples.npz`.
