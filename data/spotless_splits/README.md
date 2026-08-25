# Spotless dataset splits

The [SpotLessSplats-compatible dataset](https://doi.org/10.5683/SP3/WOFXFT)
encodes its image subsets with filename prefixes but does not directly provide
the `split.json` files expected by this repository:

- `0clean*` images belong to `clean`.
- `1extra*` images belong to `extra`.
- `2clutter*` images belong to `clutter`.

The JSON files in this directory record those filename-based subsets for the
ten scenes used by 3DGS-HPC. The main experiments train on `clutter` and test
on `extra`; the dominant-distractor experiment trains on `clean` and tests on
`extra`. The upstream `crab1` scene is not used by this project and is therefore
not included here.

After downloading the dataset and normalizing the scene directory names as
described in the root README, copy the split files into the dataset:

```bash
cp -r data/spotless_splits/* /path/to/spotless_dataset/
```

Some prepared archives may already contain identical `split.json` files. In
that case, no additional copy is needed.
