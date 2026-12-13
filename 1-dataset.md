# The dataset

The models in this repository train on the **COde (Casangels Oro-dental)** dataset: 8,775 checkups from 4,800 patients, with 49,938 intra-oral photographs, 8,056 radiographs, and `complete_dataset.csv`, which carries the clinicians' notes for each checkup. The 11 labels the models predict are keywords matched from those notes, not annotations drawn on the images.

## Download

- **Link:** https://drive.google.com/file/d/1pyGtiw83Vo8EKq_KJQB-rWYWYtw7gxh7/view?usp=sharing (anyone with the link can open it)
- **File:** `COde-Dataset (1).zip`
- **Size:** 963,785,879 bytes, about 963 MB
- **sha256:** `f4e5664ef4d57caa7ecdf68963551dccf0053e380efeb2f198f1cd5d2d68781d`. This is the checksum of the upstream COde archive at the dataset's public source, which this Drive copy is meant to mirror. It was not computed on the Drive file itself, and matching byte counts alone do not prove the bytes are identical, so check the copy you downloaded:

```bash
sha256sum "COde-Dataset (1).zip"
```

If it matches, you have the same archive as upstream. If it does not, tell me before using the data, because the copy has been modified.

## Licence and limits

- Licence **CC BY 4.0**; attribution is required if you publish anything built on it.
- DOI **10.57967/hf/6421**.
- The dataset's Data Usage Agreement forbids any attempt to re-identify a patient and limits use to research, education and development.
- This Drive copy is the same public COde dataset, not a modified version of it.

## Unpacking

Unpack the zip so that `complete_dataset.csv` and `Images/` end up in the same folder:

```
COde/
  complete_dataset.csv
  Images/
    Photographs/
    Radiographs/
```

Then point the notebook at that folder. On Colab it expects it at `/content/COde`; on Kaggle, in the notebook's output folder.

## The notebook downloads it itself

You do not have to fetch anything by hand to run the notebook. Section 2 streams the same zip from the dataset's public home, checks the byte count, and unpacks it to `/content/COde` on Colab. The link above is for when you want the file on your own machine, or when the session has no internet.

## Why it is not in this repository

GitHub blocks any single file over 100 MB, and a repository carrying a gigabyte of images is slow for everyone to clone. The data stays a download, not a commit.
