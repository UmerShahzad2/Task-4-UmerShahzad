# MobileNet-SSD Model Files

The **Object Detection** mode requires two pretrained Caffe model files
that are **not bundled with this repository** (the weights file is
~23 MB, and this project intentionally avoids committing large binaries
to keep the codebase portable and diff-friendly).

The application already:

- detects at startup whether these files are present (**System Health**
  page),
- refuses to fabricate detections if they are missing, and instead
  shows a clear, actionable message on the Object Detection page.

## Required files

Place both files directly inside this `models/` directory:

```
models/
├── MobileNetSSD_deploy.prototxt      (network architecture, ~29 KB)
└── MobileNetSSD_deploy.caffemodel    (trained weights, ~23 MB)
```

## Where to get them

These are the standard, widely-used pretrained weights from
**chuanqi305/MobileNet-SSD** (Caffe implementation of Google's
MobileNet-SSD, trained on Pascal VOC0712, mAP = 0.727):

- Repository: <https://github.com/chuanqi305/MobileNet-SSD>
- Prototxt: `https://github.com/chuanqi305/MobileNet-SSD/blob/master/voc/MobileNetSSD_deploy.prototxt`
- Caffemodel: available from the same repository (see its README for the
  direct download link/mirror, as large binaries on GitHub are often
  served through Git LFS or an external mirror linked from the README).

Download both files, rename them exactly as shown above if needed, and
copy them into this folder.

## Verifying the install

After adding the files, open the **System Health** page in the app (or
run the test suite) — the "MobileNet-SSD Model" check will switch from
`WARNING` to `READY` once both files are detected and loadable.

```bash
python -m unittest tests.test_detection -v
```

## Supported classes (Pascal VOC, 20 classes)

```
aeroplane, bicycle, bird, boat, bottle, bus, car, cat, chair, cow,
diningtable, dog, horse, motorbike, person, pottedplant, sheep, sofa,
train, tvmonitor
```
