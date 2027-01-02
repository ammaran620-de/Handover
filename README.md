# Handover

Follow one person across several cameras and keep the same ID.

**[Open Handover](https://ammaran620-de.github.io/Handover/)** · [One-page manual](https://ammaran620-de.github.io/Handover/manual.pdf)

Handover finds people in each camera, places them on a shared floor map, and joins the views that show the same person. When it isn't sure who someone is, it says so instead of guessing.

## Results

Scored on [WILDTRACK](https://www.epfl.ch/labs/cvlab/data/data-wildtrack/): 7 overlapping cameras in a crowd. Training and tuning used frames 0–359. The scores below are on frames 360–399 (952 labelled positions), the last 20 seconds of the same scene, so they do not show how it does at a new site.

| Version | IDF1 | MOTA | HOTA |
| --- | --- | --- | --- |
| IDs finalised after the clip | 95.4 | 90.8 | 89.4 |
| IDs settled as it goes, half a second behind | 94.4 | 88.7 | 88.4 |
| Ready-made models, no training on WILDTRACK | 93.7 | 87.9 | |

IDF1 and MOTA use a 1 m match on the floor. Three versions, some with more than one setting, were scored on the test frames during the work, so treat small gaps between methods as ties.

**Without overlap.** With the floor map and overlap removed in software, appearance alone picks the right person on another camera 20 seconds later:

| Scene | People to choose from | Right | Guessing |
| --- | --- | --- | --- |
| WILDTRACK, human labels, frames 0–359 | about 15 | 80% | 9% |
| Warehouse, own IDs checked by eye | about 5 | 98% | 23% |

Grouping every sighting in the 7-camera hall by appearance alone, with no floor map, scores 94.4 IDF1 against the floor-map IDs (77.7 before). 97% of boxes land in the right person's group. It still makes 11 groups for 7 people: person 4 is split in two and three small fragments stay separate. Settings were chosen on the 4-camera clip and WILDTRACK frames 0–359, then scored once on the hall.

The warehouse IDs already use appearance, and their settings were adjusted on those clips, so read that 98% as agreement with our own result. The right person is always among the choices, so a real gap between rooms will be harder. Full numbers are in [`results/scores.json`](results/scores.json).

## What is here

- `tracking/`: the tracker. `mct.py` handles cameras and scoring, `mct2.py` merges views and tracks, `mct3.py` joins short tracks and checks doubtful ones.
- `tracking/reproduce.py`: recomputes the WILDTRACK score from saved detections.
- `notebooks/`: the Kaggle notebooks, in the order they run.
- `tracking/second_look.py` and `second_look_apply.py`: give a number to partly hidden people, using where the floor map expects them. They need the original clips, which are not in this repo. In the hall this took boxes with a number from 92.2% to 98.3%. Edge slivers, such as one shoe, are no longer counted, and doubtful cases found by eye were set back to unsure.
- `tracking/match_strength.py` and `match_strength_apply.py`: give every numbered box a match strength. A second appearance model, which the tracker doesn't use, compares the box with that person's other sightings and with everyone else's. The cut-off for strong was chosen on the 4-camera clip. In the hall, 84.3% of boxes are strong, 11.7% medium and 3.9% weak, and boxes given the most similar wrong person's number on purpose came out strong 0.06% of the time. The comparison uses our own IDs, checked by eye, so it is a consistency check and not an accuracy score. Needs the original clips and the model file.
- `docs/`: the app. Overview, follow a person across cameras, camera wall, people list, zones with alert rules, reports, settings and help. It plays recorded sample sites.

## Recompute the score

Put WILDTRACK's calibrations and labels in one folder, with the three files notebook 3 produces: `trained_feats.npz`, `merge.json` and `tuned.json`. They are not in this repo, so you cannot rerun the score from a clone alone. The settings search in notebook 3 is limited by time, so a fresh run can pick slightly different settings.

```
pip install numpy scipy scikit-learn opencv-python-headless
DATA=/path/to/folder python tracking/reproduce.py
```

## Run the app yourself

```
python -m http.server --directory docs
```

Then open http://localhost:8000. It replays one minute of recorded, already processed video from two sites. It is not a live feed. The clips use a ready-made detector, with settings adjusted on them and every ID checked by eye. The map positions are smoothed. Notebook 4 writes the track files it reads.

## Limits

- Cameras need to be calibrated.
- The most accurate detector takes about 0.95 s per moment for 7 cameras on a T4, so this version is not real time.
- Cameras with real gaps between them have not been tested. In the aisle clip one person leaves every view for 17 seconds and gets the same number back, but that is a single case.

## Data and licences

- This code: [AGPL-3.0](LICENSE).
- Warehouse footage: [NVIDIA PhysicalAI-SmartSpaces](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The two clips in `docs/` are Warehouse_026 and Warehouse_027, resized and compressed, with heads blurred.
- WILDTRACK: get it from its authors. Not included here.
- Detection uses Ultralytics YOLO (AGPL-3.0). Appearance uses OSNet weights trained on MSMT17, which is research data. Check both before commercial use.
- Match strength uses [YoutuReID from the OpenCV model zoo](https://github.com/opencv/opencv_zoo/tree/main/models/person_reid_youtureid), Apache-2.0. Not included here.
