Road Scene Analyzer: the three trained CNN weight files the app uses. They are committed in the repository at these
paths (the paths configs/demo.yaml expects), so nothing has to be installed.

runs/lane_cnn_s0/best.pt           LaneCNN (lane patch filter; E1, E1b, E7), seed 0
runs/object_cnn_noaug_s0/best.pt   ObjectCNN (vehicle crop classifier; E2, E3, E5, E6), seed 0, no augmentation
  bias.json                        val-tuned per-class logit bias (E5)
  temperature.json                 val-fitted temperature (E6)
runs/thermal_finetune_s1/best.pt   thermal ObjectCNN (person, bicycle, car; E13), best validation macro-F1

Run the app:  .venv/bin/python app.py
