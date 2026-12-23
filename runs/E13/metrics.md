# E13 metrics

hardware: Linux-6.18.67+-x86_64-with-glibc2.39 | x86_64 | python 3.13.16 | torch 2.11.0+cu130 device cuda

## Data (FLIR ADAS v2 thermal crops, cache/thermal_counts.json)

| split | folders | frames | videos | background | person | bicycle | car | bg_hard | bg_random | dropped_small | dropped_by_cap | day_night_crops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train | images_thermal_train | 8951 | 119 | 8772 | 8000 | 3574 | 8000 | 2290 | 6482 | person 25440 bicycle 1842 car 21390 | car 24840 person 4277 | day 18970 night 9304 unknown 72 |
| val | images_thermal_train | 1791 | 14 | 1976 | 2800 | 1077 | 8000 | 344 | 1632 | person 9961 bicycle 744 car 8012 | car 3381 | day 9802 night 4051 |
| test | video_thermal_test | 3749 | 8 | 3528 | 2473 | 38 | 8000 | 646 | 2882 | person 9850 bicycle 75 car 15992 | car 6525 | day 3117 night 1760 unknown 9162 |
| test_images | images_thermal_val | 1144 | 17 | 1450 | 1256 | 135 | 4577 | 405 | 1045 | person 3214 bicycle 35 car 2556 | - | day 5566 night 1852 |


## video test (official video_thermal_test): support (low = fewer than 50 crops or fewer than 3 videos; its F1 is not reliable)

| class | crops | videos | low_support |
|---|---|---|---|
| background | 3528 | 8 | False |
| person | 2473 | 5 | False |
| bicycle | 38 | 1 | True |
| car | 8000 | 8 | False |


## video test (official video_thermal_test): mean +- std over seeds (plain argmax)

| arm | accuracy | macro_f1 | f1_background | f1_person | f1_bicycle | f1_car | train_min_per_seed |
|---|---|---|---|---|---|---|---|
| scratch | 0.942 +- 0.001 (n=3) | 0.773 +- 0.006 (n=3) | 0.925 +- 0.004 (n=3) | 0.965 +- 0.003 (n=3) | 0.249 +- 0.028 (n=3) | 0.954 +- 0.001 (n=3) | 3.2 |
| finetune | 0.945 +- 0.007 (n=3) | 0.796 +- 0.017 (n=3) | 0.935 +- 0.006 (n=3) | 0.954 +- 0.014 (n=3) | 0.338 +- 0.064 (n=3) | 0.956 +- 0.007 (n=3) | 3.3 |


## video test (official video_thermal_test): paired comparison scratch vs finetune (same crops, same seeds)

| seed | acc_scratch | acc_finetune | scratch_wrong_finetune_right | scratch_right_finetune_wrong | mcnemar_p |
|---|---|---|---|---|---|
| 0 | 0.943 | 0.941 | 269 | 304 | 0.155 |
| 1 | 0.942 | 0.941 | 251 | 254 | 0.929 |
| 2 | 0.941 | 0.954 | 336 | 156 | 0.000 |

Macro-F1 finetune minus scratch per seed: +0.032, +0.007, +0.029; mean +0.023, paired t p = 0.0988 (n = 3 seeds: low power, "not significant" means "not shown").

Per-video sign test (the crops come from 8 videos; neighbouring frames are near duplicates, so per-crop McNemar treats dependent items as independent and its p-values are optimistic): accuracy pooled over seeds, finetune better on 3 videos, scratch better on 5, tied 0; exact sign test p = 0.727.

| video | n_crops | acc_scratch | acc_finetune | finetune_minus_scratch |
|---|---|---|---|---|
| 4FRnNpmSmwktFJKjg | 2271 | 0.989 | 0.989 | -0.000 |
| 5RSrbWYu9eokv5bvR | 396 | 0.795 | 0.747 | -0.048 |
| 6tLtjdkv5K5BuhB37 | 3006 | 0.953 | 0.920 | -0.033 |
| SCiKdG3MqZfiE292B | 9351 | 0.845 | 0.874 | 0.030 |
| ZAtDSNuZZjkZFvMAo | 20910 | 0.967 | 0.966 | -0.001 |
| ePoikf5LyTTfqchga | 1044 | 0.987 | 0.988 | 0.001 |
| t3f7QC8hZr6zYXpEZ | 3570 | 0.994 | 0.992 | -0.001 |
| vbrSzr4vFTm5QwuGH | 1569 | 0.994 | 0.996 | 0.001 |


## video test (official video_thermal_test): day / night (FLIR metadata; macro-F1 over classes present in the group)

| arm | group | n_crops | n_videos | accuracy | macro_f1_present_classes |
|---|---|---|---|---|---|
| scratch | all | 14039 | 8 | 0.942 +- 0.001 (n=3) | 0.773 +- 0.006 (n=3) |
| scratch | day | 3117 | 1 | 0.845 +- 0.004 (n=3) | 0.870 +- 0.003 (n=3) |
| scratch | night | 1760 | 4 | 0.976 +- 0.001 (n=3) | 0.980 +- 0.001 (n=3) |
| scratch | unknown | 9162 | 3 | 0.969 +- 0.000 (n=3) | 0.842 +- 0.010 (n=3) |
| finetune | all | 14039 | 8 | 0.945 +- 0.007 (n=3) | 0.796 +- 0.017 (n=3) |
| finetune | day | 3117 | 1 | 0.874 +- 0.018 (n=3) | 0.893 +- 0.015 (n=3) |
| finetune | night | 1760 | 4 | 0.973 +- 0.003 (n=3) | 0.976 +- 0.003 (n=3) |
| finetune | unknown | 9162 | 3 | 0.964 +- 0.006 (n=3) | 0.856 +- 0.019 (n=3) |


## video test (official video_thermal_test): domain gap, RGB BDD object CNN unchanged on thermal crops (shared classes only)

| model | seeds | n_scored | accuracy | macro_f1_shared | f1_background | f1_car | predicted_outside_shared |
|---|---|---|---|---|---|---|---|
| BDD RGB object CNN, unchanged, plain argmax | 1 | 11528 | 0.636 | 0.667 | 0.681 | 0.652 | 1045.000 |
| BDD RGB object CNN, unchanged, + E5 logit bias (as deployed) | 1 | 11528 | 0.786 | 0.789 | 0.757 | 0.822 | 300.000 |
| thermal scratch (this experiment) | 3 | 11528 | 0.939 +- 0.002 (n=3) | 0.943 +- 0.002 (n=3) | 0.929 +- 0.004 (n=3) | 0.957 +- 0.001 (n=3) | nan |
| thermal finetune (this experiment) | 3 | 11528 | 0.945 +- 0.008 (n=3) | 0.950 +- 0.006 (n=3) | 0.939 +- 0.005 (n=3) | 0.960 +- 0.006 (n=3) | nan |

Scored ONLY on crops whose true class the RGB model also knows (background, car); a prediction outside these classes (bus / motorcycle for the RGB model, person / bicycle for the thermal models) counts as wrong, and macro-F1 averages the shared classes only. The thermal rows are the same models as above, rescored on the same crops with the same rule, so the rows are comparable. Status: evaluated: runs/object_cnn_noaug_s0/best.pt.

## video test (official video_thermal_test): confusion matrices

### scratch (sum over 3 seeds; rows true, cols predicted)

| true | pred_background | pred_person | pred_bicycle | pred_car |
|---|---|---|---|---|
| background | 10298 | 26 | 78 | 182 |
| person | 79 | 7099 | 91 | 150 |
| bicycle | 8 | 7 | 90 | 9 |
| car | 1293 | 168 | 352 | 22187 |


### finetune (sum over 3 seeds; rows true, cols predicted)

| true | pred_background | pred_person | pred_bicycle | pred_car |
|---|---|---|---|---|
| background | 10338 | 25 | 50 | 171 |
| person | 89 | 7038 | 77 | 215 |
| bicycle | 6 | 1 | 106 | 1 |
| car | 1096 | 280 | 290 | 22334 |


## video test (official video_thermal_test): per seed (learning curves in each run folder)

| arm | seed | accuracy | macro_f1 | f1_background | f1_person | f1_bicycle | f1_car | shared_accuracy | shared_macro_f1 | shared_f1_background | shared_f1_car | best_epoch | best_val_f1 | train_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scratch | 0 | 0.943 | 0.770 | 0.924 | 0.966 | 0.236 | 0.955 | 0.941 | 0.943 | 0.929 | 0.958 | 28 | 0.936 | 3.204 |
| scratch | 1 | 0.942 | 0.769 | 0.930 | 0.961 | 0.230 | 0.954 | 0.939 | 0.945 | 0.933 | 0.957 | 23 | 0.939 | 3.267 |
| scratch | 2 | 0.941 | 0.780 | 0.922 | 0.967 | 0.281 | 0.952 | 0.938 | 0.940 | 0.925 | 0.955 | 29 | 0.938 | 3.269 |
| finetune | 0 | 0.941 | 0.802 | 0.934 | 0.939 | 0.383 | 0.952 | 0.939 | 0.947 | 0.938 | 0.956 | 28 | 0.942 | 3.268 |
| finetune | 1 | 0.941 | 0.776 | 0.930 | 0.957 | 0.264 | 0.953 | 0.941 | 0.946 | 0.935 | 0.958 | 28 | 0.946 | 3.269 |
| finetune | 2 | 0.954 | 0.809 | 0.941 | 0.965 | 0.366 | 0.964 | 0.954 | 0.956 | 0.945 | 0.968 | 23 | 0.944 | 3.267 |


## image test (official images_thermal_val): support (low = fewer than 50 crops or fewer than 3 videos; its F1 is not reliable)

| class | crops | videos | low_support |
|---|---|---|---|
| background | 1450 | 17 | False |
| person | 1256 | 13 | False |
| bicycle | 135 | 8 | False |
| car | 4577 | 17 | False |


## image test (official images_thermal_val): mean +- std over seeds (plain argmax)

| arm | accuracy | macro_f1 | f1_background | f1_person | f1_bicycle | f1_car | train_min_per_seed |
|---|---|---|---|---|---|---|---|
| scratch | 0.958 +- 0.003 (n=3) | 0.884 +- 0.008 (n=3) | 0.953 +- 0.004 (n=3) | 0.948 +- 0.005 (n=3) | 0.663 +- 0.021 (n=3) | 0.973 +- 0.002 (n=3) | 3.2 |
| finetune | 0.960 +- 0.000 (n=3) | 0.888 +- 0.004 (n=3) | 0.954 +- 0.001 (n=3) | 0.952 +- 0.004 (n=3) | 0.670 +- 0.021 (n=3) | 0.975 +- 0.000 (n=3) | 3.3 |


## image test (official images_thermal_val): paired comparison scratch vs finetune (same crops, same seeds)

| seed | acc_scratch | acc_finetune | scratch_wrong_finetune_right | scratch_right_finetune_wrong | mcnemar_p |
|---|---|---|---|---|---|
| 0 | 0.961 | 0.960 | 84 | 97 | 0.372 |
| 1 | 0.955 | 0.960 | 131 | 96 | 0.024 |
| 2 | 0.958 | 0.960 | 108 | 90 | 0.227 |

Macro-F1 finetune minus scratch per seed: -0.000, +0.014, -0.004; mean +0.003, paired t p = 0.609 (n = 3 seeds: low power, "not significant" means "not shown").

Per-video sign test (the crops come from 17 videos; neighbouring frames are near duplicates, so per-crop McNemar treats dependent items as independent and its p-values are optimistic): accuracy pooled over seeds, finetune better on 9 videos, scratch better on 5, tied 3; exact sign test p = 0.424.

| video | n_crops | acc_scratch | acc_finetune | finetune_minus_scratch |
|---|---|---|---|---|
| 57kWWRyeqqHs3Byei | 4557 | 0.953 | 0.953 | -0.000 |
| AP7PvpujjZZGLnsJt | 750 | 0.968 | 0.971 | 0.003 |
| CcyAxT5682LqWZtBv | 9 | 1.000 | 1.000 | 0.000 |
| JhYLiFCieHQHaY8o7 | 1971 | 0.957 | 0.958 | 0.001 |
| KBSpgyBNLpCNTsqtG | 198 | 0.960 | 0.944 | -0.015 |
| M3RnGhMTucGPeqziZ | 810 | 0.975 | 0.978 | 0.002 |
| Qk8msXvMopoYNDdco | 3351 | 0.957 | 0.960 | 0.003 |
| WcRvuoSJHRxDoTmaT | 288 | 0.976 | 0.965 | -0.010 |
| YQpCvGJxowy9uhkCw | 579 | 0.945 | 0.950 | 0.005 |
| k5bTJAiyEgHismN7Y | 747 | 0.894 | 0.916 | 0.021 |
| kBvcuDMtYv2Z4kmXi | 2433 | 0.986 | 0.986 | -0.001 |
| mKfYgxHA8ZZmXvw56 | 627 | 0.949 | 0.960 | 0.011 |
| nMfT5vK8MfEEjQ44W | 1752 | 0.952 | 0.955 | 0.003 |
| qymmXK6iWMStjBiLf | 588 | 0.997 | 0.995 | -0.002 |
| u4wQrdwdNJzdq7pXY | 69 | 1.000 | 1.000 | 0.000 |
| zNdAaaFeDJs27cYb7 | 87 | 0.897 | 0.897 | 0.000 |
| zp8ed5vPKfAJ2fKWh | 3438 | 0.953 | 0.954 | 0.001 |


## image test (official images_thermal_val): day / night (FLIR metadata; macro-F1 over classes present in the group)

| arm | group | n_crops | n_videos | accuracy | macro_f1_present_classes |
|---|---|---|---|---|---|
| scratch | all | 7418 | 17 | 0.958 +- 0.003 (n=3) | 0.884 +- 0.008 (n=3) |
| scratch | day | 5566 | 10 | 0.952 +- 0.004 (n=3) | 0.852 +- 0.011 (n=3) |
| scratch | night | 1852 | 7 | 0.976 +- 0.001 (n=3) | 0.951 +- 0.007 (n=3) |
| finetune | all | 7418 | 17 | 0.960 +- 0.000 (n=3) | 0.888 +- 0.004 (n=3) |
| finetune | day | 5566 | 10 | 0.955 +- 0.000 (n=3) | 0.854 +- 0.005 (n=3) |
| finetune | night | 1852 | 7 | 0.975 +- 0.001 (n=3) | 0.953 +- 0.005 (n=3) |


## image test (official images_thermal_val): domain gap, RGB BDD object CNN unchanged on thermal crops (shared classes only)

| model | seeds | n_scored | accuracy | macro_f1_shared | f1_background | f1_car | predicted_outside_shared |
|---|---|---|---|---|---|---|---|
| BDD RGB object CNN, unchanged, plain argmax | 1 | 6027 | 0.540 | 0.617 | 0.655 | 0.580 | 1366.000 |
| BDD RGB object CNN, unchanged, + E5 logit bias (as deployed) | 1 | 6027 | 0.762 | 0.765 | 0.707 | 0.822 | 370.000 |
| thermal scratch (this experiment) | 3 | 6027 | 0.960 +- 0.004 (n=3) | 0.967 +- 0.003 (n=3) | 0.958 +- 0.004 (n=3) | 0.976 +- 0.002 (n=3) | nan |
| thermal finetune (this experiment) | 3 | 6027 | 0.961 +- 0.001 (n=3) | 0.968 +- 0.001 (n=3) | 0.959 +- 0.001 (n=3) | 0.977 +- 0.001 (n=3) | nan |

Scored ONLY on crops whose true class the RGB model also knows (background, car); a prediction outside these classes (bus / motorcycle for the RGB model, person / bicycle for the thermal models) counts as wrong, and macro-F1 averages the shared classes only. The thermal rows are the same models as above, rescored on the same crops with the same rule, so the rows are comparable. Status: evaluated: runs/object_cnn_noaug_s0/best.pt.

## image test (official images_thermal_val): confusion matrices

### scratch (sum over 3 seeds; rows true, cols predicted)

| true | pred_background | pred_person | pred_bicycle | pred_car |
|---|---|---|---|---|
| background | 4152 | 39 | 25 | 134 |
| person | 23 | 3645 | 61 | 39 |
| bicycle | 22 | 31 | 322 | 30 |
| car | 165 | 203 | 160 | 13203 |


### finetune (sum over 3 seeds; rows true, cols predicted)

| true | pred_background | pred_person | pred_bicycle | pred_car |
|---|---|---|---|---|
| background | 4155 | 40 | 28 | 127 |
| person | 29 | 3658 | 47 | 34 |
| bicycle | 20 | 38 | 323 | 24 |
| car | 160 | 184 | 161 | 13226 |


## image test (official images_thermal_val): per seed (learning curves in each run folder)

| arm | seed | accuracy | macro_f1 | f1_background | f1_person | f1_bicycle | f1_car | shared_accuracy | shared_macro_f1 | shared_f1_background | shared_f1_car | best_epoch | best_val_f1 | train_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scratch | 0 | 0.961 | 0.891 | 0.957 | 0.951 | 0.680 | 0.975 | 0.965 | 0.970 | 0.963 | 0.978 | 28 | 0.936 | 3.204 |
| scratch | 1 | 0.955 | 0.876 | 0.949 | 0.943 | 0.640 | 0.972 | 0.957 | 0.964 | 0.954 | 0.975 | 23 | 0.939 | 3.267 |
| scratch | 2 | 0.958 | 0.886 | 0.953 | 0.952 | 0.669 | 0.972 | 0.958 | 0.966 | 0.958 | 0.974 | 29 | 0.938 | 3.269 |
| finetune | 0 | 0.960 | 0.890 | 0.954 | 0.947 | 0.686 | 0.974 | 0.961 | 0.968 | 0.960 | 0.977 | 28 | 0.942 | 3.268 |
| finetune | 1 | 0.960 | 0.890 | 0.953 | 0.952 | 0.679 | 0.974 | 0.960 | 0.967 | 0.958 | 0.976 | 28 | 0.946 | 3.269 |
| finetune | 2 | 0.960 | 0.883 | 0.954 | 0.955 | 0.646 | 0.975 | 0.963 | 0.968 | 0.959 | 0.977 | 23 | 0.944 | 3.267 |


## Notes

- Splits (flir.val_source = train_videos): train / val are disjoint sets of images_thermal_train videos (model selection on val macro-F1); test = official video_thermal_test; test_images = official images_thermal_val. No video is in two splits (group check: {'overlap': {}, 'removed': {}}). Each test set is scored once, here; nothing is tuned on it.
- Both arms: same crops, epochs, batch, lr, class weights and normalization (thermal train statistics); only the initial weights differ. finetune copies every BDD tensor except the classifier head (class lists differ); see init in each run meta.json.
- The video test has almost no bicycles (FLIR counts: 113 boxes in the whole split) and its videos partly come from other cameras (index.json tags 50hfov / boson / adk), so read its bicycle F1 and macro-F1 with the support table; the image test (17 videos) is the better estimate for bicycle.
