# Results

## Object-distance estimation on NYU Depth V2

Throughout, smaller error and latency values and larger tolerance-success fractions are preferable. The v2 validation comparison used 2,265 eligible object observations from 50 scenes. Each observation compared median predicted and measured camera-axis depth over the same sensor-valid object interior. The 0.5-4 m evaluation covered 654 official test frames from 215 separate scenes. Calibration, training and model selection used separate scene partitions. The primary selection criterion was balanced relative error; MAE and tolerance success describe accuracy in physical units.

### Table 1. Validation results for the principal candidates

| Candidate | Balanced object relative score ↓ | Object MAE ↓ | P90 error ↓ | Within 25 cm ↑ | Depth latency on this T4 |
|---|---:|---:|---:|---:|---:|
| Pretrained metric Depth Anything Base | 0.143348 | 0.253530 m | 0.548288 m | 64.37% | 69.20 ms |
| Object-trained Depth Anything Small, epoch 10 | 0.147756 | **0.231089 m** | **0.503567 m** | **65.70%** | 61.04 ms |
| Object-trained Depth Anything Small, epoch 5 | 0.148163 | 0.258316 m | 0.573863 m | 62.65% | 60.14 ms |
| Pretrained metric Depth Anything Small | 0.181187 | 0.316841 m | 0.662339 m | 51.30% | 59.77 ms |
| Pretrained YOLO x, 768 | 0.184173 | 0.308530 m | 0.671899 m | 52.89% | 85.24 ms |
| Pretrained YOLO l, 768 | 0.184484 | 0.261779 m | 0.578487 m | 60.93% | 49.18 ms |
| YOLO finalist 0, seed 123, full validation | 0.203395 | 0.369383 m | 0.750924 m | 42.38% | 32.93 ms |
| Calibratable pretrained YOLO n, 512 | 0.316499 | 0.447413 m | 0.948206 m | 39.60% | 23.79 ms |
| Unchanged pretrained YOLO n, 512 | 0.470160 | 0.699370 m | 1.438012 m | 22.69% | 23.79 ms |

A fixed scale correction lowered pretrained YOLO Nano MAE by 25.20 cm. Eight short search trials completed, followed by four 80-epoch runs across two finalist configurations and seeds 42 and 123. Full-validation finalist scores ranged from 0.203395 to 0.214627. All four trailed pretrained Depth Anything Base on the balanced criterion. The best short-search objective (0.201983) used capped validation and should be interpreted within that search.

Our epoch-10 Small checkpoint reduced MAE by **8.58 cm (27.06%)** relative to pretrained Small and increased success within 25 cm by **14.40 percentage points**. Its 90th-percentile absolute error fell by 15.88 cm. Base achieved the lowest balanced score, whereas epoch-10 Small achieved the lowest MAE among the displayed candidates. These findings concern the complete training procedure. The saved run stopped during epoch 12 and provides no later checkpoint evaluation.

### Table 2. Locked compact-v3 official test comparison

| Candidate | Balanced score | MAE | Median error | P90 error | Within 25 cm | Overestimated by >25 cm | T4 depth time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Depth Anything Base | 0.1375 | 0.239 m | 0.174 m | 0.501 m | 64.42% | 20.94% | 71.44 ms |
| YOLO Small | 0.2586 | 0.403 m | 0.323 m | 0.855 m | 39.80% | 22.24% | 31.53 ms |
| Raw YOLO Nano | 0.4692 | 0.646 m | 0.525 m | 1.306 m | 23.77% | 66.77% | 27.72 ms |

| Official candidate | Mean object relative error | Within 10 cm | Within 10% | 95% CI for balanced score |
|---|---:|---:|---:|---:|
| Depth Anything Base | 0.10650 | 31.18% | 60.61% | 0.12451-0.15172 |
| YOLO Small | 0.18068 | 16.13% | 35.70% | 0.24197-0.27549 |
| Raw YOLO Nano | 0.31514 | 9.44% | 23.34% | 0.43118-0.51023 |

Across 9,437 observations, Base lowered mean error by 16.41 cm relative to YOLO Small at the cost of 39.91 ms more median depth-stage time on the Tesla T4. The observed overestimation rates above 25 cm differed by only 1.30 percentage points. Neither rate measures a missed steering trigger: that event also depends on the reference distance and chosen threshold. Confidence intervals used 500 scene-cluster bootstrap replicates. The trained Small checkpoint appears only in validation. V2's planned ensemble, official test, transfer and automatic localization cells had no saved outcomes; compact v3 supplied the three-model test above.

## Supporting experiments

### Robot-video distillation

### 2.1 Building a training set from video

In the first robot notebook we extracted 1,498 training frames from one mall video and 343 validation frames from another. Splitting by recording matters because adjacent frames often show essentially the same view. A larger depth model produced a dense pseudo-label for each frame, allowing us to train the smaller YOLO26n-depth student without collecting sensor depth for the entire video. On average, 73% of training pixels and 77% of validation pixels had valid labels. The optional tape-measure calibration file was absent, so the label-generation scale remained 1.0. Subsequent student calibration therefore inherited the teacher's distance scale.

On 301 evaluation images, using 320-pixel model input and reference depths from 0.3 to 3.0 m, the original student had absolute relative error (AbsRel) of 1.874 and RMSE of 4.653 m against the teacher. After fine-tuning, these fell to 0.253 and 0.585 m. The fraction passing the delta-1 ratio threshold rose from 0.015 to 0.743. This was evidence that the student learned to reproduce the teacher on held-out footage. Physical accuracy required an independent reference.

### 2.2 Separating scale, scene transfer, and depth-map shape

The revised robot pipelines evaluated held-out footage from the same setting and footage from a new setting. They also compared two training augmentation configurations and a second teacher. We examined raw predictions, predictions multiplied by one shared scale, and predictions rescaled separately for each image. A shared correction measures how consistently one scale works across images. Per-image alignment gives the model a scale correction from each reference image and helps diagnose the quality of the spatial depth pattern. It is an evaluation aid that would require unavailable reference information in live use.

On the new footage, globally aligned AbsRel against the teacher fell from 0.719 for the original student to 0.205 with default augmentation and 0.231 with the metric augmentation configuration. Under per-image alignment, the original scored 0.121, compared with 0.162 and 0.174 for the two trained students. The default student's global improvement was 0.514, with a paired 95% interval for the error change of -0.671 to -0.365. The per-image error increased by 0.041, with an interval of +0.025 to +0.058. The teachers themselves disagreed by 0.078 AbsRel on this footage. Together, these observations suggest that more consistent scale across images accounted for much of the apparent gain. The matching saved summaries in robot v2 and v3 represent overlapping evidence.

### 2.3 Checking the result with a Kinect

Robot v3 added 150 synchronized RGB and sensor-depth pairs from TUM Freiburg2 Pioneer 360. Evaluation used reference pixels between 0.5 and 4.0 m.

| Model | Raw AbsRel | Globally aligned AbsRel | Per-image aligned AbsRel | Global multiplier needed |
|---|---:|---:|---:|---:|
| Original student | 2.802 | 0.286 | 0.098 | 0.254 |
| Default-augmentation student | 0.558 | 0.128 | 0.088 | 0.654 |
| Metric-augmentation student | 0.586 | 0.204 | 0.155 | 0.653 |
| Large teacher | 0.370 | 0.139 | 0.080 | 0.728 |
| Extra-large teacher | 0.218 | 0.142 | 0.074 | 0.842 |

The original student's multiplier of 0.254 indicates substantial overestimation. Both trained students brought that multiplier closer to one. The default student also modestly improved per-image aligned error on this sensor sequence, illustrating that the shape result depended on the evaluation environment. The 0.5–1 m bucket returned no usable score, leaving particular uncertainty at the shortest distances. Robot v3 also exported the metric student to LiteRT. Across 20 parity images, the median exported-to-PyTorch prediction ratio was 1.000 and mean relative difference rounded to 0.000%. This tested numerical conversion fidelity.

### Training with physical measurements

### 3.1 Masked objects in a small custom dataset

The v4 experiment started from the distilled weights and inspected 90 measured images. Example labels contained a single recorded distance such as 0.5, 1.0, 1.5, or 2.0 m inside an object mask. Such a label supervises the object's representative distance. It supplies little information about depth variation across the object's surface or about the background. We grouped images by perceptual hash before assigning 63 to training, 13 to validation, and 14 to testing. The procedure found 90 groups. We fine-tuned inside the measured regions and evaluated one representative estimate per object.

| Model | Validation median absolute error | Test median absolute error | Test mean absolute error |
|---|---:|---:|---:|
| Original YOLO26n-depth | 12.656 m | 13.424 m | 13.061 m |
| Distilled robot student | 4.836 m | 4.483 m | 4.751 m |
| Distilled student after measured-depth training and calibration | 0.077 m | 0.058 m | 0.083 m |

All 14 final test estimates were within 25 cm, and 11 of 14 were within 10% of the measured distance. Thirteen test examples belonged to the 1–3 m bucket. The near-duplicate check reported zero leaks, and horizontal flipping changed mean error from 0.083 to 0.077 m. These checks address duplicate images and sensitivity to flipping. Similar backgrounds, object sizes, or repeated measurement distances could still make this collection easier than deployment. The training-curve diagnostic missed its results file because the actual run directory had a suffix. The notebook did record final evaluations and a 19.9 MB LiteRT export.

### 3.2 Dense supervision on separate TUM sequences

The single-camera Colab experiment used Freiburg1 desk, desk2, and room sequences for training, validation, and testing respectively. We compared the pretrained model, a baseline with a multiplicative scale estimated from training data (0.9301), and two fine-tuning learning rates. Validation AbsRel selected the model trained at 0.0001. The following are the held-out pixel results.

| Candidate | MAE (m) | RMSE (m) | AbsRel | Delta-1 |
|---|---:|---:|---:|---:|
| Pretrained | 0.530 | 0.611 | 0.361 | 0.489 |
| Scale calibration alone | 0.457 | 0.536 | 0.310 | 0.537 |
| Fine-tuned at 0.00003 | 0.636 | 0.740 | 0.418 | 0.423 |
| Fine-tuned at 0.0001 | 0.331 | 0.419 | 0.207 | 0.619 |

MAE averages absolute errors in metres. RMSE gives greater weight to large misses. AbsRel divides each absolute error by its reference distance, so a 20 cm miss counts more heavily at 1 m than at 4 m. Delta-1 measures the fraction for which the larger of predicted/reference and reference/predicted is below 1.25. The selected run reduced held-out AbsRel by 42.80% relative to pretrained. Calibration alone also helped, while the lower learning rate performed worse than either baseline. This comparison shows why a calibration baseline and an independent model-selection sequence were both necessary.

## Abbreviations, notation and units

| Term or saved field | Meaning in these results |
|---|---|
| RGB / RGB-D | Red, green and blue image channels / RGB accompanied by reference depth. |
| NYU / TUM | New York University Depth V2 / Technical University of Munich RGB-D benchmark. |
| YOLO; n/s/m/l/x | You Only Look Once model family; nano, small, medium, large and extra-large size variants. YOLO rows here use depth estimators. |
| DA, DAV2 or dav2 | Depth Anything V2. Small and Base denote distinct model sizes. |
| GT; pred; val; ft | Ground truth or measured reference; prediction; validation; fine-tuned. A teacher label is a proxy reference. |
| MAE; MedAE; P90 AE | Mean, median and 90th percentile of absolute errors. All three use metres unless another unit is shown. Lower is better. |
| RMSE | Root mean squared error, the square root of the average squared depth discrepancy. Larger errors have greater influence. Lower is better. |
| AbsRel; obj_rel | Average absolute error divided by the corresponding positive reference depth before averaging. Dimensionless. Object rows use object medians; pixel experiments evaluate depth maps. |
| Q; score | Mean relative error within each scene and distance bin, averaged across represented scenes in each bin, then across populated bins. Boundaries are 0.5, 1, 2, 3 and 4 m. Lower is better. |
| Delta-1, delta1 or d1 | Fraction with max(prediction/reference, reference/prediction) below 1.25. Higher is better. |
| SILog | Scale-invariant logarithmic depth error. Describes spread in log-depth discrepancies. Lower is better. |
| success_010 / success_025 / success_10pct | Fractions with absolute error below 0.10 m / 0.25 m / relative error below 0.10. Tables headed with % multiply fractions by 100. |
| overestimate_025 | Fraction with signed error (predicted minus reference depth) above +0.25 m. |
| CI; pp | Confidence interval; percentage points. A change from 51.30% to 65.70% is 14.40 pp. |
| Raw / global / image | Prediction at native scale / one common scale correction / a separate reference-derived scale per image. The last is a diagnostic of depth-map shape. |
| test_same / test_new | Held-out robot footage from the same setting / a new setting. Teacher comparisons use pseudo-labels. |
| LR; seed; epoch | Learning rate; random initialization or sampling seed; one pass through training data. |
| n_objects / n_scenes | Eligible object observations / represented scenes. Multiple observations may come from one scene. |
| NaN | No numerical estimate available for that entry. An empty distance bucket cannot be interpreted as zero error. |
| GPU; T4; ms; m; cm | Graphics processing unit; NVIDIA Tesla T4; milliseconds; metres; centimetres. Timing covers the stated depth stage. |
| LiteRT / TFLite; PT | Exported inference runtime/model format and PyTorch checkpoint, respectively. Parity compares numerical outputs on matching inputs. |
| IQR | Interquartile range, the 75th percentile minus the 25th percentile. |

## Supplementary notebook tables

The following saved outputs retain the original precision and candidate IDs. Search checkpoint scores can use capped validation. The four rows marked fullval are the repeated-seed results on full validation. Repeated outputs in robot v2 and v3 represent overlapping evaluations.

### Four full-validation finalist runs

~~~text
rank  seed               candidate    score  obj_mae_m  obj_median_ae_m  obj_p90_ae_m  obj_rel  success_010  success_025  success_10pct  overestimate_025  n_objects  n_scenes  populated_bins  depth_ms
    0    42  final_0_seed42_fullval 0.209382   0.354260         0.287421      0.723967 0.163847     0.185430     0.442826       0.404415          0.194702       2265        50               4 31.812124
    0   123 final_0_seed123_fullval 0.203395   0.369383         0.300572      0.750924 0.167259     0.176600     0.423841       0.381015          0.186755       2265        50               4 32.929371
    1    42  final_1_seed42_fullval 0.214627   0.365190         0.293364      0.773253 0.163304     0.182340     0.442826       0.381898          0.157174       2265        50               4 33.107847
    1   123 final_1_seed123_fullval 0.210359   0.346074         0.266582      0.737098 0.158092     0.191611     0.468433       0.427815          0.198675       2265        50               4 34.797435
~~~

### V2 candidate and checkpoint scores

~~~text
score  obj_mae_m  obj_p90_ae_m  success_025   depth_ms
pretrained_dav2_base     0.143348   0.253530      0.548288     0.643709  69.202179
dav2_object_epoch_010    0.147756   0.231089      0.503567     0.656954  61.042229
dav2_object_epoch_005    0.148163   0.258316      0.573863     0.626490  60.135350
pretrained_dav2_small    0.181187   0.316841      0.662339     0.513024  59.769406
pretrained_yolo_x_768    0.184173   0.308530      0.671899     0.528918  85.236954
pretrained_yolo_l_768    0.184484   0.261779      0.578487     0.609272  49.182977
search_005_last          0.201983   0.373189      0.728721     0.407792  32.773705
final_0_seed123_fullval  0.203395   0.369383      0.750924     0.423841  32.929371
search_005_epoch20       0.203615   0.373475      0.754826     0.417316  32.281387
search_005_best          0.204409   0.354406      0.719164     0.426840  31.390708
final_0_seed42_fullval   0.209382   0.354260      0.723967     0.442826  31.812124
final_1_seed123_fullval  0.210359   0.346074      0.737098     0.468433  34.797435
final_1_seed42_epoch10   0.213315   0.367402      0.774448     0.442424  32.827776
final_0_seed123_epoch20  0.214278   0.377060      0.760309     0.402597  42.310847
final_1_seed42_fullval   0.214627   0.365190      0.773253     0.442826  33.107847
final_0_seed123_epoch10  0.214717   0.364138      0.734924     0.426840  31.456185
final_1_seed123_epoch50  0.214919   0.346591      0.738483     0.457143  35.208852
final_1_seed123_epoch20  0.215011   0.338539      0.731024     0.478788  33.782506
final_1_seed42_epoch30   0.216029   0.348680      0.765544     0.451948  32.234796
final_0_seed42_epoch40   0.216200   0.358877      0.740752     0.433766  33.104404
final_0_seed123_epoch30  0.216793   0.351546      0.713116     0.428571  31.919722
final_1_seed42_epoch50   0.216979   0.362530      0.775623     0.438095  32.159096
final_1_seed123_epoch40  0.217083   0.345519      0.735416     0.461472  36.827041
search_006_last          0.217099   0.349871      0.737087     0.466667  35.687748
pretrained_yolo_m_768    0.217520   0.311904      0.630939     0.486976  48.975245
final_0_seed42_epoch50   0.217632   0.362770      0.714803     0.430303  31.336815
final_0_seed42_epoch20   0.217916   0.389245      0.793233     0.400866  31.703336
final_1_seed123_epoch30  0.218006   0.354297      0.759709     0.461472  35.089772
final_1_seed42_epoch70   0.218821   0.352901      0.771179     0.463203  33.319629
final_0_seed42_best      0.219103   0.336728      0.700326     0.469264  31.794099
final_1_seed42_best      0.219184   0.339372      0.702487     0.464069  44.272946
final_1_seed123_epoch60  0.219409   0.348056      0.748138     0.455411  35.922918
final_0_seed42_epoch30   0.219504   0.352925      0.701570     0.437229  31.623159
final_1_seed42_last      0.219603   0.350777      0.769522     0.467532  34.422244
search_002_epoch10       0.219677   0.362873      0.780370     0.459740  26.346804
final_0_seed42_epoch60   0.219808   0.370460      0.735766     0.424242  32.245177
final_1_seed42_epoch60   0.220033   0.359556      0.795230     0.452814  34.028959
final_0_seed42_last      0.220142   0.370323      0.730136     0.430303  32.025773
search_006_epoch20       0.220944   0.347840      0.724463     0.461472  34.344238
final_1_seed123_epoch70  0.221352   0.347490      0.749185     0.450216  33.745534
final_0_seed42_epoch70   0.221411   0.372300      0.729391     0.421645  31.160365
search_002_epoch20       0.222021   0.361024      0.778651     0.460606  25.383490
final_0_seed123_best     0.222639   0.353411      0.696965     0.420779  31.709895
search_002_best          0.222688   0.360165      0.771577     0.458009  25.253091
final_0_seed123_epoch40  0.223163   0.366836      0.748908     0.419913  31.483495
search_002_last          0.223282   0.359556      0.768800     0.460606  29.006975
final_1_seed123_last     0.223826   0.344581      0.741284     0.461472  34.063538
final_0_seed42_epoch10   0.224430   0.411405      0.818628     0.369697  31.135984
final_1_seed42_epoch40   0.224729   0.357592      0.772797     0.442424  38.159962
final_1_seed42_epoch20   0.225324   0.355045      0.792247     0.451082  32.216761
final_0_seed123_epoch60  0.226607   0.365669      0.719650     0.417316  34.830112
final_0_seed123_epoch50  0.226728   0.366202      0.745663     0.412121  33.534309
final_0_seed123_last     0.227913   0.373816      0.737113     0.409524  33.209772
final_0_seed123_epoch70  0.228178   0.372070      0.737194     0.412121  32.457997
search_005_epoch10       0.228597   0.460942      0.939899     0.309091  32.504630
search_001_last          0.229137   0.392437      0.873932     0.412121  26.014604
search_003_epoch10       0.229800   0.369395      0.789433     0.445887  25.570889
final_1_seed123_epoch10  0.230512   0.345190      0.755026     0.479654  33.601431
final_1_seed123_best     0.230512   0.345190      0.755026     0.479654  32.955187
search_007_epoch20       0.232209   0.415005      0.881127     0.376623  27.876137
search_007_epoch10       0.233267   0.375320      0.768426     0.423377  28.299651
search_001_epoch20       0.233370   0.404316      0.888945     0.395671  26.099710
search_001_best          0.234145   0.381007      0.834444     0.443290  24.663037
search_004_epoch10       0.235659   0.325757      0.643182     0.472727  37.278803
search_007_last          0.237636   0.401401      0.854151     0.389610  32.025338
search_003_best          0.237692   0.373558      0.754172     0.431169  28.193765
search_003_last          0.237976   0.369088      0.742790     0.436364  27.222354
search_006_best          0.238059   0.341324      0.709707     0.467532  30.904442
search_003_epoch20       0.238508   0.370068      0.744893     0.438961  27.693725
search_004_epoch20       0.242427   0.330228      0.672992     0.477922  36.847302
search_004_best          0.242442   0.330254      0.671629     0.468398  37.214238
search_004_last          0.243018   0.330501      0.674931     0.473593  37.292129
search_001_epoch10       0.243180   0.400859      0.858228     0.397403  23.263283
search_006_epoch10       0.244504   0.372747      0.791248     0.440693  34.890737
search_007_best          0.249453   0.373668      0.772351     0.422511  28.013911
pretrained_yolo_s        0.250026   0.361174      0.761558     0.443267  24.687667
search_004_epoch0        0.252007   0.354898      0.746537     0.464935  36.422606
pretrained_yolo_s_768    0.253275   0.347602      0.715834     0.431788  39.285269
search_000_epoch20       0.260804   0.645990      1.306320     0.223377  22.625716
search_000_epoch10       0.263454   0.646976      1.311640     0.229437  22.344066
search_000_last          0.265401   0.666866      1.343862     0.216450  24.640060
search_000_epoch0        0.265506   0.471712      0.990677     0.335065  22.706619
search_000_best          0.265506   0.471712      0.990677     0.335065  24.499463
search_002_epoch0        0.273373   0.404171      0.862055     0.418182  28.313364
search_003_epoch0        0.280681   0.411316      0.863668     0.407792  26.730614
pretrained_yolo_n_768    0.286725   0.395731      0.816237     0.402208  31.248209
search_001_epoch0        0.289458   0.427664      0.922882     0.373160  23.381544
search_006_epoch0        0.294124   0.382871      0.817751     0.431169  35.443296
final_1_seed42_epoch0    0.294124   0.382871      0.817751     0.431169  31.558339
final_1_seed123_epoch0   0.302194   0.384597      0.827625     0.416450  33.829913
pretrained_yolo_n        0.316499   0.447413      0.948206     0.396026  23.792190
final_0_seed42_epoch0    0.362997   0.431555      0.847490     0.357576  31.591418
search_005_epoch0        0.362997   0.431555      0.847490     0.357576  32.578856
final_0_seed123_epoch0   0.364676   0.431300      0.831677     0.339394  34.123160
search_007_epoch0        0.368211   0.439109      0.893385     0.343723  28.590717
pretrained_yolo_n_raw    0.470160   0.699370      1.438012     0.226932  23.792190
~~~

### Dense TUM validation

~~~text
mae_m    rmse_m    absrel    delta1
ft_lr_1em04  0.206998  0.287811  0.160145  0.765041
calibrated   0.445709  0.528499  0.312205  0.470971
ft_lr_3em05  0.479945  0.562009  0.336771  0.458448
pretrained   0.486724  0.571285  0.339778  0.487633
~~~

### Dense TUM held-out aggregate and distance breakdown

~~~text
mae_m    rmse_m    absrel    delta1  selected_on_validation
pretrained   0.530454  0.611261  0.361310  0.488809                   False
calibrated   0.456642  0.536437  0.310231  0.536834                   False
ft_lr_3em05  0.636252  0.740073  0.417880  0.422539                   False
ft_lr_1em04  0.330913  0.419013  0.206684  0.619077                    True
          pretrained  calibrated  ft_lr_3em05  ft_lr_1em04
distance                                                  
0.5-1 m     0.609523    0.524515     0.630660     0.292215
1-2 m       0.387277    0.332337     0.442189     0.176527
2-3 m       0.273077    0.259603     0.346708     0.234182
3-4 m       0.227100    0.228795     0.269114     0.330151
~~~

### Robot evaluation against the teacher

~~~text
Baseline (first model): base. References are teacher labels, NOT ground truth.
[val] base: 214 images (8s)
[val] ft_metric: 214 images (4s)
[val] ft_default: 214 images (5s)
[val] teacher_l: 214 images (13s)
[val] teacher_x: 214 images (25s)

[val] 214 images | reference pixels 0.3-6.0 m
model       AbsRel raw  AbsRel global-scale  AbsRel per-image-scale  d1 raw  d1 global  SILog  global scale needed
----------  ----------  -------------------  ----------------------  ------  ---------  -----  -------------------
base        1.522       0.318                0.184                   0.041   0.482      0.227  0.441              
ft_metric   0.302       0.314                0.236                   0.513   0.520      0.278  1.034              
ft_default  0.222       0.228                0.161                   0.679   0.685      0.199  1.034              
teacher_l   0.028       0.028                0.022                   0.998   0.998      0.030  1.003              
teacher_x   0.094       0.077                0.060                   0.937   0.940      0.079  0.947              
global scale needed = median(reference / prediction): 1.00 means the same metres as the reference, 0.50 means the model predicts distances twice as large, 2.00 twice as small.

[val] AbsRel by distance, raw (no scale fix)
model       0.3-1  1-3    3-6  
----------  -----  -----  -----
base        2.289  1.606  1.386
ft_metric   1.255  0.306  0.221
ft_default  0.920  0.233  0.168
teacher_l   0.043  0.030  0.026
teacher_x   0.143  0.105  0.084

[val] AbsRel by distance, global-scale aligned
model       0.3-1  1-3    3-6  
----------  -----  -----  -----
base        0.533  0.339  0.290
ft_metric   1.332  0.327  0.220
ft_default  0.985  0.242  0.170
teacher_l   0.044  0.030  0.026
teacher_x   0.135  0.085  0.069

[val] Filtered mask (flip-consistent pixels only) vs all pixels, AbsRel global-scale
model       all pixels  filtered only  gap   
----------  ----------  -------------  ------
base        0.318       0.315          -0.003
ft_metric   0.314       0.308          -0.006
ft_default  0.228       0.223          -0.005
teacher_l   0.028       0.023          -0.005
teacher_x   0.077       0.075          -0.002

[val] Paired AbsRel difference vs base (negative = better than baseline)
model       alignment  diff    95% CI            verdict                   
----------  ---------  ------  ----------------  --------------------------
ft_metric   global     -0.004  [-0.036, +0.028]  no clear difference       
ft_metric   image      +0.052  [+0.040, +0.063]  WORSE (95% CI excludes 0) 
ft_default  global     -0.090  [-0.119, -0.057]  BETTER (95% CI excludes 0)
ft_default  image      -0.023  [-0.033, -0.012]  BETTER (95% CI excludes 0)
teacher_l   global     -0.290  [-0.317, -0.264]  BETTER (95% CI excludes 0)
teacher_l   image      -0.162  [-0.175, -0.150]  BETTER (95% CI excludes 0)
teacher_x   global     -0.241  [-0.267, -0.216]  BETTER (95% CI excludes 0)
teacher_x   image      -0.124  [-0.136, -0.113]  BETTER (95% CI excludes 0)
[test_same] base: 184 images (4s)
[test_same] ft_metric: 184 images (4s)
[test_same] ft_default: 184 images (4s)
[test_same] teacher_l: 184 images (11s)
[test_same] teacher_x: 184 images (20s)

[test_same] 184 images | reference pixels 0.3-6.0 m
model       AbsRel raw  AbsRel global-scale  AbsRel per-image-scale  d1 raw  d1 global  SILog  global scale needed
----------  ----------  -------------------  ----------------------  ------  ---------  -----  -------------------
base        2.126       0.288                0.158                   0.003   0.630      0.192  0.362              
ft_metric   0.254       0.263                0.158                   0.635   0.654      0.194  1.048              
ft_default  0.218       0.221                0.122                   0.768   0.770      0.151  1.016              
teacher_l   0.027       0.027                0.017                   0.999   0.999      0.024  1.000              
teacher_x   0.113       0.089                0.052                   0.929   0.935      0.069  0.936              
global scale needed = median(reference / prediction): 1.00 means the same metres as the reference, 0.50 means the model predicts distances twice as large, 2.00 twice as small.

[test_same] AbsRel by distance, raw (no scale fix)
model       0.3-1  1-3    3-6  
----------  -----  -----  -----
base        2.733  2.142  2.045
ft_metric   1.595  0.260  0.174
ft_default  1.371  0.218  0.141
teacher_l   0.029  0.028  0.029
teacher_x   0.163  0.106  0.114

[test_same] AbsRel by distance, global-scale aligned
model       0.3-1  1-3    3-6  
----------  -----  -----  -----
base        0.522  0.310  0.265
ft_metric   1.720  0.297  0.167
ft_default  1.409  0.223  0.142
teacher_l   0.029  0.028  0.029
teacher_x   0.158  0.093  0.088

[test_same] Filtered mask (flip-consistent pixels only) vs all pixels, AbsRel global-scale
model       all pixels  filtered only  gap   
----------  ----------  -------------  ------
base        0.288       0.278          -0.010
ft_metric   0.263       0.266          +0.003
ft_default  0.221       0.219          -0.002
teacher_l   0.027       0.023          -0.005
teacher_x   0.089       0.085          -0.004

[test_same] Paired AbsRel difference vs base (negative = better than baseline)
model       alignment  diff    95% CI            verdict                   
----------  ---------  ------  ----------------  --------------------------
ft_metric   global     -0.025  [-0.092, +0.046]  no clear difference       
ft_metric   image      -0.000  [-0.012, +0.012]  no clear difference       
ft_default  global     -0.067  [-0.125, -0.004]  BETTER (95% CI excludes 0)
ft_default  image      -0.036  [-0.049, -0.024]  BETTER (95% CI excludes 0)
teacher_l   global     -0.260  [-0.315, -0.213]  BETTER (95% CI excludes 0)
teacher_l   image      -0.141  [-0.156, -0.127]  BETTER (95% CI excludes 0)
teacher_x   global     -0.199  [-0.252, -0.152]  BETTER (95% CI excludes 0)
teacher_x   image      -0.107  [-0.120, -0.094]  BETTER (95% CI excludes 0)
[test_new] base: 59 images (1s)
[test_new] ft_metric: 59 images (1s)
[test_new] ft_default: 59 images (1s)
[test_new] teacher_l: 59 images (4s)
[test_new] teacher_x: 59 images (6s)

[test_new] 59 images | reference pixels 0.3-6.0 m
model       AbsRel raw  AbsRel global-scale  AbsRel per-image-scale  d1 raw  d1 global  SILog  global scale needed
----------  ----------  -------------------  ----------------------  ------  ---------  -----  -------------------
base        0.577       0.719                0.121                   0.188   0.174      0.144  1.265              
ft_metric   0.226       0.231                0.174                   0.612   0.615      0.225  1.029              
ft_default  0.240       0.205                0.162                   0.630   0.661      0.211  0.911              
teacher_l   0.029       0.028                0.015                   0.998   0.998      0.020  1.004              
teacher_x   0.102       0.078                0.048                   0.948   0.976      0.064  0.941              
global scale needed = median(reference / prediction): 1.00 means the same metres as the reference, 0.50 means the model predicts distances twice as large, 2.00 twice as small.

[test_new] AbsRel by distance, raw (no scale fix)
model       0.3-1  1-3    3-6  
----------  -----  -----  -----
base        nan    0.549  0.597
ft_metric   nan    0.327  0.191
ft_default  nan    0.292  0.221
teacher_l   nan    0.039  0.025
teacher_x   nan    0.088  0.109

[test_new] AbsRel by distance, global-scale aligned
model       0.3-1  1-3    3-6  
----------  -----  -----  -----
base        nan    0.766  0.728
ft_metric   nan    0.353  0.192
ft_default  nan    0.256  0.189
teacher_l   nan    0.039  0.025
teacher_x   nan    0.082  0.081

[test_new] Filtered mask (flip-consistent pixels only) vs all pixels, AbsRel global-scale
model       all pixels  filtered only  gap   
----------  ----------  -------------  ------
base        0.719       0.720          +0.001
ft_metric   0.231       0.215          -0.016
ft_default  0.205       0.197          -0.008
teacher_l   0.028       0.023          -0.005
teacher_x   0.078       0.077          -0.001

[test_new] Paired AbsRel difference vs base (negative = better than baseline)
model       alignment  diff    95% CI            verdict                   
----------  ---------  ------  ----------------  --------------------------
ft_metric   global     -0.488  [-0.647, -0.333]  BETTER (95% CI excludes 0)
ft_metric   image      +0.053  [+0.035, +0.070]  WORSE (95% CI excludes 0) 
ft_default  global     -0.514  [-0.671, -0.365]  BETTER (95% CI excludes 0)
ft_default  image      +0.041  [+0.025, +0.058]  WORSE (95% CI excludes 0) 
teacher_l   global     -0.691  [-0.853, -0.533]  BETTER (95% CI excludes 0)
teacher_l   image      -0.106  [-0.119, -0.093]  BETTER (95% CI excludes 0)
teacher_x   global     -0.641  [-0.803, -0.482]  BETTER (95% CI excludes 0)
teacher_x   image      -0.072  [-0.085, -0.059]  BETTER (95% CI excludes 0)

Saved /content/drive/MyDrive/robot_depth/output/eval.json
~~~

### Robot evaluation against Kinect depth

~~~text
150 image/depth pairs from /content/tum/rgbd_dataset_freiburg2_pioneer_360 (depth scale 5000). Reference = SENSOR depth, scored over 0.5-4.0 m.
base: 150 images (7s)
ft_default: 150 images (5s)
ft_metric: 150 images (5s)
teacher_l: 150 images (10s)
teacher_x: 150 images (17s)

[real depth] 150 images | reference pixels 0.5-4.0 m
model       AbsRel raw  AbsRel global-scale  AbsRel per-image-scale  d1 raw  d1 global  SILog  global scale needed
----------  ----------  -------------------  ----------------------  ------  ---------  -----  -------------------
base        2.802       0.286                0.098                   0.013   0.453      0.129  0.254              
ft_default  0.558       0.128                0.088                   0.104   0.862      0.121  0.654              
ft_metric   0.586       0.204                0.155                   0.196   0.635      0.199  0.653              
teacher_l   0.370       0.139                0.080                   0.314   0.800      0.104  0.728              
teacher_x   0.218       0.142                0.074                   0.611   0.788      0.096  0.842              
global scale needed = median(reference / prediction): 1.00 means the same metres as the reference, 0.50 means the model predicts distances twice as large, 2.00 twice as small.

[real depth] AbsRel by distance, raw (no scale fix)
model       0.5-1  1-2    2-4  
----------  -----  -----  -----
base        nan    3.048  2.406
ft_default  nan    0.640  0.424
ft_metric   nan    0.742  0.334
teacher_l   nan    0.441  0.254
teacher_x   nan    0.257  0.156

[real depth] AbsRel by distance, global-scale aligned
model       0.5-1  1-2    2-4  
----------  -----  -----  -----
base        nan    0.287  0.286
ft_default  nan    0.110  0.153
ft_metric   nan    0.216  0.185
teacher_l   nan    0.131  0.154
teacher_x   nan    0.137  0.150

[real depth] Paired AbsRel difference vs base (negative = better than baseline)
model       alignment  diff    95% CI            verdict                   
----------  ---------  ------  ----------------  --------------------------
ft_default  raw        -2.245  [-2.461, -2.029]  BETTER (95% CI excludes 0)
ft_default  image      -0.009  [-0.015, -0.004]  BETTER (95% CI excludes 0)
ft_metric   raw        -2.216  [-2.431, -1.995]  BETTER (95% CI excludes 0)
ft_metric   image      +0.057  [+0.051, +0.064]  WORSE (95% CI excludes 0) 
teacher_l   raw        -2.432  [-2.632, -2.229]  BETTER (95% CI excludes 0)
teacher_l   image      -0.018  [-0.022, -0.014]  BETTER (95% CI excludes 0)
teacher_x   raw        -2.584  [-2.786, -2.378]  BETTER (95% CI excludes 0)
teacher_x   image      -0.023  [-0.028, -0.020]  BETTER (95% CI excludes 0)
~~~

### Custom measured data: Original model

~~~text
[val] n=13
  per-object depth: median |d|=12.656 m   mean |d|=11.576 m
  per-object relative: median=951.560%
  %|d|<0.25m=0.0%  <0.50m=0.0%  <10%=0.0%
  pixel (inside mask): AbsRel=9.888 RMSE=11.723 d1=0.000
    0-1 m: n=2  median |d|=5.299 m
    1-3 m: n=11  median |d|=13.396 m

[test] n=14
  per-object depth: median |d|=13.424 m   mean |d|=13.061 m
  per-object relative: median=923.068%
  %|d|<0.25m=0.0%  <0.50m=0.0%  <10%=0.0%
  pixel (inside mask): AbsRel=9.975 RMSE=13.173 d1=0.000
    0-1 m: n=1  median |d|=6.842 m
    1-3 m: n=13  median |d|=13.517 m
~~~

### Custom measured data: Distilled model

~~~text
[val] n=13
  per-object depth: median |d|=4.836 m   mean |d|=4.746 m
  per-object relative: median=450.423%
  %|d|<0.25m=0.0%  <0.50m=0.0%  <10%=0.0%
  pixel (inside mask): AbsRel=4.855 RMSE=4.780 d1=0.000
    0-1 m: n=2  median |d|=5.045 m
    1-3 m: n=11  median |d|=4.504 m

[test] n=14
  per-object depth: median |d|=4.483 m   mean |d|=4.751 m
  per-object relative: median=385.183%
  %|d|<0.25m=0.0%  <0.50m=0.0%  <10%=0.0%
  pixel (inside mask): AbsRel=3.851 RMSE=4.765 d1=0.000
    0-1 m: n=1  median |d|=3.325 m
    1-3 m: n=13  median |d|=4.493 m
~~~

### Custom measured data: Measured-depth fine-tuning

~~~text
[val] n=13
  per-object depth: median |d|=0.077 m   mean |d|=0.108 m
  per-object relative: median=7.655%
  %|d|<0.25m=84.6%  <0.50m=100.0%  <10%=69.2%
  pixel (inside mask): AbsRel=0.078 RMSE=0.108 d1=1.000
    0-1 m: n=2  median |d|=0.038 m
    1-3 m: n=11  median |d|=0.097 m

[test] n=14
  per-object depth: median |d|=0.058 m   mean |d|=0.083 m
  per-object relative: median=5.268%
  %|d|<0.25m=100.0%  <0.50m=100.0%  <10%=78.6%
  pixel (inside mask): AbsRel=0.060 RMSE=0.090 d1=1.000
    0-1 m: n=1  median |d|=0.030 m
    1-3 m: n=13  median |d|=0.066 m
~~~

The custom-data flip check changed test MAE from 0.083 to 0.077 m. Perceptual-hash diagnostics flagged zero validation or test leaks. With 14 test observations, each object contributes about 7.14 percentage points to a test success rate.

## Export and deployment evidence

The robot-v3 LiteRT conversion matched the original checkpoint on 20 images to the displayed precision (median ratio 1.000; mean relative difference 0.000% after rounding). The separate Android object-distance export passed on ten calibration images. Its LiteRT mean relative discrepancy was 5.10e-7 and its median ratio to the reference was 1.000000066. The v4 notebook also recorded a 19.9 MB LiteRT export. Numerical parity and file size characterize conversion; phone latency, steering response and collision frequency require separate measurements. [Android parity record](android/export_parity.json)

## Primary project records

All numerical results above come from the saved project notebooks. The robot stages are in [robot pipeline](notebooks/robot_depth_pipeline.ipynb), [revised evaluation](notebooks/robot_depth_pipeline_v2.ipynb), and [sensor and export checks](notebooks/robot_depth_pipeline_v3.ipynb). The measured-object adaptation is in [the executed v4 notebook](notebooks/v4_real_depth_finetune-v2%20%281%29.ipynb). Dense sensor-depth comparisons are in [single-camera results](notebooks/single_camera_depth_colab_results.ipynb). The larger competition and final evaluation are in [object-distance v2 results](notebooks/object_distance_colab_v2_results.ipynb) and [compact v3 results](notebooks/object_distance_colab_v3_compact_results.ipynb). Companion setup notebooks describe the same workflows. They do not constitute independent experimental repetitions.
