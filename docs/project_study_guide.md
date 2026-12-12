# Understanding the smartphone robot project and writing the paper in your own words

## The project in one minute

The engineering goal is an indoor car that uses a phone camera to judge clearance and an ESP32 to turn away from an obstacle. The research question we actually measured is narrower: given an RGB frame and a known object region, how accurately can a model estimate that object's distance in metres? The phone-side design uses the estimated distance to decide **when** to steer and the obstacle's image position to decide **which way** to steer.

The team's main experimental work is object-distance v2. You built a way to measure individual objects, corrected model scale, compared pretrained models, searched YOLO training configurations, repeated the finalists with different seeds, and trained Depth Anything Small to care explicitly about object distances. Fine-tuning reduced Small's **validation MAE from 31.7 to 23.1 cm**. Compact v3 then completed a different comparison on the official test scenes. **Pretrained Depth Anything Base averaged 23.9 cm absolute error** across 9,437 eligible observations. Those two findings answer different questions and belong in different tables.

Read this guide in three passes. First follow the diagrams and tell the project story aloud. Then use the experiment sections to check what the team actually ran. Finally use the writing prompts to select the small portion of the evidence needed in a concise paper.

## Diagram 1. The proposed car architecture

Use this figure in the introduction or system-design section. In a Markdown editor, copy the entire fenced block. In a Mermaid editor, copy from the line beginning with flowchart through the last arrow. Each diagram below is independent.

```mermaid
flowchart TD
    A["RGB frame"] --> B["Range + side"]
    B --> C{"d < T?"}
    C -->|Turn| D["ESP32"]
    C -->|Forward| D
    D -->|Feedback| A
```

**Suggested caption.** Proposed smartphone–ESP32 control loop. Distance triggers the steering decision, obstacle position supplies the direction, and vehicle motion produces the next observation.

In the figure, d is the estimated obstacle distance and T is the turning threshold. The phone is responsible for perception and the steering decision. The ESP32 is responsible for actuation. In the benchmark the region comes from the dataset annotation. In the physical system it must come from a live localization procedure. A turn away from one obstacle can lead toward another, so an arrow labelled “turn” describes a requested action rather than a verified successful avoidance. The phone model, command protocol, numeric operating threshold, and car speed should be specified only from actual implementation records.

## Diagram 2. How an image becomes one measured result

```mermaid
flowchart TD
    A["Predicted depth"] --> C["Masked medians"]
    B["Sensor depth"] --> C
    C --> D["Signed error"]
```

**Suggested caption.** Matched-support evaluation. Both medians use the same sensor-valid interior pixels, so changing the model leaves the object and its measurement support fixed.

**Worked example with invented numbers for illustration.** Suppose three interior readings are 1.0, 1.2, and 1.5 m and the corresponding predictions are 1.1, 1.4, and 1.6 m. Their medians are 1.2 and 1.4 m. The signed error is +0.2 m, the absolute error is 0.2 m, and the relative error is 0.2/1.2, about 16.7%. This example illustrates the arithmetic only; the implemented evaluation requires at least 25 valid pixels. A positive signed error means that the object appears farther away to the controller. A median reduces the influence of extreme pixels, but the nearest protruding part of a chair can be closer than its median surface.

## Diagram 3. What changed during object-aware training

```mermaid
flowchart TD
    A["Frozen encoder"] --> B["Trainable predictor"]
    B --> C["Training loss"]
    D["Filled depth"] --> C
    E["Raw depth + masks"] --> C
    C -->|Update| B
```

**Suggested caption.** Object-aware adaptation of Depth Anything Small. Filled depth supplies dense supervision and raw sensor readings supply object-distance targets. The encoder stays frozen during optimization.

The extra supervision is used during training. An RGB image is still sufficient to run the depth network at inference. To report one distance for a particular object, the surrounding application also needs its region. This distinction explains how the team could train with a sensor dataset and still design a vehicle with only one camera.

## Diagram 4. How the results were selected

```mermaid
flowchart TD
    A["Fitting"] --> B["Calibration"]
    C["Baselines"] --> B
    B --> D["Validation"]
    D -->|v2| E["Trained Small"]
    D -->|v3| F["Official test"]
    F --> G["Pretrained Base"]
```

**Suggested caption.** Fitting, calibration, model selection, and official testing use separate scenes. The epoch-10 Small result comes from validation. The compact test compares pretrained Base, YOLO Small, and raw YOLO Nano.

For a short two-column paper, prioritize diagrams 1 and 3. The first explains the application and the third diagram explains the team's training contribution. Diagram 2 is particularly useful when teaching what “distance” means. Diagram 4 works well in a presentation or when a reader might confuse the v2 and v3 results.

## Detailed experiment walkthrough

## 1. Research question and experimental design

An RGB image records projected appearance. A small nearby object and a larger, more distant object can occupy the same image area. A learned monocular estimator uses cues such as perspective, familiar size, and surrounding surfaces to predict depth at each pixel. For a vehicle, the practical question is narrower: how far away is the particular object ahead? We therefore moved from evaluating entire depth maps to evaluating distances inside object regions. Depth sensors and measured labels supplied references during development. At prediction time the depth model received a single RGB image.

We investigated three questions. Could a small student learn useful depth from unlabeled robot footage? How much did physical supervision add beyond scale calibration? Which candidate gave the best object-distance estimates across scenes, and what computation did that accuracy require? The notebooks form related experiments with different targets and splits. Their scores cannot be pooled into one overall accuracy.

## 2. Learning from robot footage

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

## 3. Training on physical distance measurements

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

## 4. Measuring distance to individual objects across scenes

### 4.1 Data, selection, and scoring

We used NYU Depth V2 RGB images, indoor scene identifiers, sensor depth, and instance annotations to associate depth values with particular objects. This setup allows evaluation of distance estimation with a known object region. A deployed detector would introduce additional errors from missed objects and inaccurate boundaries. The experiment separated model fitting, calibration selection, validation ranking, and final testing by scene.

| Partition | Images | Scenes | Object observations before final scoring filters |
|---|---:|---:|---:|
| Training | 522 | 162 | 10,580 |
| Calibration | 111 | 37 | 2,143 |
| Validation | 162 | 50 | 3,152 |
| Official test | 654 | 215 | 12,817 |

The main evaluation covered measured objects at 0.5–4 m. Eligibility filtering left 2,265 validation observations and 9,437 official test observations. The primary score balances relative error across scenes and distance bins, limiting the influence of frequently observed scenes or ranges. Object MAE answers a different question: how many metres off was a prediction on average? We also tracked the 90th percentile of absolute error, tolerance success, and overestimation. Overestimating the distance is especially relevant when a vehicle uses available clearance to decide when to slow down.

### 4.2 Object-distance v2 experiments

**Object measurement.** A depth network predicts one value per pixel, while the robot needs one distance per object. For instance $i$, let $V_i$ contain the eligible pixels inside its annotated region with valid sensor readings. We compared the median predicted camera-axis depth with the median measured depth at the same locations,

$$
\hat d_i=\operatorname{median}_{p\in V_i}\hat D(p),\qquad
d_i=\operatorname{median}_{p\in V_i}D(p).
$$

This definition makes the task reproducible. For a chair viewed at an angle, for example, the target represents its visible surface at the median depth. Its closest leg may be nearer. We measured both absolute error in metres and relative error $|\hat d_i-d_i|/d_i$. Relative error gives a 20 cm miss greater weight at short range. The balanced validation score additionally accounts for the distribution across scenes and distance bins.

**Calibration baseline.** Before updating any weights, we asked how much error could be removed by correcting the output scale. The original YOLO Nano at 512-pixel input produced 0.699 m validation MAE. Allowing a multiplier chosen on separate calibration scenes brought MAE to 0.447 m with the same weights and inference time. A trained model therefore had to compete against a baseline that already corrected part of its scale error. We also evaluated larger pretrained YOLO variants and metric Depth Anything V2 Small and Base.

**YOLO training and selection.** We used Optuna to investigate model size, input resolution (416, 512, 640 or 768), learning rate, weight decay, layer freezing, and log-depth and gradient-loss settings. Four predefined configurations anchored the search. Eight trials completed from a nominal budget of twelve. The short runs used a 24-epoch budget and capped validation set, giving a best search objective of 0.201983. We then trained two finalist configurations for 80 epochs each with seeds 42 and 123 and scored all four on full validation. Their balanced scores ranged from 0.203395 to 0.214627. All four trailed pretrained Depth Anything Base at 0.143348. The 320 finalist training epochs thus answered a practical question about this search space: extending the strongest YOLO configurations did not close the observed accuracy gap.

**Object-aware fine-tuning.** We froze the pretrained Depth Anything Small encoder and trained the remaining parameters. Filled depth supplied dense supervision and raw sensor readings supplied the object targets. The objective combined a scale-sensitive log-depth term, a spatial gradient term, and an object term,

$$
\mathcal L=\mathcal L_{\mathrm{log}}+0.1\mathcal L_{\mathrm{grad}}+0.3\mathcal L_{\mathrm{obj}},\qquad
\mathcal L_{\mathrm{obj}}=\frac{1}{K}\sum_{i=1}^{K}|\log\hat d_i-\log d_i|.
$$

Here $K$ counts the eligible sampled objects in a batch. Training sampled up to 12 instance IDs per image and required at least 25 valid measured pixels per included object. The gradient term rewards agreement about where and how rapidly depth changes. The object term directly penalizes a multiplicative error in the distance assigned to a visible object. This experiment changed the training objective and parameters of an existing architecture.

| Selected full-validation comparisons | Balanced score | MAE (m) | 90th-percentile absolute error (m) | Within 25 cm |
|---|---:|---:|---:|---:|
| Raw YOLO Nano, 512 | 0.4702 | 0.699 | 1.438 | 22.69% |
| Calibratable YOLO Nano, 512 | 0.3165 | 0.447 | 0.948 | 39.60% |
| Best YOLO finalist by balanced score | 0.2034 | 0.369 | 0.751 | 42.38% |
| Pretrained YOLO Large, 768 | 0.1845 | 0.262 | 0.578 | 60.93% |
| Pretrained Depth Anything Small | 0.1812 | 0.317 | 0.662 | 51.30% |
| Object-trained Small, epoch 5 | 0.1482 | 0.258 | 0.574 | 62.65% |
| Object-trained Small, epoch 10 | 0.1478 | 0.231 | 0.504 | 65.70% |
| Pretrained Depth Anything Base | 0.1433 | 0.254 | 0.548 | 64.37% |

The epoch-10 Small checkpoint reduced validation MAE by 27.1% against pretrained Small and raised 25 cm success by 14.4 percentage points. Base retained the best balanced score, while trained Small achieved lower mean and 90th-percentile errors. These results support object-aware fine-tuning as a procedure. Isolating the effect of the object term would require repeating the training with its coefficient set to zero.

The saved run stopped during epoch 12 of the planned 30-epoch Small experiment. Epoch 10 was the last evaluated checkpoint. The v2 notebook contains no completed outputs for the proposed flip/ensemble comparison, official test, TUM transfer check, or automatic localization demonstration. The compact follow-up below provides the official comparison for its three available candidates. The object-trained Small results remain validation measurements.

### 4.3 Locked compact evaluation

Compact v3 reused the scene split and completed the previously missing official comparison without retraining. Validation selected pretrained Depth Anything Base for accuracy and YOLO Small from the restricted mobile shortlist. Raw YOLO Nano provided a reference. The notebook recovered the following completed results.

| Candidate | Balanced score | MAE | Median error | P90 error | Within 25 cm | Overestimated by >25 cm | T4 depth time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Depth Anything Base | 0.1375 | 0.239 m | 0.174 m | 0.501 m | 64.42% | 20.94% | 71.44 ms |
| YOLO Small | 0.2586 | 0.403 m | 0.323 m | 0.855 m | 39.80% | 22.24% | 31.53 ms |
| Raw YOLO Nano | 0.4692 | 0.646 m | 0.525 m | 1.306 m | 23.77% | 66.77% | 27.72 ms |

For Base, 31.18% of objects were within 10 cm and 60.61% were within 10% of their measured distance. Its 90th-percentile error was about half a metre, meaning roughly one object in ten had an even larger error. The notebook resampled scenes in 500 bootstrap replicates to preserve dependence among objects from the same scene. The resulting balanced-score intervals were 0.1245–0.1517 for Base, 0.2420–0.2755 for Small, and 0.4312–0.5102 for raw Nano. The ranking held across these intervals. Only the three displayed candidates received this compact test comparison.

## 5. Discussion and conclusion

The clearest evidence for learning physical scale came from changing the supervision and retaining baselines. Distillation moved a small network closer to teacher predictions and improved its raw sensor-depth error on a separate robot sequence. A single scale correction explained part of the improvement available on the dense TUM task. Training directly against measurements improved further when validation selected the learning rate. On the larger object task, the pretrained Base model still led the tested shortlist. Training added value in specific settings, and the strongest baseline set a demanding standard.

The 5.8 cm custom-set result and the 23.9 cm NYU result answer different questions. The first is a median across 14 narrowly distributed measured examples. The second is a mean across 9,437 eligible observations spanning 215 scenes. Even on NYU alone, Base's median and mean differ by more than 6 cm because large errors pull up the mean. Reporting the dataset, unit of observation, and error statistic alongside each number prevents a misleading claim of centimetre-level accuracy everywhere.

For a vehicle prototype, Base offers the best measured accuracy among the officially tested candidates. Small is a plausible candidate when computation is scarce. The timing column measures the depth stage on a Tesla T4. Camera acquisition, object localization, phone inference, control latency, and braking distance would all enter a vehicle-level evaluation. Compact v3 saved reference predictions and deferred Android export to a separate CPU stage. Earlier successful robot-model exports establish feasibility for those specific weights. A decisive follow-up would collect independent measured approaches to obstacles with the target camera, report errors by range and object type, and measure end-to-end latency on the intended device. The present contribution is an evaluated indoor ranging component and a documented account of where its predictions remain unreliable.

## Project evidence

All numerical results above come from the saved project notebooks. The robot stages are in [robot pipeline](../notebooks/robot_depth_pipeline.ipynb), [revised evaluation](../notebooks/robot_depth_pipeline_v2.ipynb), and [sensor and export checks](../notebooks/robot_depth_pipeline_v3.ipynb). The measured-object adaptation is in [the executed v4 notebook](../notebooks/v4_real_depth_finetune-v2%20%281%29.ipynb). Dense sensor-depth comparisons are in [single-camera results](../notebooks/single_camera_depth_colab_results.ipynb). The larger competition and final evaluation are in [object-distance v2 results](../notebooks/object_distance_colab_v2_results.ipynb) and [compact v3 results](../notebooks/object_distance_colab_v3_compact_results.ipynb). Companion setup notebooks describe the same workflows. They do not constitute independent experimental repetitions.


## What the notebook results establish

### The strongest comparison of our own training

On the same 2,265 eligible NYU validation observations, pretrained Depth Anything Small had MAE of 0.316841 m. The epoch-10 object-trained Small checkpoint reached 0.231089 m. The difference is 8.58 cm per object on average, or a 27.06% relative reduction. The proportion within 25 cm rose from 51.30% to 65.70%, an increase of 14.40 percentage points. The 90th-percentile error fell by 15.88 cm, from 0.662339 to 0.503567 m. Agreement across these three metrics shows that the improvement extended to the upper end of the error distribution. The training run supports the complete procedure, including its calibration protocol. A matched loss ablation would be needed to attribute the gain to one term. [v2 validation evidence](object_distance_v2_results_review.md)

Epochs 5 and 10 also tell different stories depending on the criterion. Over those five epochs MAE fell from 0.258316 to 0.231089 m, while the balanced score moved only from 0.148163 to 0.147756. A reader looking only at the selection score would miss much of the change in metre error. The run ended during epoch 12, leaving the later planned checkpoints unmeasured. [Executed v2 experiment](../notebooks/object_distance_colab_v2_results.ipynb)

### Which improvements survived a stronger baseline?

Calibrating pretrained YOLO Nano reduced validation MAE from 0.699370 to 0.447413 m with the same network weights. Its 25 cm success rose from 22.69% to 39.60%. That inexpensive intervention removed about 25.2 cm of average error. The four longer YOLO finalists then tested whether the search procedure could produce a stronger candidate: even the best finalist by balanced score (0.203395) trailed pretrained YOLO Large at 768-pixel input (0.184484). Large also had lower MAE, 0.261779 versus 0.369383 m, at a higher T4 depth time, 49.18 versus 32.93 ms. This is a measured outcome of the specific search space and training budget. [v2 comparison](object_distance_v2_results_review.md)

### What transferred to independent physical measurements?

On new robot footage, the default distilled student's globally aligned error against the teacher fell from 0.719 to 0.205, but its per-image aligned error rose from 0.121 to 0.162. Once each image was allowed its own reference scale, the original student reproduced the teacher's spatial depth pattern more closely on that footage. On the independent 150-frame Kinect sequence, however, raw sensor-relative error fell from 2.802 to 0.558, while per-image aligned error improved modestly from 0.098 to 0.088. The reference and alignment choice both matter. The shortest 0.5–1 m sensor bucket returned no usable score on that sequence. [Robot sensor and teacher evaluations](../notebooks/robot_depth_pipeline_v3.ipynb)

The dense TUM experiment provides a separate check against calibration alone. On the held-out room sequence the selected learning rate of 0.0001 gave pixel MAE of 0.330913 m, compared with 0.456642 m after scale calibration alone and 0.530454 m for pretrained weights. The selected run therefore removed another 12.57 cm of average pixel error beyond calibration. The alternative learning rate of 0.00003 produced 0.636252 m MAE. Training could make the outcome worse, and selecting the learning rate on a separate validation sequence mattered. [Dense sensor results](../notebooks/single_camera_depth_colab_results.ipynb)

### What did the final shortlist buy us?

On 9,437 official test observations, using pretrained Base instead of YOLO Small reduced MAE by 16.41 cm and the 90th-percentile error by 35.43 cm. Per 100 observations, approximately 64 Base estimates and 40 Small estimates fell within 25 cm. Yet approximately 21 Base estimates and 22 Small estimates overstated distance by more than 25 cm. These rounded rates describe a dataset-wide pattern; a statistical comparison of that specific overestimation difference would require a paired analysis. Base took 39.91 ms longer per depth prediction on the T4. A model can substantially improve typical precision while changing the frequency of a particular error direction much less. [Official result table](../notebooks/object_distance_colab_v3_compact_results.ipynb)

## Reading the numbers without losing their meaning

**Scale versus shape.** A map can place nearby surfaces in the right order while predicting every distance at twice its physical value. A single multiplier can repair that particular error. If different parts of the image are distorted by different amounts, a multiplier cannot repair the pattern. This is why the calibrated baseline is a real experiment and why improved agreement with a teacher does not, on its own, establish metric accuracy.

**Balanced score versus mean error.** To reproduce the balanced score, first calculate each object's absolute error divided by its reference distance. Average those relative errors within each scene and distance bin. Within each populated bin, average the scene means. Finally average the populated bin means. The bin edges are 0.5, 1, 2, 3, and 4 m. MAE instead gives every eligible observation equal weight and retains units of metres. A candidate can lead one ranking and trail the other. Report which criterion selected the winner.

**Training improvement versus a loss ablation.** The epoch-10 run changed model parameters under a combined objective. Its before-and-after comparison measures the complete procedure. To attribute a specific gain to the object term, repeat the same training with the object coefficient at zero, holding the remaining choices fixed. To claim a held-out improvement for trained Small, evaluate it and pretrained Small under the same fixed test procedure.

**A real decision can flip despite a small error.** Suppose the illustrative turning threshold is 1.0 m and a physically measured obstacle is at 0.95 m. Predicting 1.05 m produces only 10 cm absolute error and still misses the turn trigger. Conversely, predicting 2.40 m for an object at 2.00 m gives 40 cm error but leaves this particular threshold decision unchanged. The benchmark's 20.9% overestimation statistic is therefore insufficient to infer how often the car misses a required turn.

**Numerical parity versus on-device timing.** A later Android artifact records export parity on ten calibration images. The median LiteRT-to-reference prediction ratio was approximately 1.00000007. This is evidence that conversion preserved predictions for those inputs. Sensor-to-command latency includes capture, preprocessing, localization, depth, decision, and communication; the time to physical response also includes actuation. The 31.5 and 71.4 ms figures describe the benchmark's T4 depth stage. [Export parity record](../android/export_parity.json)

## How to turn the evidence into your own paper

| Section | Question to answer in your own words | Essential detail | Detail that would weaken the claim |
|---|---|---|---|
| Abstract | What was measured, what changed, and what was the outcome? | Give one validation result for your training and one official result with the model named. | Calling a tolerance percentage the overall accuracy of the car. |
| Introduction | Why does a car need an object measurement when it already has a depth map? | Give a concrete obstacle example and define the physical quantity. | Claiming general autonomous driving from indoor ranging experiments. |
| System design | Which component sees, decides, and acts? | Phone estimates depth and chooses a command; ESP32 controls motion. | Adding an undocumented wireless protocol, controller threshold, or response time. |
| Methods | How could another student reproduce the comparison? | Define masks, raw and filled depth, calibration, partitions, training stages, and the selection metric. | Listing package installation steps while omitting how labels and errors were computed. |
| Results | What changed when only scale changed? What changed after training? | Pair each candidate with its own baseline, split, unit, and metric. | Combining teacher agreement, pixel error, and object error into one accuracy percentage. |
| Discussion | Where would an average conceal an important failure? | Discuss the upper tail, overestimation, supplied regions, and observations near the threshold. | Treating all objects from the same scene as independent evidence. |
| Conclusion | Which finding survives every qualification? | Training improved Small on validation; Base led the official comparison; physical avoidance needs trials. | Announcing a deployed collision-prevention rate without vehicle observations. |

**A practical drafting exercise.** Close this guide and explain the experiment to a classmate using four sentences: what the robot needs, how you turned a map into a measurement, what you changed during training, and what improved on which split. Reopen the tables to check the model names, counts, and units. Keep original sources cited even when every sentence is in your own words.

## What to measure next

1. Fix the operating threshold before inspecting outcomes. Count missed triggers among genuinely near objects and unnecessary triggers among genuinely farther objects. Break results down by distance from the threshold.
2. Replace supplied masks with the actual phone-side localization method. Compare distance error and obstacle-side decisions with the supplied-mask baseline. Include centred obstacles, narrow legs, and occupied space on both sides.
3. Record timestamps for camera capture, command issuance, reception, and first physical turn on the intended hardware. At speed v during delay t, the robot travels approximately v times t before turning starts. Check sustained operation as well as startup.
4. Run controlled approaches to measured obstacles. Record the side, starting position, speed, command, minimum clearance, and outcome. This connects a perception error or control delay to an observed physical consequence.

## One-paragraph revision summary

The vehicle design divides perception and decision-making on a phone from actuation on an ESP32. The experiments primarily evaluate the perception stage. Earlier robot-video and physical-depth experiments exposed the importance of scale and independent reference measurements. Object-distance v2 then made individual visible objects the unit of evaluation, established calibrated baselines, tested YOLO configurations, and adapted Depth Anything Small using an object-aware training loss. The adapted Small model improved on validation. Compact v3 established the official test accuracy and T4 computation trade-off for three available candidates. The strongest remaining question is how often errors near the actual threshold change the command and whether the physical car clears the obstacle after that command.
