# Single-camera object ranging for a smartphone-controlled car

This course project investigates how accurately a phone camera can estimate the distance to an indoor obstacle. In the proposed vehicle, the phone estimates depth and requests a turn away from an obstacle when its estimated distance falls below a threshold. An ESP32 executes the motion command. The experiments in this repository evaluate the vision component against measured depth.

**Read the [final project paper](docs/indoor_robot_final_paper.pdf) for the methods and conclusions, or the [results tables and metric glossary](results.md) for the numerical evidence.** The [study guide](docs/project_study_guide.md) explains the experiments and includes the system and training diagrams.

## What the experiments found

| Experiment | Finding |
|---|---|
| Scale calibration | On validation, a scale correction reduced pretrained YOLO Nano's mean absolute object-distance error (MAE) from 0.699 m to 0.447 m with the same weights. |
| Object-aware training | On 2,265 validation observations, fine-tuning Depth Anything V2 Small reduced MAE from 0.317 m to 0.231 m. The fraction within 25 cm rose from 51.3% to 65.7%. |
| Official test | Across 9,437 eligible observations in 215 NYU Depth V2 scenes, pretrained Depth Anything Base achieved 0.239 m MAE at 71.4 ms per depth prediction on a Tesla T4. YOLO Small achieved 0.403 m at 31.5 ms. |
| Mobile export | The exported YOLO Small model matched its reference predictions on ten calibration images, with a median output ratio of approximately 1.00000007. [Export parity record](android/export_parity.json) |

The benchmark estimates median camera-axis depth over a supplied object region. A chair's nearest leg can be closer than its median visible surface. Applying these results to driving requires live obstacle localization, target-phone timing, and physical trials of the steering policy.

## Start with the notebooks

| Goal | Run or inspect |
|---|---|
| Run a self-contained first experiment | [Single-camera depth Colab](notebooks/single_camera_depth_colab.ipynb) downloads TUM RGB-D sequences, compares raw and calibrated baselines, and trains two learning rates. [Saved results](notebooks/single_camera_depth_colab_results.ipynb) |
| Reproduce the main object-distance training experiment | [Object-distance v2](notebooks/object_distance_colab_v2.ipynb) prepares NYU Depth V2, separates scenes, calibrates predictions, searches YOLO configurations, and fine-tunes Depth Anything Small with an object-level loss. [Saved results](notebooks/object_distance_colab_v2_results.ipynb) |
| Evaluate the final shortlist or export the mobile model | [Compact v3](notebooks/object_distance_colab_v3_compact.ipynb) reuses v2 records and runs zero training epochs. [Saved official test](notebooks/object_distance_colab_v3_compact_results.ipynb) |
| Follow the earlier robot experiments | [Robot pipeline v3](notebooks/robot_depth_pipeline_v3.ipynb) compares teacher agreement with Kinect sensor measurements. [Measured-object fine-tuning](notebooks/v4_real_depth_finetune-v2%20%281%29.ipynb) evaluates the custom dataset. |

### Run in Google Colab

1. Upload the chosen notebook to [Google Colab](https://colab.research.google.com/). Select a T4 GPU runtime for training or evaluation. Allow internet access for datasets and pretrained weights, and several GB of free storage for the TUM experiment.
2. For the self-contained TUM experiment, run all cells and download the results ZIP before the runtime ends. Use the scale in its deployment settings when reproducing predictions.
3. For object-distance v2, mount Google Drive when prompted so checkpoints and evaluation records persist. The saved run completed eight short trials and four longer finalist runs. Depth Anything training stopped during epoch 12. Its epoch-10 checkpoint was evaluated on validation. [Run review](docs/object_distance_v2_results_review.md)
4. For compact v3, start with `RUN_MODE='evaluate'` and point `SOURCE` to the original Drive output, by default `MyDrive/depth_experiments/object_distance_v2_full_01`. The executed notebook preserves logs; private trained weights must come from the saved run. The notebook reports missing checkpoints and can reconstruct public baselines.
5. To generate the mobile export, switch compact v3 to `RUN_MODE='export'` in a CPU runtime using the same Drive. This stage uses the saved Android candidate and golden predictions without retraining or fetching NYU again.

## Repository map

| Location | Contents |
|---|---|
| [notebooks/](notebooks/) | Colab experiments, executed notebooks, and the Python evaluation engines. |
| [android/](android/) | Mobile export metadata, tensor details, calibration examples, and numerical parity measurements. The current workspace also contains the exported model binaries. |
| [api/script.py](api/script.py) | Laptop webcam or video depth viewer with centre and cursor distance readouts. |
| [kd-script/script.py](kd-script/script.py) | Robot-video frame extraction, teacher labelling, student training, and evaluation. |
| [dataset/](dataset/) | Tools for preparing custom object masks and tape-measured distance labels. |
| [tools/](tools/) and [tests/](tests/) | Notebook generators, saved-result audit, and tests for the object-distance engines. |
| [docs/](docs/) | Paper, study guide, experimental rationale, and v2 run audit. |

## Local development

From the repository root, the following commands regenerate the audit and standalone Colab notebooks after changes to their companion sources. Notebook generation rewrites the corresponding generated files. Run the tests in a Python environment with pytest and the experiment dependencies available.

```powershell
python tools/analyze_depth_v2_results.py
python tools/build_depth_v2_notebook.py
python tools/build_depth_v3_notebook.py
python -m pytest tests/test_depth_object_v2.py tests/test_depth_object_v3.py -q
```

To preview depth on a laptop with a compatible checkpoint, install the viewer dependencies and run the script with a webcam index or video path. This example uses the local Android candidate's PyTorch weights. Its recorded input size and scale are in the [input metadata](android/input.json).

```powershell
python -m pip install ultralytics opencv-python
python api/script.py --model android/android_depth.pt --source 0 --imgsz 512
```
