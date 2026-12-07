# TensorFlow and TensorFlow Lite: training and exporting the model

!!! info "Implements"
    [The model](../design/model.md): its architecture, its training data and its INT8 form for the NPU.

!!! abstract "What this page covers"
    This page describes the tools that turn the model's design into a file that the board can run: TensorFlow to
    define and train the model on the VM, and TensorFlow Lite to export it as an INT8 file for the NPU. It first
    describes the general process, which applies to any model meant for the NPU, and then follows it for this
    project's model, from preparing the data to evaluating the result.

## The tools

**TensorFlow** is a machine learning library for Python. Its **Keras** interface defines a model as a chain of layers
and trains it with a few function calls. Training happens on the VM, in 32-bit floating point (FP32), and produces a
trained model file (`.keras`).

**TensorFlow Lite** (TFLite) is TensorFlow's format and runtime for small devices. Its *converter*, which runs on the
VM, turns a trained model into a compact `.tflite` file and can quantise it to INT8 on the way. Its *runtime*, which
runs on the board, loads the `.tflite` file and runs it, on the NPU if it is told to
(see [NPU inference](npu-inference.md)).

<div class="diagram" markdown="0">
--8<-- "assets/diagrams/ml-workflow.svg"
</div>

## The process for any model

Getting a model onto the NPU takes two steps, and the decisions made in the first step decide whether the second one
works.

**Step 1: design and train the model.** Three choices come first:

- **The type of model.** Make sure the NPU supports the operations the model uses, by checking NXP's list of
  operations supported by the VX delegate in the i.MX Machine Learning User's Guide (UG10166). Then test that the
  model actually runs faster on the NPU than on the CPU, and that INT8 quantisation keeps its accuracy acceptable for
  the application.
  <!-- TODO(Roel): link the supported-operator list if you have a stable URL. -->
- **The architecture**: for a neural network, how many layers it has and of which types.
- **The data**: collect it or find it, and split it into training, validation and test sets, so that the model is
  always tested on examples it has not learned from.

The training program is then written and run in Python with Keras.

**Step 2: export it for the NPU.** The trained model is converted from `.keras` to `.tflite` and quantised from FP32
to INT8 in the same step. Quantisation needs a *representative dataset*: a small set of real inputs that the converter
runs through the model to find the range of values in each layer, so that it can map them onto the 256 levels of an
8-bit integer. The `.tflite` file is then copied to the board.

The rest of this page follows these two steps for the project's model.

## Set up the Python environment

On the VM, in the repository folder:

```bash
python3 -m venv --system-site-packages ~/vfi-env && source ~/vfi-env/bin/activate
pip install -r requirements.txt
```

`--system-site-packages` lets the environment also use the Python packages installed with `apt`, in particular
PyGObject (`python3-gi`), which GStreamer needs from Python. With it, the same environment can run the model scripts,
the viewer and `make_burst_demo.sh`.

This installs TensorFlow 2.21 with Keras (training, export and evaluation), PyTorch and LPIPS (only for the LPIPS
score in the evaluation) and a few helpers. `requirements.txt` lists the exact versions the project used. Training and
evaluation also decode video, so `ffmpeg` must be installed as well (`sudo apt install ffmpeg`). Activate the
environment in every new terminal before you run the model scripts.

!!! warning "Import PyTorch before TensorFlow"
    A Python program that imports both libraries crashes if it imports TensorFlow first. `model/evaluate.py` already
    imports `torch` first; keep that order in any script of your own.

## Prepare the training and test data

The data is not in the repository, because of its size. All of it goes in `datasets/` and `streaming/videos/` in the
repository folder:

1. **The Blender films.** Download *Big Buck Bunny* (480p), *Elephants Dream* (480p) and *Tears of Steel* (720p) from
   [download.blender.org](https://download.blender.org/) into `datasets/blender/bbb/`, `datasets/blender/ed/` and
   `datasets/blender/tos/`.
2. **Decode them once.** From the `model/` folder, run:

    ```bash
    cd model
    python3 blender_triplets.py
    ```

    This decodes the films into grey 448×256 frames in `datasets/blender/frames/` (about 5 GB, which can be deleted
    and rebuilt from the films at any time) and picks the groups of frames used for training. It takes a few minutes.

3. **Vimeo-90K.** Put the Vimeo-90K triplets in `datasets/vimeo90k/`. The lists in `splits/` (`train.txt`, `val.txt`
   and `eval.txt`) say which triplets are used for training, validation and testing.
   <!-- TODO(Roel): say whether the reader needs the whole Vimeo-90K triplet set or only the triplets listed in splits/,
        and where to download it. -->
4. **The Sintel trailer**, for the test set, in `streaming/videos/sintel_trailer-480p.mp4`
   (see [Get the videos](../demo/prepare.md#get-the-videos)).

## Train it

From the `model/` folder:

```bash
python3 train.py              # -> ../artifacts/vfi_unet.keras
```

On the VM described in [What you need](../demo/prepare.md#what-you-need), training takes about 20 minutes on the
CPU. To keep a long run going after the terminal closes, start it with `setsid nohup python3 train.py > train.log &`,
which detaches it from the terminal and writes its output to a file.

`train.py`'s defaults are the deployed recipe:

- **The loss** is the Charbonnier loss: the absolute difference between the predicted and the real frame, rounded
  off near zero so that it is smooth everywhere. Like the absolute difference, and unlike a squared difference, it is
  not dominated by a few large errors.
- **The optimiser** is Adam with a learning rate of 0.001, lowered gradually along a cosine curve (*cosine decay*)
  until the end of training.
- **The length**: 12 epochs of 250 steps, each step a batch of 8 examples, with 20% of the examples from Vimeo-90K
  (`--vimeo-fraction`) and random seed 0.

These values were chosen in experiments that changed one thing at a time: the output type, the mix of data, the
model's width, the loss and the seed. The runs are listed in `model/experiments/run_experiments.sh`, and their scores
are written to `artifacts/experiments/`.

## Export it for the NPU

From the `model/` folder:

```bash
python3 export_tflite.py      # -> ../artifacts/vfi_unet.tflite (about 80 KB)
```

The export calibrates the quantisation on 100 real pairs of frames from the Blender films. It also follows four rules,
each of which comes from the way the NPU and its software work:

!!! abstract "The four export rules"
    **1. Fully INT8, the input and the output too.** The NPU computes only in fixed point, and any floating-point
    operation falls back to the CPU without warning, taking away what the NPU offers.

    **2. One scale per layer (per-tensor), not per channel.** TensorFlow quantises each output channel with its own
    scale by default. NXP's Machine Learning User's Guide (UG10166) says the NPU is optimised for one scale per layer,
    so the export uses per-tensor scales.

    **3. A fixed batch size of 1.** With a flexible batch size, the transposed convolutions in the decoder work out
    their output shape with a `STACK` operation, which TIM-VX, the NPU's compiler, cannot compile. The model then fails
    to load on the NPU with `Setup node STACK fail`.

    **4. An input scale of exactly 1/255.** The export adds two *sentinel* pixels, one fully black (0) and one fully
    white (1), to the calibration data. They pin the input range to exactly 0–1, so the input scale is exactly 1/255
    and the relay can pass the decoder's 0–255 pixel values straight in, with only a shift by the *zero point* (the
    integer that stands for 0) and no floating-point conversion. The relay checks this when it starts and refuses a
    model that breaks the rule.

The output's scale comes from the calibration and is not a round number, so the relay turns the model's INT8 output
back into pixel values with a 256-entry lookup table, one entry for each possible output value.

## Evaluate it

```bash
python3 evaluate.py           # PSNR, SSIM and LPIPS, beside frame hold and linear blend
```

`evaluate.py` scores the model on the test sets described in [The model](../design/model.md#how-the-predictions-are-judged),
next to the two simple methods, frame hold and linear blend. Add `--no-lpips` to skip the LPIPS score, which is the
only part that needs PyTorch.

After any change to the model or its export, also time the new `.tflite` file on the board
([Measurement: timing a model](measurement.md#timing-a-model)), and note the frame size with the time, because the
time depends on the number of pixels.

## Where things are

| File | What it does |
| --- | --- |
| `model/model.py` | The architecture, the loss, and the paths of the trained model and its export |
| `model/data.py` | The Vimeo-90K and Blender loaders, the augmentation, and the test sets |
| `model/blender_triplets.py` | Decodes the Blender films once and picks the training windows |
| `model/train.py` | Training. The defaults are the deployed recipe; the options are for the experiments |
| `model/export_tflite.py` | The INT8 export, with the rules above |
| `model/evaluate.py` | PSNR, SSIM and LPIPS |
| `model/experiments/` | The runs behind the choices, and other model experiments (see its README) |
| `artifacts/vfi_unet.keras`, `artifacts/vfi_unet.tflite` | The deployed model (under 1 MB together, tracked in git) |

## Common problems

| What you see | Why, and what to do |
| --- | --- |
| A script crashes when it imports TensorFlow | PyTorch was imported after TensorFlow. Import `torch` first |
| `SyntaxError` about a backslash in an f-string | The code targets Python 3.10, which, unlike newer versions, does not allow a backslash inside an f-string's braces. Move the expression into a variable |
| `Setup node STACK fail` on the board | The model has a flexible batch size. Export it again with `export_tflite.py`, which fixes the batch at 1 |
| The relay says `input scale ... is not 1/255; re-export` | The model was exported without the sentinel pixels. Export it with `export_tflite.py` |

!!! tip "Next"
    [NPU inference](npu-inference.md): run the exported model on the NPU.
