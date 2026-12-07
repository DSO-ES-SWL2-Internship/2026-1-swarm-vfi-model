# The model

!!! abstract "What this page covers"
    This page describes the neural network that predicts the missing frames: the idea behind it, the decisions that
    fit it to the NPU and to the video, the data it learns from, and how its predictions are judged. How to train and
    export it is on the [TensorFlow and TensorFlow Lite](../implementation/tensorflow.md) page.

## The problem: a model that fits the hardware

[Recovering lost frames](lost-frames.md) needs a model that takes two video frames and predicts the frame halfway
between them. The model has to run on the NPU, which computes only in fixed point
(see [The hardware](hardware.md#the-npu-the-focus-of-the-project)), and it has to keep up with a 24 fps video,
which leaves 1/24 s, or about 41.7 ms, for each frame. The quality of the predictions matters less than these two
constraints, because the project is about using the hardware, not about the best possible interpolation.

## The idea: a blend plus a correction

The simplest guess for a missing frame is the average of the frame before and the frame after it, a *linear blend*.
A blend is sharp wherever nothing moves, but where something moves it shows the object twice, faintly, in both of its
positions. The model therefore does not predict the frame from scratch. It starts from the blend and learns only a
correction, called *delta*, for the places where the blend is wrong:

<div class="diagram" markdown="0">
--8<-- "assets/diagrams/blend-correction.svg"
</div>

This gives `output = clip((A + B) / 2 + delta, 0, 1)`, and two details make it work well:

- **The correction starts at zero.** Before any training, the model is exactly a plain blend, so training only has to
  learn what the blend gets wrong, and the model starts from a sensible result instead of noise.
- **The average is a convolution, not a separate calculation.** The two frames enter the model as two channels of
  one image. A 1×1 convolution with both weights fixed at 0.5 averages them. Because it is an ordinary convolution,
  the whole model stays in operations that the NPU can run.

The correction itself comes from a small *U-Net*, a common network shape for image-to-image tasks. Its first half
(the encoder) shrinks the image twice while learning more and more features (16, 32 and then 64 channels); its
second half (the decoder) grows the image back to full size. *Skip connections* pass the fine detail from each
encoder stage straight to the decoder stage of the same size, so that detail is not lost in the shrinking. The whole
model has about 70 thousand parameters.

## Design decisions

### Grey frames at 448×256

The model works on grey images of 448×256 pixels:

- **Grey, because the decoder already provides it.** A decoded video frame is stored as one brightness channel (Y,
  the *luma*) plus two colour channels. The brightness channel on its own is a grey image, so the model can use it
  without any colour conversion, and one channel is a third of the work of three.
- **Video range, because that is what the decoder gives.** In video, brightness usually runs from 16 (black) to 235
  (white) rather than from 0 to 255. The model is trained on frames in this same range, so the application does not
  have to convert them.
- **448×256, a small size close to the video's shape.** Fewer pixels mean less work for each prediction. The size
  keeps roughly the 16:9 shape of the 854×480 video, and both sides divide evenly by 4, which the U-Net's two
  halvings need.

<!-- TODO(Roel): confirm these are the actual reasons for 448x256 (or replace them with yours). -->

### Fixed point for the NPU

Because the NPU computes only in fixed point, the trained model is quantised to 8-bit integers (INT8) when it is
exported, with one scale per layer, as NXP recommends. The input and the output are INT8 as well, so no part of the
model falls back to the CPU. Quantising loses a little accuracy compared with the floating-point model, which is the
price of running on the NPU. The export has a few more rules of its own; the
[export section](../implementation/tensorflow.md#export-it-for-the-npu) lists them with their reasons.

### The training data

The model learns from groups of three frames: the two outer frames are its input and the middle frame is the answer
it should give. Two sources provide these groups:

- **Frames from three open Blender films** (*Big Buck Bunny*, *Elephants Dream* and *Tears of Steel*), 80% of the
  training examples. The films contain plenty of motion, so the model learns how moving objects should look between
  two frames.
- **Vimeo-90K triplets**, 20% of the training examples. Vimeo-90K is a widely used dataset of three-frame clips from
  real videos. On its own it has too little motion: a model trained only on it learns to blend rather than to follow
  movement.

<!-- TODO(Roel): add the reason for keeping 20% Vimeo-90K at all (supervisor's question: if the Blender films add the
     motion, what are the Vimeo triplets for?). If Blender-only was never tried, say so as a limitation. -->

From the films, the training takes frames *t*, *t* + *g* and *t* + 2*g*, with a gap *g* of either 1 or 2 frames. The
gap of 2 matters because filling a burst of three lost frames starts by predicting a frame two periods away from each
of its neighbours (see [Recovering lost frames](lost-frames.md#filling-a-gap-by-repeated-halving)). Each example is
also flipped and played backwards at random, which gives the model more variety from the same frames.

The demo's own film, the *Sintel* trailer, is never used for training. It is kept for testing, so the scores show how
the model does on a film it has not seen.

## How the predictions are judged

The model's predictions are compared with the real middle frames, using three standard scores, and with the same
scores for two simple methods: frame hold (repeat the previous frame) and linear blend.

| Score | What it measures |
| --- | --- |
| **PSNR** (in dB, higher is better) | How close the pixel values are |
| **SSIM** (0 to 1, higher is better) | How similar the structure of the two images is: edges, textures, contrast |
| **LPIPS** (lower is better) | How different the two images look, according to a neural network trained on people's judgements |

The test sets are 40 held-out Vimeo-90K triplets and 120 clips each from the Sintel trailer with frames one and two
periods apart.

## Limitations

- **The model is small and was not tuned for quality.** It is meant to exercise the NPU, so its predictions are not
  sharp, especially where things move a lot.
- **It sees only brightness.** The recovered video is grey.
- **The scores judge single frames.** They do not measure whether the video looks smooth over time, which is what a
  viewer notices most, and they are computed on grey frames from small test sets.
- **Quantisation costs some accuracy**, compared with the floating-point model it was made from.

!!! info "Implemented with"
    - [TensorFlow and TensorFlow Lite](../implementation/tensorflow.md): training, exporting and evaluating the model
    - [NPU inference](../implementation/npu-inference.md): running the exported model on the NPU
