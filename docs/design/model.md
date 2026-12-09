# The Model

!!! abstract "What this page covers"
    This page describes the neural network that predicts the missing frames: the idea behind it, the decisions that
    fit it to the NPU and to the video, the data it learns from, and how its predictions are judged. How to train and
    export it is on the [TensorFlow and TensorFlow Lite](../implementation/tensorflow.md) page.

## The Problem: A Model That Fits the Hardware

[Recovering lost frames](lost-frames.md) needs a model that takes two video frames and predicts the frame halfway
between them. The model has to run on the NPU, which computes only in fixed point
(see [The hardware](hardware.md#the-npu-the-focus-of-the-project)), and it has to keep up with a 24 fps video,
which leaves 1/24 s, or about 41.7 ms, for each frame.

## The Idea: A Blend Plus a Correction

### Linear Blend
In recovering frames over gaps, there are various techniques to make a guess for the frame that was lost. The simplest technique is called *linear blend*, which involves taking the average of the frame before and the frame after it. 

### The Correction
* A blend is sharp wherever nothing moves. 
* However, it falls short where an object moves. In that case, a linear blend would result in the object being shown twice, faintly, in both of its positions.
* In an attempt to address this limitation, the model learns and guesses a *delta*, to correct for the places where the blend is wrong.

<div class="diagram" markdown="0">
--8<-- "assets/diagrams/blend-correction.svg"
</div>

### Putting Them Together
This gives `output = clip((A + B) / 2 + delta, 0, 1)`. 

Two details make it work well:

- **The correction starts at zero.** Before any training, the model is exactly a plain blend, so training only has to
  learn what the blend gets wrong, and the model starts from a sensible result instead of noise.
- **The average is a convolution, not a separate calculation.** The two frames enter the model as two channels of
  one image. A 1×1 convolution with both weights fixed at 0.5 averages them. Since it is an ordinary convolution,
  the whole model stays in operations that the NPU can run.

### U-Net Model
The correction itself comes from a small *U-Net*, a common network shape for image-to-image tasks (such as image segmentation). 

The main ideas of a U-Net are outlined as such:

* **Encoder:** Its first half shrinks the image twice while learning more and more features (16, 32 and then 64 channels)
* **Decoder:** Its second half grows the image back to full size. 
* **Skip Connections:** pass the fine detail from each
encoder stage straight to the decoder stage of the same size, so that detail is not lost in the shrinking.

All in all, these features of the U-Net enable it to capture both global patterns and finer details that help in producing the recovered frame.

## Model Design Decisions

### Input Grey Frames at 448×256

The model works on grey images of 448×256 pixels:

- **Grey, because the decoder already provides it.** A decoded video frame is stored as one brightness channel (Y,
  the *luma*) plus two colour channels. The brightness channel on its own is a grey image, so the model can use it
  without any colour conversion, and one channel is a third of the work of three.
- **Video range, because that is what the decoder gives.** In video, brightness usually runs from 16 (black) to 235
  (white) rather than from 0 to 255. The model is trained on frames in this same range, so the application does not
  have to convert them.
- **448×256.** Fewer pixels mean less work for each prediction. A low resolution is deliberately chosen so that training and inference are faster.

### Fixed Point for the NPU

In order for the model to run, and run optimally on the NPU:

* The trained model is quantised to 8-bit integers (INT8) when it is
exported, so that it is supported by the NPU. 
* There is one scale factor per layer (called per-tensor quantisation), as per NXP's recommendation. 
* The input and the output are INT8 as well, so no part of the
model falls back to the CPU. 

Quantising loses a little accuracy compared with the floating-point model, which is the price of running on the NPU. 

The export has a few more rules of its own; the
[export section](../implementation/tensorflow.md#step-2-export-it-for-the-npu) lists them with their reasons.

### The Training Data

The model learns from groups of three frames: the two outer frames are its input and the middle frame is the answer
it should give. Two sources provide these groups:

- **Frames from three open Blender films** (*Big Buck Bunny*, *Elephants Dream* and *Tears of Steel*), 80% of the
  training examples. The films contain plenty of motion, so the model learns how moving objects should look between
  two frames.
- **Vimeo-90K triplets**, 20% of the training examples. Vimeo-90K is a widely used dataset of three-frame clips from
  real videos. It adds real camera footage to the animated films, so that the model learns from a mix of sources
  and types of video. On its own it has too little motion: a model trained only on it learns to blend rather than to follow
  movement.

From the films, the training takes frames *t*, *t* + *g* and *t* + 2*g*, with a gap *g* of either 1 or 2 frames. The
gap of 2 matters because filling a burst of three lost frames starts by predicting a frame two periods away from each
of its neighbours (see [Recovering lost frames](lost-frames.md#filling-a-gap-by-repeated-halving)). 

Each example is
also flipped and played backwards at random, which gives the model more variety from the same frames.

The demo's own film, the *Sintel* trailer, is never used for training. It is kept for testing, so the scores show how
the model does on a film it has not seen.

## How the Predictions Are Judged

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
- **Quantisation costs a bit of accuracy**, compared with the floating-point model it was made from.

!!! info "Implemented with"
    - [TensorFlow and TensorFlow Lite](../implementation/tensorflow.md): training, exporting and evaluating the model
    - [NPU inference](../implementation/npu-inference.md): running the exported model on the NPU
