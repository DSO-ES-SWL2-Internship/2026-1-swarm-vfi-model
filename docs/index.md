# i.MX 8M Plus Hardware Utilisation using VFI

!!! abstract "What this site covers"
    This site documents an internship project on NXP's i.MX 8M Plus. It is written for an engineer who wants to
    understand the project, run its demonstration, and use its tools and processes as a starting point for further
    work. This page states the project's aims, gives an overview of its key ideas, and points to the pages that go
    into each of them.

## Aims

The i.MX 8M Plus is a system-on-chip with several kinds of processing unit: a CPU, a GPU, a video processing unit
(VPU) and a neural processing unit (NPU). The project set out to:

- find out how the board's hardware units can best be used together to keep a video stream usable when some of its
  frames are lost on the way (its *payload availability*);
- learn and document how software for such an application is developed for the board, from training a model to
  building the board's Linux image;
- optimise the application for the hardware, by giving each part of the work to the unit that suits it.

<!-- TODO(Roel): check that "payload availability" is described the way you mean it. -->

## The key ideas

Video sent over a wireless network that passes through several devices can lose frames on the way, and a viewer then
sees the video stutter. **Video frame interpolation (VFI)** makes new frames that fit between existing ones, so a
receiver can replace the lost frames with predictions:

<div class="diagram" markdown="0">
--8<-- "assets/diagrams/vfi-concept.svg"
</div>

In this project, the predictions come from a small neural network, **the model**, which runs on the NPU. The model sits
inside a **video pipeline** on the board, which receives the video, decodes it, prepares each frame for the model, and
encodes and sends on the result. Every step of the pipeline runs on the hardware unit that suits it: the VPU decodes
and encodes, the GPU scales, the NPU runs the model, and the CPU runs the application's own logic. This is how the
application exercises the hardware.

The **demonstration** uses three devices. A Raspberry Pi 4B streams a video to the i.MX 8M Plus board. The board
drops frames on purpose, to simulate a lossy network, and recovers them with the model. A computer (a virtual machine)
shows the result next to the same video without recovery.

The project is about using the hardware, not about the quality of the predicted frames. The model is deliberately
small, and these pages concentrate on how the application is designed, built and run.

## How these pages are organised

The pages are in three sections. **Design** explains the ideas and the decisions behind the project: what each part
is for, and why it is built the way it is. **Demonstration** prepares and runs the demo. **Implementation** describes
the tools and libraries used to build each part, and how the project uses them, as a springboard for further
development. Each design page links to the implementation page that realises it, and each implementation page links
back to its design.

To see the project working first, start with the [demonstration overview](demo/overview.md). To understand it, read
the design pages in order. To build on it, go to the implementation pages.

### Design

| Page | What it explains |
| --- | --- |
| [The hardware](design/hardware.md) | The board's processing units, and which unit does which job |
| [Recovering lost frames](design/lost-frames.md) | Why frames are lost, what VFI is, and how a gap of several frames is filled |
| [The model](design/model.md) | The neural network that predicts the missing frames, and how the NPU shaped it |
| [The video pipeline](design/pipeline.md) | The pipeline that the model sits in, from the incoming stream to the outgoing one |

### Demonstration

| Page | What it is for |
| --- | --- |
| [Overview](demo/overview.md) | What the three demos show, and what you should see |
| [Preparing the demos](demo/prepare.md) | Setting up the three devices, once |
| [Running the demos](demo/run.md) | Running each demo, and what to do when something goes wrong |

### Implementation

| Page | What it covers |
| --- | --- |
| [TensorFlow and TensorFlow Lite](implementation/tensorflow.md) | Training the model and exporting it for the NPU |
| [NPU inference](implementation/npu-inference.md) | Running the exported model on the NPU, from Python or C++ |
| [GStreamer](implementation/gstreamer.md) | Building the video pipeline around the model |
| [Yocto](implementation/yocto.md) | Building the Linux image that everything runs on |
| [Measurement](implementation/measurement.md) | Tools to see and time what the hardware is doing |

## Credits

Training data: *Big Buck Bunny*, *Elephants Dream* and *Tears of Steel*, © Blender Foundation, Creative Commons
Attribution (Big Buck Bunny and Tears of Steel: CC BY 3.0; Elephants Dream: CC BY 2.5); Vimeo-90K (Xue et al., IJCV
2019). The test and demo video is the *Sintel* trailer, © Blender Foundation | durian.blender.org, CC BY 3.0. The films
are not in this repository.
