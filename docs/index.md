# Exploring Hardware Usage of i.MX 8M Plus

!!! abstract "What the whole site is about"
    This site documents an internship project on NXP's i.MX 8M Plus. It is written for an engineer who wants to
    understand the project, run its demos, and use its tools and processes for further work. 
    
!!! abstract "What this page covers"
    This page states the project's aims, gives an overview of its key ideas, and points to the pages that go
    into each of them.

## Aims

The i.MX 8M Plus is a system-on-chip with several kinds of processing unit: a CPU, a GPU, a video processing unit
(VPU) and a neural processing unit (NPU). The project set out to:

- **Exploration:** find out how the board's hardware units can best be used to improve the speed and/or reliability of a wireless link (i.e. *payload availability*);
- **Development:** learn and document how software for such an application is developed for the board, from training a model to
  building the board's Linux image;
- **Optimisation:** optimise the application for the hardware, by giving each part of the work to the unit that suits it.

## Overview of Key Ideas

### Application - Video Frame Interpolation (VFI)
Video sent over a wireless network that passes through several devices can lose frames on the way. Someone watching on the receiving end would see the video stutter.

To reduce this stuttering, **Video frame interpolation (VFI)** replaces these lost frames by generating and inserting new frames between existing ones:

<div class="diagram" markdown="0">
--8<-- "assets/diagrams/vfi-concept.svg"
</div>

### Implementation
In this project, the predictions come from a small neural network, **the model**, which runs on the NPU. 

The model sits
inside a **video pipeline** on the board. The video pipeline prepare the frames to be fed into the model, runs the model inference, and makes use of the generated frame to assemble the smoother output video.

The project attempts **hardware utilisation** by offloading the various tasks of the video pipeline to various hardware units. For example, the VPU decodes
and encodes the MP4 video, the GPU adjusts the video's resolution and the NPU speeds up the machine learning model.

### Project Demo
The demo uses three devices. 
1. A Raspberry Pi 4B streams a video to the i.MX 8M Plus board. 
2. The i.MX 8M Plus drops frames on purpose, to simulate a lossy network. It then recovers them with the model. 
3. This recovered video stream is forwarded to a a computer (a virtual machine), so that a side-by-side comparison (lossy vs recovered) can be shown.

### Focus of Project
The project is focuses on using the hardware, exploring its how to use the hardware and why we might want to use the hardware (thorugh the benefits that it provides).

As such, the project doesn't optimise the visual quality produced by the VFI model. 
* A small model is used for demonstration purposes, and also because a smaller model would allow for faster prototyping (i.e. faster model training and deployment). 
* While optimisations to improve the quality of VFI is not explored, this documentation still shares about its basic implementation.

## How these pages are organised

The pages are in three sections. 
1. **Design** explains the ideas and the decisions behind the project: what each part is for, and why it is built the way it is.
2. **Demonstration** talks about the project demos, and how to prepare and run them. 
3. **Implementation** describes
the tools and libraries used to build each part, and how the project uses them. This section can be used as a springboard for further
development. 

Recommended reading order:
1. To see the project working first, start with the [demonstration overview](demo/overview.md). 
2. To understand it, read the design pages in order. 
3. To build upon it, go to the implementation pages.

### Design

| Page | What it explains |
| --- | --- |
| [The hardware](design/hardware.md) | The board's processing units, and which unit does which job |
| [Recovering lost frames](design/lost-frames.md) | Why frames are lost, what VFI is, and how a gap of several frames is filled |
| [The model](design/model.md) | The neural network that predicts the dropped frames, and how the NPU shaped it |
| [The video pipeline](design/pipeline.md) | The pipeline that the model sits in, to process the incoming video stream, and to send out the processed one |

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
