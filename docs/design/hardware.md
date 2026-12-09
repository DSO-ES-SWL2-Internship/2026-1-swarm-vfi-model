# The Hardware: Which Unit Does Which Job

!!! abstract "What this page covers"
    This page introduces the processing units of the i.MX 8M Plus and the idea that the whole project is built
    around: give each part of the application to the hardware unit that was designed for it.

## The Problem: One CPU for Every Job

The video application carries out various heavy, repetitive tasks, such as decoding compressed video, resizing every frame,
running the frames through a neural network, and compressing (i.e. encoding) the result again. 

While it is possible to run all of them in software, i.e. on the CPU (the four Arm Cortex-A53 cores), it is not ideal as it will run slow and inefficiently. This is because the CPU is a general-purpose processor, as opposed to the other hardware units that are specialised to run the various tasks in a fast and efficient manner.

As seen in the demos, the problem with forcing all these tasks onto the CPU is that:

* Running everything on the CPU is slow. In our video application, the output video cannot keep up with a real-time 24 fps video stream.
* These tasks would compete for CPU resources with Linux and other applications that we might want to run.

## The Idea: Offloading to Specialised Units

The i.MX 8M Plus is a system-on-chip (SoC): a single chip that holds the CPU and several specialised processing units,
all sharing the same memory through an interconnect. 

Rather than running all of the tasks on the CPU, we **offload** them, which means to move a job from the CPU to the specialised hardware units.

Through offloading, we are able to run the program faster, and also free up CPU resources, so that it can be used to run Linux, the core application logic, and other applications that we might want to run as well.

<div class="diagram" markdown="0">
--8<-- "assets/diagrams/soc.svg"
</div>

### What Each Unit Is Designed For

| Unit | Designed for | Key facts |
| --- | --- | --- |
| **CPU** (4× Cortex-A53) | General-purpose work; runs Linux | Up to 1.8 GHz · 32 KB + 32 KB L1 per core · 512 KB shared L2 · NEON SIMD |
| **VPU** | Video decoding and encoding | Decode 1080p60: H.265 (incl. 10-bit), H.264, VP9, VP8 (G1 + G2) · Encode 1080p60: H.264, H.265 (VC8000E) |
| **3D GPU** (GC7000UL) | 3D graphics, and general parallel computing | 2 shaders, 16 GFLOPS (FP32) · OpenGL ES 3.x, Vulkan, OpenCL 1.2 · can run neural networks in INT8 or FP16 |
| **NPU** | Neural network inference | 2.3 TOPS · fixed-point INT8 / INT16 only |
| **G2D** (2D GPU, GC520L) | 2D work: scaling, colour conversion, blending | A separate engine; shares a power domain and logic with the 3D GPU |

Every unit shares one DRAM (32-bit LPDDR4-4000 or DDR4-3200, up to 8 GB, with inline ECC), which the interconnect
(the Network-on-Chip, NoC) connects to all of them. The chip also has a Cortex-M7 microcontroller core and a HiFi 4
DSP, which this project does not use. 

The specifications come from NXP's i.MX 8M Plus fact sheet, datasheet and
Machine Learning User's Guide (UG10166); see the
[credits](https://github.com/DSO-ES-SWL2-Internship/2026-1-swarm-vfi-model#credits-and-references).

## The NPU, the Focus of the Project

The NPU is the unit built for neural network inference, and running the project's model on it is the main goal.

Two properties of the NPU guide the design of the model and of the application around it:

- **It computes in fixed point only.** The NPU works with whole numbers (INT8 or INT16), not floating-point numbers.
  A model has to be *quantised* before it can run there: its values are stored as 8-bit integers together with a
  scale that maps them back to real numbers. Any operation left in floating point falls back to the CPU.
- **Only some operations are supported.** The NPU is only able to run and accelerate a select set of operators, as outlined in [NXP's list for the VX delegate](https://github.com/nxp-imx/tflite-vx-delegate-imx/blob/lf-6.18.20_2.0.0/op_status.md). When attempting to run a model on the NPU with operators outside of this list, the model inference will 'fallback' to using the CPU.

[The model](model.md) explains how these constraints shaped the network.

## How This Project Assigns the Work

Each step of the application runs on the unit whose design matches it:

| Step | Unit | Why this unit |
| --- | --- | --- |
| Receive the video, drop and detect lost frames, run the application logic | CPU | Control and bookkeeping, which is what a general-purpose processor is for |
| Decode the H.264 video | VPU (decoder) | Video decoding is the decoder's only job |
| Scale each frame down to the model's size | 3D GPU (OpenCL) | Scaling repeats the same small calculation for every pixel, which suits a GPU's many parallel units |
| Predict the missing frames | NPU | The model is a neural network, which is what the NPU is for |
| Encode the result as H.264 | VPU (encoder) | Video encoding is the encoder's only job |

The G2D can also scale frames, and the measurement scripts include it as an alternative, but the application uses
the 3D GPU for scaling. The same application can also be told to run every step on the CPU. Comparing the two is the
point of the second and third demos (see the [demonstration overview](../demo/overview.md)).

## Limitations

- **Offloading one step speeds up the whole only if that step was the slowest.** [The video pipeline](pipeline.md)
  explains why.

!!! info "Implemented with"
    - [NPU inference](../implementation/npu-inference.md): how an application hands the model to the NPU
    - [GStreamer](../implementation/gstreamer.md): which pipeline elements use the VPU and the GPU
    - [Measurement](../implementation/measurement.md): how to see which unit is working
