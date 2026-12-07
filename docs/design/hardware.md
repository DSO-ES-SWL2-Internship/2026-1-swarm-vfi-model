# The hardware: which unit does which job

!!! abstract "What this page covers"
    This page introduces the processing units of the i.MX 8M Plus and the idea that the whole project is built
    around: give each part of the application to the unit that was designed for it. The other design pages build on
    this one, so it is the place to start.

## The problem: one CPU for every job

A video application does several kinds of heavy, repetitive work: it decodes compressed video, resizes every frame,
runs a neural network on the frames, and compresses the result again. The board's CPU, four Arm Cortex-A53 cores,
can do all of it in software. The CPU is general-purpose, though, so each of these jobs takes it far more effort than
it would take hardware built for that one job, and all of them compete for the same four cores as Linux and the
application itself.

## The idea: offloading to specialised units

The i.MX 8M Plus is a system-on-chip (SoC): a single chip that holds the CPU and several specialised processing units,
all sharing the same memory through an interconnect. Moving a job from the CPU to a unit designed for it is called
**offloading**. A specialised unit does its job with less effort than the CPU, and every job it takes over leaves the
CPU free for the work that only the CPU can do, such as running Linux and the application's own logic.

<div class="diagram" markdown="0">
--8<-- "assets/diagrams/soc.svg"
</div>

### What each unit is designed for

| Unit | Designed for | Key facts |
| --- | --- | --- |
| **CPU** (4× Cortex-A53) | General-purpose work; runs Linux | Up to 1.8 GHz · 32 KB + 32 KB L1 per core · 512 KB shared L2 · NEON SIMD |
| **VPU** | Video decoding and encoding | Decode 1080p60: H.265 (incl. 10-bit), H.264, VP9, VP8 (G1 + G2) · Encode 1080p60: H.264, H.265 (VC8000E) |
| **3D GPU** (GC7000UL) | 3D graphics, and general parallel computing | 2 shaders, 16 GFLOPS (FP32) · OpenGL ES 3.x, Vulkan, OpenCL 1.2 · can run neural networks in INT8 or FP16 |
| **NPU** | Neural network inference | 2.3 TOPS · fixed-point INT8 / INT16 only |
| **G2D** (2D GPU, GC520L) | 2D work: scaling, colour conversion, blending | A separate engine; shares a power domain and logic with the 3D GPU |

Every unit shares one DRAM (32-bit LPDDR4-4000 or DDR4-3200, up to 8 GB, with inline ECC), which the interconnect
(the Network-on-Chip, NoC) connects to all of them. The chip also has a Cortex-M7 microcontroller core and a HiFi 4
DSP, which this project does not use. The specifications come from NXP's i.MX 8M Plus fact sheet, datasheet and
Machine Learning User's Guide (UG10166); see the
[credits](https://github.com/DSO-ES-SWL2-Internship/2026-1-swarm-vfi-model#credits-and-references).

## The NPU, the focus of the project

The NPU is the unit built for neural network inference, and running the project's model on it is the main goal.
Three properties of the NPU shape the design of the model and of the application around it:

- **It computes in fixed point only.** The NPU works with whole numbers (INT8 or INT16), not floating-point numbers.
  A model has to be *quantised* before it can run there: its values are stored as 8-bit integers together with a
  scale that maps them back to real numbers. Any operation left in floating point falls back to the CPU.
- **It is optimised for one scale per layer.** Quantisation can use one scale for a whole layer (*per-tensor*) or
  one for each output channel (*per-channel*). NXP recommends per-tensor for this NPU, so the project's model uses it.
- **It compiles the network on the first run.** The first time a model runs, the NPU's software compiles it into
  commands for the hardware, so the first inference is slow. The compiled result can be cached for later runs.

[The model](model.md) explains how these constraints shaped the network.

## How this project assigns the work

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

- **Offloading moves the computing, not the memory traffic.** All units share one DRAM, so a frame that passes from
  unit to unit is still read and written in the same memory.
- **A unit helps only if the software can use it.** The NPU runs only the operations that its compiler supports,
  and an unsupported or floating-point operation falls back to the CPU without an error.
- **Offloading one step speeds up the whole only if that step was the slowest.** [The video pipeline](pipeline.md)
  explains why.

!!! info "Implemented with"
    - [NPU inference](../implementation/npu-inference.md): how an application hands the model to the NPU
    - [GStreamer](../implementation/gstreamer.md): which pipeline elements use the VPU and the GPU
    - [Measurement](../implementation/measurement.md): how to see which unit is working
