# The video pipeline

!!! abstract "What this page covers"
    The model on its own only turns two frames into one. This page describes the video pipeline that the model sits
    in: the harness that turns a compressed video stream into frames for the model, and the model's frames back into
    a stream. It explains the steps of the pipeline, why it is split in two, and why its steps run side by side.

## The problem: from a stream to frames and back

The video arrives at the board as a compressed H.264 stream over the network, and it has to leave the same way. The
model, on the other hand, needs uncompressed grey frames of 448×256 pixels (see [The model](model.md)). Something has
to turn the stream into frames the model can use, pass the frames to the model, and turn the result back into a
stream, continuously and fast enough to keep up with the video.

## The idea: a chain of steps

A *video pipeline* is a chain of steps in which each step does one job on a frame and passes the result to the next.
The relay on the board uses these steps:

1. **Receive** the stream from the network and unpack the video from it.
2. **Decode** the compressed video into frames.
3. **Scale** each frame down to the model's size, and keep only its brightness (grey).
4. **Recover**: drop frames to simulate the loss, and fill each gap with the model.
5. **Encode** the frames back into compressed video.
6. **Send** the stream on to the viewer.

Each step runs on the unit that suits it, as described in [The hardware](hardware.md#how-this-project-assigns-the-work):

<div class="diagram" markdown="0">
--8<-- "assets/diagrams/demo-setup.svg"
</div>

## Design decisions

### Two pipelines, joined by the application

A pipeline step normally takes one frame in and gives one frame out. The recovery step does not fit that pattern: it
needs two frames at once (the frames on either side of a gap), and it sometimes gives out more frames than it
received. The relay is therefore built as **two pipelines with the application in between**. The first pipeline
receives, decodes and scales, and hands each frame to the application. The application drops frames, fills the gaps
with the model, and hands the frames in order to the second pipeline, which encodes and sends them. Between the two
pipelines the application is free to do whatever it needs.

### Steps that work side by side

If one thread of execution runs every step, each frame has to go through all the steps before the next frame can
start, and the time per frame is the sum of the times of all the steps. If instead every step gets its own thread,
with a small buffer (a *queue*) between neighbouring steps, the steps work on different frames at the same time. This
is the same idea as an assembly line: once the line is full, a finished frame comes out every time the **slowest**
step finishes one.

<div class="diagram" markdown="0">
--8<-- "assets/diagrams/threads-queues.svg"
</div>

Both timelines use the same time scale; the length of each step is only an illustration. This is also the idea
behind the offloading: moving a step to faster hardware speeds up the pipeline only if that step was the slowest one.

### Keeping the decoder's colour format

The decoder gives out frames in a YUV format, in which the brightness (Y) is stored separately from the colour (U and
V). The brightness on its own is exactly the grey image the model needs. The scaling step therefore keeps the YUV
format, so that taking the grey image afterwards is a plain copy of the brightness, with no colour arithmetic.

### A container made for streaming

Compressed video has to be wrapped in a *container* that says where each frame starts and ends. Video files usually
use MP4, which keeps its index of the frames in one place, so a player needs that index before it can play anything.
The relay receives and sends **MPEG transport stream** (MPEG-TS) instead: a container made of small packets, each with
its own sync marker, so a receiver can start reading anywhere in a continuous network stream.

### Sending at the video's own pace

The second pipeline sends frames at the pace given by their timestamps, so the viewer receives the video in real time,
not as fast as the board can produce it. When encoding falls behind, the application waits before handing over more
frames, instead of collecting frames without limit.

## Limitations

- **The input must be constant 24 fps H.264.** The gap detection relies on a constant frame rate, so another video
  has to be converted first.
- **The output is grey and small.** The pipeline sends on the model's own 448×256 grey frames, not the full-colour
  video it received.
- **The network connections use TCP**, which resends lost data rather than losing it. The real loss of a multi-hop
  network is not reproduced; the loss is simulated inside the pipeline (see
  [Recovering lost frames](lost-frames.md#limitations)).

!!! info "Implemented with"
    - [GStreamer](../implementation/gstreamer.md): the library the relay's two pipelines are built with, and the
      elements behind each step
