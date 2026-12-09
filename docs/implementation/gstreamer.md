# GStreamer: Building the Pipeline

!!! info "What part of the design this implements"
    [The video pipeline](../design/pipeline.md), and the frame dropping and gap filling of
    [Recovering lost frames](../design/lost-frames.md).

!!! abstract "What this page covers"
    The relay on the board, `streaming/scripts/relay.py`, is built with GStreamer. This page explains what GStreamer
    is, how the relay's two pipelines are put together from its elements, what the Python code between them does,
    and which options change the relay's behaviour. You do not need it to run the demos, but you do need it to change
    what the relay does.

## Tools and Libraries

**GStreamer** is a library for building media pipelines out of small pieces called **elements**. 

* Each element does
one job, such as reading a network stream, decoding video or scaling a frame, and passes **buffers** (here, video
frames or pieces of the stream) to the next element. 
* To create a video processing pipeline, you describe the chain of elements (in code), and GStreamer moves the data
through it. Two neighbouring elements agree on the format of the data they exchange, such as `GRAY8` at 448×256
pixels; this description of a format is called the **caps** (short for capabilities).
* GStreamer comes with elements that do their work on the CPU. If you want to make use of the hardware, NXP adds its own set of elements that use the board's hardware:
`vpudec` and `vpuenc_h264` use the VPU, and `imxvideoconvert_ocl` uses the GPU through OpenCL. Swapping one element
for another is how the relay on the i.MX8 switches a step between the CPU and a hardware unit.

## Two Pipelines, Joined by Python

As the [design](../design/pipeline.md#two-pipelines-joined-by-the-application) explains, the relay is two pipelines
with the application in between. The first pipeline is called **arm A**, the second **arm B**. Two special elements
connect them to Python: `appsink` hands frames out of arm A to Python, and `appsrc` takes frames from Python into
arm B.

<div class="diagram" markdown="0">
--8<-- "assets/diagrams/relay-pipeline.svg"
</div>

## Arm A: Receive and Prepare

| Element | What it does | Why |
| --- | --- | --- |
| `tcpclientsrc` | Connects to the Pi and reads the incoming byte stream | The Pi's sender is the server and the relay connects to it. With `--input`, the relay reads a local MP4 file with `filesrc` instead |
| `tsdemux` | Unpacks the H.264 video from the MPEG transport stream (TS) | TS is a container made of small packets, each with its own sync marker, so the relay can start reading anywhere in a continuous network stream. With a local MP4 file, `qtdemux` does this job |
| `h264parse` | Finds where each frame starts and ends in the H.264 data | The decoder needs whole frames |
| decoder | Turns H.264 into raw frames: `vpudec` (on the VPU) or `avdec_h264` (on the CPU) | The first step offloaded to hardware |
| `queue` | Holds a few frames, and gives everything after it its own thread | See [Threads and queues](#threads-and-queues) |
| scaler | Shrinks each frame from the video's 854×480 to the model's 448×256: `imxvideoconvert_ocl` (on the GPU), or `videocrop ! videoscale` (on the CPU) | The model takes 448×256 frames only (see [The model](../design/model.md#input-grey-frames-at-448256)), and shrinking before the model means every later step handles fewer pixels |
| `videoconvert` | Takes the brightness (Y) plane as a grey image (`GRAY8`) | The model works on grey frames. The scaler kept the YUV format, so this is a copy, with no colour arithmetic |
| `appsink` | Hands each frame to Python | The way out of arm A |


Some notes about the exact implementation follow:

### The Scaler Keeps the YUV Format

As discussed in the [design](../design/pipeline.md#keeping-the-decoders-colour-format), the decoder outputs frames in YUV format, to be fed through the scaler and into the model. This scaler will retain this YUV format, and the model is trained for and uses the brightness (Y) plane. 

`imxvideoconvert_ocl` (GPU scaler) scales in the decoder's own NV12 format (NV12 in, NV12 out), so the `videoconvert` after it (on the CPU)
 only has to copy the Y plane, with no colour conversion and no range conversion.

### Cropping Is Needed Only for the CPU Scaler on VPU Frames

The VPU decoder **pads its frames** to a multiple of 16 pixels (for 480p video, from 854 to 864 columns) and marks the
real picture with crop information. Only the VPU decoder does this: `avdec_h264` (CPU decoder) gives out frames at their true size.

- The **GPU scaler follows the crop information**, so it needs nothing extra.
- The **CPU scaler (`videoscale`) ignores it**, and would scale the padding into the picture. For the CPU scaler, the
  relay therefore inserts a `videocrop` in front of it and sets it when the first frame arrives, from the difference
  between the decoder's frame size and the stream's real picture size. This would define how much the `videocrop` element would crop. With the VPU decoder, this would crop out the extra padding. With the CPU decoder the difference is zero,
  and the crop does nothing.

| Decoder | Scaler | Crop |
| --- | --- | --- |
| VPU | GPU (the default) | not needed: the GPU scaler handles it |
| VPU | CPU | a real crop, worked out at start-up |
| CPU | CPU | present, but set to 0 |

None of the three demos uses a real crop. It matters only when the VPU decoder is combined with the CPU scaler, as in
some of the [measurements](measurement.md).

## The Middle: Python

The Python code between the arms is the method `RandomLossRecovery.on_new_sample` in `relay.py`, which runs once for
every frame that reaches the `appsink`. It implements the steps described in
[Recovering lost frames](../design/lost-frames.md):

1. **Maybe drop the frame.** `RandomFrameDropper` (in `frame_dropper.py`) decides, following the rules in
   [Simulating the loss](../design/lost-frames.md#simulating-the-loss). A dropped frame is simply not passed on.
2. **Look for a gap.** The frame's timestamp is compared with the previous kept frame's. A difference of more than
   one frame period (1/24 s) means that frames are missing, and its size says how many.
3. **Fill the gap** by repeated halving (`gap_fill_plan` in `frame_dropper.py`): each missing frame is predicted by
   the model as the midpoint of two frames that already exist, and gets the timestamp of its own place in the gap.
4. **Push everything in order** into arm B's `appsrc`: first the predicted frames, then the kept frame.

## Arm B: Encode and Send

| Element | What it does | Why |
| --- | --- | --- |
| `appsrc` | Takes the frames that Python pushes in | The way into arm B. With `block=True`, the model waits when arm B falls behind, instead of frames piling up without limit |
| `queue` | Holds a few frames, and gives the encoding its own thread | See [Threads and queues](#threads-and-queues) |
| `videoconvert` → `I420` | Puts the grey frame into the brightness plane of a YUV frame, with neutral colour | The format is fixed to `I420`, so that the encoder never converts it with range handling of its own |
| encoder | `vpuenc_h264` (on the VPU); otherwise `x264enc`, otherwise `avenc_mpeg4` (on the CPU); all at about 2 Mbit/s | The second step offloaded to hardware |
| `mpegtsmux` | Packs the H.264 into an MPEG transport stream | The same container as the Pi's stream |
| `tcpserversink` | Waits for the viewer to connect, then sends | With `sync=True`, frames are sent at the pace of their timestamps, so the video plays in real time |

### The Output Is Given the Video's Frame Rate

An encoder needs to know the real frame rate. Without it, `avenc_mpeg4` assumes 25 fps and drops frames whose
timestamps collide on its 25 fps grid. The relay therefore reads the frame rate from the caps that reach the
`appsink` (24/1) and gives it to the `appsrc`.

## Threads and Queues

A GStreamer pipeline runs in one thread unless something splits it, and a `queue` element does exactly that:
everything after a `queue` runs in a thread of its own. With the queues, decoding, scaling and the model each work on
a different frame at the same time, as described in
[Running the Steps in Parallel](../design/pipeline.md#running-the-steps-in-parallel).

The `appsrc` already hands frames to arm B on its own thread, so the model and the encoder run on different threads
even without the queues (`--no-queues`). The relay's statistics line reports this as `shared_thread: false`.

## Options

`run_relay.sh` and `run_demo2.sh` start the relay with the demo's settings; `python3 relay.py --help` lists every
option. A typical direct call:

```bash
python3 relay.py toy_unet_tflite --host <Pi address> --drop-probability 0.3 --max-drop-run 3
```

| Option | Values (default) | What it chooses |
| --- | --- | --- |
| first argument | `passthrough`, `frame_hold`, `linear_blend`, `toy_unet_tflite` | How missing frames are made. `toy_unet_tflite` is the model; the others are simple methods for comparison |
| `--host`, `--port` | the Pi's address, port (5000) | Where to read the video from |
| `--listen-port` | port (5001) | Where the viewer connects |
| `--decoder` | `auto`, `cpu`, `vpu` (`auto`) | `auto` uses the VPU when it is there |
| `--scaler` | `auto`, `cpu`, `ocl` (`auto`) | `auto` uses the GPU (OpenCL) after the VPU decoder, and the CPU otherwise |
| `--encoder` | `auto`, `vpu`, `x264`, `mpeg4` (`auto`) | `auto` uses the VPU, otherwise x264, otherwise MPEG-4 |
| `--inference` | `npu`, `cpu` (`npu`) | Where the model runs |
| `--model` | a `.tflite` file (`artifacts/vfi_unet.tflite`) | Another model to load |
| `--input` | an MP4 file, as a path or a name in `streaming/videos/` | Read a local file instead of the Pi's stream |
| `--output` | `vm`, `fake`, `file` (`vm`) | `fake` throws the output away and runs as fast as possible, for measuring; `file` saves it to `--output-file` |
| `--no-queues` | | Leave the queues out, to see what they add |
| `--idle-timeout` | seconds (10) | Stop when no frame has arrived for this long, in case the Pi disconnects without closing the connection cleanly |
| `--drop-probability`, `--max-drop-run`, `--seed` | (no dropping), (1), (42) | The simulated loss. Without `--drop-probability`, nothing is dropped; every method except `passthrough` then makes a frame between every pair of frames, doubling the frame rate |

The run scripts set their own values for some of these through environment variables: `PI_HOST`, `PI_PORT`,
`LISTEN_PORT`, `IDLE_TIMEOUT` (60), `DROP_PROBABILITY` (0.3) and `MAX_DROP_RUN` (3). When it finishes, the relay
prints a `relay_stats` line with timing figures, which the [measurement scripts](measurement.md#timing-the-relay) read.

## Common Problems

| What you see | Why, and what to do |
| --- | --- |
| `Unsupported timestamp gap` | The input is not a constant 24 fps, or a gap is longer than `--max-drop-run` allows. Convert the video with `ffmpeg -i in.mp4 -vf fps=24 -c:v libx264 -an out.mp4` |
| `Address already in use` | Another relay is still running. Stop it with `pkill -f relay.py` |

!!! tip "Next"
    [Yocto](yocto.md): the Linux image that the whole pipeline runs on.
