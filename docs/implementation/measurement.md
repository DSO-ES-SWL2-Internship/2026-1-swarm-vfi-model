# Measurement: evaluating the setup

!!! info "Implements"
    The checks behind [The hardware](../design/hardware.md) and [The video pipeline](../design/pipeline.md): which
    unit is doing which job, how long each step takes, and what each offload changes.

!!! abstract "What this page covers"
    Once the setup runs, the next question is how well it uses the hardware. This page describes the tools the project
    uses to find out, from a live view of the load on each unit to scripts that time the model, the relay and the
    pipeline one change at a time. It describes how to run them and how to read their output; it does not list
    results.

## Working practices

A few habits make measurements on the board trustworthy:

- **Check the board with `benchmark_model` first** after any change to the model or to the image. It takes a minute
  and shows whether the NPU still works.
- **Change one thing at a time**, both when training and when measuring, so that a difference has only one cause.
- **Measure before you believe.** Time a change before assuming that it helps.
- **Write down the settings with every number.** Frames per second mean little without the resolution, the delegate
  and the number of threads.

## Watching the hardware live

`streaming/scripts/hw_monitor.py` shows the load on every unit in one screen, next to any running pipeline. It only
reads counters, so it does not disturb what it watches:

```bash
mount -t debugfs none /sys/kernel/debug      # once per boot
python3 hw_monitor.py                        # --interval 0.1 (seconds), --csv load.csv to save every sample
```

[Reading the load monitor](../demo/run.md#reading-the-load-monitor) explains its rows. For a quick look at the four CPU
cores only, `htop` is in the image as well, and `top` shows one row per core after you press ++1++.

The monitor's figures have limits that are worth knowing before you read too much into them:

- **The CPU figures include the monitor itself**, about 1% of one core.
- **The GPU and NPU figures come from the GPU driver's load counter.** Use them to see whether a unit is working,
  not as an exact percentage.
- **The VPU has no load counter.** The monitor counts the decoder's and the encoder's interrupts instead, and shows
  them as frames per second.
- **The G2D has no load counter at all**, so its work cannot be seen.

## Timing a model

TensorFlow Lite includes a benchmark tool on the board, `benchmark_model`. It is the quickest way to time a model on
each unit:

```bash
B=/usr/bin/tensorflow-lite-2.19.0/examples/benchmark_model
M=$HOME/vfi/artifacts/vfi_unet.tflite

$B --graph=$M --num_runs=100                                        # CPU, one thread
$B --graph=$M --num_runs=100 --num_threads=4                        # CPU, four threads
$B --graph=$M --num_runs=100 --warmup_runs=5 \
   --external_delegate_path=/usr/lib/libvx_delegate.so              # NPU
USE_GPU_INFERENCE=1 $B --graph=$M --num_runs=3 --warmup_runs=1 \
   --external_delegate_path=/usr/lib/libvx_delegate.so              # GPU
```

Read the `Inference (avg)` figure, in microseconds. The warm-up runs keep the NPU's one-off compiling out of the
average. The tool feeds the model random input, which is fine for timing a convolutional network, because it does
the same amount of work whatever the pixel values are. The GPU command uses fewer runs because each run takes much
longer there.

`model/experiments/benchmarks/benchmark_backends.sh` runs the same three backends over one or more models and writes
a table of the average times to `outputs/benchmarks/`.

## Timing the relay

When the relay finishes, it prints a `relay_stats` line: the time from the first to the last encoded frame (leaving
out start-up and the NPU's warm-up), the CPU time used by the relay and by the whole board over the same span, and the
average time per frame of each step. For measuring, run the relay on a local file as fast as it can go, so that the
network and real-time pacing do not hide its speed:

```bash
python3 relay.py toy_unet_tflite --input sintel_trailer-480p.mp4 --output fake
```

`streaming/experiments/relay_bench.py` uses this to measure what each offload adds. It runs the relay several times,
moving one step at a time from the CPU to its hardware unit (all CPU, then the VPU decoder, the GPU scaler, the NPU,
and finally the VPU encoder), each without and with the queues, and tabulates the `relay_stats` figures.

```bash
python3 streaming/experiments/relay_bench.py      # on the board; --repeats N, --match TEXT
```

## Timing the pipeline without the model

These scripts in `streaming/experiments/` look at the video steps on their own. They are one-off investigations,
kept so that a measurement can be repeated; the demo does not use them. Run them on the board unless noted.

| Script | What it measures |
| --- | --- |
| `pipeline_bench.py` | Decode, scale and encode on the CPU, VPU and G2D, without and with queues, and compares the time per frame with the sum and with the slowest of the step times |
| `codec_suite.py` | Every combination of decoder, scaler and encoder at 480p, 720p and 1080p: speed, CPU time and load. `plot_codec_suite.py` and `plot_utilisation.py` plot its results on the VM (they need `matplotlib`) |
| `trace_buffers.py` | How a frame is handed from one unit to the next: what kind of memory holds it, and whether it is copied |
| `scaler_tlb.py` | Why the CPU scaler is slower on frames from the VPU than on ordinary memory |
| `test_g2d_colour.sh` | Which colour setting gives the right grey when the G2D scales |

The `README.md` in that folder describes each script and where it writes its results. One caveat applies to
`codec_suite.py`: its CPU encoder is MPEG-4, not H.264, so its CPU and VPU encoding times are not a like-for-like
comparison.

## Comparing videos

| Script | What it does |
| --- | --- |
| `streaming/scripts/make_burst_demo.sh` | On the VM: runs the relay's frame dropping and recovery on the CPU on a local video, and makes a side-by-side video of the result with and without recovery. It needs the Python environment from [TensorFlow and TensorFlow Lite](tensorflow.md#set-up-the-python-environment), because it runs the model on the VM, and that environment must be created with `--system-site-packages` so that it also sees GStreamer |
| `streaming/experiments/compare_videos.sh` | On the VM: plays an original and a received video side by side, scaled up |

The quality of the model's predictions is measured separately, with `model/evaluate.py`
([Evaluate it](tensorflow.md#evaluate-it)).

## Limitations of the measurements

- **Timings on the board vary from run to run.** Linux runs other work at the same time, so repeat each run (most
  scripts take `--repeats`) and compare results measured the same way.
- **Load is not the same as speed.** A unit that shows as busy is not necessarily the step that limits the pipeline;
  the slowest step does (see [Steps that work side by side](../design/pipeline.md#steps-that-work-side-by-side)).
- **The counters are indirect** for the GPU, the NPU and the VPU, as described above.
