# Running the demos

!!! abstract "What this page covers"
    This page runs the three demos, one after another, and explains how to read the load monitor. It assumes the
    devices are ready ([Preparing the demos](prepare.md)); what each demo should show is described in the
    [demonstration overview](overview.md). Problems you may meet along the way are covered at the end.

## The order to start things in

The three programs connect to each other in a fixed way. The Pi's sender waits for the relay to connect to it. The
relay, however, connects to the Pi only once the viewer has connected to the relay, so that no frame is sent before
anyone can watch it. This leads to one rule: **the sender must already be running when you press Connect in the
viewer.** These pages always start the programs in the same order: Pi, then board, then VM.

If the relay has not run since the model last changed, run the check at the end of
[Preparing the demos](prepare.md#check-that-everything-is-ready) first. It makes the NPU compile the model, which
otherwise delays the start of the first demo. The relay prints how long this *warm-up* took.

## Demo 1: the full pipeline

=== "1. Pi"

    ```bash
    cd ~/vfi/streaming/scripts
    ./run_sender.sh
    ```

    The sender prints `Listening on 0.0.0.0:5000 -- waiting for receiver to connect...`.

=== "2. i.MX8"

    ```bash
    cd ~/vfi/streaming/scripts
    PI_HOST=<Pi address> ./run_relay.sh
    ```

    Wait for `Listening on 0.0.0.0:5001 for the VM to connect...`. (Without `PI_HOST`, the relay uses the default
    address, `172.20.10.2`.)

=== "3. VM"

    ```bash
    cd streaming/scripts
    python3 demo_viewer.py --host <board address> --connect
    ```

    A window opens with the two panels, and the video starts. Without `--connect`, press **Connect** yourself.

What you should see is described in the [overview](overview.md#what-to-expect). The sender and the relay stop when
the video ends. To run the demo again, start the sender and the relay again, then press **Connect**.

## Demo 2: all on the CPU

This demo needs **two terminal windows on the board**: one for the relay and one for the load monitor.

=== "1. Pi"

    ```bash
    cd ~/vfi/streaming/scripts
    ./run_sender.sh
    ```

=== "2. i.MX8, window 1"

    ```bash
    cd ~/vfi/streaming/scripts
    PI_HOST=<Pi address> ./run_demo2.sh cpu
    ```

=== "3. i.MX8, window 2"

    ```bash
    cd ~/vfi/streaming/scripts
    python3 hw_monitor.py
    ```

=== "4. VM"

    ```bash
    cd streaming/scripts
    python3 demo_viewer.py --host <board address> --connect
    ```

In this mode the relay runs every step on the CPU: software decoding (`avdec_h264`), software scaling, the model on
four CPU threads, and a software encoder (MPEG-4). The relay's output is also saved to `/tmp/demo2_cpu.log` on the
board.

## Demo 3: with the hardware units

Demo 3 is run exactly like Demo 2, with one change in the board's first window:

```bash
PI_HOST=<Pi address> ./run_demo2.sh hw
```

This runs the relay's normal path: VPU decoding, GPU scaling, the model on the NPU and VPU encoding. Its output is
saved to `/tmp/demo2_hw.log`.

## Reading the load monitor

`hw_monitor.py` redraws its screen every 0.1 s (`--interval` changes this). Each figure is an average over the last
second, so the numbers stay steady while the screen updates.

| Row | What it shows |
| --- | --- |
| CPU 0–3 | How busy each of the four CPU cores is, in percent |
| GPU | The GPU's load, as reported by its driver |
| NPU | The NPU's load, as reported by the same driver |
| VPU decode / encode | Frames per second through the video decoder and encoder. The VPU has no load counter, so the monitor counts its frames instead |

The GPU and NPU rows show **whether** a unit is working, not reliably how busy it is, so read them as "on" or "off"
rather than as a percentage. The G2D has no load counter at all, and the monitor says so. If the GPU and NPU rows
are missing, the debug file system is not mounted: run `mount -t debugfs none /sys/kernel/debug`.

<!-- TODO(Roel): the old docs said the GPU/NPU rows "count idle cycles" (from your investigation); hw_monitor.py's
     header says they are "the galcore driver's busy %". Decide which is right, fix the other, and say here what you
     found and how. -->

## Changing the frame loss

The relay's drop settings come from environment variables, with the demo's values as defaults:

```bash
DROP_PROBABILITY=0.2 MAX_DROP_RUN=2 ./run_relay.sh --seed 7
```

The "Without VFI" video on the VM must be made again with the same three values (see
[Get the videos](prepare.md#get-the-videos)); otherwise the two panels stutter in different places.

## When something goes wrong

| What you see | Why, and what to do |
| --- | --- |
| The relay prints nothing after "Listening on 0.0.0.0:5001" | It is waiting for the viewer. Press **Connect**, or start the viewer with `--connect` |
| The viewer connects, but no video appears | The sender was not running when the relay tried to reach the Pi. Start again in the order Pi, board, VM |
| `Address already in use` on port 5001 | An earlier relay is still running. Stop it with `pkill -f relay.py` |
| `Missing local video(s)` in the viewer | `streaming/videos/stuttering_burst.mp4` or the trailer is missing on the VM. See [Get the videos](prepare.md#get-the-videos) |
| The viewer does not start: `No module named 'gi'` | It ran in a Python virtual environment that cannot see the system's packages. Run `deactivate`, or use `/usr/bin/python3` |
| The first frame takes a long time | The NPU is compiling the model. This happens once after every model change; run the relay once before you present |
| `Unsupported timestamp gap` | The input video is not a constant 24 fps. Convert it with `ffmpeg -i in.mp4 -vf fps=24 -c:v libx264 -an out.mp4` and use the result |
| The relay says `running on CPU, NOT the NPU` | It did not find `/usr/lib/libvx_delegate.so`: the board is not running the project's image |
| The stutter on the left does not match the right | The "Without VFI" video was made with other drop settings than the relay's. Make it again with the relay's values |
| The board does not answer SSH | Its Wi-Fi did not connect. Use the serial console, as in [Join the network](prepare.md#join-the-network) |

!!! warning "Run the right copy of the code"
    If the board has more than one copy of the repository, running the relay from an older one runs an old relay
    with an old model. Always start from `~/vfi/streaming/scripts`. The relay prints the model it loads
    (`toy_unet_tflite: model vfi_unet.tflite`).
