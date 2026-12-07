# Demonstration overview

!!! abstract "What this page covers"
    This page explains what the three demos are meant to show, and what you should see when each one runs correctly.
    Read it before you prepare the devices, so that you know what you are aiming for.
    [Preparing the demos](prepare.md) then sets up the devices, and [Running the demos](run.md) runs them.

## The three devices

The demos use three devices on the same Wi-Fi network:

<div class="diagram" markdown="0">
--8<-- "assets/diagrams/demo-setup.svg"
</div>

| Device | Role | What runs there |
| --- | --- | --- |
| **Raspberry Pi 4B** | Plays the part of a camera: streams a video file over the network | `sender.py` |
| **i.MX 8M Plus board** | The *relay*: drops frames on purpose, recovers them with the model, and streams the result on | `relay.py`, and `hw_monitor.py` to show the load |
| **VM** (a virtual machine on your computer) | Shows the result next to the same video without recovery | `demo_viewer.py` |

The video is the *Sintel* trailer at 480p and 24 fps. The relay drops frames as described in
[Recovering lost frames](../design/lost-frames.md#simulating-the-loss), and the viewer shows two panels side by side.
The left panel, **Without VFI**, is a recording made beforehand on the VM, with the same frames dropped and the
previous frame held in their place. The right panel, **With VFI**, is the live stream from the relay, with the same
frames dropped and recovered by the model.

## The three demos

| Demo | What it shows | Relay command (run on the i.MX8) |
| --- | --- | --- |
| **1. Full pipeline** | The full working setup: lost frames are recovered on the i.MX 8M Plus board | `./run_relay.sh` |
| **2. All CPU** | The performance of the setup using only the CPU, without the other specialised hardware units | `./run_demo2.sh cpu` |
| **3. With hardware** | The full working setup with the load monitor, to show the utilisation of the other hardware units | `./run_demo2.sh hw` |

Demos 1 and 3 use the same pipeline, with each step on its hardware unit. Demo 3 adds the load monitor, so that it can
be compared with Demo 2, which runs every step on the CPU: software decoding, software scaling, the model on four CPU
threads, and a software encoder.

## What to expect

In every demo, both panels in the viewer are **grey and small (448×256)**, because the viewer shows everything the way
the model sees it (see [The model](../design/model.md#grey-frames-at-448256)). The two panels start together when the
first recovered frame arrives and then run roughly side by side; they are not matched frame for frame.

**Demo 1, full pipeline.** The left panel stutters wherever frames were dropped. The right panel plays the same
moments more smoothly, because the missing frames have been replaced by predictions. The predictions are not sharp:
the model is small and was not tuned for quality, as the project is about the hardware.

**Demo 2, all CPU.** The right panel lags behind, because the CPU cannot keep up with real time when it does every
step itself, and the run takes longer than the trailer. In the load monitor, all four CPU cores stay close to full,
and the NPU, GPU and VPU rows stay close to zero.

**Demo 3, with hardware.** The right panel keeps up with real time. In the load monitor, fewer CPU cores are busy than
in Demo 2, the VPU rows show frames being decoded and encoded, and the GPU and NPU rows show that those units are
working.

## Limitations of the demos

- **The loss is simulated.** The relay drops frames after decoding them; it does not run over a real lossy network.
- **One video.** All the demos use the same trailer, at 480p and 24 fps.
- **The load monitor shows whether a unit is working, not how busy it is.** See
  [Measurement](../implementation/measurement.md#watching-the-hardware-live).

!!! tip "Next"
    [Prepare the demos](prepare.md): set up the three devices once.
