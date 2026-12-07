# Demonstration overview

!!! abstract "What this page covers"
    This page explains what the three demos are meant to show, and what you should see when each one runs correctly. After understanding the demos, you can refer to [Preparing the demos](prepare.md) to set the devices for the demos, and [Running the demos](run.md) to run them.

## The three devices

The demos use three devices on the same Wi-Fi network:

<div class="diagram" markdown="0">
--8<-- "assets/diagrams/demo-setup.svg"
</div>

| Device | Role | What runs there |
| --- | --- | --- |
| **Raspberry Pi 4B** | Streams a video file to the i.MX8 over the network | `sender.py` |
| **i.MX 8M Plus board** | The *relay*: drops frames on purpose, recovers them with the model, and streams the result to the VM | `relay.py`, and `hw_monitor.py` to show the load |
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
| **2. All CPU** | The performance and hardware utilisation of the setup _using only the CPU_, without the other specialised hardware units | `./run_demo2.sh cpu` |
| **3. With hardware** | The same video pipeline but with various tasks offloaded to the hardware units, to demonstrate performance improvement and hardware utilisation | `./run_demo2.sh hw` |

Demos 1 and 3 use the same pipeline, with each step offloaded to the different hardware units (rather than running all on the CPU). The difference is that demo 3 adds the load monitor. 

Demo 3 is meant to be shown in comparison to demo 2, to demonstrate the effect on performance and hardware utilisation (% usage) when everything runs on the CPU (demo 2) and when there is hardware offloading (demo 3).

## What to expect

In every demo, both panels in the viewer are **grey and small (448×256)**, which is the same format the the model is trained on and needs as an input (see [The model](../design/model.md#grey-frames-at-448256)). The two panels start together when the
first recovered frame arrives and then contineu running side by side at their own respective paces.

**Demo 1, full pipeline.** 
* The left panel (video with dropped frames) stutters wherever frames were dropped. 
* The right panel (video with recovered frames) plays the same
moments more smoothly, because the missing frames have been replaced by predictions.
* Note that the predictions are not sharp/high quality. Since the project is about the hardware, the model chosen is small and not tuned for quality.

**Demo 2, all CPU.** 
* The right panel (video with recovered frames) lags behind, because the CPU cannot keep up with real time when it does every
step itself, and the run takes longer than the trailer. 
* With the load monitor (`hw_monitor.py`) open, all four CPU cores stay close to full, and the NPU, GPU and VPU rows stay close to zero.

**Demo 3, with hardware.** 
* The right panel keeps up with real time. 
* With the load monitor open, fewer CPU cores are busy than
in Demo 2. Additionally, the VPU rows show frames being decoded and encoded, and the GPU and NPU rows show that those units are
working.

## Limitations of the demos

- **The loss is simulated.** The relay drops frames after decoding them; it does not run over a real lossy network.
- **The load monitor shows whether a unit is working, not how busy it is.** See
  [Measurement](../implementation/measurement.md#watching-the-hardware-live).

!!! tip "Next"
    [Prepare the demos](prepare.md): set up the three devices once.
