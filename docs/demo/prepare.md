# Preparing the demos

!!! abstract "What this page covers"
    This page sets up the three devices so that they can run the demos. Each device needs setting up only once. The
    steps go device by device, and at the end a short set of checks confirms that everything is ready. To understand
    what the devices will do, read the [demonstration overview](overview.md) first.

## What you need

| Device | What the project used | Notes |
| --- | --- | --- |
| **VM** | Ubuntu 22.04.5 LTS on VMware, 10 virtual CPUs, 7 GB RAM; Python 3.10.12, GStreamer 1.20.3, ffmpeg 4.4.2 | Other recent Ubuntu versions are likely to work, but these are the versions the project was tested with |
| **Raspberry Pi** | Raspberry Pi 4B <!-- TODO(Roel): add the Pi's OS and version, Python and GStreamer versions: `cat /etc/os-release`, `python3 --version`, `gst-launch-1.0 --version` --> | Only streams a file, so it needs very little |
| **i.MX 8M Plus board** | NXP i.MX 8M Plus EVK, booting from an SD card with the project's Linux image | The image already contains everything the relay needs |
| **Network** | One Wi-Fi network that all three devices join (the project used a phone hotspot) | The board and the Pi must be able to reach each other, and the VM must be able to reach both |

!!! info "Network addresses used in these pages"
    The scripts default to the addresses that the phone hotspot gave out: **Pi `172.20.10.2`** and **board
    `172.20.10.10`**. A hotspot or router hands out addresses by DHCP, so yours are likely to be different. Find each
    device's address as described below, then tell the scripts: set `PI_HOST=<Pi address>` when you start the relay,
    and pass `--host <board address>` to the viewer.

## 1. The VM

### Get the code

=== "With git"

    ```bash
    git clone https://github.com/DSO-ES-SWL2-Internship/2026-1-swarm-vfi-model.git
    cd 2026-1-swarm-vfi-model
    ```

    Later, `git pull` brings in updates.

=== "Without git"

    ```bash
    wget https://github.com/DSO-ES-SWL2-Internship/2026-1-swarm-vfi-model/archive/refs/heads/master.zip
    unzip master.zip
    cd 2026-1-swarm-vfi-model-master
    ```

    To update later, download it again. (`sudo apt install unzip wget` if either is missing.)

The rest of these pages give paths inside this folder, the *repository folder*.

### Install the system packages

```bash
sudo apt install ffmpeg python3-gi gir1.2-gtk-3.0 \
    gstreamer1.0-tools gstreamer1.0-gtk3 gstreamer1.0-libav \
    gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly
```

`ffmpeg` makes the "Without VFI" video in the next step, and the other packages run the viewer: its window (GTK) and
its GStreamer pipelines, used from Python through PyGObject (`python3-gi`). The demo needs only the system's own
`python3` and these packages. The Python environment with TensorFlow is needed only to train or export the model,
and is described in [TensorFlow and TensorFlow Lite](../implementation/tensorflow.md#set-up-the-python-environment).

!!! warning "Python virtual environments and the viewer"
    The viewer needs PyGObject, which `apt` installs for the system's Python. A virtual environment sees it only if it
    was created with `--system-site-packages`, as the one on the TensorFlow page is. In any other environment the
    viewer stops with `No module named 'gi'`; run `deactivate` first, or call `/usr/bin/python3` directly.

### Get the videos

The demo plays one video, the *Sintel* trailer. The VM needs it twice: as the original, and as the "Without VFI"
recording that the viewer plays in its left panel. Both go in `streaming/videos/`, a folder that is not in git:

```bash
mkdir -p streaming/videos
```

**1. The trailer.** Download `sintel_trailer-480p.mp4` from
[download.blender.org/durian/trailer](https://download.blender.org/durian/trailer/) into `streaming/videos/`. The
viewer shows it only if you ask for the third, "Original", panel, but it will not start without the file.

**2. The "Without VFI" video.** Make it from the trailer with the same drop settings as the relay (probability 0.3,
bursts of up to 3 frames, seed 42), so that it drops exactly the same frames:

```bash
cd streaming/scripts
python3 make_stuttering_baseline.py --input ../videos/sintel_trailer-480p.mp4 \
    --output ../videos/stuttering_burst.mp4 --drop-probability 0.3 --max-run 3 --seed 42
cd ../..
```

The script needs only `ffmpeg` and the standard Python library. If you later change the relay's drop settings, make
this video again with the same values, or the two panels will stutter in different places.

## 2. The Raspberry Pi

The Pi only streams a video file, so its setup is short. Work on the Pi itself (with a screen and keyboard) until it
is on the network; after that you can use SSH from the VM.

### Join the network

Connect the Pi to the same Wi-Fi network as the board, with its usual network settings (the desktop's network menu,
or `sudo raspi-config`). Find its address with `hostname -I`, and check from the VM that you can log in:
`ssh pi@<Pi address>`.

### Install the packages

```bash
sudo apt install git python3-gi gir1.2-gstreamer-1.0 gstreamer1.0-tools \
    gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad
```

### Get the sender and the video

The sender, `sender.py`, finds the video relative to its own location, so the two have to be in the repository's
folder layout, in `~/vfi` on the Pi.

=== "With git"

    On the Pi:

    ```bash
    git clone https://github.com/DSO-ES-SWL2-Internship/2026-1-swarm-vfi-model.git ~/vfi
    mkdir -p ~/vfi/streaming/videos
    ```

    The video is not in git. From the VM, in the repository folder, copy it across:

    ```bash
    scp streaming/videos/sintel_trailer-480p.mp4 pi@<Pi address>:vfi/streaming/videos/
    ```

    Later, `cd ~/vfi && git pull` brings in updates.

=== "Without git"

    From the VM, in the repository folder, make the folders and copy the files:

    ```bash
    ssh pi@<Pi address> mkdir -p vfi/streaming/scripts vfi/streaming/videos
    scp streaming/scripts/{sender.py,run_sender.sh} pi@<Pi address>:vfi/streaming/scripts/
    scp streaming/videos/sintel_trailer-480p.mp4 pi@<Pi address>:vfi/streaming/videos/
    ```

Either way, the Pi should now have these three files:

```
~/vfi/streaming/scripts/sender.py
~/vfi/streaming/scripts/run_sender.sh
~/vfi/streaming/videos/sintel_trailer-480p.mp4
```

## 3. The i.MX 8M Plus board

### The Linux image

The board runs a custom Linux image built with Yocto. The image already contains everything the relay needs:
TensorFlow Lite 2.19 with NXP's VX delegate (the software that hands the model to the NPU), GStreamer with NXP's
plugins for the VPU and the GPU, Python with `numpy`, and Wi-Fi that connects by itself at boot. Nothing has to be
installed on the board.

1. Write the image to an SD card, as described in
   [Yocto: flash the image](../implementation/yocto.md#flash-the-image). If you do not have a built image, the same
   page explains how to build one.
2. Set the board's boot switches to **0011** (boot from the SD card). <!-- TODO(Roel): name the switch bank (e.g. SW4) and where it is on the board. -->
3. Insert the card and power the board on.

### Open the serial console

The serial console is a text terminal on the board that works without any network, and it is how you find the
board's address and fix its network settings. Connect the board's debug USB port to the VM and open
`/dev/ttyUSB2` at 115200 baud (8N1) with a terminal program such as `picocom` or PuTTY. Log in as `root`, with no
password.

!!! tip "One program per serial port"
    Close any other program that uses the port (PuTTY, for example) before you open it. Two programs reading the same
    port garble each other's output.

### Join the network

The image joins the Wi-Fi network whose name and password were written into it when it was built. To use a different
network, edit the settings on the board and restart Wi-Fi, from the serial console:

```bash
vi /etc/wpa_supplicant/wpa_supplicant-mlan0.conf     # set ssid="..." and psk="..."
systemctl restart wpa_supplicant@mlan0
```

To change it in the image itself, see [Yocto: Wi-Fi](../implementation/yocto.md#part-2-a-custom-recipe-wi-fi).

Then find the board's address with `ip addr show mlan0` (the `inet` line), and check from the VM that you can log in:
`ssh root@<board address>`.

If the board did not get an address, run `wpa_cli -i mlan0 scan` and then `udhcpc -i mlan0` on the serial console. If
there is no `mlan0` interface at all, the Wi-Fi driver did not load; see
[Yocto: common problems](../implementation/yocto.md#common-problems).

### Copy the relay and the model

The board does not need the video, because it receives it from the Pi. It needs the relay's scripts and the model.

=== "With git"

    The image includes git, and the board needs internet access to reach GitHub. On the board:

    ```bash
    git clone https://github.com/DSO-ES-SWL2-Internship/2026-1-swarm-vfi-model.git ~/vfi
    ```

    The model, `artifacts/vfi_unet.tflite`, is tracked in git, so it comes with the clone. Later,
    `cd ~/vfi && git pull` brings in updates. If `~/vfi` already exists, for example from an earlier copy, rename it
    first (`mv ~/vfi ~/vfi-old`), because `git clone` needs a new or empty folder.

=== "Without git"

    From the VM, in the repository folder, make the folders and copy the files:

    ```bash
    ssh root@<board address> mkdir -p vfi/streaming/scripts vfi/artifacts
    scp streaming/scripts/{relay.py,frame_dropper.py,hw_monitor.py,run_relay.sh,run_demo2.sh} \
        root@<board address>:vfi/streaming/scripts/
    scp artifacts/vfi_unet.tflite root@<board address>:vfi/artifacts/
    ```

The relay finds the model at `../../artifacts/vfi_unet.tflite`, relative to its own folder, which is why the folder
layout matters. It also keeps the compiled NPU version of the model in `artifacts/vx_cache/`, so the compiling is done
only once.

### Check that the NPU runs the model

Before anything else, check that the model runs on the NPU. This is the quickest test that the image, the NPU
software and the model are all working:

```bash
/usr/bin/tensorflow-lite-2.19.0/examples/benchmark_model \
    --graph=$HOME/vfi/artifacts/vfi_unet.tflite --external_delegate_path=/usr/lib/libvx_delegate.so
```

The output should end with an `Inference (avg)` line and contain no errors. The first inference is much slower than
the others, because the NPU compiles the model on its first run.

### Turn on the load monitor (once per boot)

The load monitor, `hw_monitor.py`, reads the GPU and NPU load from the kernel's debug file system, which has to be
mounted after every boot:

```bash
mount -t debugfs none /sys/kernel/debug     # "already mounted" is fine
```

## Check that everything is ready

| Check | Command | What you should see |
| --- | --- | --- |
| The VM reaches the board | `ssh root@<board address>` | a shell on the board |
| The VM reaches the Pi | `ssh pi@<Pi address>` | a shell on the Pi |
| The NPU runs the model | the `benchmark_model` command above | an `Inference (avg)` line, no errors |
| The relay works on its own | see below | the same number of dropped and recovered frames |

The last check runs the relay on a local copy of the trailer, without the Pi or the viewer, so you need to copy the
trailer to the board for it. From the VM:

```bash
ssh root@<board address> mkdir -p vfi/streaming/videos
scp streaming/videos/sintel_trailer-480p.mp4 root@<board address>:vfi/streaming/videos/
```

Then on the board:

```bash
cd ~/vfi/streaming/scripts
python3 relay.py toy_unet_tflite --input sintel_trailer-480p.mp4 --output fake \
    --drop-probability 0.3 --max-drop-run 3
```

The relay should report `running on the NPU (vx_delegate)` when it starts, and finish with
`End-Of-Stream reached -- end of file.` In the statistics it prints at the end, the number in
`Dropped frames: N in ... bursts` should equal the number in `Recovered frames: N`: every lost frame was replaced.
This first run also compiles the model for the NPU and caches the result, so the demos start quickly afterwards.

!!! tip "Next"
    [Run the demos](run.md).
