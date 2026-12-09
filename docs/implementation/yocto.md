# Yocto: Building the Board's Linux Image

!!! info "What part of the design this implements"
    The environment that every part of the [video pipeline](../design/pipeline.md) runs in: the Linux system on the
    board, with the drivers and libraries for the NPU, the VPU and the GPU.

!!! abstract "What this page covers"
    The board runs a custom Linux image built with **Yocto**. This page explains what Yocto is, how the project's image
    is built and written to an SD card, and how it is customised, with two worked examples: adding ready-made packages
    (the common, easy case) and writing recipes of your own (the Wi-Fi setup). It ends with the device tree changes
    that the image needs.

The build files live in a separate repository,
[2026-1-swarm-imx8-docker](https://github.com/DSO-ES-SWL2-Internship/2026-1-swarm-imx8-docker) (called *imx-docker*
below). This page describes what is in it.

## Tools: Yocto Bitbake

Yocto does not give you a Linux image. It gives you a tool that **builds** one, for your board and to your
specification, from source code. Some of the important words/terms to learn about:

| Word | What it is |
| --- | --- |
| **Recipe** (`.bb`) | Instructions to fetch, build and package *one* program or library |
| **Layer** (`meta-...`) | A folder of recipes and settings. NXP provides several (`meta-imx-bsp`, `meta-imx-ml`, ...), and the project adds its own, `meta-dso` |
| **bbappend** (`.bbappend`) | A small file that **changes an existing recipe** without copying it. This is how the project customises NXP's recipes |
| **Image** | The finished system: a list of packages, written out as a disk image |
| **BitBake** | The tool that reads all of this and runs the build |

Two files decide what an image contains: `local.conf` holds the settings and the list of packages, and
`bblayers.conf` lists the layers that are used.

## Before You Build

NXP's Yocto releases support only certain Linux distributions as the build machine, so the project builds **inside a
Docker container** that provides one, using NXP's `imx-docker` scripts. For the release used here, the container runs
Ubuntu 24.04. The build targets:

- machine `imx8mpevk` (the i.MX 8M Plus EVK)
- distro `fsl-imx-xwayland`
- NXP release `6.18.20-2.0.0` ("wrynose")
- image `core-image-base`, with the project's additions on top

You need Docker on the build machine, and plenty of disk space and time: a first build downloads and compiles the
whole system.

```bash
git clone https://github.com/DSO-ES-SWL2-Internship/2026-1-swarm-imx8-docker.git imx-docker
cd imx-docker
```

The files that are important for the project's custom image:

| File | What it does |
| --- | --- |
| `mybuild.sh` | Builds the Docker image (the build machine) |
| `myrun.sh` | Starts the container and runs the Yocto build in it (`yocto-build.sh`) |
| `yocto-builds/myconf/local.conf` | **The project's settings and package list.** Copied into the build's `conf/` folder on every build |
| `yocto-builds/myconf/bblayers.conf` | The project's layer list, copied the same way |
| `yocto-builds/sources/meta-dso/` | **The project's own layer** |
| `flash-sd.sh` | Writes the finished image to an SD card |

!!! info "Edit the files in `myconf/`, not the build's `conf/`"
    `yocto-build.sh` copies `myconf/*` over the build's `conf/` folder on every `./myrun.sh` build, so a change made
    directly in `build_fsl-imx-xwayland/conf/` is lost on the next one. The layer list in `myconf/bblayers.conf` must
    keep the project's layer: `BBLAYERS += "${BSPDIR}/sources/meta-dso"`.

## Build the Image

There are two ways to run a build:

1. `./myrun.sh` does the whole job from start to finish, and is the one to use for a
first build and whenever the settings in `myconf/` change. 
2. A shell inside the container gives you `bitbake` to run
yourself, which is quicker for building one recipe or the SDK, but skips some of the steps.

### Method 1: The Full Build: `myrun.sh`

```bash
./mybuild.sh      # once: builds the Docker image
./myrun.sh        # runs the full Yocto build in the container; the first build takes hours
```

`myrun.sh` starts the container and runs `yocto-build.sh` in it, which does four things in order:

1. **Fetches NXP's sources** for the release (`repo init` and `repo sync`), and brings them up to date on later runs.
2. **Sets up the build folder**, `build_fsl-imx-xwayland/`, with NXP's setup script (`imx-setup-release.sh`).
3. **Copies the project's settings** from `myconf/` over the build folder's `conf/`.
4. **Builds the image** (`bitbake core-image-base`).

Later builds are much faster, because BitBake reuses the results of everything that did not change (its *shared
state cache*, or *sstate cache*). This is known as an incremental build.

### Method 2: A Shell Inside the Build Environment

To run `bitbake` yourself, for example to build a single recipe or the SDK, start the container with the same
settings that `myrun.sh` uses. Without them, `docker-run.sh` falls back to other defaults (another distro, image and
folder):

```bash
DOCKER_WORKDIR=$(pwd)/yocto-builds MACHINE=imx8mpevk DISTRO=fsl-imx-xwayland IMAGES=core-image-base \
    ./docker-run.sh 6.18.20-2.0.0
```

The shell starts in `yocto-builds/`. Load the build environment, which also moves you into the build folder, and run
BitBake:

```bash
source sources/base/setup-environment build_fsl-imx-xwayland
bitbake core-image-base
```

This route only does step 4 of the full build (i.e. the build itself). It neither fetches the sources nor copies `myconf/`, and it uses the
build folder exactly as the last build left it. It therefore needs at least one `./myrun.sh` build first. If you have
changed a file in `myconf/` since that build, copy the settings across before running BitBake:

```bash
cp ../myconf/* conf/
```

Either way, the finished image is in `build_fsl-imx-xwayland/tmp/deploy/images/imx8mpevk/`. The file you want is
`core-image-base-imx8mpevk.rootfs.wic.zst`.

### Flash the Image

Writing the image to an SD card erases the card, so **check the device name first** with `lsblk`, and use the whole
disk (for example `/dev/sdb`), not a partition (`/dev/sdb1`). Writing to the wrong disk destroys its contents.

Quick check: You can run `lsblk` with and without the SD card plugged in. The device/partitions that show up only with the SD card plugged in are the ones for the SD card.

```bash
./flash-sd.sh -n /dev/sdX      # dry run: does all the checks and writes nothing
./flash-sd.sh /dev/sdX         # writes the newest build
```

`flash-sd.sh` writes every byte of the image, including the empty space before the boot partition. That space is
where U-Boot, the boot loader, keeps any settings saved with `saveenv`, so a freshly written card always starts with
U-Boot's built-in defaults, including the device tree described [below](#part-3-the-device-tree-and-the-cortex-m7).

Then set the board's boot switches to **0011** (boot from the SD card), insert the card and power on.

## Part 1: Add Ready-Made Packages

This is the easy case, and most of what you will do. NXP and the Yocto community already have recipes for almost
everything, so you only have to **say which ones you want in the image**, in `local.conf`:

```text
IMAGE_INSTALL:append = " tensorflow-lite tensorflow-lite-vx-delegate"
```

Mind the **space after the opening quote**: `append` joins the strings with no separator.

The project adds these packages, grouped by purpose:

| Purpose | Packages |
| --- | --- |
| Run the model on the NPU | `tensorflow-lite`, `tensorflow-lite-vx-delegate` |
| Video pipeline | `gstreamer1.0` and its `-plugins-base`, `-plugins-good`, `-plugins-bad` (each with its `-meta` package), `gstreamer1.0-libav`, `gstreamer1.0-plugins-ugly-x264`, and `imx-gst1.0-plugin` (NXP's VPU and GPU elements) |
| Python for the relay | `python3-pygobject`, `gstreamer1.0-python`, `python3-numpy`, `python3-pillow` |
| GPU (OpenCL) | `libopencl-imx`, `clinfo`, `imx-gpu-viv-tools` |
| Wi-Fi | `kernel-module-nxp-wlan`, `kernel-module-mwifiex`, `kernel-module-mwifiex-pcie`, `linux-firmware-nxp8997-sdio`, `linux-firmware-pcie8997`, `wpa-supplicant` (see Part 2) |
| Networking | `openssh` (through `EXTRA_IMAGE_FEATURES`), `net-tools`, `avahi-daemon`, `avahi-libnss-mdns`, `iperf3` |
| Development and debugging | `git`, `ca-certificates`, `vim`, `gdbserver`, `htop`, `rsync`, `sysstat`, `perf`, and `package-management` (through `EXTRA_IMAGE_FEATURES`) |
| Measurement | `nnshark` (a GStreamer tracer that reports the load of the G2D, the 3D GPU and the NPU), tested but not used at the end|
| Earlier experiments | `onnxruntime`, and `nnstreamer` with its TFLite, Python and query packages. Neither is used by the relay |

**To add a package:** find its recipe name (`bitbake -s | grep <name>`), add it to `IMAGE_INSTALL:append`, build the
image, and write it to the SD card again.

## Part 2: A Custom Recipe: Wi-Fi Connectivity Example

If you want to add a custom recipe, so that you can have your own custom programs or configurations built into the image, you can refer to this part of the guide below. This will walk through how to build a custom recipe, with custom Wi-Fi connectivity as a worked example:

NXP's barebones image cannot know how *this* board should join *this* network. That needs changes that cannot be made through a ready-made package. As such, you need to have a custom recipe. In this example, you would need a kernel option, a boot setting, and some configuration files. This recipe lives in the `meta-dso` layer.

### The Pattern

Every customisation in `meta-dso` is a **bbappend** that does the same four things:

```text
# 1. look for files next to this recipe
FILESEXTRAPATHS:prepend := "${THISDIR}/files:"    
           
# 2. add our file to the recipe's sources
SRC_URI += "file://mlan0.network"        

# 3. after the normal install, also put it in the image
do_install:append() {                                   
    install -D -m0644 ${UNPACKDIR}/mlan0.network ${D}${systemd_unitdir}/network/25-mlan0.network
}

# 4. tell the packaging step that this file belongs in the package
FILES:${PN} += "${systemd_unitdir}/network/25-mlan0.network"
```

The last line is easy to forget, and without it the file is built but never ends up in the package.

### The Pieces That Make Wi-Fi Work

The board's Wi-Fi is an NXP 88W8997 chip on a **PCIe** card, driven by the `mwifiex` driver. Connecting by itself at
boot takes five pieces:

| Piece | Where | What it does |
| --- | --- | --- |
| **Kernel driver** | `recipes-kernel/linux/linux-imx_%.bbappend` + `files/mwifiex.cfg` | A *config fragment*: two lines, `CONFIG_MWIFIEX=m` and `CONFIG_MWIFIEX_PCIE=m`, merged into the kernel's configuration so that the driver is built as a module |
| **Packages** | `local.conf` | The driver modules, the firmware and `wpa-supplicant` (Part 1), and `KERNEL_MODULE_AUTOLOAD += "mwifiex_pcie"` so that the driver loads at boot |
| **Firmware conflict** | `recipes-bsp/firmware-imx/firmware-nxp-wifi_%.bbappend` | Two packages provide the same firmware files. `RCONFLICTS` and `RREPLACES` tell the package manager which one wins |
| **Join the network** | `recipes-connectivity/wpa-supplicant/` | Installs `/etc/wpa_supplicant/wpa_supplicant-mlan0.conf` (readable by root only) and starts `wpa_supplicant@mlan0.service` at boot |
| **Get an address** | `recipes-core/systemd/systemd-conf_%.bbappend` | A `systemd-networkd` file, `25-mlan0.network`, that asks for an address by DHCP when the `mlan0` interface appears |

### Setting Your Own Network

The network's name and password are in
`meta-dso/recipes-connectivity/wpa-supplicant/files/wpa_supplicant-mlan0.conf`:

```text
ctrl_interface=/var/run/wpa_supplicant
ctrl_interface_group=0
update_config=1

network={
	scan_ssid=1
	ssid="<your network name>"
	psk="<your network password>"
}
```

Put your own values in before you build. On a board that is already running, the same file can be edited in
`/etc/wpa_supplicant/` instead ([Join the network](../demo/prepare.md#join-the-network)).

!!! warning "Keep the real password out of git"
    The repository is public. Commit this file only with placeholders, put the real values in just before you build,
    and do not commit them. A password that was committed once stays in the git history, so change the password
    itself if that happens.


## Part 3: The Device Tree and the Cortex-M7

The *device tree* is a file that tells the Linux kernel which hardware the board has and how it is connected. NXP
provides several for the EVK, and U-Boot loads one of them at boot. None of NXP's trees fits this image as shipped:

- The default tree, `imx8mp-evk.dtb`, leaves the **PCIe** controller switched off, so there is no Wi-Fi.
- `imx8mp-evk-pcie.dtb` switches PCIe on, but it does not set aside the memory and devices that the **Cortex-M7**
  needs.
- `imx8mp-evk-rpmsg.dtb` sets up the Cortex-M7, but has no PCIe.

The image needs Wi-Fi and, for a later part of the internship, the Cortex-M7, so `meta-dso` builds a tree that
combines the two:

| Change | Where | What it does |
| --- | --- | --- |
| A combined tree | `recipes-kernel/linux/files/0001-arm64-dts-imx8mp-evk-add-rpmsg-pcie-dtb.patch` | A kernel patch that builds `imx8mp-evk-rpmsg-pcie.dtb`: the Cortex-M7 tree with NXP's PCIe overlay applied on top |
| U-Boot's default tree | `recipes-bsp/u-boot/u-boot-imx_%.bbappend` | Changes U-Boot's built-in default from `imx8mp-evk.dtb` to `imx8mp-evk-rpmsg-pcie.dtb` |
| Keep the Cortex-M7's clocks on | the same bbappend | Adds `clk_ignore_unused pd_ignore_unused` to the kernel's command line, so that Linux does not switch off clocks and power domains that it thinks are unused but the Cortex-M7 needs |

Both U-Boot changes are made by patching U-Boot's source before it is built (`do_configure:prepend`), so they are part
of U-Boot's built-in defaults. A U-Boot setting changed by hand on the board (`setenv`, `saveenv`) would be lost
whenever the card is written again; patching the recipe makes the fix part of every build. *In general, things you change when the board is powered on live only as long as the image lives. If you flash a new image, then whatever changes you make in the U-Boot or with programs on the board won't be remembered.*

### Smaller Customisations

| Recipe | What it does |
| --- | --- |
| `linux-imx_%.bbappend` + `files/firmware-fallback.cfg` | Switches off the kernel's firmware-loading fallback (`CONFIG_FW_LOADER_USER_HELPER_FALLBACK`). With it on, a driver that asks for a missing, optional firmware file waits 60 s for a helper program that never answers, which delayed the boot |
| `base-files_%.bbappend` | Installs a `.bashrc` and a `.profile` for `root`. It uses `${ROOT_HOME}`, not `/etc/skel`, because `skel` is copied only when a *new* account is created, and `root` already exists |
| `nativesdk-packagegroup-sdk-host.bbappend` | Removes `nativesdk-mxsldr`, a tool for older i.MX chips that this board does not need. Its source server was down, which broke the SDK build |

## Write Your Own bbappend

1. Find the recipe you want to change: `bitbake-layers show-recipes '<name>*'`.
2. In `meta-dso`, create the same folder path, and a file named after the recipe followed by `_%.bbappend` (the `%`
   matches any version).
3. Put your files in a `files/` folder next to it, and follow [the pattern](#the-pattern) above.
4. Make sure the layer is in `bblayers.conf` (see the warning above).
5. Build the recipe on its own first, `bitbake <recipe>`, and then the image.
6. To see which bbappends apply to a recipe, run `bitbake-layers show-appends`.

## Common Problems

| What you see | Why, and what to do |
| --- | --- |
| The board has no `mlan0` interface | The Wi-Fi driver is missing, almost always because `meta-dso` was left out of the build. Check `myconf/bblayers.conf` (see the warning above) and build again |
| `mlan0` exists, but the board gets no address | It cannot join the network. Check the name and password in `/etc/wpa_supplicant/wpa_supplicant-mlan0.conf`, then run `wpa_cli -i mlan0 scan` and `udhcpc -i mlan0` |
| The board boots with the wrong device tree | U-Boot is using settings saved on the card with `saveenv`. In U-Boot, run `env default -a` and then `saveenv`, or write the card again with `flash-sd.sh` |
| The SDK build fails while fetching `nativesdk-mxsldr` | The `nativesdk-packagegroup-sdk-host.bbappend` is missing; it removes that package |

!!! tip "Next"
    [Measurement](measurement.md): evaluate the setup once it runs. To compile your own C++ for the board without
    rebuilding the image, see [NPU inference: C++ with the SDK](npu-inference.md#method-2-c-with-the-sdk).
