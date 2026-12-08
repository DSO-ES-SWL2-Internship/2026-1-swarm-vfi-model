# NPU inference: running the model on the NPU

!!! info "What part of the design this implements"
    [The hardware](../design/hardware.md#the-npu-the-focus-of-the-project): the NPU's part of the work, and
    [The model](../design/model.md) as it runs on the board.

!!! abstract "What this page covers"
    Once the model is exported as a `.tflite` file ([TensorFlow and TensorFlow Lite](tensorflow.md)), an application
    on the board has to load it and route its work to the NPU. This page describes the software that does that, what
    any such application has to do, and three ways to build the application.

## Tools and Libraries

Three pieces of libraries are used so that the application is able to run the model's inference, and to request for this inference to run on the NPU. All three are part of the board's Linux image
(see [Yocto](yocto.md)):

1. *Running model inference:* **The TensorFlow Lite runtime** loads a `.tflite` model and runs it. Python programs use it through the
   `tflite_runtime` package, and C++ programs through its C++ library.
2. *Using the NPU:* **NXP's VX delegate**, `/usr/lib/libvx_delegate.so`. A *delegate* is a TFLite plug-in that takes over the parts of
   a model that some other hardware can run. The VX delegate hands the model to the NPU; without it, the runtime runs
   the model on the CPU.
3. *Delegate's "backend":* **TIM-VX**, the library underneath the delegate that compiles the model's operations into commands for the NPU.

## What an application does

Whether it is written in Python or in C++, an application that uses the NPU goes through the same four steps:

| Step | What happens |
| --- | --- |
| **Set up** | Load the model, and attach the VX delegate, which sends the work to the NPU |
| **Warm up** | Run the model once. The NPU compiles the model on its first run, which is slow; later runs are fast |
| **Run** | Copy the input in, run the model (*invoke*), and read the output |
| **Check** | Compare the time against your budget (for 24 fps video, well under 41.7 ms per frame) |

The VX delegate is not linked into the program. Rather, it is loaded **by its path, when the program runs**. In the examples
below, `frames` is the model's input: two grey 448×256 frames, already shifted by the input's zero point to INT8 and
stacked as two channels, as the relay does it (see [GStreamer: the middle](gstreamer.md#the-middle-python)).

=== "Python"

    ```python
    import numpy as np
    from tflite_runtime.interpreter import Interpreter, load_delegate

    # Setup: Prepare the model interpreter and VX delegate
    vx = load_delegate("/usr/lib/libvx_delegate.so")
    interp = Interpreter(model_path="vfi_unet.tflite", experimental_delegates=[vx])
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]

    # Warm up: the first run compiles the model for the NPU
    interp.set_tensor(inp["index"], np.zeros(inp["shape"], dtype=inp["dtype"]))
    interp.invoke()

    # Run (frames: int8, shape (1, 256, 448, 2))
    interp.set_tensor(inp["index"], frames)
    interp.invoke()
    result = interp.get_tensor(out["index"])
    ```

=== "C++"

    ```cpp
    #include "tensorflow/lite/model.h"
    #include "tensorflow/lite/interpreter.h"
    #include "tensorflow/lite/kernels/register.h"
    #include "tensorflow/lite/delegates/external/external_delegate.h"

    // Setup: Prepare the model interpreter
    auto model = tflite::FlatBufferModel::BuildFromFile("vfi_unet.tflite");
    tflite::ops::builtin::BuiltinOpResolver resolver;
    std::unique_ptr<tflite::Interpreter> interp;
    tflite::InterpreterBuilder(*model, resolver)(&interp);

    // Setup: Prepare the VX Delegate
    auto opts = TfLiteExternalDelegateOptionsDefault("/usr/lib/libvx_delegate.so");
    interp->ModifyGraphWithDelegate(TfLiteExternalDelegateCreate(&opts));
    interp->AllocateTensors();

    // Warm up
    TfLiteTensor* t = interp->input_tensor(0);
    std::memset(t->data.raw, 0, t->bytes);
    interp->Invoke();

    // Run (frames: int8, 256 x 448 x 2 values; n_bytes = 256 * 448 * 2)
    std::memcpy(interp->typed_input_tensor<int8_t>(0), frames, n_bytes);
    interp->Invoke();
    int8_t* result = interp->typed_output_tensor<int8_t>(0);
    ```

## Ways to build an application

There are three ways to put your own program on the board, from the quickest to change to the most permanent:

| Method | Best for | What a change costs |
| --- | --- | --- |
| **Python script** | Trying things out. The relay is built this way | Copy the file with `scp` and run it |
| **C++ with the SDK** | Code that has to live in a C++ program | Cross-compile on the VM, copy the program with `scp` |
| **A Yocto recipe** | A finished program that ships inside the image | Rebuild the image and write it to the SD card again |

For day-to-day work, use Python or the SDK. The recipe route suits a release, and this page only outlines it.

### Method 1: a Python script

A Python script needs no build step, and the Python example above is the core of one.

1. **Write the script** on the VM.
2. **Copy the script and the model** to the board:
   ```bash
   scp my_app.py artifacts/vfi_unet.tflite root@<board address>:~/
   ```
3. **Run it** on the board:
   ```bash
   ssh root@<board address> python3 my_app.py
   ```

The relay (`streaming/scripts/relay.py`) is a Python application that is the equivalent of `my_app.py`: it loads the model with the delegate,
warms it up, and calls it for every missing frame. 

Remember that, if you want to use a library, you must make sure that it is inside the image, or at least installed afterwards. To see how you can integrate a library into the image, you can see [Yocto: add ready-made packages](yocto.md#part-1-add-ready-made-packages).

### Method 2: C++ with the SDK

The 2nd and 3rd method involves building the application in C++, rather than in Python. Method 2 involves compiling the C++ code in the development machine (the VM) but for running on the i.MX8. This is known as **cross-compiling**.

For development of programs for the i.MX8, and with the libraries that you intend to use, you can use Yocto Bitbake (see [Yocto Bitbake](./yocto.md)) to get the **SDK**. This SDK comes with the cross-compiler and
with a copy of the board's libraries and headers (TFLite 2.19 and the VX delegate among them). This all-in-one 'package' means that a program built with
it links against exactly the libraries the board has.

!!! info "Why cross-compile?" The CPU on your laptop is much more powerful than the CPU on the i.MX 8M Plus, so compiling programs on the laptop would be much faster. Furthermore, there is typically much more storage on the laptop than there is on the SD card, so there is more space to fit a large compiler. Since we are compiling programs for the i.MX8 but on the laptop (each with their own different architectures), we need a cross-compiler to bridge this architectural gap.

#### 1. Build the SDK (once)

Inside the Yocto build environment (see [Yocto: a shell inside the build environment](yocto.md#a-shell-inside-the-build-environment)):

```bash
bitbake -k core-image-base -c populate_sdk
```

- `-c populate_sdk` builds the SDK instead of the image

- `-k` makes BitBake carry on with everything it can when one
task fails, so that a single failure does not hide the others. 

The result is an installer of about 2 GB in
`tmp/deploy/sdk/`, named like
`fsl-imx-xwayland-glibc-x86_64-core-image-base-armv8a-imx8mpevk-toolchain-6.18-wrynose.sh`. It is made from the same
image recipe as the board's image, so its libraries match the board's.

#### 2. Install the SDK (once)

```bash
./fsl-imx-xwayland-glibc-x86_64-core-image-base-armv8a-imx8mpevk-toolchain-6.18-wrynose.sh -d ~/sdk/imx8mp
```

Then, **in every new terminal** that you build in, load its settings and check them:

```bash
source ~/sdk/imx8mp/environment-setup-armv8a-poky-linux
echo $CXX      # aarch64-poky-linux-g++ ... --sysroot=...
which cmake    # a path under ~/sdk/imx8mp
```

#### 3. Build your program

The example program in `model/cpp/npu_infer_test` finds TFLite through its pkg-config file:

```cmake
cmake_minimum_required(VERSION 3.16)
project(npu_infer_test CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(PkgConfig REQUIRED)
pkg_check_modules(TFLITE REQUIRED IMPORTED_TARGET tensorflow2-lite)
add_executable(npu_infer_test npu_infer_test.cpp)
target_link_libraries(npu_infer_test PRIVATE PkgConfig::TFLITE)
```

From `model/cpp/npu_infer_test`:

```bash
cmake -B build && cmake --build build
file build/npu_infer_test     # ELF 64-bit LSB pie executable, ARM aarch64
```

The `file` command is the quickest way to confirm that the program was built for the board and not for the VM.

#### 4. Copy and run

The program reads the model at run time, so copy both the model and the program:

```bash
scp build/npu_infer_test ../../../artifacts/vfi_unet.tflite root@<board address>:~/
ssh root@<board address> ./npu_infer_test vfi_unet.tflite
```

The program is small (about 215 KB), because it is linked dynamically: it uses the board's own
`libtensorflow-lite.so`.

### Method 3: a Yocto recipe

This 3rd method, much like the 2nd method, makes use of a C++ application. Unlike Method 2 (compiling the program by itself and copying it over to the board, separate from the image), Method 3 integrates the application into the Linux image itself. In other words, the image comes with the application inside.

To achieve this, you write a recipe that tells BitBake how to build your program. BitBake then cross-compiles and packages it, and
the package goes into the image. The program is then tracked and versioned with the image, and its dependencies are
handled for you, which suits a finished program. 

The disadvantage is that every time you want to make a change, it is a rebuild and a fresh SD card, which
makes it a poor fit for day-to-day development. [Yocto](yocto.md) explains how recipes and layers work.

## Moving files to and from the board

| What | How |
| --- | --- |
| A file to the board | `scp file root@<board address>:~/` |
| A folder, sending only what changed | `rsync -av folder/ root@<board address>:~/folder/` (`rsync` is in the image) |
| A terminal without the network | The serial console: `/dev/ttyUSB2`, 115200 baud, user `root`, no password (see [Open the serial console](../demo/prepare.md#open-the-serial-console)) |

## Common problems

| What you see | Why, and what to do |
| --- | --- |
| The first inference takes a long time | The NPU is compiling the model. This is normal, and happens again after every model change. The relay caches the compiled model in `artifacts/vx_cache/` |
| The model runs, but at CPU speed (slow) | Either the delegate was not loaded (check that `/usr/lib/libvx_delegate.so` exists and that the program loads it), or the model contains floating-point operations. Export it again with `export_tflite.py` ([the export rules](tensorflow.md#export-it-for-the-npu)) |
| `Setup node STACK fail` | The model has a flexible batch size. Export it again with the batch fixed at 1 |

!!! tip "Next"
    [GStreamer](gstreamer.md): the pipeline around the model.
