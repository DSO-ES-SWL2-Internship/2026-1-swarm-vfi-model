*[NPU]: Neural Processing Unit, a hardware block built to speed up neural networks
*[VPU]: Video Processing Unit, the hardware block that decodes and encodes video
*[GPU]: Graphics Processing Unit, a hardware block for graphics and for work that can run in parallel
*[CPU]: Central Processing Unit, the main processor cores, which run Linux
*[G2D]: the board's 2D graphics engine, used for scaling, colour conversion and blending
*[DSP]: Digital Signal Processor, a processor specialised for audio and signal processing
*[M7]: the Arm Cortex-M7 core, a small processor on the chip that runs separately from the Linux cores
*[VFI]: Video Frame Interpolation, making new frames that fit between existing ones
*[ML]: Machine Learning
*[INT8]: whole numbers stored in 8 bits, the number format the NPU works with fastest
*[INT16]: whole numbers stored in 16 bits
*[FP32]: 32-bit floating-point numbers (numbers with a decimal point)
*[FP16]: 16-bit floating-point numbers (numbers with a decimal point)
*[TOPS]: Tera Operations Per Second, a trillion operations per second
*[GFLOPS]: Giga Floating-point Operations Per Second, a billion operations per second
*[SIMD]: Single Instruction, Multiple Data. One instruction works on several values at once
*[NEON]: Arm's SIMD instruction set, used by the CPU
*[ECC]: Error-Correcting Code, memory protection that fixes small errors
*[DRAM]: Dynamic RAM, the main memory that all the units share
*[TS]: MPEG Transport Stream, a video container made of small packets, so it can be sent over a plain network stream
*[MP4]: a common video file format
*[YUV]: a colour format with one brightness channel (Y) and two colour channels (U and V)
*[NV12]: a YUV layout that stores all the brightness values first, then the colour values
*[PCIe]: PCI Express, a fast connection between the chip and a card, used here for the Wi-Fi card
*[DHCP]: Dynamic Host Configuration Protocol, how a device gets its network address automatically
*[EVK]: Evaluation Kit, NXP's development board
*[SDK]: Software Development Kit
*[VM]: Virtual Machine, the computer that runs the viewer and the model training
*[PSNR]: Peak Signal-to-Noise Ratio, how close two images are in pixel values (higher is better)
*[SSIM]: Structural Similarity Index, how similar two images look structurally (0 to 1, higher is better)
*[LPIPS]: Learned Perceptual Image Patch Similarity, a score for how different two images look to a person (lower is better)
*[TIM-VX]: the library that compiles a model's operations into commands for the NPU
*[VX delegate]: the TensorFlow Lite plug-in that hands work to the NPU
