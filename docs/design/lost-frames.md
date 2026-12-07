# Recovering lost frames

!!! abstract "What this page covers"
    This page explains the application that the project uses to exercise the hardware: why video frames get lost,
    how video frame interpolation (VFI) can replace them, and how the application fills a gap of several lost frames.
    The next page, [The model](model.md), describes the neural network that makes the replacement frames.

## The problem: frames lost on the way

Video sent over a wireless network that passes through several devices on its way (a *multi-hop* network) can lose
data at every hop. When a frame does not arrive, the simplest thing a receiver can do is to show the previous frame
again for longer, which is called a *frame hold*. The video keeps playing, but it stutters: motion stops for a moment
and then jumps ahead.

## The idea: video frame interpolation

Video frame interpolation (VFI) makes a new frame that fits between two existing frames. It is usually used to raise
a video's frame rate, for example to turn 24 frames per second into 48. Here it is used to replace frames that never
arrived: the receiver takes the frames on either side of a gap and predicts what the missing frames looked like.

<div class="diagram" markdown="0">
--8<-- "assets/diagrams/vfi-concept.svg"
</div>

## How this project does it

### Simulating the loss

The demo needs loss that is the same every time it runs, so that the result can be compared with a recording.
Instead of relying on a real lossy network, the board drops frames on purpose, right after decoding them, following
three rules:

1. At each frame that is kept, a burst of lost frames starts with a set probability.
2. The length of a burst is chosen at random between 1 and a set maximum.
3. The frame after a burst is always kept, and so is the very first frame. This way there is always a frame on each
   side of a gap to predict from.

The random choices come from a generator with a fixed *seed*, so the same seed drops the same frames on every run.
The demo uses a probability of 0.3, bursts of up to 3 frames and seed 42. The probability is the chance that a burst
*starts*, not the share of frames lost: with these settings the bursts add up to about 38% of the frames.

### Finding a gap

Every decoded frame carries a timestamp. At 24 frames per second the frames are 1/24 s apart, so when the time
between two kept frames is a whole number *n* of frame periods, *n* − 1 frames are missing. The application only
accepts gaps that a burst could have made. A gap that is not a whole number of frame periods, or that is longer than
the longest burst, stops it with an error, which is why the input video must have a constant frame rate of 24 fps.

### Filling a gap by repeated halving

The model always predicts the frame exactly halfway between two frames. To fill a gap of several frames, the
application uses it again and again: first it predicts the middle frame of the gap, then the middle of each half, and
so on until no frame is missing. Every predicted frame gets the timestamp of its own place in the gap, and all the
frames are then sent on in order.

<div class="diagram" markdown="0">
--8<-- "assets/diagrams/gap-filling.svg"
</div>

In the first step of this example, the model predicts frame 4 from frames 2 and 6, which are four frame periods
apart. That is why the model is trained on frames both one and two periods away from the middle (see
[The model](model.md#the-training-data)).

## Limitations

- **A predicted frame is a guess.** The model only sees the frames on either side of the gap, so anything that
  starts and ends inside the gap, such as a quick movement, cannot be recovered.
- **The receiver has to wait for the frame after the gap.** A gap can only be filled once the next kept frame has
  arrived, so the recovered frames are shown later than they would have been.
- **Halving is exact only for some gap lengths.** It places every frame exactly when the gap is a power of two frame
  periods long (a burst of 1 or 3 lost frames). For a burst of 2, one frame lands up to half a frame period away
  from its true place in time.
- **The loss is simulated after decoding.** On a real network, losing compressed data also damages the frames
  decoded after it, because H.264 frames are stored as differences from other frames. A real receiver would have to
  detect and handle that as well.

!!! info "Implemented with"
    - [GStreamer](../implementation/gstreamer.md#the-middle-python): the Python code between the two pipelines
      that drops frames, finds the gaps and fills them (`relay.py`, `frame_dropper.py`)
    - [TensorFlow and TensorFlow Lite](../implementation/tensorflow.md): training the model that predicts the frames
