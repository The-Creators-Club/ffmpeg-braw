# mpv with Blackmagic RAW

mpv decodes through FFmpeg's libraries, so an mpv built against this tree
opens `.braw` files like any other video: playback, seeking, frame
stepping, sound. Stock mpv builds carry their own FFmpeg and cannot.

Started 2026-12-04; it works. Status at the end of this file.

## Building (Windows)

One script does all of it: `tools/braw/build_mpv.sh`. It runs in an MSYS2
UCRT64 shell and needs these packages (once):

```bash
P=mingw-w64-ucrt-x86_64
pacman -S --needed make git diffutils $P-gcc $P-pkgconf $P-meson $P-ninja $P-nasm \
    $P-libplacebo $P-libass $P-luajit $P-vulkan-headers $P-vulkan-loader $P-shaderc \
    $P-spirv-cross $P-lcms2 $P-zlib $P-libjpeg-turbo $P-uchardet $P-zimg $P-libiconv \
    $P-dav1d $P-libjxl $P-libxml2 $P-ffnvcodec-headers $P-bzip2 $P-xz \
    $P-rubberband $P-libarchive $P-libbluray $P-libdvdnav $P-mujs
```

```bash
tools/braw/build_mpv.sh <work directory> [jobs]
```

What it does, in the work directory:

1. `ffmpeg/`: a copy of this tree's sources (what git tracks or would add),
   so the build never touches the checkout and its own small test build.
2. A full FFmpeg (every native decoder and demuxer, dav1d, JPEG XL, Vulkan,
   D3D11VA, NVIDIA decoding) as
   shared libraries, installed into `prefix/`.
3. `mpv/`: mpv's current sources from GitHub, built against `prefix/`.
4. `dist/`: `mpv.exe`, `ffmpeg.exe`, `ffprobe.exe` and every DLL they need.
   That folder is self-contained; copy it anywhere.

Running it again after a change to the decoder rebuilds only what changed.

## Using it

```bash
mpv clip.braw
```

shows the clip as its own metadata (or its sidecar file) says, which for
camera originals usually means Blackmagic Design Film: flat, as Resolve
shows it before any colour management. The decoder's options go through
`--vd-lavc-o`:

```bash
mpv --vd-lavc-o=gamma="Blackmagic Design Extended Video",gamut=Rec.709 clip.braw
mpv --vd-lavc-o=gamma="Rec.2100 ST2084 (PQ)",gamut=Rec.2020 clip.braw      # HDR
mpv --vd-lavc-o=kelvin=4300,tint=10,exposure=0.5 clip.braw
```

Frames are tagged with their transfer function and primaries where FFmpeg
has a name for them (Rec.709, Rec.2020, P3, PQ, HLG, V-Log, linear), so mpv
tone-maps the HDR outputs by itself.

A profile for `mpv.conf` that makes camera originals watchable:

```
[braw]
profile-cond=get("current-tracks/video/codec", "") == "braw"
profile-restore=copy
vd-lavc-o=gamma=Blackmagic Design Extended Video,gamut=Rec.709
```

### On the GPU

The decoder has a Vulkan back end: the CPU only reads the bitstream, the
picture is made on the GPU and stays there, and `gpu-next` shows it without
a copy. mpv uses it with:

```
vo=gpu-next
gpu-api=vulkan
hwdec=vulkan
hwdec-codecs=all        # mpv's default list does not know braw
hwdec-threads=12        # mpv gives a hardware decoder 4 threads; this one still
                        # reads the bitstream on the CPU, and 4 threads top out near 100 fps at 6K
video-sync=display-resample
```

As a profile that only touches `.braw` files:

```
[braw]
profile-cond=get("current-tracks/video/codec", "") == "braw"
profile-restore=copy
hwdec=vulkan
hwdec-codecs=all
hwdec-threads=12
demuxer-max-bytes=2GiB
vd-lavc-o=gamma=Blackmagic Design Extended Video,gamut=Rec.709
```

**`demuxer-max-bytes` is needed for sound.** The cameras write about a
second of picture, then that second's sound. mpv keeps at most 150 MB of
unplayed packets by default; a 6K clip at 12:1 has 86 MB between two
pieces of sound and plays, an 8K clip of the 12K camera has 345 MB, and
mpv then finds no sound to play once a second ("Too many packets in the
demuxer packet queues", "Audio device underrun detected"): the sound comes
and goes. With the limit raised it holds the second it needs (checked
with `--vo=null --ao=null`: both warnings are gone).

(`vo`, `gpu-api` and `video-sync` cannot change per file; set them at the
top of `mpv.conf`.)

## Status

Tested 2026-12-04 on a desktop (RTX 3080, 144 Hz screen) with a PYXIS 6K
clip (6048x4032, 30 fps), mpv 0.42-dev, window 960x640.

| What | Result |
|---|---|
| Build script | works; `dist/` is 67 MB |
| Software decoding | plays at 30 fps, no dropped frames; picture as `ffmpeg` decodes it |
| Vulkan decoding | plays at 30 fps, no dropped frames, 4 or 12 threads; the frame mpv shows is the same one the software path shows |
| Colour tags | Extended Video + Rec.709 arrives as bt.1886 / bt.709, PQ + Rec.2020 as pq / bt.2020 (mpv tone-maps it); Blackmagic Film has no tag and is shown as it is |
| Exact seeks (8 across the clip) | Vulkan: 32 ms on average, 41 ms at most. Software: 93 ms, 136 ms |
| Played at 3.33x (= 100 frames a second), video only | Vulkan, 12 threads: 100 shown, none dropped, in the clean runs. Software: 38 a second, cannot keep up |
| Played at 4.8x (= 144 frames a second) | Vulkan, `display-resample`: 143.7 shown, none dropped |
| Software decoding since then | about twice as fast (see the speed table in `README.md`); the software rows above are from before |
| mpv's own rendering of a 6K frame | 0.8 ms (three passes), 0.1 ms with `profile=fast` |

**Open: the 100 fps runs were not repeatable.** Some came out at 100 shown
and none dropped, others at half that or less, with either timing mode.
mpv's render time was under a millisecond in all of them and the decoder
alone does 281 frames a second on 12 threads, so neither is the limit; the
machine was in use during the test with the mpv window behind other
windows, and Windows presents a window that is not in front at a lower
rate. To be repeated with the window in front and nothing else running:

```bash
mpv --no-config --no-audio --vo=gpu-next --gpu-api=vulkan --hwdec=vulkan --hwdec-codecs=all \
    --hwdec-threads=12 --video-sync=display-resample --speed=3.3334 \
    --script=tools/braw/mpv_rate.lua --script-opts=mpv_rate-out=rate.txt clip.braw
```

`tools/braw/mpv_rate.lua` measures how fast the video really advanced and
how many frames were dropped over six seconds, and mpv's render passes;
`tools/braw/mpv_seek.lua` (`--script-opts=mpv_seek-out=seek.txt`) times
eight exact seeks. Both write one small text file and quit.

## Not tried yet

A 100 fps camera original (the test played a 30 fps clip fast). URSA Cine
12K LF clips decode on the GPU as well (about 60 frames a second at
8192x5360 with 8 threads or more; about 21 in software), and an anamorphic clip
is shown unsqueezed (mpv follows the sample aspect ratio).

If you replace a stock mpv with this build, keep its updater from running:
it would fetch a stock mpv again, which cannot open `.braw`.
