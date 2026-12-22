# ffmpeg-braw

A fork of [FFmpeg](https://github.com/FFmpeg/FFmpeg) with a decoder for
**Blackmagic RAW** (`.braw`), including the current bitstream (version 5).
It needs no Blackmagic software, and it works in `ffmpeg`, `ffprobe`, mpv
and anything else built on libavcodec.

## Read this first

- **This decoder is entirely vibe coded.** An AI wrote all of it. Nobody
  has reviewed it line by line.
- **It has been tested in a live environment.** It runs on real camera
  footage in a working post-production setup, and its pictures have been
  compared with what Blackmagic's own software shows (figures below).
- **As far as we know it is the only publicly available FFmpeg that can
  decode Blackmagic RAW version 5**, the bitstream current cameras record.
- Treat it as experimental all the same. Check its output before you rely
  on it, and keep using Blackmagic's software for anything that matters
  until you have.
- This project is not affiliated with or endorsed by Blackmagic Design.
  "Blackmagic RAW" is their trademark.

## What you get

- **`.braw` in any FFmpeg workflow.** Transcode camera originals straight
  to ProRes, H.264/H.265, AV1 or image sequences, make proxies, run
  filters, pipe frames to another program: one command, no intermediate
  file and no Blackmagic software installed. It runs from scripts and on
  machines without a screen.
- **The raw controls on the command line.** White balance and tint, ISO,
  exposure, the output gamma and gamut, and the custom tone curve are
  options of the decoder. Left alone, the picture is the one the clip's
  own settings describe.
- **Settings made in DaVinci Resolve carry over.** A `.sidecar` file next
  to the clip is honoured.
- **A picture close to Blackmagic's own.** On the tested cameras 99.9 % or
  more of all samples are within one 16-bit step of what Blackmagic's
  software produces (per camera below).
- **16-bit or 32-bit float RGB at full resolution.** Float output keeps
  values below 0 and above 1, for HDR, ACES and effects work.
- **Fast, and faster on a GPU.** On the CPU alone, multithreaded and with
  AVX2, a 6K clip decodes at about 100 frames a second on 24 threads, and at
  half size at about 300. With Vulkan 6K runs at up to 300 frames a second
  and an 8K clip of the 12K camera at about 60 (figures below). The GPU
  picture is handed to mpv without a copy.
- **Playback in mpv**, with sound, frame stepping and exact seeking (every
  frame is a key frame; a seek takes about 30 ms on the GPU).
- **Metadata, timecode and sound.** `ffprobe` shows the camera, firmware,
  lens and slate data as ordinary tags, the timecode, and the PCM audio
  track.
- **Open source** under FFmpeg's licence (LGPL 2.1 or later), so other
  programs built on libavcodec can use it.

What it is not: an encoder (it only reads `.braw`), or a replacement for
Blackmagic's software on cameras and settings nobody has tested here.

## Tested cameras

Frames of every clip were decoded on the CPU and on the GPU, and compared
with the picture Blackmagic's software makes from the same frame.

| Camera | Firmware | Recorded as | Bitstream | Result |
|---|---|---|---|---|
| Blackmagic PYXIS 6K | 9.2.1 | 6048x4032 (open gate 3:2) at 30 fps; 6048x3408 at 23.976 and 30 fps; constant bitrate 12:1 | v5 | full picture; 99.98 % of samples within one 16-bit step of Blackmagic's picture, in every gamma and gamut tried |
| Blackmagic Cinema Camera 6K | 8.3 | 6048x4032 at 23.976 fps; constant bitrate 5:1 | v5 | full picture; 99.95 % of samples within one step |
| Blackmagic Pocket Cinema Camera 6K | 7.3 | 6144x3456 at 25 fps; constant quality Q5 | v2 | full picture; 99.98 % of samples within one step |
| Blackmagic URSA Cine 12K LF | 9.5.3 | 8K 3:2 open gate, 8192x5360 at 23.976 fps; constant bitrate 3:1; 1.8x anamorphic | v5 | full picture; 99.88 % of samples within one step, mean error 0.06 of a step. Anamorphic clips keep their recorded size and carry the sample aspect ratio (9:5 for 1.8x) |

The PYXIS 6K is the camera this has seen the most footage from (several
clips, and the one played day to day). The URSA Cine 12K LF rests on two
clips, the other two cameras on one clip each.

Settings tried on a PYXIS 6K frame, all with the same match: the gammas
Blackmagic Design Film, Video, Extended Video and Custom (with every tone
control moved) and Rec.2100 PQ; the gamuts Blackmagic Design, Rec.709 and
Rec.2020; changed white balance, tint, ISO and exposure.

Untested, to be taken as experimental:

- other recording modes of the URSA Cine 12K cameras (full 12K, 4K), and
  the URSA Cine 17K;
- other compression settings than the ones in the table. They are expected
  to work (the format is the same), but nobody has checked;
- frame rates above 30 fps and off-speed recording;
- every camera not in the table. Clips from older cameras that use
  generation 4 colour science decode to sensor planes, but get no picture
  unless a generation 5 setting applies.

### Test environment

| | |
|---|---|
| System | Windows 11 Pro, 64-bit |
| CPU | Intel Core Ultra 7 270K Plus (24 cores), 128 GB of memory |
| GPU | NVIDIA GeForce RTX 3080, 10 GB, driver 617.42 |
| Build | GCC 16.1 (MinGW-w64, UCRT), FFmpeg `master` of December 2026 |
| Player | mpv 0.42-dev built against this tree, `--vo=gpu-next --gpu-api=vulkan --hwdec=vulkan` |
| Use | camera originals on local disks and on network storage, played and decoded in a working post-production setup |

Not tested: Linux and macOS, AMD and Intel GPUs, ARM processors, other
compilers. Nothing in the decoder is specific to Windows or to NVIDIA, but
none of that has been run.

## Test footage wanted

We would love more test footage, to keep expanding what this decodes and
to move cameras from "experimental" to "tested". If you have a camera or
a recording mode that is not in the table:

- a few seconds is enough;
- say which camera, which resolution and frame rate, and which
  compression setting it was recorded with;
- open an [issue](../../issues) with a link to the clip (any file host);
  only send footage you are allowed to share.

Reports of clips that decode wrongly on a tested camera are just as
welcome: attach or link the clip, and say what Blackmagic's software shows
that this does not. So are reports from the systems listed as not tested.

## What it needs

To run:

- **Nothing from Blackmagic**: no DaVinci Resolve, no Blackmagic RAW
  player, no SDK, no licence key.
- **For CPU decoding**, any machine FFmpeg runs on (only 64-bit x86 has
  been run). Memory: about 0.5 GB for 6K, about 1 GB for 8K clips of the
  12K camera.
- **For GPU decoding**, a graphics card and driver with Vulkan 1.3, as
  FFmpeg's other Vulkan decoders need. Tested on a 10 GB card; the process
  also uses 1 to 2 GB of system memory, more with more threads. The CPU
  still reads the bitstream, so threads matter on the GPU path as well.
- **Fast storage for real-time playback.** The cameras write a lot of
  data: about 90 MB a second for 6K at 12:1 and 30 fps, about 360 MB a
  second for 8K at 3:1. A disk or network share slower than that plays
  with stutter whatever the decoder does.

A Windows (64-bit) build is under [Releases](../../releases) (experimental,
like everything here). On other systems it has to be built (below).

To build: what FFmpeg needs (a C compiler, make). For the GPU path also
the Vulkan headers and a GLSL compiler (glslang or shaderc's `glslc`); the
shaders are compiled when FFmpeg is built.

## Using it

```bash
ffmpeg -i clip.braw ...                      # the picture as the clip's own settings say (gbrp16le, full range)
ffmpeg -gamma "Blackmagic Design Extended Video" -gamut "Rec.709" -i clip.braw ...
ffmpeg -kelvin 4300 -tint 10 -iso 800 -exposure 0.5 -i clip.braw ...
ffmpeg -output float -i clip.braw ...        # gbrpf32le, values outside 0..1 kept
ffmpeg -output planes -i clip.braw ...       # the coded sensor planes, for testing
ffmpeg -lowres 1 -i clip.braw ...            # half size, decoded from half the data: about three times as fast,
                                             # for proxies and previews (not the URSA Cine 12K yet)
ffmpeg -hwaccel vulkan -hwaccel_output_format vulkan -i clip.braw ...   # on the GPU
ffmpeg -h decoder=braw                       # every option
```

Some whole commands:

```bash
# a ProRes 422 HQ master in Rec.709, sound copied
ffmpeg -gamma "Blackmagic Design Extended Video" -gamut "Rec.709" -i clip.braw \
       -c:v prores_ks -profile:v 3 -pix_fmt yuv422p10le -c:a copy master.mov

# a 1080p H.264 proxy (libx264 needs a GPL build; `-c:v h264_nvenc -cq 20`
# or any other encoder your build has works the same way)
ffmpeg -gamma "Blackmagic Design Extended Video" -gamut "Rec.709" -i clip.braw \
       -vf scale=1920:-2 -c:v libx264 -crf 20 -pix_fmt yuv420p -c:a aac proxy.mp4

# one frame, 10 seconds in, as a 16-bit PNG and as a small JPEG
ffmpeg -ss 10 -i clip.braw -frames:v 1 frame.png
ffmpeg -ss 10 -gamma "Blackmagic Design Extended Video" -gamut "Rec.709" -i clip.braw \
       -frames:v 1 -vf scale=1920:-2 -q:v 3 frame.jpg

# what is in the file: streams, timecode, camera and slate metadata
ffprobe clip.braw
ffprobe -v error -show_entries format_tags -of default=nw=1 clip.braw
# per-frame data (decodes the frames) and per-packet sizes
ffprobe -v error -select_streams v:0 -show_frames clip.braw
ffprobe -v error -select_streams v:0 -show_packets clip.braw
```

Gammas and gamuts go by their names in Blackmagic's software (Blackmagic
Design Film / Video / Extended Video / Custom, Linear, Rec.709, Rec.2100
Hybrid Log Gamma, Rec.2100 ST2084 (PQ), ACEScct, V-Log, S-Log3, N-Log, Canon
Log2, ARRI LogC3, ARRI LogC4, DaVinci Intermediate, L-Log; gamuts as listed
in `libavcodec/braw_cameras.h`). Custom takes `-contrast`, `-saturation`,
`-midpoint`, `-highlights`, `-shadows`, `-black_level`, `-white_level`,
`-video_black_level`. These are input options: they go before `-i`.

A sidecar file next to the clip (`clip.sidecar`, written by Blackmagic's
software when raw settings are changed) is honoured, as DaVinci Resolve
does; `-braw_sidecar 0` before `-i` ignores it. Settings that change during
a clip use their first value. Frames carry transfer and primaries tags
where FFmpeg has a name for the chosen gamma and gamut (Blackmagic Design
Film has none and is left untagged).

Not there yet: embedded and sidecar 3D LUTs, highlight recovery,
sizes below a half, half size for the URSA Cine 12K, generation 4 colour
science.

Playing clips in mpv, with a build script for Windows:
[`doc/braw/MPV.md`](doc/braw/MPV.md).

## Speed

Measured on the test machine above while it was in use, decoding to
full-resolution 16-bit RGB with nothing done to the frames afterwards
(`-f null`). CPU figures move by about 10 per cent between runs. They need
a processor with AVX2 (any from about the last ten years) and a build made
with GCC or Clang; without either the picture is the same, but slower.

PYXIS 6K, 6048x4032 (24 megapixels a frame), 12:1:

| | frames a second |
|---|---|
| CPU, 1 thread | 8 |
| CPU, 4 threads | 30 |
| CPU, 8 threads | 47 |
| CPU, 16 threads | 80 |
| CPU, 24 threads | 105 |
| CPU, half size (`-lowres 1`), 1 thread | 21 |
| CPU, half size, 4 threads | 86 |
| CPU, half size, 8 threads | 165 |
| CPU, half size, 24 threads | 320 |
| Vulkan, picture kept on the GPU, 4 threads | 145 |
| Vulkan, 8 threads | 258 |
| Vulkan, 12 threads | 270 to 305 |
| Vulkan, picture downloaded to system memory, 12 threads | 40 |

URSA Cine 12K LF, 8192x5360 (44 megapixels and 15 MB of data a frame), 3:1:

| | frames a second |
|---|---|
| CPU, 8 threads | 11 |
| CPU, 16 threads | 17 |
| CPU, 24 threads | 21 |
| Vulkan, picture kept on the GPU, 6 threads | 53 |
| Vulkan, 8 threads or more | 60 (58 to 66 between runs) |

What that means in practice:

- **6K plays in real time on the CPU alone** on a current desktop
  processor: 24 fps needs about 4 threads, 30 fps about 6.
- **8K from the 12K camera does not quite** (21 fps on 24 threads); it needs
  the GPU, where it plays with room to spare.
- **For proxies and previews, half size is the fast way** on the CPU: about
  three times the speed of the full picture.
- **On the GPU, 6K leaves most of the card idle**: a frame costs it about
  3.3 ms, so playback at 30 fps keeps it about a tenth busy. An 8K frame
  costs about 13 ms.
- **Keep the picture on the GPU.** With the Vulkan back end the CPU only
  reads the bitstream; compute shaders do the inverse transform, the edge
  filter and the colour stage, and the picture stays in GPU memory
  (`AV_PIX_FMT_VULKAN`), which mpv's `gpu-next` shows without a copy.
  Downloading a 6K 16-bit frame to system memory costs more than making
  it, so for transcoding to a CPU encoder the plain CPU decoder is usually
  the faster choice; use the GPU path for display or with a GPU encoder.
- The GPU picture is within one 16-bit step of the CPU decoder's in all
  but a handful of samples.
- In mpv an exact seek takes about 32 ms on the GPU (6K).

## Branches

| Branch | What |
|---|---|
| `master` | Mirror of upstream FFmpeg `master` |
| `braw` | Upstream `master` plus the BRAW commits on top, rebased onto upstream from time to time |

## Building on Windows (Git Bash + WinLibs gcc)

It builds like FFmpeg. A minimal test build:

```bash
export TMPDIR=<a POSIX temp dir>      # configure's own temp files
export TEMP=<a Windows temp dir> TMP=$TEMP   # gcc's temp files
./configure --cc=gcc --disable-everything --disable-x86asm --disable-doc --disable-network \
  --disable-autodetect --enable-decoder=braw,pcm_s24le,rawvideo --enable-demuxer=mov,rawvideo \
  --enable-protocol=file,pipe --enable-encoder=rawvideo,pcm_s16le,wrapped_avframe \
  --enable-muxer=rawvideo,null,framecrc,framemd5,md5,wav \
  --enable-filter=scale,format,crop,null,select,trim --enable-swscale
# with the Vulkan back end, add (the headers and a GLSL compiler: glslang or shaderc's glslc):
#   --enable-vulkan --enable-hwaccel=braw_vulkan --enable-filter=hwdownload,hwupload \
#   --extra-cflags=-I<Vulkan-Headers>/include --glslc=<path to glslang or glslc>
mingw32-make -j16 ARFLAGS=rcD 'AR_O=$@' ffmpeg.exe
```

- Under Git Bash, configure picks MSVC-style `ar` flags, so `ARFLAGS` and
  `AR_O` are overridden on the make line.
- WinLibs' linker refuses `fftools/fftoolsres.o` ("multiple non-default
  manifests"). For a local test build, comment out the
  `OBJS-$(1) += fftools/fftoolsres.o` line in `fftools/Makefile`.
- `mingw32-make` cannot read `/e/...` paths, so an out-of-tree build from
  another drive fails. Build in-tree, or in a copy of the tree.

A full build with every FFmpeg decoder and encoder, and mpv on top of it,
is what `tools/braw/build_mpv.sh` does (MSYS2 UCRT64; see
[`doc/braw/MPV.md`](doc/braw/MPV.md)). On Linux and macOS the usual
`./configure && make` applies; those builds are untested.

Useful probes:

```bash
ffmpeg -v debug -threads 1 -i clip.braw -frames:v 1 -f null -             # frame header fields, colour parameters
ffmpeg -threads 24 -i clip.braw -map 0:v -frames:v 96 -f null -           # speed
```

`tools/braw/gpu_check.py <ffmpeg> <output folder> <clip> [input options]`
decodes the first frames on the CPU and through Vulkan, 16-bit and float,
and reports how far apart the two pictures are (expected: one 16-bit step
at most, bar a handful of samples on the 12K cameras).

## Credits

The starting point is the decoder by **Paul B Mahol** (2019), cleaned up and
posted to ffmpeg-devel by **Lynne** on 2025-04-15 and withdrawn there the
same day. Their commit is kept as their own, under the original LGPL 2.1+
header. It decodes bitstream versions 1 and 2 to sensor planes; everything
after it is this fork's.

## Licence

The FFmpeg tree's own (LGPL 2.1 or later for the files this fork adds).
Nothing here needs `--enable-nonfree`.

---

Below is FFmpeg's own README, unchanged.

# FFmpeg README

FFmpeg is a collection of libraries and tools to process multimedia content
such as audio, video, subtitles and related metadata.

## Libraries

* `libavcodec` provides implementation of a wider range of codecs.
* `libavformat` implements streaming protocols, container formats and basic I/O access.
* `libavutil` includes hashers, decompressors and miscellaneous utility functions.
* `libavfilter` provides means to alter decoded audio and video through a directed graph of connected filters.
* `libavdevice` provides an abstraction to access capture and playback devices.
* `libswresample` implements audio mixing and resampling routines.
* `libswscale` implements color conversion and scaling routines.

## Tools

* [ffmpeg](https://ffmpeg.org/ffmpeg.html) is a command line toolbox to
  manipulate, convert and stream multimedia content.
* [ffplay](https://ffmpeg.org/ffplay.html) is a minimalistic multimedia player.
* [ffprobe](https://ffmpeg.org/ffprobe.html) is a simple analysis tool to inspect
  multimedia content.
* Additional small tools such as `aviocat`, `ismindex` and `qt-faststart`.

## Documentation

The offline documentation is available in the **doc/** directory.

The online documentation is available in the main [website](https://ffmpeg.org)
and in the [wiki](https://trac.ffmpeg.org).

### Examples

Coding examples are available in the **doc/examples** directory.

## License

FFmpeg codebase is mainly LGPL-licensed with optional components licensed under
GPL. Please refer to the LICENSE file for detailed information.

## Contributing

Patches should be submitted to [Forgejo](https://code.ffmpeg.org/FFmpeg/FFmpeg/pulls) or the [ffmpeg-devel mailing list](https://lists.ffmpeg.org/mailman3/lists/ffmpeg-devel.ffmpeg.org/) using `git format-patch` or `git send-email`. Github pull requests should be avoided because they are not part of our review process and **will be ignored**.

See [https://ffmpeg.org/developer.html](https://ffmpeg.org/developer.html) for more information.
