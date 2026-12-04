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

## Tested cameras

| Camera | Bitstream | State |
|---|---|---|
| Blackmagic PYXIS 6K | v5 | full picture; 99.98 % of samples within one 16-bit step of Blackmagic's picture, in every gamma and gamut tried |
| Blackmagic Cinema Camera 6K | v5 | full picture, same match |
| Blackmagic Pocket Cinema Camera 6K | v2 | full picture, same match |
| Blackmagic URSA Cine 12K LF, 8K 3:2 open gate (8192x5360) | v5 | full picture; mean error 0.06 of a 16-bit step, 99.88 % of samples within one step. Anamorphic clips keep their recorded size and carry the sample aspect ratio (9:5 for 1.8x) |

Everything else is untested and should be taken as experimental:

- other recording modes of the URSA Cine 12K cameras (full 12K, 4K);
- every camera not in the table. Clips from older cameras that use
  generation 4 colour science decode to sensor planes, but get no picture
  unless a generation 5 setting applies.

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
that this does not.

## Using it

```bash
ffmpeg -i clip.braw ...                      # the picture as the clip's own settings say (gbrp16le, full range)
ffmpeg -gamma "Blackmagic Design Extended Video" -gamut "Rec.709" -i clip.braw ...
ffmpeg -kelvin 4300 -tint 10 -iso 800 -exposure 0.5 -i clip.braw ...
ffmpeg -output float -i clip.braw ...        # gbrpf32le, values outside 0..1 kept
ffmpeg -output planes -i clip.braw ...       # the coded sensor planes, for testing
ffmpeg -hwaccel vulkan -hwaccel_output_format vulkan -i clip.braw ...   # on the GPU
ffmpeg -h decoder=braw                       # every option
```

Gammas and gamuts go by their names in Blackmagic's software (Blackmagic
Design Film / Video / Extended Video / Custom, Linear, Rec.709, Rec.2100
Hybrid Log Gamma, Rec.2100 ST2084 (PQ), ACEScct, V-Log, S-Log3, N-Log, Canon
Log2, ARRI LogC3, ARRI LogC4, DaVinci Intermediate, L-Log; gamuts as listed
in `libavcodec/braw_cameras.h`). Custom takes `-contrast`, `-saturation`,
`-midpoint`, `-highlights`, `-shadows`, `-black_level`, `-white_level`,
`-video_black_level`. The clip's metadata (camera, gamma, crop, lens data)
shows up as ordinary container tags in `ffprobe`.

A sidecar file next to the clip (`clip.sidecar`, written by Blackmagic's
software when raw settings are changed) is honoured, as DaVinci Resolve
does; `-braw_sidecar 0` before `-i` ignores it. Settings that change during
a clip use their first value. Frames carry transfer and primaries tags
where FFmpeg has a name for the chosen gamma and gamut.

Not there yet: embedded and sidecar 3D LUTs, highlight recovery,
reduced-resolution decoding, generation 4 colour science.

Playing clips in mpv, with a build script for Windows:
[`doc/braw/MPV.md`](doc/braw/MPV.md).

## Speed

Full-resolution 16-bit RGB, on a 24-core desktop with an RTX 3080.

PYXIS 6K, 6048x4032:

| | frames a second |
|---|---|
| CPU only, 24 threads | 51 |
| Vulkan (`-hwaccel vulkan`), picture kept on the GPU, 6 threads | 167 |
| ... 12 threads | 269 |

URSA Cine 12K LF, 8192x5360 (44 megapixels and 15 MB of data a frame):

| | frames a second |
|---|---|
| CPU only, 24 threads | 12 |
| Vulkan, picture kept on the GPU, 6 threads | 53 |
| ... 8 threads or more | 60 |

With the Vulkan back end the CPU only reads the coefficients out of the
bitstream. Compute shaders do the inverse transform, the edge filter and
the colour stage, and the picture stays in GPU memory
(`AV_PIX_FMT_VULKAN`), which mpv's `gpu-next` shows without a copy. Its
picture is within one 16-bit step of the CPU decoder's in all but a
handful of samples. Downloading the picture to system memory (`-hwaccel
vulkan` without `-hwaccel_output_format vulkan`) is far slower than making
it: use the GPU path for display, or encode on the GPU.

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

A full build with every FFmpeg decoder, and mpv on top of it, is what
`tools/braw/build_mpv.sh` does (MSYS2 UCRT64; see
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
