#!/bin/bash
# Build mpv against this tree, so that it plays .braw files.
#
# Run from an MSYS2 UCRT64 shell (see doc/braw/MPV.md for the packages):
#
#     tools/braw/build_mpv.sh <work directory> [jobs]
#
# The work directory gets: ffmpeg/ (a copy of this tree's sources, built
# there so the build never touches the checkout), prefix/ (the installed
# FFmpeg), mpv/ (mpv's sources and build) and dist/ (mpv.exe with every
# DLL it needs: copy that folder anywhere).
set -euo pipefail

work=${1:?usage: build_mpv.sh <work directory> [jobs]}
jobs=${2:-$(( $(nproc) / 2 ))}
src=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$work"
work=$(cd "$work" && pwd)

echo "== sources: $src -> $work/ffmpeg"
mkdir -p "$work/ffmpeg"
# everything git knows or would add: no build products
# (tar keeps the files' times, so make rebuilds only what changed)
(cd "$src" && git ls-files -co --exclude-standard -z | tar --null -T - -cf -) |
    tar -xf - -C "$work/ffmpeg"
# the checkout may carry a local workaround in this file; build the committed one
(cd "$src" && git show HEAD:fftools/Makefile) > "$work/ffmpeg/fftools/Makefile.new"
cmp -s "$work/ffmpeg/fftools/Makefile.new" "$work/ffmpeg/fftools/Makefile" ||
    cp "$work/ffmpeg/fftools/Makefile.new" "$work/ffmpeg/fftools/Makefile"
rm -f "$work/ffmpeg/fftools/Makefile.new"

echo "== FFmpeg"
cd "$work/ffmpeg"
# every native decoder and demuxer, plus what a player misses without them:
# AV1 in software (dav1d), JPEG XL, DASH manifests (libxml2), NVIDIA decoding
flags="--prefix=$work/prefix --enable-shared --disable-static
    --disable-doc --disable-debug --disable-autodetect
    --enable-zlib --enable-bzlib --enable-lzma --enable-schannel
    --enable-d3d11va --enable-dxva2 --enable-mediafoundation
    --enable-vulkan
    --enable-ffnvcodec --enable-cuda --enable-cuvid --enable-nvdec --enable-nvenc
    --enable-libdav1d --enable-libjxl --enable-libxml2"
fresh=0
if [ ! -f config.h ] || [ "$(cat .braw_configure 2>/dev/null)" != "$flags" ]; then
    ./configure $flags
    echo "$flags" > .braw_configure
    fresh=1
fi
make -j"$jobs"
make install

echo "== mpv"
if [ ! -d "$work/mpv/.git" ]; then
    git clone --depth 1 https://github.com/mpv-player/mpv "$work/mpv"
fi
cd "$work/mpv"
export PKG_CONFIG_PATH="$work/prefix/lib/pkgconfig"
if [ ! -f build/build.ninja ]; then
    meson setup build --buildtype=release -Dlua=luajit
elif [ $fresh = 1 ]; then
    # FFmpeg changed shape: let mpv look at it, and at the installed libraries, again
    meson setup build --wipe --buildtype=release -Dlua=luajit
fi
ninja -C build -j"$jobs"

echo "== dist"
mkdir -p "$work/dist"
cp build/mpv.exe build/mpv.com "$work/dist/"
cp "$work"/prefix/bin/*.dll "$work"/prefix/bin/ffmpeg.exe "$work"/prefix/bin/ffprobe.exe "$work/dist/"
# the toolchain's libraries mpv and FFmpeg were linked against
for round in 1 2 3; do
    for f in "$work"/dist/*.exe "$work"/dist/*.dll; do
        PATH="$work/dist:$PATH" ldd "$f" 2>/dev/null |
            awk '$3 ~ /^\/(ucrt64|mingw64|clang64)\// { print $3 }'
    done | sort -u | while read -r dll; do
        [ -f "$work/dist/$(basename "$dll")" ] || cp "$dll" "$work/dist/"
    done
done
echo "done: $work/dist/mpv.exe"
