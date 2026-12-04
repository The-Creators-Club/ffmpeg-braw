"""gpu_check.py <ffmpeg> <out dir> <clip> [extra input options...]: CPU picture against Vulkan picture, 16-bit and float."""
import subprocess, sys, numpy as np, os
ff, out, clip, extra = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
def dec(hw, flt, frames=3):
    f = os.path.join(out, 'cmp_%s_%s.bin' % ('gpu' if hw else 'cpu', 'f' if flt else 'i'))
    cmd = [ff, '-hide_banner', '-loglevel', 'error', '-y', '-threads', '12']
    if hw: cmd += ['-hwaccel', 'vulkan']
    if flt: cmd += ['-output', 'float']
    cmd += extra + ['-i', clip, '-map', '0:v:0', '-frames:v', str(frames), '-f', 'rawvideo', f]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode or r.stderr.strip():
        print('  ffmpeg:', r.stderr.strip()[:300])
    return f
name = os.path.basename(clip)[:28]
a = np.fromfile(dec(0, 0), dtype='<u2').astype(np.int32); b = np.fromfile(dec(1, 0), dtype='<u2').astype(np.int32)
if a.size != b.size or not a.size:
    print(name, '16-bit: SIZE MISMATCH', a.size, b.size)
else:
    d = np.abs(a - b)
    print('%s 16-bit: %d samples, differing %.4f%%, over 1 step %.5f%%, max %d' % (name, a.size, (d > 0).mean() * 100, (d > 1).mean() * 100, d.max()))
a = np.fromfile(dec(0, 1, 1), dtype='<f4'); b = np.fromfile(dec(1, 1, 1), dtype='<f4')
if a.size != b.size or not a.size:
    print(name, 'float: SIZE MISMATCH', a.size, b.size)
else:
    d = np.abs(a - b)
    print('%s float: identical %.3f%%, max difference %.2e (in 16-bit steps %.3f)' % (name, (d == 0).mean() * 100, d.max(), d.max() * 65535))
