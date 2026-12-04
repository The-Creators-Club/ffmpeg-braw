-- measures how fast playback really advances between 1.5 s and 1.5 s + wait after start, writes it, quits
local o = { out = "", wait = 6 }
require("mp.options").read_options(o, "mpv_rate")
local started = false
local function snap() return { t = mp.get_time(), pos = mp.get_property_number("time-pos", 0),
    drop = mp.get_property_number("frame-drop-count", 0), ddrop = mp.get_property_number("decoder-frame-drop-count", 0),
    delayed = mp.get_property_number("vo-delayed-frame-count", 0), mist = mp.get_property_number("mistimed-frame-count", 0) } end
mp.register_event("playback-restart", function()
    if started then return end
    started = true
    mp.add_timeout(1.5, function()
        local a = snap()
        mp.add_timeout(o.wait, function()
            local b = snap()
            local fps = mp.get_property_number("container-fps", 30)
            local dt = b.t - a.t
            local f = io.open(o.out, "w")
            f:write(string.format("video advanced %.2fx real time = %.1f frames/s; shown %.1f/s; dropped by the output %.1f/s, by the decoder %.1f/s; delayed %d, mistimed %d; hwdec %s; avsync %s\n",
                (b.pos - a.pos) / dt, (b.pos - a.pos) / dt * fps, ((b.pos - a.pos) * fps - (b.drop - a.drop) - (b.ddrop - a.ddrop)) / dt,
                (b.drop - a.drop) / dt, (b.ddrop - a.ddrop) / dt, b.delayed - a.delayed, b.mist - a.mist,
                tostring(mp.get_property("hwdec-current")), tostring(mp.get_property("avsync"))))
            local passes = mp.get_property_native("vo-passes") or {}
            local sum, peak, n = 0, 0, 0
            for _, ps in ipairs(passes.fresh or {}) do sum = sum + ps.avg; peak = peak + ps.peak; n = n + 1 end
            f:write(string.format("render: %d passes, %.2f ms average, %.2f ms peak; display %.1f Hz (measured %s); jitter %s; cache %s s; dscale %s\n",
                n, sum / 1e6, peak / 1e6, mp.get_property_number("display-fps", 0), tostring(mp.get_property("estimated-display-fps")),
                tostring(mp.get_property("vsync-jitter")), tostring(mp.get_property("demuxer-cache-duration")), tostring(mp.get_property("dscale"))))
            for _, ps in ipairs(passes.fresh or {}) do f:write(string.format("   %-40s %.2f ms\n", ps.desc:sub(1, 40), ps.avg / 1e6)) end
            f:close()
            mp.commandv("quit")
        end)
    end)
end)
