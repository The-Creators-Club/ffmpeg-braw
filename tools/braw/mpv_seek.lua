-- seeks to a list of places, times each (seek command to the new frame's playback-restart), writes the times, quits
local o = { out = "" }
require("mp.options").read_options(o, "mpv_seek")
local targets = { 20, 3, 31, 12.5, 27, 0.5, 16, 9 }
local i, t0, times, started = 0, nil, {}, false
local function nxt()
    i = i + 1
    if i > #targets then
        local f = io.open(o.out, "w")
        local sum, max = 0, 0
        for _, t in ipairs(times) do sum = sum + t; if t > max then max = t end end
        f:write(string.format("seeks=%d mean_ms=%.0f max_ms=%.0f hwdec=%s\n", #times, sum / #times * 1000, max * 1000, tostring(mp.get_property("hwdec-current"))))
        f:close()
        mp.commandv("quit")
        return
    end
    t0 = mp.get_time()
    mp.commandv("seek", tostring(targets[i]), "absolute+exact")
end
mp.register_event("playback-restart", function()
    if not started then started = true; mp.add_timeout(1, nxt); return end
    if t0 then times[#times + 1] = mp.get_time() - t0; t0 = nil; mp.add_timeout(0.3, nxt) end
end)
