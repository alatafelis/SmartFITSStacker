"""Drive the Linux build under Xvfb through the release checklist B items.

usage: python3 -I gui_driver.py <name> <folder> <gpu 0|1> [skip...]
Writes /tmp/gui/<name>/result.json and screenshots.
"""
import re, json, os, re, shutil, subprocess, sys, time

name, folder, gpu = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
skip = set(a for a in sys.argv[4:] if "=" not in a)
PRESET_WAIT = next((float(a[6:]) for a in sys.argv[4:] if a.startswith("pwait=")), 2.0)
STACK_CANCEL_AFTER = next((float(a[6:]) for a in sys.argv[4:] if a.startswith("scanc=")), 3.0)
CANCEL_AFTER = next((float(a[7:]) for a in sys.argv[4:] if a.startswith("cancel=")), 5.0)
OUT = f"/tmp/gui/{name}"
os.makedirs(OUT, exist_ok=True)
APP = "/home/claude/src/fitstack/target/release/SmartFITSStacker"
CFG = "/root/.config/SmartFITSStacker"
LOG = f"{CFG}/SmartFITSStacker.log"
ENV = dict(os.environ, DISPLAY=":9", XDG_CACHE_HOME="/tmp/xdgc")
res = {"name": name, "folder": folder, "gpu": gpu}

# coordinates (window 1500x950, Japanese UI)
STACK, SAVE, RELOAD, CANCEL = (812, 23), (893, 23), (440, 23), (1053, 23)
PRESETS = {"全部": (131, 117), "ゆるい": (191, 117), "標準": (252, 117), "厳しい": (312, 117), "とても厳しい": (398, 117)}
COMPARE_BTN, COMPARE_RUN, COMPARE_CLOSE = (484, 117), (66, 149), (979, 149)
# "Compare…" sits further left in English (a click at the Japanese spot opened nothing, and
# close_compare then clicked the view row: "Every frame" turned the live preview on)
COMPARE_BTN_EN = (420, 117)
EN, JA = (1456, 23), (1387, 23)


def sh(*a):
    return subprocess.run(a, env=ENV, capture_output=True, text=True).stdout


def click(xy):
    sh("xdotool", "mousemove", str(xy[0]), str(xy[1]), "click", "1")


def shot(tag):
    sh("import", "-window", "root", f"{OUT}/{tag}.png")


def close_compare():
    """the compare window grows with its results: find its title bar's right end, press x"""
    from PIL import Image
    shot("_tmp")
    im = Image.open(f"{OUT}/_tmp.png").convert("RGB")
    y = 108
    ref = im.getpixel((200, y))
    x = im.width - 1
    while x > 200 and sum(abs(a - b) for a, b in zip(im.getpixel((x, y)), ref)) > 30:
        x -= 1
    click((x - 16, y))
    time.sleep(1)


def log_lines():
    try:
        return open(LOG, encoding="utf-8", errors="replace").read().splitlines()
    except FileNotFoundError:
        return []


def mark():
    return len(log_lines())


def wait_log(pat, since, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        for l in log_lines()[since:]:
            if re.search(pat, l):
                return l, time.time() - t0
        if not alive():
            return None, time.time() - t0
        time.sleep(1)
    return None, time.time() - t0


def blocked(since):
    return [l for l in log_lines()[since:] if "UI blocked" in l or "UI frame took" in l]


def pid():
    p = sh("pgrep", "-f", "release/SmartFITSStacker").split()
    return int(p[0]) if p else None


def alive():
    return pid() is not None


peak = [0]


def rss():
    p = pid()
    if not p:
        return 0
    for l in open(f"/proc/{p}/status"):
        if l.startswith("VmRSS"):
            v = int(l.split()[1]) // 1024
            peak[0] = max(peak[0], v)
            return v
    return 0


def wait_log_rss(pat, since, timeout):
    """wait_log that samples memory meanwhile"""
    t0 = time.time()
    while time.time() - t0 < timeout:
        rss()
        for l in log_lines()[since:]:
            if re.search(pat, l):
                return l, time.time() - t0
        if not alive():
            return None, time.time() - t0
        time.sleep(1)
    return None, time.time() - t0


def item(key, ok, **kw):
    res[key] = dict(ok=ok, **kw)
    print(key, "OK" if ok else "NG", kw, flush=True)
    json.dump(res, open(f"{OUT}/result.json", "w"), ensure_ascii=False, indent=1)


# fresh start: empty analysis cache, settings with the GPU choice
subprocess.run(["pkill", "-f", "release/SmartFITSStacker"])
time.sleep(1)
shutil.rmtree("/tmp/xdgc", ignore_errors=True)
os.makedirs(CFG, exist_ok=True)
st = json.load(open(f"{CFG}/settings.json")) if os.path.exists(f"{CFG}/settings.json") else {}
st.update(thumb_size=160.0, lang="ja", gpu=gpu, analysis_cache=True)
json.dump(st, open(f"{CFG}/settings.json", "w"))
open(LOG, "w").close()
nfiles = len([f for f in os.listdir(folder) if f.lower().endswith((".fit", ".fits"))])
res["files"] = nfiles

# B1 open -> analysis -> alignment
subprocess.Popen([APP, folder], env=ENV, stdout=open(f"{OUT}/app.out", "w"), stderr=subprocess.STDOUT)
m = 0
l1, t1 = wait_log_rss(r"analysis done", m, 3600)
l2, t2 = wait_log_rss(r"alignment done", m, 3600)
time.sleep(3)
# auto mosaic re-aligns once more
l2b, _ = wait_log(r"mosaic adjust", m, 5)
if l2b:
    wait_log(r"alignment done", next(i for i, x in enumerate(log_lines()) if "mosaic adjust" in x), 600)
sh("xdotool", "windowfocus", sh("xdotool", "search", "--name", "Smart FITS").split()[0])
shot("b1")
b = blocked(m)
item("B1", bool(l1 and l2) and not b, analysis=l1, align_s=round(t2), blocked=b, rss_mb=rss())

# B10 thumbnail columns (checked on the screenshot by eye)
# B2 reopen: everything from the saved results
if "B2" not in skip:
    m = mark()
    click(RELOAD)
    l, t = wait_log_rss(r"analysis done", m, 3600)
    wait_log(r"alignment done", m, 3600)
    time.sleep(3)
    hits = int(re.search(r"\((\d+) from", l).group(1)) if l else -1
    b = blocked(m)
    item("B2", l is not None and hits == nfiles and not b, line=l, seconds=round(t, 1), blocked=b)

# B3 presets
if "B3" not in skip:
    m = mark()
    counts = {}
    for k, xy in PRESETS.items():
        m2 = mark()
        click(xy)
        l, _ = wait_log(r"judged: ", m2, 60)
        counts[k] = int(re.search(r"judged: (\d+)", l).group(1)) if l else None
        time.sleep(1)
        rss()
        shot(f"b3_{k}")
    # rapid clicks: the last one must win and the window stay responsive
    m2 = mark()
    for k in ["厳しい", "ゆるい", "標準"]:
        click(PRESETS[k])
        time.sleep(0.3)
    # judging runs in the background: wait until no new verdicts for PRESET_WAIT seconds
    seen, quiet = -1, 0.0
    while quiet < PRESET_WAIT:
        n = sum("judged: " in x for x in log_lines()[m2:])
        quiet = 0.0 if n != seen else quiet + 0.5
        seen = n
        time.sleep(0.5)
    js = [x for x in log_lines()[m2:] if "judged: " in x]
    last = int(re.search(r"judged: (\d+)", js[-1]).group(1)) if js else None
    b = blocked(m)
    vals = [counts.get(k) for k in PRESETS]
    mono = None not in vals and all(x >= y for x, y in zip(vals, vals[1:]))
    item("B3", not b and mono and last == counts.get("標準"), counts=counts, rapid_last=last, blocked=b)

# B4 compare
if "B4" not in skip:
    m = mark()
    peak[0] = 0
    click(COMPARE_BTN)
    time.sleep(2)
    click(COMPARE_RUN)
    l, t = wait_log_rss(r"compare done|compare failed", m, 7200)
    time.sleep(2)
    shot("b4")
    b = blocked(m)
    started = [x for x in log_lines()[m:] if "compare start" in x]
    if "B5" in skip:
        close_compare()
    item("B4", bool(l and "done" in l) and not b, start=started, seconds=round(t), peak_rss_mb=peak[0], blocked=b, alive=alive())

# B5 compare cancel
if "B5" not in skip and alive():
    m = mark()
    click(COMPARE_RUN)
    time.sleep(CANCEL_AFTER)
    shot("b5_running")
    click(CANCEL)
    l, t = wait_log(r"compare done|compare cancelled|compare ended", m, 600)
    time.sleep(2)
    shot("b5_after")
    b = blocked(m)
    item("B5", alive() and not b and l is not None and "done" not in l, line=l, seconds_to_stop=round(t, 1), blocked=b)
    close_compare()

# B6 stack, toolbar disabled meanwhile
if "B6" not in skip and alive():
    m = mark()
    peak[0] = 0
    shot("b6_before")
    click(STACK)
    time.sleep(2)
    shot("b6_during")
    l, t = wait_log_rss(r"stack done|done in|stack failed", m, 7200)
    time.sleep(3)
    shot("b6_after")
    b = blocked(m)
    item("B6", l is not None and not b, line=l, seconds=round(t), peak_rss_mb=peak[0], blocked=b)

# B7 stack cancel
if "B7" not in skip and alive():
    m = mark()
    click(STACK)
    time.sleep(STACK_CANCEL_AFTER)
    click(CANCEL)
    l, t = wait_log(r"stack ended|stack done in", m, 1200)
    time.sleep(2)
    shot("b7_after")
    b = blocked(m)
    item("B7", alive() and not b and l is not None and "ended" in l, line=l, seconds_to_stop=round(t, 1), blocked=b)

# B8 save (Linux: no dialog, FITS into the folder)
if "B8" not in skip and alive():
    before = set(os.listdir(folder))
    m = mark()
    click(SAVE)
    l, t = wait_log(r"saved|save failed", m, 600)
    time.sleep(2)
    new = [f for f in set(os.listdir(folder)) - before]
    sizes = {f: os.path.getsize(os.path.join(folder, f)) for f in new}
    shot("b8")
    item("B8", bool(new) and l is not None and "failed" not in l, line=l, files=sizes)
    for f in new:
        os.remove(os.path.join(folder, f))

# B9 English
if "B9" not in skip and alive():
    click(EN)
    time.sleep(2)
    shot("b9_en")
    click(COMPARE_BTN_EN)
    time.sleep(2)
    shot("b9_en_compare")
    close_compare()
    click(JA)
    time.sleep(1)
    item("B9", True, note="screenshots b9_* checked by eye")

res["peak_rss_mb_last"] = peak[0]
res["all_blocked"] = blocked(0)
json.dump(res, open(f"{OUT}/result.json", "w"), ensure_ascii=False, indent=1)
subprocess.run(["pkill", "-f", "release/SmartFITSStacker"])
print("DONE", flush=True)
