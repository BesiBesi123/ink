"""Drive ink.exe's TUI in a pseudo-console: type keys, snapshot the emulated screen.
usage: tui_drive.py EXE CWD PORT STEPS.json  - STEPS: [["keys", "text"], ["wait", secs], ["snap", "label"]]
keys: plain text; {enter} {esc} {left} {right} {up} {down} {ctrl-e} {shift-tab} {ctrl-enter} {tab}"""
import json, sys, time, threading, re
import winpty, pyte
EXE, CWD, PORT, STEPS = sys.argv[1], sys.argv[2], sys.argv[3], json.load(open(sys.argv[4], encoding="utf8"))
COLS, ROWS = 110, 40
screen = pyte.HistoryScreen(COLS, ROWS, history=2000); stream = pyte.Stream(screen)
p = winpty.PtyProcess.spawn([EXE, "--port", PORT, "--no-start"], cwd=CWD, dimensions=(ROWS, COLS))
lock = threading.Lock()
def pump():
    while p.isalive():
        try:
            d = p.read(65536)
        except EOFError:
            break
        with lock:
            stream.feed(d)
threading.Thread(target=pump, daemon=True).start()
KEYS = {"enter": "\r", "esc": "\x1b", "left": "\x1b[D", "right": "\x1b[C", "up": "\x1b[A", "down": "\x1b[B",
        "ctrl-e": "\x05", "shift-tab": "\x1b[Z", "tab": "\t", "ctrl-c": "\x03"}
def snap(label):
    with lock:
        hist = ["".join(c.data for c in l.values()).rstrip() for l in screen.history.top]
        lines = [l.rstrip() for l in screen.display]
    print(f"===== {label} =====")
    allv = hist + lines
    while allv and not allv[-1]: allv.pop()
    print("\n".join(allv[-ROWS - 15:]))
for kind, arg in STEPS:
    if kind == "wait": time.sleep(arg)
    elif kind == "snap": snap(arg)
    elif kind == "keys":
        for part in re.split(r"(\{[a-z-]+\})", arg):
            if part.startswith("{") and part[1:-1] in KEYS: p.write(KEYS[part[1:-1]])
            elif part: p.write(part)
            time.sleep(0.15)
p.write("\x03"); time.sleep(0.3); p.write("\x03"); time.sleep(1.5)
if p.isalive(): p.terminate(True)
