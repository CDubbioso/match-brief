"""match-brief pipeline as a proofread matchday programme (1200x675)."""
from PIL import Image, ImageDraw, ImageFont

W, H = 1200, 675
PAPER = (243, 239, 230)
CARD = (251, 249, 244)
INK = (31, 29, 26)
SECOND = (107, 101, 92)
MUTED = (154, 147, 136)
HAIR = (222, 216, 204)
PEN = (179, 38, 30)       # red pen, the only accent
OK = (46, 107, 74)        # toned-down green, used once

DM = "/usr/share/fonts/truetype/google-fonts/ofl/dmsans/DMSans[opsz,wght].ttf"
SERIF = "/usr/share/fonts/truetype/google-fonts/ofl/crimsontext/CrimsonText-{}.ttf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

def dm(size, wght=400):
    f = ImageFont.truetype(DM, size)
    f.set_variation_by_axes([min(max(size, 9), 40), wght])
    return f

WORD = dm(20, 500)
STEP = ImageFont.truetype(MONO, 13)
EYEBROW = dm(15, 500)
FIXTURE = ImageFont.truetype(SERIF.format("SemiBold"), 46)
LABEL = dm(15, 400)
BODY = ImageFont.truetype(SERIF.format("Regular"), 31)
NOTE = dm(16, 500)
NOTE_SMALL = dm(15, 400)
LEDGER = ImageFont.truetype(MONO, 15)
FOOT = ImageFont.truetype(MONO, 12)

STEPS = ["Data", "Context", "Writer", "Judge", "Brief"]
CX0, CY0, CX1, CY1 = 72, 160, 812, 528     # the programme card
MX = 852                                    # margin column
TX = CX0 + 48                               # text left edge inside the card
FORM = "WWWLW"
DRAFT_A, DRAFT_B = "Leeds ", "arrive on a four-game winning run."
FIX = "have won four of their last five."

def chrome(d, active):
    d.text((72, 56), "match-brief", font=WORD, fill=INK, anchor="ls")
    x = 1128
    for i in reversed(range(5)):
        label = f"0{i + 1} {STEPS[i]}"
        w = d.textlength(label, font=STEP)
        x -= w
        on = i == active
        d.text((x, 56), label, font=STEP, fill=INK if on else MUTED, anchor="ls")
        if on:
            d.line((x, 64, x + w, 64), fill=INK, width=2)
        x -= 28
    d.line((72, 84, 1128, 84), fill=HAIR, width=1)
    d.text((72, 632), "Football data provided by the Football-Data.org API", font=FOOT, fill=MUTED, anchor="ls")
    d.text((1128, 632), "github.com/CDubbioso/match-brief", font=FOOT, fill=MUTED, anchor="rs")

def card(d):
    # soft neutral shadow, then paper
    d.rounded_rectangle((CX0 + 2, CY0 + 4, CX1 + 2, CY1 + 6), 6, fill=(229, 224, 213))
    d.rounded_rectangle((CX0, CY0, CX1, CY1), 6, fill=CARD, outline=HAIR)
    d.text((TX, CY0 + 52), "Premier League  ·  Matchday preview", font=EYEBROW, fill=SECOND, anchor="ls")
    d.text((TX, CY0 + 112), "Liverpool v Leeds United", font=FIXTURE, fill=INK, anchor="ls")
    d.line((TX, CY0 + 140, CX1 - 48, CY0 + 140), fill=HAIR, width=1)

def pips(d, n_shown):
    y = CY0 + 186
    d.text((TX, y), "Leeds, last five", font=LABEL, fill=SECOND, anchor="ls")
    x = TX + 132
    for k, r in enumerate(FORM[:n_shown]):
        box = (x, y - 17, x + 22, y + 5)
        if r == "W":
            d.rectangle(box, fill=INK)
            d.text((x + 11, y - 6), "W", font=dm(12, 500), fill=CARD, anchor="mm")
        else:
            d.rectangle(box, outline=INK, width=1)
            d.text((x + 11, y - 6), r, font=dm(12, 500), fill=INK, anchor="mm")
        x += 28
    if n_shown == 5:
        d.text((x + 8, y), "4 wins, 1 loss", font=LABEL, fill=SECOND, anchor="ls")

LINE1_Y = CY0 + 262
LINE2_Y = CY0 + 314

def draft(d, chars, struck=0.0):
    text = (DRAFT_A + DRAFT_B)[:chars]
    d.text((TX, LINE1_Y), text, font=BODY, fill=INK, anchor="ls")
    a_w = d.textlength(DRAFT_A, font=BODY)
    b_w = d.textlength(DRAFT_B[:-1], font=BODY)  # strike stops before the full stop
    if struck > 0:
        y = LINE1_Y - 10
        d.line((TX + a_w - 2, y, TX + a_w + b_w * struck, y - 1), fill=PEN, width=3)
    return TX + a_w, TX + a_w + b_w

def ring(d, x0, x1, progress):
    # a loose hand-drawn ellipse around the phrase "four-game winning run"
    pre = d.textlength(DRAFT_A + "arrive on a ", font=BODY)
    phrase = d.textlength("four-game winning run", font=BODY)
    bx0, bx1 = TX + pre - 12, TX + pre + phrase + 12
    by0, by1 = LINE1_Y - 34, LINE1_Y + 10
    import math
    cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
    rx, ry = (bx1 - bx0) / 2, (by1 - by0) / 2
    pts = []
    steps = int(64 * 1.12 * progress)
    for k in range(steps + 1):
        t = math.radians(200) + 2 * math.pi * 1.12 * k / 64  # a bit more than one turn, like a pen
        wob = 1 + 0.035 * math.sin(3 * t + 0.7) + 0.02 * math.sin(7 * t)
        grow = 1 + 0.06 * k / 64                           # the stroke drifts outward as it closes
        pts.append((cx + rx * wob * grow * math.cos(t), cy + ry * wob * grow * math.sin(t) - 2 * math.sin(t / 2)))
    if len(pts) > 1:
        d.line(pts, fill=PEN, width=3, joint="curve")
    return bx1, cy

def fix(d, chars):
    a_w = d.textlength(DRAFT_A, font=BODY)
    x = TX + a_w
    # caret under the insertion point
    d.line((x - 8, LINE2_Y - 30, x, LINE2_Y - 42, x + 8, LINE2_Y - 30), fill=PEN, width=3, joint="curve")
    d.text((x, LINE2_Y), FIX[:chars], font=BODY, fill=INK, anchor="ls")

def margin(d, lines):
    y = CY0 + 52
    for text, colour, font in lines:
        d.text((MX, y), text, font=font, fill=colour, anchor="ls")
        y += 26 if font is NOTE else 22

def ledger(d):
    rows = [("Checker only", "95%", SECOND), ("With judge", "40%", PEN), ("Final", "20/20", INK),
            ("Cost", "$0.02 / brief", INK)]
    y = CY0 + 52
    d.text((MX, y), "Verified", font=NOTE, fill=INK, anchor="ls")
    y += 34
    for label, value, colour in rows:
        d.text((MX, y), label, font=LEDGER, fill=SECOND, anchor="ls")
        d.text((1128, y), value, font=LEDGER, fill=colour, anchor="rs")
        d.line((MX, y + 12, 1128, y + 12), fill=HAIR, width=1)
        y += 36
    d.text((MX, y + 12), "283 claims checked, none wrong", font=NOTE_SMALL, fill=SECOND, anchor="ls")

frames, durations = [], []

def shot(ms, step, pip=0, chars=0, ring_p=0.0, struck=0.0, fix_chars=0, notes=(), tick=False, done=False):
    im = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(im)
    chrome(d, step)
    card(d)
    if pip:
        pips(d, pip)
    if chars:
        draft(d, chars, struck)
    if ring_p:
        ring(d, 0, 0, ring_p)
    if fix_chars:
        fix(d, fix_chars)
    if tick:
        x = TX + d.textlength(DRAFT_A + FIX, font=BODY) + 16
        d.line((x, LINE2_Y - 14, x + 8, LINE2_Y - 6, x + 24, LINE2_Y - 26), fill=OK, width=3, joint="curve")
    if done:
        ledger(d)
    else:
        margin(d, notes)
    frames.append(im)
    durations.append(ms)

N_DATA = [("Data", INK, NOTE), ("Fixture, table and last five", SECOND, NOTE_SMALL),
          ("from football-data.org", SECOND, NOTE_SMALL)]
N_CTX = [("Context", INK, NOTE), ("Form counted in code,", SECOND, NOTE_SMALL),
         ("never by the model", SECOND, NOTE_SMALL)]
N_WRITE = [("Writer", INK, NOTE), ("Claude Haiku drafts", SECOND, NOTE_SMALL),
           ("the headline and reasoning", SECOND, NOTE_SMALL)]
N_JUDGE = [("Judge", INK, NOTE), ("Claude Sonnet checks", SECOND, NOTE_SMALL),
           ("every claim against the data", SECOND, NOTE_SMALL), ("", SECOND, NOTE_SMALL),
           ("Contradicted:", PEN, NOTE), ("the form is WWWLW, a single", PEN, NOTE_SMALL),
           ("win since the defeat", PEN, NOTE_SMALL)]
N_FIX = [("Rewrite", INK, NOTE), ("The flagged claim goes back", SECOND, NOTE_SMALL),
         ("to the writer with the evidence", SECOND, NOTE_SMALL)]
N_OK = [("Judge", INK, NOTE), ("Checked again", SECOND, NOTE_SMALL), ("", SECOND, NOTE_SMALL),
        ("Supported", OK, NOTE), ("4 wins in WWWLW", OK, NOTE_SMALL)]

shot(1300, 0, notes=N_DATA)
for k in range(1, 6):
    shot(260 if k < 5 else 1300, 1, pip=k, notes=N_CTX)
full = len(DRAFT_A + DRAFT_B)
for c in range(4, full + 1, 4):
    shot(70, 2, pip=5, chars=c, notes=N_WRITE)
shot(1100, 2, pip=5, chars=full, notes=N_WRITE)
for p in (0.35, 0.7, 1.0):
    shot(140, 3, pip=5, chars=full, ring_p=p, notes=N_JUDGE[:3])
shot(2200, 3, pip=5, chars=full, ring_p=1.0, notes=N_JUDGE)
for s in (0.33, 0.66, 1.0):
    shot(120, 2, pip=5, chars=full, ring_p=1.0, struck=s, notes=N_FIX)
for c in range(3, len(FIX) + 1, 3):
    shot(70, 2, pip=5, chars=full, ring_p=1.0, struck=1.0, fix_chars=c, notes=N_FIX)
shot(900, 2, pip=5, chars=full, ring_p=1.0, struck=1.0, fix_chars=len(FIX), notes=N_FIX)
shot(1700, 3, pip=5, chars=full, ring_p=1.0, struck=1.0, fix_chars=len(FIX), tick=True, notes=N_OK)
shot(3400, 4, pip=5, chars=full, ring_p=1.0, struck=1.0, fix_chars=len(FIX), tick=True, done=True)

pal_src = frames[-1].quantize(colors=64, method=Image.Quantize.MEDIANCUT)
q = [f.quantize(palette=pal_src, dither=Image.Dither.NONE) for f in frames]
q[0].save("/home/claude/gif/match-brief-pipeline.gif", save_all=True, append_images=q[1:],
          duration=durations, loop=0, optimize=True)
for name, idx in (("a", 7), ("b", len(frames) - 12), ("c", len(frames) - 1)):
    frames[idx].save(f"/home/claude/gif/preview_{name}.png")
print(len(frames), "frames", sum(durations) / 1000, "s")
