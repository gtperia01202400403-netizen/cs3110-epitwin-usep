"""
EPITWIN-USeP : Mpox Agent-Based Simulation inside the USeP Obrero Campus
=========================================================================
CS 3110 - Modelling and Simulation | SA3 Project (Case 5: Infectious Disease Spread)

Approach  : Agent-based, discrete-time (tick) simulation with a compartmental
            SEIR + V state machine per student.
World     : USeP Obrero campus - 7 colleges around the Big Oval, Library, Canteen,
            Dormitory, University Clinic (isolation ward) and the Main Gate.

RUN
  Interactive visual simulation : python epitwin_usep_mpox.py
  Fixed random seed (reproducible): python epitwin_usep_mpox.py --seed 42
  Batch experiments (no window)   : python epitwin_usep_mpox.py --experiments --runs 10
  Requirements                    : Python 3.9+, pygame 2.x  (pip install pygame)

CONTROLS
  SPACE pause | RIGHT cycle speed | R restart | S screenshot | 1-5 toggle interventions
  Hover a student to see their details (state, location, who infected them, ...).

AI DISCLOSURE: This code was refined with the help of an AI assistant (Claude, Anthropic)
from the group's original prototype. Edit this note to describe your own contribution.

NOTE: The 7 USeP Obrero colleges are defined in the COLLEGES list (edit there if needed).
"""
import argparse
import csv
import math
import os
import random
import statistics
import sys
from collections import defaultdict, deque
from datetime import datetime

import pygame

# =====================================================================
# 1. CONFIGURATION (model constants - cite these in the report)
# =====================================================================
W, H = 1340, 780
CENTER = (700, 400)
CX, CY = CENTER

DAY_TICKS = 480          # simulation ticks per campus day (one tick = 1 step at 1x speed)
MAX_DAYS = 90
WALK_SPEED = 2.4         # pixels per tick
CONTACT_R = 14.0         # close-contact radius in pixels (skin-to-skin contact proxy)
CELL = 16                # spatial hash cell size
VAX_EFFICACY = 0.85      # JYNNEOS-like protection against infection
QUAR_DAYS = 10           # quarantine length for traced contacts
TRACE_DAYS = 14          # contact look-back window
TRACE_RATE = 0.65        # probability a recorded contact is successfully traced
DETECT_DELAY = (1.0, 6.0)  # days from symptom onset to case detection
AWARENESS_FACTOR = 0.60  # transmission multiplier when awareness campaign is active
PHASE_EDGES = [0.08, 0.40, 0.58, 0.85, 0.93]   # arrival|class AM|lunch|class PM|evening|night
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# Per-tick probability of transmission for one susceptible in close contact with one infectious
BETA_LEVELS = [("Low", 0.0002), ("Moderate", 0.0005), ("High", 0.0010), ("Surge", 0.0020)]

# Relative contact risk by location (dorm = shared living, oval = outdoors)
ZONE_RISK = {"DORM": 1.4, "CANTEEN": 1.2, "LIB": 1.0, "OVAL": 0.6, "GATE": 0.8, "CLINIC": 0.0}
# Gathering-limit capacity as a fraction of population
LIMIT_FRAC = {"CANTEEN": 0.10, "LIB": 0.08, "OVAL": 0.12}

COLLEGES = [  # (code, full name, colour, short name)
    ("CIC", "College of Information and Computing", (52, 152, 219), "Information & Computing"),
    ("CoE", "College of Engineering", (230, 126, 34), "Engineering"),
    ("CAS", "College of Arts and Sciences", (46, 184, 113), "Arts & Sciences"),
    ("CEd", "College of Education", (155, 89, 182), "Education"),
    ("CBA", "College of Business Administration", (230, 190, 20), "Business Admin."),
    ("CT", "College of Technology", (214, 80, 70), "Technology"),
    ("CAEc", "College of Applied Economics", (26, 168, 150), "Applied Economics"),
]
COLLEGE_CODES = [c[0] for c in COLLEGES]
COLLEGE_INFO = {c[0]: c for c in COLLEGES}

STATE_COLORS = {"S": (46, 134, 222), "E": (243, 156, 18), "I": (231, 76, 60),
                "R": (39, 174, 96), "V": (142, 68, 173)}
STATE_NAMES = {"S": "Susceptible", "E": "Exposed", "I": "Infectious (rash)",
               "R": "Recovered", "V": "Vaccinated"}

SCENARIOS = [  # used by --experiments
    dict(name="S1 Baseline (no intervention)", beta_idx=1, rules=[], iso=0.8, vax=0.0),
    dict(name="S2 Isolation + Contact Tracing", beta_idx=1, rules=["isolation", "tracing"], iso=0.8, vax=0.0),
    dict(name="S3 Full Response", beta_idx=1,
         rules=["isolation", "tracing", "vax", "awareness", "limits"], iso=0.8, vax=0.10),
    dict(name="S4 High Transmission (no intervention)", beta_idx=2, rules=[], iso=0.8, vax=0.0),
    dict(name="S5 40% Pre-vaccinated", beta_idx=1, rules=[], iso=0.8, vax=0.40),
]
RULE_KEYS = ["isolation", "tracing", "limits", "vax", "awareness"]


# =====================================================================
# 2. CAMPUS GEOMETRY
# =====================================================================
class Zone:
    def __init__(self, key, label, rect, kind, color=(120, 120, 120)):
        self.key, self.label, self.rect, self.kind, self.color = key, label, rect, kind, color


def build_zones():
    z = {}
    n = len(COLLEGES)
    for i, (code, name, col, _short) in enumerate(COLLEGES):
        a = math.radians(-90 + i * 360 / n)
        cx, cy = CX + 400 * math.cos(a), CY + 255 * math.sin(a)
        z[code] = Zone(code, code, pygame.Rect(int(cx - 70), int(cy - 44), 140, 88), "college", col)
    z["LIB"] = Zone("LIB", "LIBRARY", pygame.Rect(635, 217, 130, 56), "library", (120, 100, 160))
    z["CANTEEN"] = Zone("CANTEEN", "CANTEEN", pygame.Rect(635, 520, 130, 56), "canteen", (214, 140, 60))
    z["CLINIC"] = Zone("CLINIC", "CLINIC", pygame.Rect(386, 320, 76, 100), "clinic", (200, 50, 50))
    z["DORM"] = Zone("DORM", "DORM", pygame.Rect(938, 315, 80, 100), "dorm", (140, 70, 80))
    return z


ZONES = build_zones()
GATE_POS = (60, 400)


def random_point(rng, zone):
    if zone == "OVAL":
        a = rng.uniform(0, 2 * math.pi)
        r = math.sqrt(rng.uniform(0.05, 1.0))
        return CX + 200 * r * math.cos(a), CY + 90 * r * math.sin(a)
    if zone in ("GATE", "OFF"):
        return rng.randint(48, 92), rng.randint(378, 422)
    r = ZONES[zone].rect
    return rng.randint(r.left + 14, r.right - 14), rng.randint(r.top + 14, r.bottom - 12)


# =====================================================================
# 3. AGENT (STUDENT)
# =====================================================================
SKINS = [(245, 212, 184), (224, 178, 142), (186, 134, 98), (150, 104, 74)]
HAIRS = [(30, 24, 22), (45, 32, 26), (70, 50, 38), (20, 20, 24), (90, 60, 40)]


class Person:
    __slots__ = ("id", "college", "year", "dorm", "state", "timer", "x", "y", "tx", "ty", "zone",
                 "away", "leaving", "isolating", "quar", "present", "force", "contacts", "secondary",
                 "infected_by", "infected_day", "onset_day", "detected", "detect_timer", "compliant",
                 "phase_seen", "pending", "delay", "speed", "walk", "moving", "face", "skin", "hair",
                 "shirt")

    def __init__(self, pid, sim):
        r = sim.rng
        self.id = pid
        self.college = r.choice(COLLEGE_CODES)
        self.year = r.randint(1, 4)
        self.dorm = r.random() < 0.30
        self.state, self.timer = "S", 0
        self.x, self.y = random_point(r, "OFF")
        self.tx, self.ty = self.x, self.y
        self.zone = "OFF"
        self.away, self.leaving, self.isolating = True, False, False
        self.quar, self.present, self.force = 0, False, False
        self.contacts, self.secondary = {}, 0
        self.infected_by = self.infected_day = self.onset_day = None
        self.detected, self.detect_timer, self.compliant = False, 0, False
        self.phase_seen, self.pending, self.delay = -1, False, 0
        self.speed = r.uniform(0.85, 1.2) * WALK_SPEED
        self.walk, self.moving, self.face = r.uniform(0, 6.28), False, 1
        self.skin, self.hair = r.choice(SKINS), r.choice(HAIRS)
        base = COLLEGE_INFO[self.college][2]
        self.shirt = tuple(int(c * 0.88) for c in base)

    # ---------- location helpers ----------
    def set_zone(self, sim, z):
        sim.zcount[self.zone] -= 1
        self.zone = z
        sim.zcount[z] += 1

    def go_to(self, sim, z):
        self.set_zone(sim, z)
        self.tx, self.ty = random_point(sim.rng, z)

    def start_leaving(self, sim):
        if self.away:
            return
        self.leaving = True
        self.go_to(sim, "GATE")

    # ---------- epidemiological transitions ----------
    def onset(self, sim):
        P = sim.params
        self.state = "I"
        dur = max(7.0, min(21.0, sim.rng.gauss(P["infectious_days"], 3.0)))
        self.timer = dur * DAY_TICKS
        self.onset_day = sim.day
        self.detect_timer = sim.rng.uniform(*DETECT_DELAY) * DAY_TICKS
        self.compliant = sim.rng.random() < P["iso_compliance"]
        sim.log("Progression", self.id, "Infectious", self.zone)
        sim.say(f"#{self.id} ({self.college}) developed rash - infectious", STATE_COLORS["I"])
        if self.quar > 0:  # monitored contact: symptoms are reported immediately
            self.detected = True
            if sim.rules["isolation"] and self.compliant:
                self.go_isolate(sim)

    def recover(self, sim):
        self.state = "R"
        self.isolating = False
        sim.secondary_done.append(self.secondary)
        self.present = True
        self.pending, self.delay = True, sim.rng.randint(0, 40)
        sim.log("Progression", self.id, "Recovered", self.zone)
        sim.say(f"#{self.id} ({self.college}) recovered", STATE_COLORS["R"])

    def go_isolate(self, sim):
        self.isolating, self.quar, self.leaving = True, 0, False
        if self.away:
            self.away = False
            self.x, self.y = random_point(sim.rng, "GATE")
        self.go_to(sim, "CLINIC")
        sim.log("Intervention", self.id, "Clinic_Isolation", "CLINIC")
        sim.say(f"#{self.id} ({self.college}) isolated at Clinic", (120, 190, 255))

    # ---------- schedule ----------
    def pick_dest(self, sim):
        r, ph, wk, home = sim.rng, sim.phase, sim.weekend, self.college
        if wk:
            if ph == 5:
                return "DORM" if self.dorm else "LEAVE"
            opts = ([("DORM", .4), ("OVAL", .25), ("LIB", .2), ("CANTEEN", .15)] if self.dorm
                    else [("OVAL", .4), ("LIB", .3), ("CANTEEN", .3)])
            fallback = "DORM" if self.dorm else "LEAVE"
        else:
            fallback = home
            if ph in (0, 1):
                return home
            if ph == 2:
                opts = [("CANTEEN", .5), ("OVAL", .2), ("LIB", .12), (home, .18)]
            elif ph == 3:
                other = r.choice([c for c in COLLEGE_CODES if c != home])
                opts = [(home, .68), ("LIB", .15), (other, .12), ("OVAL", .05)]
            elif ph == 4:
                opts = ([("DORM", .55), ("OVAL", .30), ("CANTEEN", .15)] if self.dorm
                        else [("OVAL", .45), ("CANTEEN", .20), ("LEAVE", .35)])
            else:
                return "DORM" if self.dorm else "LEAVE"
        if sim.rules["limits"]:
            opts = [(z, w) for z, w in opts if not sim.is_full(z)] or [(fallback, 1)]
        zs, ws = zip(*opts)
        return r.choices(zs, ws)[0]

    def replan(self, sim):
        r = sim.rng
        if self.isolating:
            self.go_to(sim, "CLINIC")
            return
        if self.quar > 0:
            self.start_leaving(sim)
            return
        if sim.phase == 0:
            att = (0.70 if self.dorm else 0.12) if sim.weekend else (0.96 if self.dorm else 0.90)
            self.present = r.random() < att or (self.force and sim.day == 1)
        if not self.present:
            self.start_leaving(sim)
            return
        dest = self.pick_dest(sim)
        if dest == "LEAVE":
            self.start_leaving(sim)
            return
        if self.away:
            self.away = False
            self.x, self.y = random_point(r, "DORM" if self.dorm else "GATE")
        self.leaving = False
        self.go_to(sim, dest)

    # ---------- per-step update ----------
    def update(self, sim, dt):
        st = self.state
        if st == "E":
            self.timer -= dt
            if self.timer <= 0:
                self.onset(sim)
        elif st == "I":
            self.timer -= dt
            if self.timer <= 0:
                self.recover(sim)
            elif not self.detected:
                self.detect_timer -= dt
                if self.detect_timer <= 0 and (sim.rules["isolation"] or sim.rules["tracing"] or sim.rules["vax"]):
                    sim.report_case(self)
        if self.quar > 0:
            self.quar = max(0, self.quar - dt)

        if self.phase_seen != sim.phase:
            self.phase_seen = sim.phase
            self.pending, self.delay = True, sim.rng.randint(0, 70)
        if self.pending:
            self.delay -= dt
            if self.delay <= 0:
                self.pending = False
                self.replan(sim)

        if self.away:
            return
        dx, dy = self.tx - self.x, self.ty - self.y
        d2 = dx * dx + dy * dy
        if d2 > 16:
            d = math.sqrt(d2)
            step = min(d, self.speed * dt)
            self.x += dx / d * step
            self.y += dy / d * step
            self.walk += step * 0.35
            self.moving = True
            if abs(dx) > 1:
                self.face = 1 if dx > 0 else -1
        else:
            self.moving = False
            if self.leaving:
                self.leaving, self.away = False, True
                self.set_zone(sim, "OFF")
            elif sim.rng.random() < 0.006 * dt:
                self.tx, self.ty = random_point(sim.rng, self.zone)


# =====================================================================
# 4. SIMULATION CORE (independent of the GUI -> usable for batch experiments)
# =====================================================================
class Simulation:
    def __init__(self, params, rules=None, seed=None, verbose=True):
        self.params = dict(params)
        self.rules = {k: False for k in RULE_KEYS}
        if rules:
            self.rules.update(rules)
        self.seed = seed if seed is not None else random.randrange(1_000_000)
        self.rng = random.Random(self.seed)
        self.verbose = verbose
        self.sim_id = f"EPITWIN_{datetime.now().strftime('%H%M%S')}_{self.seed}"
        self.tick, self.day, self.frac, self.phase, self.weekend = 0, 1, 0.0, 0, False
        self.events, self.feed, self.pulses_new = [], deque(maxlen=6), []
        self.zcount = defaultdict(int)
        self.secondary_done, self.history = [], []
        self.quar_total = self.vax_total = 0
        self.finished = False
        self.peak_i, self.peak_day = 0, 0

        n = self.params["population"]
        self.people = [Person(i, self) for i in range(n)]
        self.zcount["OFF"] = n
        seeds = self.rng.sample(range(n), min(self.params["init_infected"], n))
        for i in seeds:
            p = self.people[i]
            p.state, p.force = "I", True
            p.timer = self.rng.uniform(0.3, 1.0) * self.params["infectious_days"] * DAY_TICKS
            p.detect_timer = self.rng.uniform(*DETECT_DELAY) * DAY_TICKS
            p.compliant = self.rng.random() < self.params["iso_compliance"]
        sset = set(seeds)
        for p in self.people:
            if p.id not in sset and self.rng.random() < self.params["vax_cov"]:
                p.state = "V"
        self.cum_cases = len(seeds)
        self.prev_cum = self.cum_cases
        self.record_day()
        self.say(f"Outbreak seeded: {len(seeds)} index case(s)", STATE_COLORS["I"])

    # ---------- logging ----------
    def log(self, kind, pid, new_state, loc):
        if self.verbose:
            college = self.people[pid].college if 0 <= pid < len(self.people) else "CAMPUS"
            self.events.append({"event_id": len(self.events) + 1, "simulation_id": self.sim_id,
                                "tick": self.tick, "day": self.day, "weekday": self.weekday_name,
                                "clock": self.clock_str, "event_type": kind, "person_id": pid,
                                "college": college, "new_state": new_state, "location": loc})

    def say(self, text, color=(220, 228, 238)):
        if self.verbose:
            self.feed.append((f"D{self.day:<2} {text}", color))

    # ---------- helpers ----------
    @property
    def weekday_name(self):
        return WEEKDAYS[(self.day - 1) % 7]

    @property
    def clock_str(self):
        m = int(6 * 60 + self.frac * 16 * 60)
        h, mm = (m // 60) % 24, m % 60
        return f"{(h % 12) or 12}:{mm:02d} {'AM' if h < 12 else 'PM'}"

    def is_full(self, z):
        if z not in LIMIT_FRAC:
            return False
        return self.zcount[z] >= max(6, int(LIMIT_FRAC[z] * self.params["population"]))

    def counts(self):
        c = {"S": 0, "E": 0, "I": 0, "R": 0, "V": 0, "Hosp": 0, "Quar": 0, "Campus": 0}
        for p in self.people:
            c[p.state] += 1
            if p.isolating:
                c["Hosp"] += 1
            if p.quar > 0:
                c["Quar"] += 1
            if not p.away:
                c["Campus"] += 1
        return c

    def rt_estimate(self):
        return statistics.mean(self.secondary_done) if self.secondary_done else None

    def record_day(self):
        c = self.counts()
        rec = dict(c, day=len(self.history), new_cases=self.cum_cases - self.prev_cum,
                   cum_cases=self.cum_cases, rt=self.rt_estimate())
        self.prev_cum = self.cum_cases
        self.history.append(rec)
        if c["I"] > self.peak_i:
            self.peak_i, self.peak_day = c["I"], rec["day"]

    # ---------- interventions ----------
    def report_case(self, case):
        case.detected = True
        self.log("Detection", case.id, "Case_reported", case.zone)
        if self.rules["isolation"] and case.compliant and not case.isolating:
            case.go_isolate(self)
        if self.rules["tracing"] or self.rules["vax"]:
            self.trace(case)

    def trace(self, case):
        window = TRACE_DAYS * DAY_TICKS
        for cid, t in case.contacts.items():
            if self.tick - t > window or self.rng.random() > TRACE_RATE:
                continue
            c = self.people[cid]
            if c.state in ("I", "R") or c.isolating:
                continue
            if self.rules["tracing"] and c.quar == 0:
                c.quar = QUAR_DAYS * DAY_TICKS
                c.start_leaving(self)
                self.quar_total += 1
                self.log("Intervention", c.id, "Quarantined", c.zone)
            if self.rules["vax"] and c.state == "S":
                c.state = "V"
                self.vax_total += 1
                self.pulses_new.append((c.x, c.y, "V"))
                self.log("Vaccination", c.id, "Vaccinated", c.zone)
        case.contacts.clear()
        self.say(f"Contacts of #{case.id} traced", (200, 160, 235))

    # ---------- transmission ----------
    def infect(self, q, src):
        P = self.params
        q.state = "E"
        q.timer = max(3.0, min(21.0, self.rng.gauss(P["incubation_days"], 2.5))) * DAY_TICKS
        q.infected_by, q.infected_day = src.id, self.day
        q.detected = False
        src.secondary += 1
        self.cum_cases += 1
        self.pulses_new.append((q.x, q.y, "I"))
        self.log("Infection", q.id, f"Infected_by_{src.id}", q.zone)
        self.say(f"#{q.id} ({q.college}) infected by #{src.id} @ {q.zone}", STATE_COLORS["E"])

    def transmit(self, dt):
        trace_on = self.rules["tracing"]
        mix, sources = [], []
        for p in self.people:
            if p.away or p.isolating:
                continue
            mix.append(p)
            if p.state == "I" or (trace_on and p.state == "E"):
                sources.append(p)
        if not sources:
            return
        grid = defaultdict(list)
        for p in mix:
            grid[(int(p.x) // CELL, int(p.y) // CELL)].append(p)
        beta = self.params["beta"] * (AWARENESS_FACTOR if self.rules["awareness"] else 1.0) * dt
        r2, rng, tick = CONTACT_R * CONTACT_R, self.rng, self.tick
        for s in sources:
            gx, gy = int(s.x) // CELL, int(s.y) // CELL
            infectious = s.state == "I"
            risk = beta * ZONE_RISK.get(s.zone, 1.0)
            for nx in (gx - 1, gx, gx + 1):
                for ny in (gy - 1, gy, gy + 1):
                    for q in grid.get((nx, ny), ()):
                        if q is s:
                            continue
                        dx, dy = q.x - s.x, q.y - s.y
                        if dx * dx + dy * dy > r2:
                            continue
                        if trace_on:
                            s.contacts[q.id] = tick
                        if infectious and q.state in ("S", "V"):
                            p_inf = risk if q.state == "S" else risk * (1 - VAX_EFFICACY)
                            if rng.random() < p_inf:
                                self.infect(q, s)

    # ---------- main step ----------
    def step(self, dt=1):
        if self.finished:
            return
        prev_day = self.tick // DAY_TICKS
        self.tick += dt
        cur = self.tick // DAY_TICKS
        self.day = min(cur + 1, MAX_DAYS)
        self.frac = (self.tick % DAY_TICKS) / DAY_TICKS
        self.phase = sum(1 for e in PHASE_EDGES if self.frac >= e)
        self.weekend = ((self.day - 1) % 7) >= 5
        for p in self.people:
            p.update(self, dt)
        self.transmit(dt)
        if cur > prev_day:
            self.record_day()
        if self.tick >= MAX_DAYS * DAY_TICKS:
            self.finished = True

    def extinct(self):
        h = self.history[-1]
        return h["E"] + h["I"] == 0


# =====================================================================
# 5. HEADLESS EXPERIMENT RUNNER (for the "Simulation Experiments" section)
# =====================================================================
def make_params(cfg):
    return dict(population=cfg["population"],
                init_infected=min(cfg["init_infected"], cfg["population"]),
                beta=BETA_LEVELS[cfg["beta_idx"]][1], beta_label=BETA_LEVELS[cfg["beta_idx"]][0],
                iso_compliance=cfg["iso_compliance"], vax_cov=cfg["vax_cov"],
                incubation_days=7.0, infectious_days=14.0)


def run_headless(cfg, rules, seed, dt=4):
    sim = Simulation(make_params(cfg), {k: True for k in rules}, seed, verbose=False)
    last_day = 0
    while not sim.finished:
        sim.step(dt)
        if len(sim.history) - 1 != last_day:
            last_day = len(sim.history) - 1
            if sim.extinct():
                break
    h = sim.history
    return sim, dict(
        peak_I=max(x["I"] for x in h), peak_day=sim.peak_day, total_cases=sim.cum_cases,
        attack_rate=100.0 * sim.cum_cases / sim.params["population"], end_day=len(h) - 1,
        rt_final=h[-1]["rt"] if h[-1]["rt"] is not None else float("nan"),
        clinic_peak=max(x["Hosp"] for x in h), quarantined=sim.quar_total, ring_vax=sim.vax_total)


def run_experiments(runs, pop, base_seed, dt, outdir):
    os.makedirs(outdir, exist_ok=True)
    metrics = ["peak_I", "peak_day", "total_cases", "attack_rate", "end_day", "rt_final",
               "clinic_peak", "quarantined", "ring_vax"]
    run_rows, summary_rows, curve_rows = [], [], []
    for sc in SCENARIOS:
        cfg = dict(population=pop, init_infected=5, beta_idx=sc["beta_idx"],
                   iso_compliance=sc["iso"], vax_cov=sc["vax"])
        results, curves = [], []
        print(f"\n>>> {sc['name']}  (rules: {sc['rules'] or 'none'})")
        for k in range(runs):
            seed = base_seed + k
            sim, res = run_headless(cfg, sc["rules"], seed, dt)
            results.append(res)
            hist = list(sim.history)
            while len(hist) < MAX_DAYS + 1:
                hist.append(dict(hist[-1], new_cases=0))
            curves.append(hist)
            run_rows.append(dict(scenario=sc["name"], run=k + 1, seed=seed, **res))
            print(f"   run {k + 1:>2}/{runs}  seed={seed}  peak_I={res['peak_I']:<4} "
                  f"total={res['total_cases']:<4} attack={res['attack_rate']:.1f}%")
        row = {"scenario": sc["name"], "runs": runs}
        for m in metrics:
            vals = [r[m] for r in results if not (isinstance(r[m], float) and math.isnan(r[m]))]
            row[m + "_mean"] = round(statistics.mean(vals), 2) if vals else ""
            row[m + "_sd"] = round(statistics.stdev(vals), 2) if len(vals) > 1 else 0
        summary_rows.append(row)
        for d in range(MAX_DAYS + 1):
            line = {"scenario": sc["name"], "day": d}
            for key in ("S", "E", "I", "R", "V", "new_cases"):
                line[key] = round(statistics.mean(c[d][key] for c in curves), 2)
            curve_rows.append(line)

    def dump(name, rows):
        path = os.path.join(outdir, name)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        return path

    print("\n" + "=" * 100)
    print(f"{'Scenario':<44}{'Peak I':>14}{'Peak day':>12}{'Attack %':>14}{'End day':>12}")
    for r in summary_rows:
        print(f"{r['scenario']:<44}{r['peak_I_mean']:>8} ±{r['peak_I_sd']:<5}{r['peak_day_mean']:>8} "
              f"{r['attack_rate_mean']:>9} ±{r['attack_rate_sd']:<5}{r['end_day_mean']:>8}")
    print("Saved:", dump("experiment_runs.csv", run_rows), dump("experiment_summary.csv", summary_rows),
          dump("experiment_mean_curves.csv", curve_rows))


# =====================================================================
# 6. VISUALISATION
# =====================================================================
GRASS, GRASS_ALT = (118, 168, 92), (113, 163, 88)
PATH_COLOR, PATH_BORDER = (222, 210, 190), (190, 176, 154)
ROAD = (72, 78, 86)
PANEL = (22, 28, 36, 232)
F = {}
SHADOW = None
AURA_CACHE = {}


def init_fonts():
    names = "segoeui,helveticaneue,arial,dejavusans"
    F["xs"] = pygame.font.SysFont(names, 11, bold=True)
    F["sm"] = pygame.font.SysFont(names, 13, bold=True)
    F["md"] = pygame.font.SysFont(names, 15, bold=True)
    F["lg"] = pygame.font.SysFont(names, 18, bold=True)


def seg_dist(px, py, a, b):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    t = max(0, min(1, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def shade(c, f):
    return tuple(max(0, min(255, int(v * f))) for v in c)


def draw_building(bg, z):
    r, k = z.rect, z.kind
    pygame.draw.rect(bg, (88, 130, 70), (r.x + 6, r.y + 8, r.w + 6, r.h + 6), border_radius=8)   # shadow
    pygame.draw.rect(bg, (206, 192, 168), r.inflate(10, 10), border_radius=8)                     # outer wall
    floors = {"college": (206, 219, 233), "library": (226, 212, 190), "canteen": (238, 218, 180),
              "clinic": (226, 240, 248), "dorm": (232, 208, 196)}
    pygame.draw.rect(bg, floors[k], r, border_radius=5)
    if k == "college":
        pygame.draw.rect(bg, (250, 250, 250), (r.x + 30, r.y + 10, r.w - 60, 5))               # whiteboard
        for row in range(2):
            for col in range(4):
                pygame.draw.rect(bg, (168, 140, 108), (r.x + 16 + col * 31, r.y + 36 + row * 26, 20, 11), border_radius=2)
    elif k == "library":
        for row in range(2):
            for col in range(6):
                pygame.draw.rect(bg, (120, 86, 62), (r.x + 8 + col * 20, r.y + 8 + row * 12, 16, 8))
        for col in range(3):
            pygame.draw.rect(bg, (170, 140, 110), (r.x + 18 + col * 38, r.y + 36, 26, 12), border_radius=2)
    elif k == "canteen":
        pygame.draw.rect(bg, (130, 90, 60), (r.x + 6, r.y + 6, r.w - 12, 8), border_radius=2)  # counter
        for row in range(2):
            for col in range(4):
                tx, ty = r.x + 14 + col * 28, r.y + 22 + row * 18
                pygame.draw.rect(bg, (190, 150, 110), (tx, ty, 18, 10), border_radius=3)
    elif k == "clinic":
        for row in range(3):
            for col in range(2):
                bx, by = r.x + 8 + col * 34, r.y + 28 + row * 24
                pygame.draw.rect(bg, (95, 165, 225), (bx, by, 28, 15), border_radius=3)
                pygame.draw.rect(bg, (255, 255, 255), (bx, by, 8, 15), border_radius=3)
    elif k == "dorm":
        for row in range(2):
            for col in range(2):
                bx, by = r.x + 8 + col * 36, r.y + 20 + row * 40
                pygame.draw.rect(bg, (120, 100, 150), (bx, by, 28, 16), border_radius=3)
                pygame.draw.rect(bg, (255, 255, 255), (bx, by, 8, 16), border_radius=3)
    roof = z.color
    pygame.draw.rect(bg, roof, (r.x, r.y, r.w, 8), border_top_left_radius=5, border_top_right_radius=5)
    pygame.draw.rect(bg, (250, 245, 235), r, 3, border_radius=5)
    # door facing the oval
    dx, dy = CX - r.centerx, CY - r.centery
    if abs(dx) / r.w > abs(dy) / r.h:
        x = r.right - 3 if dx > 0 else r.left - 3
        pygame.draw.rect(bg, (120, 90, 60), (x, r.centery - 9, 6, 18))
    else:
        y = r.bottom - 3 if dy > 0 else r.top - 3
        pygame.draw.rect(bg, (120, 90, 60), (r.centerx - 9, y, 18, 6))
    if k == "clinic":  # red cross sign
        cx, cy = r.right - 14, r.y + 18
        pygame.draw.rect(bg, (255, 255, 255), (cx - 9, cy - 9, 18, 18), border_radius=3)
        pygame.draw.rect(bg, (220, 45, 45), (cx - 2, cy - 7, 4, 14))
        pygame.draw.rect(bg, (220, 45, 45), (cx - 7, cy - 2, 14, 4))
    lbl = F["sm"].render(z.label, True, (255, 255, 255))
    tag = pygame.Rect(0, 0, lbl.get_width() + 16, 20)
    tag.midbottom = (r.centerx, r.y - 4)
    pygame.draw.rect(bg, (185, 42, 42) if k == "clinic" else shade(z.color, 0.62) if k == "college" else (35, 42, 52),
                     tag, border_radius=5)
    bg.blit(lbl, (tag.x + 8, tag.y + 2))


def build_background():
    bg = pygame.Surface((W, H))
    bg.fill(GRASS)
    rng = random.Random(7)
    for y in range(0, H, 40):
        if (y // 40) % 2:
            pygame.draw.rect(bg, GRASS_ALT, (0, y, W, 40))
    for _ in range(700):
        x, y = rng.randint(0, W), rng.randint(0, H)
        pygame.draw.line(bg, (98, 148, 74), (x, y), (x + 1, y - 3), 1)
    # roads
    pygame.draw.rect(bg, ROAD, (0, 0, W, 42))
    pygame.draw.rect(bg, ROAD, (0, H - 34, W, 34))
    for rx in range(20, W, 60):
        pygame.draw.rect(bg, (230, 230, 230), (rx, 19, 28, 3))
        pygame.draw.rect(bg, (230, 230, 230), (rx, H - 19, 28, 3))
    # spokes (walkways) from every building to the oval
    spokes = [(z.rect.center, CENTER) for z in ZONES.values()] + [((30, 400), CENTER)]
    for a, b in spokes:
        pygame.draw.line(bg, PATH_BORDER, a, b, 24)
    for a, b in spokes:
        pygame.draw.line(bg, PATH_COLOR, a, b, 18)
    # promenade ring + oval track
    pygame.draw.ellipse(bg, PATH_BORDER, (CX - 238, CY - 120, 476, 240))
    pygame.draw.ellipse(bg, PATH_COLOR, (CX - 232, CY - 114, 464, 228))
    pygame.draw.ellipse(bg, (176, 88, 70), (CX - 215, CY - 100, 430, 200))
    for k, (rx, ry) in enumerate([(205, 92), (195, 84), (185, 76)]):
        pygame.draw.ellipse(bg, (236, 214, 200), (CX - rx, CY - ry, 2 * rx, 2 * ry), 1)
    for k in range(8):
        rx, ry = 172 - k * 6, 62 - k * 2.3
        pygame.draw.ellipse(bg, (84, 150, 70) if k % 2 == 0 else (92, 160, 78),
                            (CX - rx, CY - ry, 2 * rx, 2 * ry))
    wl = (240, 246, 240)
    pygame.draw.rect(bg, wl, (CX - 105, CY - 40, 210, 80), 2)
    pygame.draw.line(bg, wl, (CX, CY - 40), (CX, CY + 40), 2)
    pygame.draw.circle(bg, wl, CENTER, 18, 2)
    pygame.draw.rect(bg, wl, (CX - 105, CY - 16, 24, 32), 2)
    pygame.draw.rect(bg, wl, (CX + 81, CY - 16, 24, 32), 2)
    # trees
    spoke_list = spokes
    trees = []
    for _ in range(1500):
        x, y = rng.randint(20, W - 20), rng.randint(62, H - 60)
        if len(trees) >= 46:
            break
        if any(z.rect.inflate(60, 70).collidepoint(x, y) for z in ZONES.values()):
            continue
        if ((x - CX) / 262) ** 2 + ((y - CY) / 144) ** 2 < 1:
            continue
        if any(seg_dist(x, y, a, b) < 34 for a, b in spoke_list):
            continue
        if any(math.hypot(x - tx, y - ty) < 40 for tx, ty in trees):
            continue
        trees.append((x, y))
    for tx, ty in trees:
        pygame.draw.circle(bg, (58, 95, 44), (tx + 4, ty + 6), 17)
        pygame.draw.circle(bg, (70, 124, 54), (tx, ty), 17)
        pygame.draw.circle(bg, (100, 160, 76), (tx - 4, ty - 4), 10)
    # lamp posts along the ring
    for i in range(18):
        a = i * 2 * math.pi / 18
        lx, ly = CX + 246 * math.cos(a), CY + 127 * math.sin(a)
        pygame.draw.circle(bg, (255, 240, 170), (int(lx), int(ly)), 4)
        pygame.draw.circle(bg, (90, 90, 90), (int(lx), int(ly)), 4, 1)
    for z in ZONES.values():
        draw_building(bg, z)
    # oval label + gate
    lbl = F["sm"].render("BIG OVAL", True, (255, 255, 255))
    tag = pygame.Rect(0, 0, lbl.get_width() + 16, 20)
    tag.center = (CX, CY - 52)
    pygame.draw.rect(bg, (35, 42, 52), tag, border_radius=5)
    bg.blit(lbl, (tag.x + 8, tag.y + 2))
    pygame.draw.rect(bg, (150, 40, 40), (18, 380, 18, 18), border_radius=3)
    pygame.draw.rect(bg, (150, 40, 40), (18, 402, 18, 18), border_radius=3)
    pygame.draw.rect(bg, (230, 230, 230), (14, 376, 26, 4))
    sign = F["xs"].render("USeP  OBRERO CAMPUS", True, (255, 255, 255))
    sp = pygame.Rect(10, 356, sign.get_width() + 14, 18)
    pygame.draw.rect(bg, (120, 30, 40), sp, border_radius=4)
    bg.blit(sign, (sp.x + 7, sp.y + 3))
    g = F["xs"].render("MAIN GATE", True, (255, 255, 255))
    bg.blit(g, (12, 428))
    return bg


class Pulse:
    def __init__(self, x, y, color):
        self.x, self.y, self.radius, self.alpha, self.color = x, y, 6, 255, color

    def update(self):
        self.radius += 1.2
        self.alpha -= 8
        return self.alpha > 0

    def draw(self, surf):
        s = pygame.Surface((int(self.radius * 2 + 4),) * 2, pygame.SRCALPHA)
        pygame.draw.circle(s, (*self.color, max(0, self.alpha)), (int(self.radius + 2),) * 2, int(self.radius), 3)
        surf.blit(s, (self.x - self.radius - 2, self.y - self.radius - 2))


def aura(r):
    if r not in AURA_CACHE:
        s = pygame.Surface((2 * r + 4, 2 * r + 4), pygame.SRCALPHA)
        pygame.draw.circle(s, (231, 76, 60, 55), (r + 2, r + 2), r)
        pygame.draw.circle(s, (231, 76, 60, 150), (r + 2, r + 2), r, 1)
        AURA_CACHE[r] = s
    return AURA_CACHE[r]


def draw_person(surf, p, tick, hover=False):
    ix, iy = int(p.x), int(p.y)
    st = p.state
    if st == "I":
        r = 17 + int(3 * math.sin(tick * 0.12 + p.id))
        surf.blit(aura(r), (ix - r - 2, iy - 2 - r - 2))
    surf.blit(SHADOW, (ix - 6, iy + 6))
    if st != "S":
        pygame.draw.ellipse(surf, STATE_COLORS[st], (ix - 9, iy + 3, 18, 9), 1)
    swing = int(math.sin(p.walk) * 3) if p.moving else 0
    pygame.draw.line(surf, (40, 46, 60), (ix - 2, iy + 2), (ix - 2 - swing, iy + 8), 2)
    pygame.draw.line(surf, (40, 46, 60), (ix + 2, iy + 2), (ix + 2 + swing, iy + 8), 2)
    pack_x = ix - 6 if p.face > 0 else ix + 2
    pygame.draw.rect(surf, shade(p.shirt, 0.6), (pack_x, iy - 6, 4, 8), border_radius=2)     # backpack
    pygame.draw.rect(surf, p.shirt, (ix - 4, iy - 7, 8, 10), border_radius=3)                # torso
    pygame.draw.line(surf, (250, 250, 250), (ix, iy - 6), (ix, iy - 2), 1)                   # ID lanyard
    pygame.draw.line(surf, p.skin, (ix - 5, iy - 6), (ix - 6, iy), 2)
    pygame.draw.line(surf, p.skin, (ix + 5, iy - 6), (ix + 6, iy), 2)
    pygame.draw.circle(surf, p.hair, (ix, iy - 12), 4)
    pygame.draw.circle(surf, p.skin, (ix, iy - 10), 3)
    if st == "I":  # visible mpox lesions
        for ox, oy in ((-1, -11), (2, -9), (-6, -2), (6, -3), (0, -4)):
            surf.set_at((ix + ox, iy + oy), (150, 20, 20))
            surf.set_at((ix + ox + 1, iy + oy), (150, 20, 20))
        badge = pygame.Rect(ix - 6, iy - 31, 12, 12)
        pygame.draw.rect(surf, STATE_COLORS["I"], badge, border_radius=3)
        pygame.draw.rect(surf, (255, 255, 255), badge, 1, border_radius=3)
        l = F["xs"].render("I", True, (255, 255, 255))
        surf.blit(l, (ix - l.get_width() // 2, iy - 32))
    elif st != "S":
        pygame.draw.circle(surf, STATE_COLORS[st], (ix, iy - 21), 3)
        pygame.draw.circle(surf, (255, 255, 255), (ix, iy - 21), 3, 1)
    if hover:
        pygame.draw.circle(surf, (255, 255, 255), (ix, iy - 4), 16, 2)


def panel(w, h):
    s = pygame.Surface((w, h), pygame.SRCALPHA)
    pygame.draw.rect(s, PANEL, (0, 0, w, h), border_radius=10)
    pygame.draw.rect(s, (75, 85, 98), (0, 0, w, h), 1, border_radius=10)
    return s


def put(surf, text, font, color, pos):
    surf.blit(F[font].render(text, True, color), pos)


PARAM_ROWS = [  # key, step, min, max
    ("population", 20, 40, 400),
    ("init_infected", 1, 1, 30),
    ("beta_idx", 1, 0, 3),
    ("iso_compliance", 0.1, 0.0, 1.0),
    ("vax_cov", 0.1, 0.0, 0.6),
]


def param_text(key, cfg):
    if key == "population":
        return f"Student population: {cfg['population']}"
    if key == "init_infected":
        return f"Initial infected: {cfg['init_infected']}"
    if key == "beta_idx":
        n, v = BETA_LEVELS[cfg["beta_idx"]]
        return f"Transmission (beta): {n}"
    if key == "iso_compliance":
        return f"Isolation compliance: {int(round(cfg['iso_compliance'] * 100))}%"
    return f"Initially vaccinated: {int(round(cfg['vax_cov'] * 100))}%"


def draw_hud(screen, sim, cfg, speed, status, frame_info):
    clicks = {}
    c = frame_info["counts"]
    # title
    t = F["md"].render("EPITWIN-USeP : MPOX AGENT-BASED SIMULATION  -  Obrero Campus", True, (255, 255, 255))
    tb = pygame.Rect(W // 2 - t.get_width() // 2 - 18, 7, t.get_width() + 36, 28)
    pygame.draw.rect(screen, (28, 34, 42), tb, border_radius=8)
    screen.blit(t, (tb.x + 18, tb.y + 5))

    # ---- live stats (top-left)
    p = panel(285, 146)
    put(p, f"Day {sim.day}/{MAX_DAYS}  {sim.weekday_name}  {sim.clock_str}", "lg", (255, 255, 255), (12, 8))
    for i, k in enumerate("SEIRV"):
        r = pygame.Rect(12 + i * 54, 38, 48, 22)
        pygame.draw.rect(p, STATE_COLORS[k], r, border_radius=5)
        l = F["xs"].render(f"{k} {c[k]}", True, (255, 255, 255))
        p.blit(l, (r.centerx - l.get_width() // 2, r.y + 5))
    pop = sim.params["population"]
    rt = sim.rt_estimate()
    put(p, f"Total cases: {sim.cum_cases}   Attack rate: {100 * sim.cum_cases / pop:.1f}%", "xs", (220, 228, 238), (12, 68))
    put(p, f"Rt (est.): {'%.2f' % rt if rt is not None else '--'}   Peak I: {max(sim.peak_i, c['I'])} (day {sim.peak_day})",
        "xs", (220, 228, 238), (12, 86))
    put(p, f"Clinic: {c['Hosp']}   Quarantined: {c['Quar']}   On campus: {c['Campus']}", "xs", (220, 228, 238), (12, 104))
    newc = sim.history[-1]["new_cases"]
    put(p, f"New cases (last day): {newc}   Ring-vaccinated: {sim.vax_total}", "xs", (220, 228, 238), (12, 122))
    screen.blit(p, (12, 48))

    # ---- epidemic curve (top-right)
    p = panel(285, 146)
    put(p, "EPIDEMIC CURVE (stacked population)", "xs", (210, 220, 230), (10, 7))
    plot = pygame.Rect(32, 26, 244, 92)
    pygame.draw.rect(p, (18, 22, 28), plot)
    hist = sim.history
    n = len(hist)
    if n > 1:
        cum = [0] * n
        for st in ("S", "V", "R", "E", "I"):
            upper = [cum[i] + hist[i][st] for i in range(n)]
            top = [(plot.x + int(i / MAX_DAYS * plot.w), plot.bottom - int(upper[i] / pop * plot.h)) for i in range(n)]
            bot = [(plot.x + int(i / MAX_DAYS * plot.w), plot.bottom - int(cum[i] / pop * plot.h)) for i in reversed(range(n))]
            pygame.draw.polygon(p, STATE_COLORS[st], top + bot)
            cum = upper
    for d in (0, 30, 60, 90):
        put(p, str(d), "xs", (180, 190, 200), (plot.x + int(d / MAX_DAYS * plot.w) - 5, plot.bottom + 3))
    put(p, "100%", "xs", (180, 190, 200), (3, plot.y - 2))
    put(p, "0", "xs", (180, 190, 200), (18, plot.bottom - 12))
    screen.blit(p, (W - 285 - 12, 48))

    # ---- college directory (left-middle)
    p = panel(222, 146)
    put(p, "COLLEGES  (active cases)", "xs", (210, 220, 230), (10, 7))
    for i, (code, _n, col, short) in enumerate(COLLEGES):
        y = 26 + i * 17
        pygame.draw.rect(p, col, (10, y + 2, 10, 10), border_radius=2)
        put(p, f"{code}", "xs", (255, 255, 255), (26, y))
        put(p, short[:19], "xs", (170, 182, 196), (62, y))
        k = frame_info["col_i"].get(code, 0)
        put(p, str(k), "xs", (255, 120, 110) if k else (110, 120, 130), (204, y))
    screen.blit(p, (10, 204))

    # ---- legend + event feed (bottom-left)
    p = panel(290, 195)
    put(p, "LEGEND", "xs", (210, 220, 230), (12, 8))
    for i, k in enumerate("SEIRV"):
        x, y = 12 + (i % 2) * 140, 24 + (i // 2) * 16
        pygame.draw.circle(p, STATE_COLORS[k], (x + 5, y + 7), 5)
        put(p, f"{k} {STATE_NAMES[k]}", "xs", (220, 228, 238), (x + 14, y))
    pygame.draw.line(p, (75, 85, 98), (10, 78), (280, 78))
    put(p, "EVENT FEED", "xs", (210, 220, 230), (12, 84))
    for i, (txt, col) in enumerate(list(sim.feed)):
        put(p, txt[:44], "xs", col, (12, 102 + i * 15))
    screen.blit(p, (12, 505))

    # ---- playback
    p = panel(290, 40)
    state = "|| PAUSE" if speed > 0 else "> PLAY"
    put(p, f"{state}  Speed {speed}x   (click / SPACE / ->)", "sm", (255, 255, 255), (12, 4))
    put(p, "R restart  S screenshot  1-5 interventions", "xs", (160, 172, 186), (12, 23))
    screen.blit(p, (12, 706))
    clicks["playback"] = pygame.Rect(12, 706, 290, 40)

    # ---- parameters (bottom-right)
    pw, ph = 320, 214
    px, py = W - pw - 12, 520
    p = panel(pw, ph)
    put(p, "SIMULATION PARAMETERS  (click - / +, then Restart)", "xs", (210, 220, 230), (12, 9))
    for i, (key, *_r) in enumerate(PARAM_ROWS):
        y = 28 + i * 28
        put(p, param_text(key, cfg), "sm", (255, 255, 255), (12, y + 3))
        for tag, off in (("minus", pw - 72), ("plus", pw - 40)):
            r = pygame.Rect(off, y, 26, 22)
            pygame.draw.rect(p, (55, 65, 78), r, border_radius=4)
            put(p, "-" if tag == "minus" else "+", "sm", (255, 255, 255), (r.x + 9, r.y + 2))
            clicks[f"{key}_{tag}"] = pygame.Rect(px + r.x, py + r.y, 26, 22)
    for tag, x, col, label in (("reset", 12, (41, 128, 185), "Apply & Restart"),
                               ("export", 168, (39, 174, 96), "Export CSV")):
        r = pygame.Rect(x, 172, 140, 28)
        pygame.draw.rect(p, col, r, border_radius=6)
        l = F["xs"].render(label, True, (255, 255, 255))
        p.blit(l, (r.centerx - l.get_width() // 2, r.y + 8))
        clicks[tag] = pygame.Rect(px + r.x, py + r.y, r.w, r.h)
    put(p, f"Seed: {sim.seed}", "xs", (140, 152, 166), (12, 202 - 1))
    screen.blit(p, (px, py))
    if status:
        t = F["xs"].render(status, True, (255, 255, 255))
        tb = pygame.Rect(px, py - 28, t.get_width() + 20, 22)
        pygame.draw.rect(screen, (39, 174, 96), tb, border_radius=5)
        screen.blit(t, (tb.x + 10, tb.y + 4))

    # ---- interventions (bottom-center)
    pw, ph = 666, 76
    px, py = 337, H - ph - 10
    p = panel(pw, ph)
    h = F["xs"].render("INTERVENTIONS  (click or press keys 1 - 5)", True, (210, 220, 230))
    p.blit(h, (pw // 2 - h.get_width() // 2, 8))
    labels = [("isolation", "[1] Isolation"), ("tracing", "[2] Contact Tracing"), ("limits", "[3] Gathering Limit"),
              ("vax", "[4] Ring Vaccine"), ("awareness", "[5] Awareness")]
    for i, (key, label) in enumerate(labels):
        bx = 16 + i * 128
        on = sim.rules[key]
        pygame.draw.rect(p, (39, 174, 96) if on else (52, 62, 74), (bx, 32, 122, 32), border_radius=6)
        pygame.draw.rect(p, (130, 225, 165) if on else (95, 108, 122), (bx, 32, 122, 32), 1, border_radius=6)
        l = F["xs"].render(label, True, (255, 255, 255))
        p.blit(l, (bx + 61 - l.get_width() // 2, 42))
        clicks[key] = pygame.Rect(px + bx, py + 32, 122, 32)
    screen.blit(p, (px, py))
    return clicks


def draw_tooltip(screen, p, sim, mouse):
    lines = [(f"Student #{p.id}  -  {p.college}, Year {p.year}{'  (dorm)' if p.dorm else ''}", (255, 255, 255))]
    left = ""
    if p.state in ("E", "I"):
        left = f" ({p.timer / DAY_TICKS:.1f} days left)"
    lines.append((f"State: {STATE_NAMES[p.state]}{left}", STATE_COLORS[p.state]))
    lines.append((f"Location: {p.zone.title() if p.zone not in ZONES else p.zone}", (200, 210, 220)))
    if p.infected_by is not None:
        lines.append((f"Infected by #{p.infected_by} on day {p.infected_day}", (240, 190, 120)))
    if p.secondary:
        lines.append((f"Secondary cases caused: {p.secondary}", (240, 150, 140)))
    if p.isolating:
        lines.append(("Isolated at University Clinic", (120, 190, 255)))
    w = max(F["xs"].size(t)[0] for t, _ in lines) + 20
    h = len(lines) * 16 + 12
    x, y = min(mouse[0] + 16, W - w - 6), min(mouse[1] + 16, H - h - 6)
    s = panel(w, h)
    for i, (t, col) in enumerate(lines):
        put(s, t, "xs", col, (10, 6 + i * 16))
    screen.blit(s, (x, y))


def tint_for(f):
    if f < 0.12:
        return (255, 190, 110, int(38 * (1 - f / 0.12)))
    if f > 0.80:
        return (30, 40, 100, int(95 * (f - 0.80) / 0.20))
    return None


EVENT_FIELDS = ["event_id", "simulation_id", "tick", "day", "weekday", "clock", "event_type",
                "person_id", "college", "new_state", "location"]


def export_csv(sim, outdir="epitwin_output"):
    """Export synthetic surveillance data for the Big Data pipeline:
       events.csv / events.jsonl (stream-style records), daily.csv (aggregates), linelist.csv (per student)."""
    import json
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "epitwin_events.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=EVENT_FIELDS)
        w.writeheader()
        w.writerows(sim.events)
    with open(os.path.join(outdir, "epitwin_events.jsonl"), "w") as f:  # one JSON object per line (Kafka/Spark friendly)
        for e in sim.events:
            f.write(json.dumps(e) + "\n")
    with open(os.path.join(outdir, "epitwin_daily.csv"), "w", newline="") as f:
        keys = ["day", "S", "E", "I", "R", "V", "new_cases", "cum_cases", "Hosp", "Quar", "Campus", "rt"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(sim.history)
    with open(os.path.join(outdir, "epitwin_linelist.csv"), "w", newline="") as f:
        keys = ["person_id", "college", "year_level", "dorm_resident", "final_state", "infected_by",
                "infected_day", "onset_day", "secondary_cases"]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for p in sim.people:
            w.writerow(dict(person_id=p.id, college=p.college, year_level=p.year, dorm_resident=int(p.dorm),
                            final_state=p.state, infected_by=p.infected_by, infected_day=p.infected_day,
                            onset_day=p.onset_day, secondary_cases=p.secondary))
    return f"Exported {len(sim.events)} events, daily + line list to {outdir}/"


def run_gui(seed=None, max_frames=None):
    global SHADOW
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("EPITWIN-USeP: Mpox Agent-Based Simulation @ USeP Obrero")
    clock = pygame.time.Clock()
    init_fonts()
    SHADOW = pygame.Surface((12, 5), pygame.SRCALPHA)
    pygame.draw.ellipse(SHADOW, (0, 0, 0, 70), (0, 0, 12, 5))
    bg = build_background()
    tint = pygame.Surface((W, H), pygame.SRCALPHA)
    glow = {k: pygame.Surface(z.rect.inflate(10, 10).size, pygame.SRCALPHA) for k, z in ZONES.items()}
    for k, s in glow.items():
        pygame.draw.rect(s, (231, 76, 60), s.get_rect(), border_radius=8)

    cfg = dict(population=240, init_infected=5, beta_idx=1, iso_compliance=0.8, vax_cov=0.0)
    sim = Simulation(make_params(cfg), seed=seed)
    pulses, clicks, status, status_t = [], {}, "", 0
    speed = 1
    last_speed = 1
    SPEEDS = [0, 1, 2, 4, 8]
    frames = 0
    ZONE_KEYS = list(ZONES.keys())

    def restart():
        nonlocal sim, pulses
        sim = Simulation(make_params(cfg), rules=dict(sim.rules), seed=None)
        pulses = []

    def toggle(key):
        sim.rules[key] = not sim.rules[key]
        nice = {"isolation": "Clinic isolation", "tracing": "Contact tracing", "limits": "Gathering limits",
                "vax": "Ring vaccination", "awareness": "Awareness campaign"}[key]
        sim.log("Intervention", -1, f"{nice}_{'ON' if sim.rules[key] else 'OFF'}", "CAMPUS")
        sim.say(f"{nice} {'ENABLED' if sim.rules[key] else 'disabled'}", (130, 225, 165))

    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_SPACE:
                    if speed > 0:
                        last_speed, speed = speed, 0
                    else:
                        speed = last_speed or 1
                elif ev.key == pygame.K_RIGHT:
                    speed = SPEEDS[(SPEEDS.index(speed) % 4) + 1]
                elif ev.key == pygame.K_r:
                    restart()
                elif ev.key == pygame.K_s:
                    os.makedirs("epitwin_output", exist_ok=True)
                    path = f"epitwin_output/screenshot_day{sim.day}.png"
                    pygame.image.save(screen, path)
                    status, status_t = f"Screenshot saved: {path}", 180
                elif pygame.K_1 <= ev.key <= pygame.K_5:
                    toggle(RULE_KEYS[[pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5].index(ev.key)])
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                m = ev.pos
                if clicks.get("playback") and clicks["playback"].collidepoint(m):
                    speed = SPEEDS[(SPEEDS.index(speed) + 1) % len(SPEEDS)]
                    if speed:
                        last_speed = speed
                for key, stp, lo, hi in PARAM_ROWS:
                    for tag, sgn in (("minus", -1), ("plus", 1)):
                        r = clicks.get(f"{key}_{tag}")
                        if r and r.collidepoint(m):
                            v = cfg[key] + sgn * stp
                            cfg[key] = round(max(lo, min(hi, v)), 2) if isinstance(stp, float) else int(max(lo, min(hi, v)))
                            cfg["init_infected"] = min(cfg["init_infected"], cfg["population"])
                if clicks.get("reset") and clicks["reset"].collidepoint(m):
                    restart()
                    status, status_t = f"Restarted: {cfg['population']} students", 150
                elif clicks.get("export") and clicks["export"].collidepoint(m):
                    status, status_t = export_csv(sim), 200
                for key in RULE_KEYS:
                    if clicks.get(key) and clicks[key].collidepoint(m):
                        toggle(key)

        if speed > 0 and not sim.finished:
            steps, dt = {1: (1, 1), 2: (2, 1), 4: (4, 1), 8: (4, 2)}[speed]
            for _ in range(steps):
                sim.step(dt)
        for (x, y, st) in sim.pulses_new:
            pulses.append(Pulse(x, y, STATE_COLORS[st]))
        sim.pulses_new.clear()

        # ---- render
        screen.blit(bg, (0, 0))
        zn, zi, col_i = defaultdict(int), defaultdict(int), defaultdict(int)
        counts = {"S": 0, "E": 0, "I": 0, "R": 0, "V": 0, "Hosp": 0, "Quar": 0, "Campus": 0}
        visible = []
        for p in sim.people:
            counts[p.state] += 1
            if p.isolating:
                counts["Hosp"] += 1
            if p.quar > 0:
                counts["Quar"] += 1
            if p.state == "I":
                col_i[p.college] += 1
            if p.away:
                continue
            counts["Campus"] += 1
            visible.append(p)
            zn[p.zone] += 1
            if p.state == "I" and not p.isolating:
                zi[p.zone] += 1
        for k in ZONE_KEYS:
            if zi[k]:
                g = glow[k]
                g.set_alpha(min(150, 40 + zi[k] * 30))
                screen.blit(g, ZONES[k].rect.inflate(10, 10).topleft)
        mouse = pygame.mouse.get_pos()
        hover = None
        best = 15
        for p in visible:
            d = math.hypot(p.x - mouse[0], p.y - 4 - mouse[1])
            if d < best:
                best, hover = d, p
        for p in sorted(visible, key=lambda q: q.y):
            draw_person(screen, p, sim.tick, p is hover)
        # occupancy tags
        for k in ZONE_KEYS + ["OVAL"]:
            if k == "OVAL":
                pos = (CX, CY + 52)
            else:
                r = ZONES[k].rect
                pos = (r.centerx, r.bottom + 12)
            n, ik = zn[k], zi[k]
            if n == 0:
                continue
            t = F["xs"].render(f"{n} students" + (f" | {ik} infectious" if ik else ""), True,
                               (255, 255, 255))
            tb = t.get_rect(center=pos).inflate(10, 4)
            s = pygame.Surface(tb.size, pygame.SRCALPHA)
            pygame.draw.rect(s, (200, 50, 45, 215) if ik else (30, 36, 44, 190), s.get_rect(), border_radius=6)
            screen.blit(s, tb.topleft)
            screen.blit(t, t.get_rect(center=pos))
        pulses[:] = [pl for pl in pulses if pl.update()]
        for pl in pulses:
            pl.draw(screen)
        tcol = tint_for(sim.frac)
        if tcol and tcol[3] > 2:
            tint.fill(tcol)
            screen.blit(tint, (0, 0))
        if status_t > 0:
            status_t -= 1
        else:
            status = ""
        clicks = draw_hud(screen, sim, cfg, speed, status, {"counts": counts, "col_i": col_i})
        if sim.finished:
            t = F["lg"].render("SIMULATION COMPLETE (Day 90)  -  Export CSV or press R to restart", True, (255, 255, 255))
            tb = t.get_rect(center=(W // 2, 62)).inflate(30, 14)
            pygame.draw.rect(screen, (39, 100, 160), tb, border_radius=8)
            screen.blit(t, t.get_rect(center=(W // 2, 62)))
        if hover:
            draw_tooltip(screen, hover, sim, mouse)
        pygame.display.flip()
        clock.tick(60)
        frames += 1
        if max_frames and frames >= max_frames:
            return screen, sim


# =====================================================================
# 7. ENTRY POINT
# =====================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="EPITWIN-USeP mpox agent-based simulation")
    ap.add_argument("--experiments", action="store_true", help="run batch scenarios headlessly and write CSVs")
    ap.add_argument("--runs", type=int, default=10, help="replications per scenario")
    ap.add_argument("--pop", type=int, default=240, help="population for experiments")
    ap.add_argument("--seed", type=int, default=None, help="random seed (GUI) / base seed (experiments)")
    ap.add_argument("--dt", type=int, default=4, help="time-step size for experiments (1 = finest)")
    ap.add_argument("--out", default="epitwin_output", help="output folder for experiment CSVs")
    a = ap.parse_args()
    if a.experiments:
        pygame.font.init()
        run_experiments(a.runs, a.pop, a.seed if a.seed is not None else 1000, a.dt, a.out)
    else:
        run_gui(a.seed)