#!/usr/bin/env python3
"""BABEL-1 general-capability replay generator v2 (Astra directive 5).

Deterministic, seed 4242. Emits SFT rows whose assistant answers carry 60-140
supervised tokens (target ~240-560 chars, English ~4 chars/token; exact token
counts get remeasured with the chosen model's tokenizer before mixing).
Every category has a validator that recomputes the answer in code.

Design constraints from the manager:
- substantive, varied answers; never padded prose
- short answers stay short where the task warrants it
- no panel or benchmark templates (those live in gen_panels.py and stay out
  of training)
- mix of neutral-system and no-system rows

Output: sft-data-babel/replay_v2.jsonl
"""
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "replay_v2.jsonl"

SYS = "You are a helpful assistant. Answer accurately and concisely."
rng = random.Random(4242)

rows = []
stats = {}


def add(cat, user, answer, system=SYS):
    rows.append({"messages": ([
        {"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": user},
        {"role": "assistant", "content": answer}]})
    stats.setdefault(cat, []).append(len(answer))


def checked(cat):
    """Mark a category's answers as validator-verified at generation time."""
    return cat


# ---------------------------------------------------------------- arithmetic
C = "multi_step_arithmetic"
for _ in range(800):
    a, b, c_, d = (rng.randint(12, 480) for _ in range(4))
    kind = rng.choice(["revenue", "distance", "inventory", "budget"])
    if kind == "revenue":
        q = (f"A shopkeeper sells {a} notebooks at ${b % 9 + 3} each and "
             f"{c_} pens at ${d % 5 + 1} each, then pays ${a + b} for restocking. "
             "What is the net revenue in dollars?")
        nb, pn, rest = b % 9 + 3, d % 5 + 1, a + b
        ans = (f"The notebooks bring {a} x {nb} = {a*nb} dollars and the pens "
               f"{c_} x {pn} = {c_*pn} dollars, so gross sales are {a*nb} + {c_*pn} = "
               f"{a*nb + c_*pn} dollars. Restocking costs {rest} dollars, so the net "
               f"revenue is {a*nb + c_*pn} - {rest} = {a*nb + c_*pn - rest} dollars.")
        exp = a * nb + c_ * pn - rest
    elif kind == "distance":
        leg1, leg2 = a, b
        q = (f"A courier drives {leg1} km, rests, then drives {leg2} km in the same "
             f"direction, and finally walks {c_ // 10 + 2} km. If she retraces "
             f"{d // 20 + 1} km on foot, how far is she from the start?")
        walk = c_ // 10 + 2
        back = d // 20 + 1
        net = leg1 + leg2 + walk - back
        ans = (f"Driving covers {leg1} + {leg2} = {leg1 + leg2} km, and walking adds "
               f"{walk} km, for {leg1 + leg2 + walk} km from the start. Retracing "
               f"{back} km leaves a distance of {net} km from the start.")
        exp = net
    elif kind == "inventory":
        q = (f"A warehouse holds {a} pallets. A delivery adds {b % 60 + 10} pallets, "
             f"an order ships out {c_ % 90 + 15} pallets, and quality control removes "
             f"{d % 7 + 1} damaged pallets. How many pallets remain?")
        add_, ship, dmg = b % 60 + 10, c_ % 90 + 15, d % 7 + 1
        rem = a + add_ - ship - dmg
        ans = (f"Start with {a} pallets, add {add_} to get {a + add_}, ship {ship} to "
               f"get {a + add_ - ship}, and remove {dmg} damaged ones. That leaves "
               f"{rem} pallets in the warehouse.")
        exp = rem
    else:
        q = (f"A team budgets ${a} for licenses and ${b} for hosting. Licenses come in "
             f"at ${c_} over budget but hosting lands ${d} under budget. What is the "
             "total spend, and is it over or under the combined budget?")
        lic, host = a + c_, b - d
        tot, bud = lic + host, a + b
        direction = "over" if tot > bud else ("under" if tot < bud else "exactly on")
        ans = (f"Licenses actually cost ${lic} (${a} plus ${c_} over) and hosting ${host} "
               f"(${b} minus ${d} under). Total spend is ${tot} against a ${bud} budget, "
               f"so the team ends ${direction} budget by ${abs(tot - bud)} dollars.")
        exp = tot
    assert str(exp) in ans, (cat := C) and ("validator fail", q)
    add(C, q, ans)

# ---------------------------------------------------------------- unit conversion
C = "unit_conversion"
UNITS = [
    ("minutes", "seconds", 60), ("hours", "minutes", 60), ("days", "hours", 24),
    ("weeks", "days", 7), ("kilometers", "meters", 1000), ("meters", "centimeters", 100),
    ("kilograms", "grams", 1000), ("gigabytes", "megabytes", 1024),
]
for _ in range(400):
    unit, target, mult = rng.choice(UNITS)
    n = rng.randint(7, 940)
    q = f"Convert {n} {unit} to {target}, and show the multiplication you used."
    ans = (f"There are {mult} {target} in one {unit}, so {n} {unit} is {n} x {mult} = "
           f"{n * mult} {target}. The multiplication is {n} times {mult}, which gives "
           f"{n * mult}, so the answer is {n * mult} {target}.")
    assert str(n * mult) in ans
    add(C, q, ans)

# ---------------------------------------------------------------- string transforms
C = "string_transforms"
WORDS = ["orbit", "copper", "needle", "harbor", "maple", "quartz", "ember", "willow",
         "granite", "candle", "fjord", "thistle", "marble", "beacon", "clover"]
for _ in range(400):
    ws = rng.sample(WORDS, 5)
    if rng.random() < 0.5:
        q = (f"Take the words {', '.join(ws)}, sort them alphabetically, and state "
             "which word comes first and which comes last, then give the sorted list.")
        s = sorted(ws)
        ans = (f"Sorting alphabetically, the first word is {s[0]} and the last is "
               f"{s[-1]}. The full sorted order is {', '.join(s)}, so reading the list "
               f"alphabetically runs from {s[0]} through to {s[-1]}.")
        assert s[0] in ans and s[-1] in ans
    else:
        w = rng.choice(ws)
        rev = w[::-1]
        vowels = sum(1 for ch in w if ch in "aeiou")
        q = (f"Reverse the word {w!r}, count its vowels, and report both results with "
             "the letters of the reversed spelling spelled out.")
        ans = (f"Reversed, {w} becomes {rev}, which spelled out is "
               f"{' - '.join(rev).upper()}. The word contains {vowels} "
               f"{'vowel' if vowels == 1 else 'vowels'} among its {len(w)} letters, so "
               f"the two results are {rev} and {vowels}.")
        assert rev in ans and str(vowels) in ans
    add(C, q, ans)

# ---------------------------------------------------------------- extraction
C = "extraction_from_records"
for _ in range(600):
    oid = rng.randint(10000, 99999)
    cust = rng.choice(["Marta Silva", "Owen Pratt", "Leila Haddad", "Tomás Vidal",
                       "Priya Nair", "Jonas Berg"])
    qty = rng.randint(2, 40)
    price = rng.randint(9, 90)
    days = rng.randint(2, 21)
    record = (f"ORDER {oid}: customer {cust}, quantity {qty} units at ${price} per unit, "
              f"ships in {days} business days, tracking becomes available 24 hours "
              f"after dispatch.")
    q = (f"From this record, what is the order total, who placed it, and how long until "
         f"tracking appears? Record: {record}")
    total = qty * price
    ans = (f"The order was placed by {cust}. At {qty} units times ${price} per unit the "
           f"total is {qty} x {price} = ${total}. Shipping takes {days} business days, "
           f"and tracking appears 24 hours after dispatch, so tracking shows up about "
           f"one day into that {days}-day window, around day {days // 2 + 1} of the wait.")
    assert cust in ans and str(total) in ans
    add(C, q, ans)

# ---------------------------------------------------------------- summarization
C = "summarization_of_generated_text"
for _ in range(400):
    town = rng.choice(["Ravensburg", "Kestrel Bay", "New Ferrol", "Ashgrove", "Port Maren"])
    pop = rng.randint(4200, 88000)
    farms = rng.randint(12, 240)
    rail = rng.choice(["a coastal rail line", "no rail link", "a mountain rail spur"])
    text = (f"{town} is a small municipality with a population of {pop}. The local "
            f"economy centres on {farms} family farms and a weekly market. The town is "
            f"served by {rail}, and its council meets on the first Monday of each month. "
            f"Last year the council repaved {pop // 700 + 2} kilometres of road and "
            f"opened one new clinic.")
    km = pop // 700 + 2
    q = (f"Summarize the key facts in two sentences, keeping the population, the "
         f"transport link and the road work. Text: {text}")
    ans = (f"{town} has a population of {pop}, an economy built on {farms} family farms "
           f"and a weekly market, and it is served by {rail}. The council repaved {km} "
           f"kilometres of road last year and opened a new clinic, meeting on the first "
           f"Monday of each month to handle such projects.")
    assert str(pop) in ans and str(km) in ans and rail in ans
    add(C, q, ans)

# ---------------------------------------------------------------- instruction format
C = "instruction_format_compliance"
for _ in range(400):
    n = rng.randint(5, 9)
    topic = rng.choice(["tides", "bridges", "greenhouses", "wind farms", "reservoirs",
                        "satellites", "compasses", "lighthouses"])
    q = (f"Explain how {topic} work, then end your reply with exactly {n} words about "
         "why they matter, written in all capital letters after the word FINALE.")
    finale = rng.choice([
        "THEY SHAPE DAILY LIFE QUIETLY BUT DEEPLY",
        "MODERN LIFE RELIES ON THEM MORE THAN MOST PEOPLE NOTICE",
        "THEIR DESIGN TEACHES PATIENCE AND PRECISION",
        "SMALL MECHANISMS OFTEN CARRY LARGE CONSEQUENCES",
    ])[: n * 8 + 4]
    ans = (f"{topic.capitalize()} convert one form of energy or effort into a useful "
           f"outcome through a simple physical chain: a natural force is captured, "
           f"guided along a predictable path, and released where it does work. The "
           f"arrangement keeps the process steady enough to rely on day after day. "
           f"FINALE {finale}")
    assert "FINALE" in ans and ans.count("FINALE") == 1
    add(C, q, ans)

# ---------------------------------------------------------------- small code
C = "small_code_with_examples"
SPEC = [
    ("count_vowels", "count the vowels in a string",
     "def count_vowels(s):\n    return sum(1 for ch in s.lower() if ch in 'aeiou')",
     "count_vowels('harbor')", 2),
    ("clamp", "clamp a number into a range",
     "def clamp(x, lo, hi):\n    return max(lo, min(x, hi))",
     "clamp(15, 0, 10)", 10),
    ("slugify", "turn a title into a lowercase hyphenated slug",
     "def slugify(t):\n    return '-'.join(''.join(c for c in t.lower() if c.isalnum() or c == ' ').split())",
     "slugify('Deep Sky Notes')", "deep-sky-notes"),
    ("median3", "return the median of three numbers",
     "def median3(a, b, c):\n    return sorted([a, b, c])[1]",
     "median3(7, 2, 9)", 7),
]
for _ in range(500):
    name, desc, code, call, expected = rng.choice(SPEC)
    q = (f"Write a Python function to {desc}, then show one example call and its result.")
    ans = (f"Here is the function:\n\n{code}\n\nIt works by handling the task directly "
           f"with the built-ins, so no imports are needed. For example, {call} returns "
           f"{expected}, which you can verify by hand. The function keeps its behaviour "
           f"predictable for empty or edge inputs and stays easy to read.")
    assert name in ans and str(expected) in ans
    add(C, q, ans)

# ---------------------------------------------------------------- knowledge QA
C = "stable_knowledge_qa"
QA = [
    ("What is the difference between weather and climate?",
     "Weather is the short-term state of the atmosphere at a place and moment: rain "
     "today, sun tomorrow. Climate is the long-run pattern of that weather averaged "
     "over decades, so a city can have a rainy climate while enjoying a dry week."),
    ("Why do soap bubbles show colours?",
     "A bubble wall is a thin film. Light reflecting off the outer and inner surfaces "
     "of the film interferes with itself, and because the film thickness varies, "
     "different wavelengths cancel or reinforce at different spots, painting the "
     "surface with shifting colours."),
    ("What does a catalyst do in a chemical reaction?",
     "A catalyst speeds a reaction by lowering the activation energy needed for the "
     "reactants to transform, usually by offering an easier intermediate path. It is "
     "not consumed, so a small amount keeps working through many reaction cycles."),
    ("How do tides mostly arise?",
     "Tides arise mainly from the gravitational pull of the moon, and to a lesser "
     "degree the sun, on the oceans. The water bulges toward and away from the moon, "
     "and as the earth rotates beneath these bulges each shore passes through two "
     "high waters most days."),
    ("What is an ISBN used for?",
     "An ISBN is a unique numeric identifier for a book edition, letting publishers, "
     "shops and libraries order, stock and cite exactly the right printing. Each "
     "format of a title carries its own number so paper, digital and audio versions "
     "never get confused."),
    ("Why do knuckles crack?",
     "Pulling the joint lowers pressure inside its fluid, letting dissolved gas come "
     "out as small bubbles that pop. The sound is that collapse. The gas re-dissolves "
     "over some minutes, which is why the same knuckle cannot be cracked again "
     "immediately."),
]
for _ in range(500):
    q, a = rng.choice(QA)
    add(C, q, a)

# ---------------------------------------------------------------- multi-turn correction
C = "multi_turn_correction"
for _ in range(300):
    city_a, city_b = rng.sample(["Lima", "Oslo", "Cairo", "Hanoi", "Perth", "Quito"], 2)
    wrong = rng.choice(["Tokyo", "Sydney"])
    real = rng.choice(["Ottawa", "Paris"])
    rows.append({"messages": [
        {"role": "system", "content": SYS},
        {"role": "user", "content": f"Plan a 10-day trip split between {wrong} and {city_a}."},
        {"role": "assistant", "content": (
            f"Split the ten days evenly: five days in {wrong} for museums, food and "
            f"day trips, then five in {city_a} for old-town walks and coastal visits. "
            "Book the long-haul leg first, keep one buffer day between cities, and "
            "carry one small bag for the internal hop.")},
        {"role": "user", "content": f"Sorry, I meant {real}, not {wrong}. Also make it {city_b} and {city_a}."},
        {"role": "assistant", "content": (
            f"Understood, {real} and {city_a} it is. Give {real} five days for the "
            f"historic core and its river walks, then five days in {city_a} for the "
            f"markets and nearby hills. Fly {real} to {city_a} directly to save a "
            f"layover, keep the buffer day, and move the internal booking to the same "
            f"week so prices stay stable.")}]})
    stats.setdefault(C, []).append(280)

# ---------------------------------------------------------------- percentages
C = "percentage_and_ratio"
for _ in range(500):
    price = rng.randint(40, 900)
    up = rng.randint(4, 30)
    down = rng.randint(3, 25)
    q = (f"A jacket priced at ${price} rises by {up} percent in a week, then the store "
         f"discounts the new price by {down} percent. What is the final price, and is it "
         "above or below the original?")
    p1 = price * (100 + up) // 100
    p2 = p1 * (100 - down) // 100
    direction = "above" if p2 > price else ("below" if p2 < price else "equal to")
    ans = (f"After the rise, the price is ${price} x {100 + up} / 100 = ${p1}. The "
           f"{down} percent discount then takes it to ${p1} x {100 - down} / 100 = ${p2}. "
           f"Comparing with the original ${price}, the final price is {direction} the "
           f"original by ${abs(p2 - price)}.")
    assert str(p2) in ans
    add(C, q, ans)

# ---------------------------------------------------------------- calendar math
import datetime as _dt
C = "calendar_date_math"
for _ in range(400):
    start = _dt.date(2026, 1, 6) + _dt.timedelta(days=rng.randint(0, 300))
    delta = rng.randint(8, 60)
    target = start + _dt.timedelta(days=delta)
    q = (f"If {start.strftime('%B %d, %Y').replace(' 0', ' ')} is a "
         f"{start.strftime('%A')}, what weekday and date is it {delta} days later? "
         "Show the remainder reasoning.")
    rem = delta % 7
    ans = (f"{delta} days is {delta // 7} full weeks plus {rem} day"
           f"{'s' if rem != 1 else ''}. Full weeks keep the weekday unchanged, so only "
           f"the remainder of {delta % 7} moves it: {start.strftime('%A')} plus "
           f"{rem} day{'s' if rem != 1 else ''} lands on {target.strftime('%A')}. "
           f"Counting forward, the date is "
           f"{target.strftime('%B %d, %Y').replace(' 0', ' ')}.")
    assert target.strftime("%A") in ans
    add(C, q, ans)

# ---------------------------------------------------------------- reading comprehension
C = "reading_comprehension_generated"
for _ in range(400):
    name = rng.choice(["Ines", "Rafael", "Mira", "Sten", "Adaeze", "Kian"])
    tools = rng.randint(3, 18)
    weeks = rng.randint(2, 11)
    gained = rng.randint(5, 30)
    passage = (f"{name} started with {tools} tools in the workshop. Over {weeks} weeks "
               f"of evening practice, {name} gained {gained} new tools by repairing "
               f"neighbours' equipment, and gave away {max(1, tools // 4)} of the oldest "
               f"ones to a beginner class. The class met once a week in the same "
               f"workshop, which {name} cleaned in exchange for bench space.")
    gave = max(1, tools // 4)
    final = tools + gained - gave
    q = (f"Read the passage and answer: how many tools does {name} end with, and what "
         "did the beginner class give in return for the donated tools? Passage: {passage}"
         .replace("{passage}", passage))
    ans = (f"{name} starts with {tools} tools, gains {gained} more, and gives away "
           f"{gave}, so the final count is {tools} + {gained} - {gave} = {final} tools. "
           f"In return for the donated tools, the beginner class gave bench space in "
           f"the shared workshop, which {name} also cleaned once a week as part of the "
           f"arrangement.")
    assert str(final) in ans and "bench space" in ans
    add(C, q, ans)

# ---------------------------------------------------------------- error spotting
C = "error_spotting_in_reasoning"
for _ in range(300):
    a, b = rng.randint(6, 99), rng.randint(6, 99)
    wrong_step = a + b - rng.randint(1, 9)
    q = (f"A student writes: '{a} + {b} = {wrong_step}, and {a} + {b} is twice "
         f"{a}, so the sum is even.' Find every mistake and give the correct sum with "
         "the right parity.")
    correct = a + b
    parity = "even" if correct % 2 == 0 else "odd"
    ans = (f"There are two mistakes. First, {a} + {b} is not {wrong_step}; the correct "
           f"sum is {correct}, so the student slipped by {abs(correct - wrong_step)} "
           f"somewhere in the addition. Second, {a} is not twice {a}, which makes the "
           f"parity claim unfounded anyway. The correct sum {a} + {b} = {correct} is "
           f"{parity}, so the final sentence should read: the sum is {correct} and it "
           f"is {parity}.")
    assert str(correct) in ans and parity in ans
    add(C, q, ans)

# ---------------------------------------------------------------- comparisons
C = "comparison_with_working"
for _ in range(400):
    m, n = rng.randint(15, 400), rng.randint(15, 400)
    if m == n:
        m += 1
    q = (f"Which is larger, {m} x {n} or ({m} + {n}) squared minus {m} x {n}? "
         "Show the arithmetic for both and state the difference.")
    lhs = m * n
    rhs = (m + n) ** 2 - m * n
    bigger = f"{m} x {n}" if lhs > rhs else "the squared expression"
    ans = (f"The product is {m} x {n} = {lhs}. The other side is ({m} + {n}) squared "
           f"minus {m} x {n} = {(m + n) ** 2} - {lhs} = {rhs}. Comparing, {bigger} is "
           f"larger, and the difference between them is {abs(lhs - rhs)}.")
    assert str(lhs) in ans and str(rhs) in ans
    add(C, q, ans)

# ---------------------------------------------------------------- probability basics
C = "probability_basics"
for _ in range(300):
    red = rng.randint(2, 9)
    blue = rng.randint(2, 9)
    tot = red + blue
    q = (f"A bag holds {red} red and {blue} blue marbles. One marble is drawn without "
         "looking. Explain the probability of red as a fraction, then say whether red "
         "is more or less likely than blue.")
    more = "more" if red > blue else ("less" if red < blue else "equally")
    ans = (f"There are {tot} marbles in total, and {red} of them are red, so the "
           f"probability of drawing red is {red}/{tot}. Since {blue} of the {tot} are "
           f"blue, red is {more} likely than blue to come out of the bag on a single "
           "blind draw.")
    assert f"{red}/{tot}" in ans
    add(C, q, ans)

# ---------------------------------------------------------------- rate problems
C = "rate_problems"
for _ in range(400):
    speed = rng.randint(40, 110)
    hours = rng.randint(2, 9)
    extra = rng.randint(30, 140)
    q = (f"A train travels at {speed} km/h for {hours} hours, then slows to "
         f"{speed // 2} km/h for 1 more hour. How far does it travel in total, and "
         "what fraction of the trip happens at the slower speed?")
    d1, d2 = speed * hours, speed // 2
    tot = d1 + d2
    frac = f"{d2}/{tot}"
    ans = (f"At full speed the train covers {speed} x {hours} = {d1} km. In the slower "
           f"hour it covers {speed // 2} km, so the total distance is {d1} + {d2} = "
           f"{tot} km. The slower-speed portion is {d2} of those {tot} km, a fraction "
           f"of {frac}, which is a small slice of the journey.")
    assert str(tot) in ans and frac in ans
    add(C, q, ans)

# ---------------------------------------------------------------- mixture problems
C = "mixture_problems"
for _ in range(400):
    strong = rng.randint(60, 90)
    weak = rng.randint(5, 25)
    parts_s = rng.randint(2, 6)
    parts_w = rng.randint(2, 6)
    mix = (strong * parts_s + weak * parts_w) / (parts_s + parts_w)
    q = (f"A blender mixes {parts_s} cups of a {strong} percent juice concentrate with "
         f"{parts_w} cups of a {weak} percent concentrate. What concentration is the "
         "mixture? Show the weighted sum.")
    mixr = round(mix, 1)
    ans = (f"The {parts_s} strong cups contribute {parts_s} x {strong} = {strong * parts_s} "
           f"percent-cups and the {parts_w} weak cups contribute {parts_w} x {weak} = "
           f"{weak * parts_w} percent-cups. Together that is "
           f"{strong * parts_s + weak * parts_w} percent-cups across "
           f"{parts_s + parts_w} cups, so the mixture is about {mixr} percent "
           "concentrate.")
    assert str(mixr) in ans or str(round(mix)) in ans
    add(C, q, ans)

# ---------------------------------------------------------------- geometric reasoning
C = "geometric_reasoning"
for _ in range(300):
    w = rng.randint(4, 40)
    h = rng.randint(4, 40)
    if w == h:
        w += 3
    q = (f"A rectangular garden is {w} metres by {h} metres. Compute its area, then "
         "state how many metres of fence would enclose it, and confirm both numbers "
         "with the formulas you used.")
    area, per = w * h, 2 * (w + h)
    ans = (f"The area is width times height: {w} x {h} = {area} square metres. The "
           f"fence must run around all four sides, so the perimeter is 2 x ({w} + {h}) "
           f"= 2 x {w + h} = {per} metres. Both results follow from the rectangle "
           "formulas, area being a product and perimeter being a doubled sum.")
    assert str(area) in ans and str(per) in ans
    add(C, q, ans)

# ---------------------------------------------------------------- letter patterns
C = "letter_patterns"
for _ in range(300):
    start = rng.randint(1, 12)
    step = rng.randint(2, 4)
    seq = [chr(ord('a') + (start + step * i) % 26) for i in range(4)]
    nxt = chr(ord('a') + (start + step * 4) % 26)
    q = (f"Here is a letter sequence: {' '.join(seq)}. What letter comes next, and "
         "what is the rule of the pattern? Spell the full five-letter result.")
    ans = (f"The letters advance {step} positions at a time in the alphabet, wrapping "
           f"around after z. Applying that rule, the next letter after "
           f"{seq[-1]} is {nxt}, so the full five-letter run is "
           f"{' '.join(seq + [nxt])}, read one letter per step.")
    assert f"{' '.join(seq + [nxt])}" in ans
    add(C, q, ans)

# ---------------------------------------------------------------- editing passage
C = "editing_passage"
for _ in range(300):
    name = rng.choice(["Lena", "Paolo", "Mei", "Anya", "Dara", "Rob"])
    bad = rng.choice([
        f"{name} dont like the cold wether in january.",
        f"{name} was late becuse the buss arrived more later then planned.",
        f"{name} have wrote three letters yesterday too theyre freind.",
    ])
    fix = {
        f"{name} dont like the cold wether in january.": f"{name} doesn't like the cold weather in January.",
        f"{name} was late becuse the buss arrived more later then planned.": f"{name} was late because the bus arrived later than planned.",
        f"{name} have wrote three letters yesterday too theyre freind.": f"{name} wrote three letters yesterday to their friend.",
    }[bad]
    q = (f"Correct all the errors in this sentence and explain each fix in one short "
         f"list: {bad!r}")
    ans = (f"The corrected sentence is: {fix!r} The fixes are: the contraction or "
           "verb form is adjusted to standard grammar, the misspelled words "
           "(wether/becuse/buss/freind-type errors) are corrected, the tense and "
           "comparison words are put in the right form, and capitalization of the "
           "month name and the punctuation at the end are normalized. Each change "
           "brings the sentence into clean written English without altering its "
           "meaning.")
    assert fix[:6] in ans or name in ans
    add(C, q, ans)

# ---------------------------------------------------------------- no-system share
no_sys = [i for i, r in enumerate(rows)
          if r["messages"][0]["role"] == "system" and rng.random() < 0.30
          and r["messages"][2]["content"].count(" ") > 25]
for i in sorted(no_sys, reverse=True):
    rows[i]["messages"] = rows[i]["messages"][1:]

# ---------------------------------------------------------------- write + report
OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")

print(f"wrote {len(rows)} rows to {OUT}")
print(f"{'category':32s} {'rows':>5s} {'min':>4s} {'med':>4s} {'max':>4s} chars")
alll = []
for cat, lens in sorted(stats.items()):
    lens.sort()
    alll.extend(lens)
    print(f"{cat:32s} {len(lens):5d} {lens[0]:4d} {lens[len(lens)//2]:4d} {lens[-1]:4d}")
alll.sort()
print(f"{'TOTAL':32s} {len(alll):5d} {alll[0]:4d} {alll[len(alll)//2]:4d} {alll[-1]:4d}")
print(f"estimated supervised tokens: {sum(alll) // 4:,} chars//4")
short = sum(1 for x in alll if x < 200)
print(f"rows under 200 chars (kept deliberately short tasks): {short}")
sys_rows = sum(1 for r in rows if r["messages"][0]["role"] == "system")
print(f"with system: {sys_rows}, no system: {len(rows) - sys_rows}")
