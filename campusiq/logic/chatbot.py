"""
CampusIQ chatbot brain.

This is a rule + search bot, NOT a generative AI model.
For every message it decides which part of the campus assistant should answer:

    1. greeting / help
    2. library, time table, exams, assignments (Pandas tables)
    3. campus navigation   (place names + route finder, see logic/graph.py)
    4. events and notices  (events.csv)
    5. college numbers     (departments.csv, placement.csv)
    6. study + college FAQ (NumPy search, see logic/retrieval.py)

Every reply is a small dictionary:
    {"topic": "...", "text": "...", "bullets": [...], "link": {"label": "...", "endpoint": "..."}}
"""
from datetime import date, datetime, timedelta

from logic.graph import CampusGraph
from logic.retrieval import Retriever, tokenize

GREETINGS = {"hi", "hello", "hey", "namaste", "hii", "helo", "good morning", "good evening"}
WHERE_WORDS = {"where", "route", "way", "reach", "direction", "located", "location", "path",
               "navigate", "walk", "far", "find", "go", "map"}
EVENT_WORDS = {"event", "notice", "fest", "workshop", "hackathon", "holiday", "upcoming",
               "happening", "today", "tomorrow", "week", "match", "tournament", "camp", "lecture"}
COLLEGE_WORDS = {"seat", "intake", "faculty", "department", "branch", "placement", "placed", "lab"}
GENERIC_NAME_WORDS = {"block", "room", "central", "main", "hostel"}

SUGGESTIONS = [
    "What is my next class?",
    "When is the next exam?",
    "Which assignments are due?",
    "Library timings",
    "Books on operating systems",
    "Where is the library?",
    "How do I reach the canteen from the main gate?",
    "What events are coming up?",
    "Tell me about placement",
    "What is normalization?",
    "How do I get a bonafide certificate?",
]


class CampusBot:
    def __init__(self, knowledge, faq, places, edges, events, depts, placement,
                 timetable=None, exams=None, assignments=None, books=None, lib_hours=None):
        self.study = Retriever(knowledge, key_col="keywords", title_col="topic", text_col="answer")
        self.faq = Retriever(faq, key_col="keywords", title_col="question", text_col="answer")
        self.graph = CampusGraph(places, edges)
        self.places = places[places["type"] != "Junction"]
        self.events = events
        self.depts = depts
        self.placement = placement
        self.timetable = timetable
        self.exams = exams
        self.assignments = assignments
        self.books = books
        self.lib_hours = lib_hours

    # ------------------------------------------------------------------ main
    def reply(self, message):
        text = (message or "").strip()
        if not text:
            return self.help()
        low = text.lower()
        words = set(tokenize(text))
        raw_words = set(low.replace("?", " ").replace(",", " ").split())

        if low in GREETINGS or (len(raw_words) <= 2 and raw_words & GREETINGS):
            return self.help("Hello! I am the CampusIQ assistant. You can ask me about:")

        campus = self.campus_reply(low, words)
        if campus is not None:
            return campus

        found = self.find_places(low, words)
        if found and (words & {self._s(w) for w in WHERE_WORDS} or len(words) <= 3 or "from" in low):
            return self.navigation(low, found)

        if words & {self._s(w) for w in EVENT_WORDS}:
            return self.events_reply(low, words)

        if "placement" in low or "placed" in low:
            return self.placement_reply()

        dept = self.find_department(low)
        if dept is not None:
            return self.department_reply(dept)
        if words & {"seat", "intake", "faculty", "department", "branch"}:
            return self.departments_reply()

        return self.search_reply(text)

    # ------------------------------------------- library / timetable / exams
    def campus_reply(self, low, words):
        """Answer from the Library, Time Table, Exam and Assignment tables."""
        raw = low.replace("?", " ").replace(",", " ").replace(".", " ").split()
        has = lambda *ws: any(r.startswith(w) for r in raw for w in ws)
        asks_where = has("where", "route", "reach", "way", "direction", "locat", "navigate", "from")
        if self.assignments is not None and has("assignment", "homework", "deadline", "due", "submission"):
            return self.assignment_reply(low)
        if self.exams is not None and has("exam", "viva", "test", "mid") \
                and not has("fee", "certificate", "ticket", "admit", "form", "result", "how"):
            return self.exam_reply(low)
        if self.timetable is not None and has("timetable", "class", "schedule", "period", "lecture") \
                and not has("event"):
            return self.timetable_reply(low)
        if self.lib_hours is not None and (has("library", "book", "author", "fine", "borrow", "librarian")):
            if has("fine", "late", "overdue"):
                return self.fine_reply()
            if has("timing", "open", "close", "hour", "time"):
                return self.library_hours_reply()
            if asks_where:
                return None
            if has("book", "author", "available", "copy"):
                reply = self.book_reply(words)
                if reply is not None:
                    return reply
            return self.library_hours_reply()
        return None

    def library_hours_reply(self):
        now = datetime.now()
        h = self.lib_hours[self.lib_hours["day"] == now.strftime("%A")]
        now_txt = now.strftime("%H:%M")
        if h.empty or not h.iloc[0]["open"]:
            status = "The library is closed today."
        else:
            o, c = h.iloc[0]["open"], h.iloc[0]["close"]
            status = f"The library is {'open' if o <= now_txt < c else 'closed'} now (today {o} to {c})."
        bullets = [f"{r.day}: {r.open} to {r.close}" if r.open else f"{r.day}: closed"
                   for r in self.lib_hours.itertuples()]
        return {"topic": "Library", "text": status, "bullets": bullets,
                "link": {"label": "Open Library", "endpoint": "library"}}

    def book_reply(self, words):
        skip = {self._s(w) for w in ("library", "book", "author", "available", "copy", "borrow", "search", "find", "have")}
        keys = [w for w in words if w not in skip]
        if not keys:
            return None
        b = self.books
        blob = (b["title"] + " " + b["author"] + " " + b["subject"]).str.lower()
        toks = blob.apply(lambda t: set(tokenize(t)))
        hit = b[toks.apply(lambda t: all(k in t or any(k in x for x in t) for k in keys))]
        if hit.empty:
            return {"topic": "Library", "text": "I found no book for that. Try a subject or author name.",
                    "bullets": [], "link": {"label": "Open Library", "endpoint": "library"}}
        bullets = [f"{r.title} by {r.author}: {int(r.available)}/{int(r.copies)} available, shelf {r.shelf}"
                   for r in hit.head(5).itertuples()]
        return {"topic": "Library", "text": f"I found {len(hit)} book(s):", "bullets": bullets,
                "link": {"label": "Open Library", "endpoint": "library", "args": {"q": " ".join(keys)}}}

    def fine_reply(self):
        return {"topic": "Library",
                "text": "You can keep a book for 14 days. After that the fine is Rs. 2 per extra day (sample rule).",
                "bullets": ["Example: 20 days kept = 6 late days = Rs. 12"],
                "link": {"label": "Try the fine calculator", "endpoint": "library"}}

    def _day_name(self, low):
        names = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
        for n in names:
            if n in low or n[:3] in low.split():
                return n.capitalize()
        if "tomorrow" in low:
            return (datetime.now() + timedelta(days=1)).strftime("%A")
        return datetime.now().strftime("%A")

    def timetable_reply(self, low):
        t = self.timetable
        link = {"label": "Open Time Table", "endpoint": "timetable"}
        day = self._day_name(low)
        rows = t[t["day"] == day].sort_values("period")
        if rows.empty and day == "Sunday":
            return {"topic": "Time Table", "text": "Sunday is a holiday, no classes. Ask for Monday's classes.",
                    "bullets": [], "link": link}
        if rows.empty:
            return {"topic": "Time Table", "text": f"No classes on {day}.", "bullets": [], "link": link}
        now = datetime.now()
        now_txt = now.strftime("%H:%M")
        is_today = day == now.strftime("%A") and "tomorrow" not in low
        if "next" in low and is_today:
            nxt = rows[rows["start"] > now_txt]
            if nxt.empty:
                return {"topic": "Time Table", "text": "No more classes today.", "bullets": [], "link": link}
            r = nxt.iloc[0]
            return {"topic": "Time Table",
                    "text": f"Next class: {r['subject']} at {r['start']} in {r['room']} with {r['faculty']}.",
                    "bullets": [], "link": link}
        bullets = [f"{r.start}-{r.end}: {r.subject} ({r.room}, {r.faculty})" for r in rows.itertuples()]
        return {"topic": "Time Table", "text": f"Classes on {day}:", "bullets": bullets, "link": link}

    def exam_reply(self, low):
        ex = self.exams.copy()
        link = {"label": "Open Exam Info", "endpoint": "timetable"}
        today = date.today()
        ex = ex[ex["exam_days"] >= 0].sort_values("exam_days")
        codes = {}
        if self.timetable is not None:
            codes = {c.lower(): n.lower() for c, n in zip(self.timetable["code"], self.timetable["subject"])}
        for w in tokenize(low):
            if w in codes:
                ex = ex[ex["subject"].str.lower() == codes[w]]
                break
        initials = ex["subject"].apply(lambda t: "".join(x[0] for x in t.replace("-", " ").split() if x[0].isalpha()).lower())
        for w in tokenize(low):
            sub = ex[ex["subject"].str.lower().str.contains(w, regex=False) | (initials == w)]
            if w not in {"exam", "test", "viva", "mid", "next", "date", "when"} and len(sub):
                ex = sub
                break
        if ex.empty:
            return {"topic": "Exam Info", "text": "No upcoming exams found.", "bullets": [], "link": link}
        rows = ex.head(1 if "next" in low else 5)
        bullets = [f"{(today + timedelta(days=int(r.exam_days))).strftime('%d %b')}: {r.subject} "
                   f"({r.exam}, {r.time}, {r.room}) - in {int(r.exam_days)} day(s)" for r in rows.itertuples()]
        return {"topic": "Exam Info", "text": "Upcoming exams (sample data):", "bullets": bullets, "link": link}

    def assignment_reply(self, low):
        a = self.assignments.copy()
        link = {"label": "Open Academic Queries", "endpoint": "academic"}
        today = date.today()
        if "overdue" in low or "missed" in low:
            a = a[a["due_days"] < 0]
        else:
            a = a[a["due_days"] >= 0]
        a = a.sort_values("due_days").head(6)
        if a.empty:
            return {"topic": "Assignments", "text": "Nothing found. You are all caught up!", "bullets": [], "link": link}
        bullets = []
        for r in a.itertuples():
            d = int(r.due_days)
            when = "overdue" if d < 0 else "due today" if d == 0 else f"due in {d} day(s)"
            bullets.append(f"{r.subject}: {r.title} ({when}, {(today + timedelta(days=d)).strftime('%d %b')})")
        return {"topic": "Assignments", "text": "Your assignments (sample data):", "bullets": bullets, "link": link}

    @staticmethod
    def _s(word):
        t = tokenize(word)
        return t[0] if t else word

    # ------------------------------------------------------------ navigation
    def find_places(self, low, words):
        """Return the places mentioned in the message, in the order they appear."""
        hits = []
        for _, row in self.places.iterrows():
            name = row["name"].lower()
            pos = low.find(name)
            if pos < 0:
                key = [w for w in tokenize(row["name"]) if w not in GENERIC_NAME_WORDS]
                for w in key:
                    if w in words:
                        pos = low.find(w[:4]) if low.find(w[:4]) >= 0 else 0
                        break
            if pos >= 0:
                hits.append((pos, row["id"]))
        hits.sort()
        return [pid for _, pid in hits]

    def navigation(self, low, found):
        g = self.graph
        if len(found) >= 2:
            a, b = found[0], found[1]
            if "from" in low:
                from_at = low.find("from")
                before = self.find_places(low[:from_at], set(tokenize(low[:from_at])))
                if before and before[0] == found[0] and len(found) == 2:
                    a, b = found[1], found[0]
                elif before and before[0] == found[1]:
                    a, b = found[0], found[1]
        else:
            b = found[0]
            a = "gate" if b != "gate" else "main"
        route = g.route(a, b)
        link = {"label": "Open the map", "endpoint": "navigation", "args": {"start": a, "goal": b}}
        if not route:
            return {"topic": "Campus Navigation", "text": "I could not find a road between those places.",
                    "bullets": [], "link": link}
        bullets = [f"Walk {s['direction']} for {s['metres']} m to {s['to']}" for s in route["steps"]]
        text = (f"From {g.name(a)} to {g.name(b)}: about {route['metres']} m, "
                f"around {route['minutes']} min on foot.")
        info = self.places[self.places["id"] == b].iloc[0]
        if len(found) == 1 and info["description"]:
            text += f" {info['name']}: {info['description']} Hours: {info['hours']}."
        return {"topic": "Campus Navigation", "text": text, "bullets": bullets, "link": link}

    # ---------------------------------------------------------------- events
    def events_reply(self, low, words):
        df = self.events.copy()
        today = date.today()
        df["date"] = [today + timedelta(days=int(n)) for n in df["offset_days"]]
        view = df[df["offset_days"] >= 0]

        if "notice" in low:
            view = view[view["kind"] == "notice"]
        elif "event" in low and "notice" not in low:
            view = view[view["kind"] == "event"]
        if "today" in low:
            view = view[view["offset_days"] == 0]
        elif "tomorrow" in low:
            view = view[view["offset_days"] == 1]
        elif "week" in low:
            view = view[view["offset_days"] <= 7]

        # a specific word such as "cricket" or "hackathon"
        skip = {self._s(w) for w in ("event", "notice", "upcoming", "today", "tomorrow", "week", "happening")} | {"coming"}
        keys = [w for w in words if w not in skip]
        if keys:
            mask = df["title"].str.lower().apply(lambda t: any(k in t for k in keys)) | \
                   df["description"].str.lower().apply(lambda t: any(k in t for k in keys))
            narrowed = df[mask & (df["offset_days"] >= 0)]
            if len(narrowed):
                view = narrowed

        view = view.sort_values(["offset_days", "id"]).head(5)
        if view.empty:
            return {"topic": "Events & Notices", "text": "I found nothing upcoming for that.",
                    "bullets": [], "link": {"label": "See all events", "endpoint": "events"}}
        bullets = [f"{r.date.strftime('%d %b')}: {r.title} ({r.time}, {r.venue})" for r in view.itertuples()]
        return {"topic": "Events & Notices", "text": "Here is what is coming up on campus (sample data):",
                "bullets": bullets, "link": {"label": "See all events", "endpoint": "events"}}

    # --------------------------------------------------------------- college
    def placement_reply(self):
        p = self.placement
        first, last = p.iloc[0], p.iloc[-1]
        change = int(last["placed_percent"] - first["placed_percent"])
        bullets = [f"{int(r.year)}: {int(r.placed_percent)}% placed" for r in p.itertuples()]
        return {"topic": "College Info",
                "text": f"Placement reached {int(last['placed_percent'])}% in {int(last['year'])}, "
                        f"up {change} points since {int(first['year'])} (sample data).",
                "bullets": bullets, "link": {"label": "See the placement chart", "endpoint": "college"}}

    def find_department(self, low):
        for r in self.depts.itertuples():
            if r.code.lower() in low.split() or r.name.lower() in low:
                return r
        return None

    def department_reply(self, r):
        return {"topic": "College Info",
                "text": f"{r.name} ({r.code}) offers {r.programs}.",
                "bullets": [f"{r.intake} seats", f"{r.faculty} faculty", f"{r.labs} labs"],
                "link": {"label": "Open College Info", "endpoint": "college", "args": {"dept": r.code}}}

    def departments_reply(self):
        bullets = [f"{r.code}: {r.intake} seats, {r.faculty} faculty, {r.labs} labs" for r in self.depts.itertuples()]
        return {"topic": "College Info", "text": "Departments and seats (sample data):",
                "bullets": bullets, "link": {"label": "Open College Info", "endpoint": "college"}}

    # ------------------------------------------------------- study and FAQ
    def search_reply(self, text):
        study = self.study.search(text, top_k=1, min_score=0.2)
        faq = self.faq.search(text, top_k=1, min_score=0.2)
        s = int(study["score"].iloc[0]) if len(study) else 0
        f = int(faq["score"].iloc[0]) if len(faq) else 0
        if s == 0 and f == 0:
            return self.help("Sorry, I could not find that. Try one of these:")
        if s >= f:
            row = study.iloc[0]
            return {"topic": "Study Help", "text": f"{row['topic']}: {row['answer']}", "bullets": [],
                    "link": {"label": "Open Study Help", "endpoint": "study", "args": {"q": text}}}
        row = faq.iloc[0]
        return {"topic": "College Info", "text": f"{row['question']} {row['answer']}", "bullets": [],
                "link": {"label": "Open College Info", "endpoint": "college", "args": {"q": text}}}

    # ------------------------------------------------------------------ help
    def help(self, text="I can help with study doubts, events, campus directions and college info. Try asking:"):
        return {"topic": "CampusIQ", "text": text, "bullets": SUGGESTIONS, "link": None}