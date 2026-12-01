from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, redirect, render_template, request, session, url_for

from logic import charts
from logic.chatbot import CampusBot
from logic.graph import CampusGraph
from logic.planner import make_plan
from logic.retrieval import Retriever

app = Flask(__name__)
app.secret_key = "campusiq-change-this-secret"   # needed to remember the chat
DATA = Path(__file__).parent / "data"


def load(name):
    """Read data/<name>.csv into a Pandas table."""
    return pd.read_csv(DATA / f"{name}.csv", keep_default_na=False)


def to_int(text, default=None, low=None, high=None):
    """Turn form text into a whole number safely."""
    try:
        value = int(float(text))
    except (TypeError, ValueError):
        return default
    if low is not None:
        value = max(low, value)
    if high is not None:
        value = min(high, value)
    return value


def to_float(text, default=None, low=None, high=None):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return default
    if low is not None:
        value = max(low, value)
    if high is not None:
        value = min(high, value)
    return value


@app.route("/")
def home():
    return render_template("home.html")      

@app.route("/study")
def study():
    subjects = load("subjects")
    knowledge = load("knowledge")

    # 1. Read what the user typed in the form
    subject = request.args.get("subject", "").strip()
    question = request.args.get("q", "").strip()
    days = to_int(request.args.get("days"), None, 1, 120)
    hours = to_float(request.args.get("hours"), None, 1, 12)

    # Subjects grouped by semester, for the dropdown
    groups = (subjects.drop_duplicates("subject")[["semester", "subject"]]
              .groupby("semester")["subject"].apply(list).to_dict())

    ctx = {"groups": groups, "subject": subject, "question": question,
           "days": days or "", "hours": hours or "",
           "searched": bool(subject or question or days or hours)}

    # 2. Answer the question (NumPy cosine similarity, see logic/retrieval.py)
    if question:
        engine = Retriever(knowledge, key_col="keywords", title_col="topic", text_col="answer")
        found = engine.search(question, top_k=3, boost_col="subject", boost_value=subject or None)
        ctx["answers"] = found.to_dict("records")

    # 3. Syllabus of the chosen subject (Pandas filter)
    if subject:
        units = subjects[subjects["subject"] == subject].sort_values("unit_no")
        ctx["units"] = units.to_dict("records")

        # 4. Study plan (NumPy) and its chart (Seaborn)
        if days and hours and not units.empty:
            plan, revision, total, tips = make_plan(units, days, hours)
            ctx.update(plan=plan.to_dict("records"), revision=revision, total=total,
                       tips=tips, plan_chart=charts.study_plan_chart(plan))

    # 5. Send everything to the HTML page
    return render_template("study.html", **ctx)

@app.route("/events")
def events():
    df = load("events")

    # offset_days = how many days from today. Turn it into a real date.
    today = date.today()
    df["date"] = [today + timedelta(days=int(n)) for n in df["offset_days"]]

    # 1. Read the filters from the URL
    kind = request.args.get("kind", "all")
    category = request.args.get("category", "all")
    when = request.args.get("when", "upcoming")
    q = request.args.get("q", "").strip()

    # 2. Filter the table (Pandas)
    view = df.copy()
    if kind in ("event", "notice"):
        view = view[view["kind"] == kind]
    if category != "all":
        view = view[view["category"] == category]
    if when == "upcoming":
        view = view[view["offset_days"] >= 0]
    elif when == "week":
        view = view[view["offset_days"].between(0, 7)]
    elif when == "month":
        view = view[view["offset_days"].between(0, 30)]
    elif when == "past":
        view = view[view["offset_days"] < 0]
    if q:
        mask = (view["title"].str.contains(q, case=False, regex=False)
                | view["description"].str.contains(q, case=False, regex=False)
                | view["venue"].str.contains(q, case=False, regex=False))
        view = view[mask]
    view = view.sort_values(["offset_days", "id"])

    # 3. Friendly labels: "Today", "Tomorrow", "In 5 days"
    def label(n):
        if n == 0:
            return "Today"
        if n == 1:
            return "Tomorrow"
        if n > 1:
            return f"In {n} days"
        return "Yesterday" if n == -1 else f"{-n} days ago"

    items = view.to_dict("records")
    for it in items:
        it["when_label"] = label(int(it["offset_days"]))
        it["day"] = it["date"].strftime("%d")
        it["month"] = it["date"].strftime("%b").upper()
        it["weekday"] = it["date"].strftime("%A")

    # 4. Numbers for the top boxes (NumPy)
    offsets = df["offset_days"].to_numpy()
    stats = {
        "upcoming": int((offsets >= 0).sum()),
        "this_week": int(((offsets >= 0) & (offsets <= 7)).sum()),
        "important": int(((df["priority"] == "important") & (offsets >= 0)).sum()),
    }

    # 5. Send everything to the HTML page
    ctx = {
        "items": items, "stats": stats,
        "categories": sorted(df["category"].unique()),
        "kind": kind, "category": category, "when": when, "q": q,
        "chart": charts.events_chart(view) if len(view) else None,
    }
    return render_template("events.html", **ctx)


@app.route("/navigation")
def navigation():
    places = load("places")
    graph = CampusGraph(places, load("edges"))

    # Junctions are only road crossings, so they are not shown to the user
    real = places[places["type"] != "Junction"]

    # 1. Read what the user chose in the form
    start = request.args.get("start", "")
    goal = request.args.get("goal", "")
    q = request.args.get("q", "").strip()
    ptype = request.args.get("type", "all")

    ctx = {"options": real[["id", "name"]].to_dict("records"), "start": start, "goal": goal,
           "q": q, "ptype": ptype, "types": sorted(set(real["type"]) - {"Entry"})}

    # 2. Find the route (Dijkstra, see logic/graph.py)
    path = None
    if start and goal:
        valid = set(real["id"])
        if start not in valid or goal not in valid:
            ctx["route_error"] = "Please choose places from the list."
        elif start == goal:
            ctx["route_error"] = "You are already there. Choose a different destination."
        else:
            route = graph.route(start, goal)
            if route:
                path = route["path"]
                ctx["route"] = route
                ctx["start_name"] = graph.name(start)
                ctx["goal_name"] = graph.name(goal)

    # 3. Draw the map (Matplotlib). The route is drawn only if there is one.
    ctx["map"] = charts.route_map(graph, path)

    # 4. Search the places (Pandas)
    found = real
    if ptype != "all":
        found = found[found["type"] == ptype]
    if q:
        mask = (found["name"].str.contains(q, case=False, regex=False)
                | found["description"].str.contains(q, case=False, regex=False)
                | found["type"].str.contains(q, case=False, regex=False))
        found = found[mask]
    ctx["places"] = found.to_dict("records")

    # 5. Send everything to the HTML page
    return render_template("navigation.html", **ctx)   


def inr(value):
    """12345678 -> 1,23,45,678 (Indian number grouping)."""
    s = str(int(round(value)))
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts + [tail])


app.jinja_env.filters["inr"] = inr

@app.route("/college")
def college():
    depts = load("departments")
    placement = load("placement")
    faq = load("faq")

    # 1. Read the form values
    code = request.args.get("dept", "all")
    q = request.args.get("q", "").strip()
    tuition = to_float(request.args.get("tuition"), None, 0, 5_000_000)
    hostel = to_float(request.args.get("hostel"), 0, 0, 2_000_000)
    hike = to_float(request.args.get("hike"), 5, 0, 25)
    years = to_int(request.args.get("years"), 4, 1, 6)

    # 2. Departments (Pandas filter) and total numbers (Pandas sum)
    shown = depts if code == "all" else depts[depts["code"] == code]
    totals = {
        "seats": int(depts["intake"].sum()),
        "faculty": int(depts["faculty"].sum()),
        "labs": int(depts["labs"].sum()),
        "ratio": round(depts["intake"].sum() / depts["faculty"].sum(), 1),
    }
    ctx = {
        "depts": shown.to_dict("records"), "all_depts": depts.to_dict("records"), "code": code,
        "totals": totals, "q": q, "tuition": tuition if tuition is not None else "",
        "hostel": hostel or "", "hike": hike, "years": years,
        "intake_chart": charts.intake_chart(depts),
        "placement_chart": charts.placement_chart(placement),
        "placed_now": int(placement["placed_percent"].iloc[-1]),
    }

    # 3. FAQ search (NumPy cosine similarity, same engine as Study Help)
    if q:
        engine = Retriever(faq, key_col="keywords", title_col="question", text_col="answer")
        ctx["faq_hits"] = engine.search(q, top_k=2).to_dict("records")

    # 4. Fee estimator (NumPy compound growth)
    if tuition is not None:
        base = tuition + hostel
        growth = (1 + hike / 100) ** np.arange(years)       # [1, 1.05, 1.1025, ...]
        yearly = base * growth
        ctx["fee_rows"] = [{"year": i + 1, "amount": float(a)} for i, a in enumerate(yearly)]
        ctx["fee_total"] = float(yearly.sum())
        ctx["fee_chart"] = charts.fee_chart(range(1, years + 1), yearly)

    # 5. Send everything to the HTML page
    return render_template("college.html", **ctx)

# =============================================================== CHATBOT
@app.route("/chat", methods=["GET", "POST"])
def chat():
    asked = session.get("chat", [])                      # only the user's questions are kept

    if request.args.get("clear"):
        session["chat"] = []
        return redirect(url_for("chat"))

    # A new message comes from the form (POST) or from a suggestion chip (?ask=...)
    text = (request.form.get("message") or request.args.get("ask") or request.args.get("q") or "").strip()
    if text:
        session["chat"] = (asked + [text[:300]])[-8:]    # keep the last 8 questions
        return redirect(url_for("chat") + "#end")

    # Build the bot and answer every saved question again (keeps the cookie small)
    bot = CampusBot(load("knowledge"), load("faq"), load("places"), load("edges"),
                    load("events"), load("departments"), load("placement"),
                    load("timetable"), load("exams"), load("assignments"),
                    load("books"), load("library_hours"))
    messages = []
    for question in asked:
        messages.append({"who": "user", "text": question})
        messages.append({"who": "bot", **bot.reply(question)})
    return render_template("chat.html", messages=messages, suggestions=bot.help()["bullets"])



# =============================================================== ACADEMIC QUERIES
@app.route("/academic")
def academic():
    subjects = load("subjects")
    knowledge = load("knowledge")
    work = load("assignments")

    sem = request.args.get("sem", "all")
    subject = request.args.get("subject", "").strip()
    q = request.args.get("q", "").strip()
    status = request.args.get("status", "all")

    # 1. One row per subject: units, average difficulty (Pandas groupby)
    summary = (subjects.groupby(["semester", "subject"])
               .agg(units=("unit_no", "count"), avg=("difficulty", "mean"))
               .reset_index())
    summary["avg"] = summary["avg"].round(1)
    summary["level"] = np.select([summary["avg"] < 2.5, summary["avg"] < 3.5], ["Easy", "Medium"], "Hard")
    semesters = sorted(summary["semester"].unique().tolist())
    shown = summary if sem == "all" else summary[summary["semester"] == to_int(sem, 0)]

    # 2. Assignments: turn due_days into a real date and a status (NumPy)
    today = date.today()
    work["due"] = [today + timedelta(days=int(n)) for n in work["due_days"]]
    days = work["due_days"].to_numpy()
    work["status"] = np.select([days < 0, days <= 3], ["overdue", "soon"], "upcoming")
    counts = {"overdue": int((days < 0).sum()), "soon": int(((days >= 0) & (days <= 3)).sum()),
              "total": int(len(work))}
    view = work if not subject else work[work["subject"] == subject]
    if status in ("overdue", "soon", "upcoming"):
        view = view[view["status"] == status]
    view = view.sort_values("due_days")
    tasks = view.to_dict("records")
    for t in tasks:
        t["due_text"] = t["due"].strftime("%d %b")
        n = int(t["due_days"])
        t["when"] = "Overdue" if n < 0 else "Today" if n == 0 else "Tomorrow" if n == 1 else f"In {n} days"

    ctx = {"summary": shown.to_dict("records"), "semesters": semesters, "sem": sem,
           "subject": subject, "q": q, "status": status, "tasks": tasks, "counts": counts,
           "stats": {"subjects": int(len(summary)), "units": int(summary["units"].sum()),
                     "hardest": summary.loc[summary["avg"].idxmax(), "subject"]}}

    # 3. Syllabus of the chosen subject, its hardest unit and a difficulty chart
    if subject:
        units = subjects[subjects["subject"] == subject].sort_values("unit_no")
        if not units.empty:
            ctx["units"] = units.to_dict("records")
            ctx["hardest_unit"] = units.loc[units["difficulty"].idxmax()].to_dict()
            ctx["diff_chart"] = charts.difficulty_chart(units)
            common = knowledge[knowledge["subject"] == subject]
            ctx["common"] = common[["topic", "answer"]].to_dict("records")

    # 4. Answer a doubt (NumPy cosine similarity)
    if q:
        engine = Retriever(knowledge, key_col="keywords", title_col="topic", text_col="answer")
        ctx["answers"] = engine.search(q, top_k=3, boost_col="subject",
                                       boost_value=subject or None).to_dict("records")
    return render_template("academic.html", **ctx)


# =============================================================== TIME TABLE & EXAMS
@app.route("/timetable")
def timetable():
    table = load("timetable")
    exams = load("exams")
    week = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]

    now = datetime.now()
    today_name = now.strftime("%A")
    day = request.args.get("day", today_name if today_name in week else "Monday")
    if day not in week:
        day = "Monday"
    show = request.args.get("show", "upcoming")          # upcoming | all | past

    # 1. Classes of the chosen day (Pandas filter). If it is today, mark done / now / next.
    rows = table[table["day"] == day].sort_values("period").to_dict("records")
    clock = now.strftime("%H:%M")
    next_found = False
    for r in rows:
        r["state"] = ""
        if day == today_name:
            if r["end"] <= clock:
                r["state"] = "done"
            elif r["start"] <= clock:
                r["state"] = "now"
            elif not next_found:
                r["state"] = "next"
                next_found = True
    real = table[~table["code"].isin(["LIB", "MEN"])]
    stats = {"today": int((table["day"] == today_name).sum()), "week": int(len(real)),
             "hours": round(len(real) * 50 / 60, 1), "subjects": int(real["code"].nunique())}

    # 2. Exams: real dates and countdown (NumPy)
    today = date.today()
    exams["date"] = [today + timedelta(days=int(n)) for n in exams["exam_days"]]
    left = exams["exam_days"].to_numpy()
    exams["state"] = np.select([left < 0, left <= 7], ["past", "soon"], "later")
    coming = exams[exams["exam_days"] >= 0].sort_values("exam_days")

    def when_text(n):
        return "Done" if n < 0 else "Today" if n == 0 else "Tomorrow" if n == 1 else f"In {n} days"

    next_exam = coming.iloc[0].to_dict() if len(coming) else None
    if next_exam:
        next_exam["when"] = when_text(int(next_exam["exam_days"]))
    if show == "upcoming":
        view = coming
    elif show == "past":
        view = exams[exams["exam_days"] < 0].sort_values("exam_days")
    else:
        view = exams.sort_values("exam_days")
    items = view.to_dict("records")
    for e in items:
        e["when"] = when_text(int(e["exam_days"]))
        e["day_text"] = e["date"].strftime("%d %b")

    ctx = {"week": week, "day": day, "today_name": today_name, "rows": rows, "stats": stats,
           "items": items, "show": show, "next_exam": next_exam,
           "grid_chart": charts.timetable_chart(table),
           "exam_chart": charts.exam_chart(coming) if len(coming) else None}
    return render_template("timetable.html", **ctx)


# =============================================================== LIBRARY
@app.route("/library")
def library():
    books = load("books")
    hours = load("library_hours")

    q = request.args.get("q", "").strip()
    subject = request.args.get("subject", "all")
    avail = request.args.get("avail", "all")
    kept = to_int(request.args.get("kept"), None, 0, 365)
    rate = to_float(request.args.get("rate"), 2, 0, 100)

    # 1. Library timings: is it open right now?
    now = datetime.now()
    today_name = now.strftime("%A")
    clock = now.strftime("%H:%M")
    rows = hours.to_dict("records")
    is_open = False
    for r in rows:
        r["today"] = r["day"] == today_name
        r["closed"] = r["open"] == ""
        if r["today"] and not r["closed"] and r["open"] <= clock < r["close"]:
            is_open = True
    today_row = next(r for r in rows if r["today"])

    # 2. Search the books (Pandas)
    found = books.copy()
    if subject != "all":
        found = found[found["subject"] == subject]
    if avail == "yes":
        found = found[found["available"] > 0]
    if q:
        mask = (found["title"].str.contains(q, case=False, regex=False)
                | found["author"].str.contains(q, case=False, regex=False)
                | found["subject"].str.contains(q, case=False, regex=False))
        found = found[mask]
    results = found.to_dict("records")
    for b in results:
        b["percent"] = int(round(100 * b["available"] / b["copies"]))
        b["state"] = "none" if b["available"] == 0 else "low" if b["available"] <= 2 else "ok"

    # 3. Numbers for the top boxes (NumPy)
    copies = books["copies"].to_numpy()
    on_shelf = books["available"].to_numpy()
    stats = {"titles": int(len(books)), "copies": int(copies.sum()), "on_shelf": int(on_shelf.sum()),
             "out": int((on_shelf == 0).sum())}

    ctx = {"results": results, "q": q, "subject": subject, "avail": avail,
           "subjects": sorted(books["subject"].unique()), "stats": stats, "hours": rows,
           "is_open": is_open, "today_row": today_row, "today_name": today_name,
           "chart": charts.library_chart(books), "kept": kept if kept is not None else "", "rate": rate}

    # 4. Late fine (NumPy): 14 days free, then a fine for every extra day
    if kept is not None:
        late = int(np.maximum(kept - 14, 0))
        ctx["fine"] = {"late": late, "amount": late * rate, "kept": kept}
    return render_template("library.html", **ctx)



# =============================================================== GENERAL ASSISTANCE
@app.route("/assistant")
def assistant():
    q = request.args.get("q", "").strip()
    show = request.args.get("show", "all")                 # all | notice | event
    events_df = load("events")
    faq = load("faq")

    # 1. Ask anything: the same bot as the Chat page, but the answer shows here
    answer = None
    if q:
        bot = CampusBot(load("knowledge"), faq, load("places"), load("edges"),
                        events_df, load("departments"), load("placement"),
                        load("timetable"), load("exams"), load("assignments"),
                        load("books"), load("library_hours"))
        answer = bot.reply(q)

    # 2. Notices and events of the next 7 days (Pandas filter)
    today = date.today()
    events_df["date"] = [today + timedelta(days=int(n)) for n in events_df["offset_days"]]
    week = events_df[events_df["offset_days"].between(0, 7)]
    if show in ("notice", "event"):
        week = week[week["kind"] == show]
    week = week.sort_values(["offset_days", "id"])
    items = week.to_dict("records")
    for it in items:
        it["day_text"] = it["date"].strftime("%d %b")
        n = int(it["offset_days"])
        it["when"] = "Today" if n == 0 else "Tomorrow" if n == 1 else f"In {n} days"

    # 3. Quick college numbers (NumPy)
    depts = load("departments")
    placement = load("placement")
    seats = depts["intake"].to_numpy()
    stats = {"seats": int(seats.sum()), "faculty": int(depts["faculty"].sum()),
             "placed": int(placement["placed_percent"].iloc[-1]),
             "week": int(events_df["offset_days"].between(0, 7).sum())}

    ctx = {"q": q, "answer": answer, "items": items, "show": show, "stats": stats,
           "faqs": faq[["question", "answer"]].to_dict("records"),
           "chips": ["What events are coming up?", "How do I get a bonafide certificate?",
                     "Tell me about placement", "Library timings", "When is the next exam?"]}
    return render_template("assistant.html", **ctx)



# =============================================================== CONTACT
@app.route("/contact", methods=["GET", "POST"])
def contact():
    error = ""
    form = {"name": "", "email": "", "message": ""}

    if request.method == "POST":
        # 1. Read the form and clean it (strip spaces, limit the length)
        form = {"name": request.form.get("name", "").strip()[:80],
                "email": request.form.get("email", "").strip()[:120],
                "message": request.form.get("message", "").strip()[:1000]}

        # 2. Check it
        domain = form["email"].split("@")[-1]
        if not form["name"] or not form["message"]:
            error = "Please fill in your name and message."
        elif "@" not in form["email"] or "." not in domain:
            error = "Please enter a valid email address."
        else:
            # 3. Save the message as one new row in data/messages.csv (Pandas)
            safe = {k: ("'" + v if v[:1] in "=+-@" else v) for k, v in form.items()}
            safe["time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            file = DATA / "messages.csv"
            pd.DataFrame([safe]).to_csv(file, mode="a", header=not file.exists(), index=False)
            return redirect(url_for("contact", sent=1) + "#form")     # POST, then redirect

    total = len(pd.read_csv(DATA / "messages.csv")) if (DATA / "messages.csv").exists() else 0
    return render_template("contact.html", error=error, form=form,
                           sent=bool(request.args.get("sent")), total=total)


# =============================================================== FEATURES
@app.route("/features")
def features():
    # Small live numbers from the CSV files (Pandas)
    stats = {
        "subjects": int(load("subjects")["subject"].nunique()),
        "events": int((load("events")["offset_days"] >= 0).sum()),
        "places": int((load("places")["type"] != "Junction").sum()),
        "books": int(len(load("books"))),
    }
    return render_template("features.html", stats=stats)

if __name__ == "__main__":
    app.run(debug=True)




