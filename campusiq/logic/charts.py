"""
Charts with Matplotlib + Seaborn.
Each function returns a "data URI" text. In HTML you show it with:
    <img src="{{ plan_chart }}">
No image file is saved on your disk.
"""
import base64
import io


import numpy as np
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

INK = "#dbe6ff"
MUTED = "#8fa3cf"
GRID = "#2a3a6b"
BLUE = "#2f6bff"
CYAN = "#38e1ff"
VIOLET = "#8b5cf6"

CATEGORY_COLORS = {
    "Academic": "#38e1ff", "Workshop": "#8b5cf6", "Sports": "#3ddc84",
    "Cultural": "#ff7ac6", "Placement": "#ffb86b", "Campus": "#6fa0ff",
}

def _new(width, height):
    """Empty dark-theme chart."""
    fig = Figure(figsize=(width, height))
    ax = fig.subplots()
    ax.set_facecolor("none")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.grid(axis="x", color=GRID, alpha=.5, linewidth=.8)
    ax.set_axisbelow(True)
    return fig, ax


def _uri(fig):
    """Chart -> PNG -> text that an <img> tag understands."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, transparent=True, bbox_inches="tight", pad_inches=.15)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def study_plan_chart(plan):
    """Horizontal bar chart: study hours for each unit."""
    fig, ax = _new(7, max(2.6, 0.62 * len(plan) + 1))
    palette = sns.blend_palette([BLUE, CYAN], n_colors=len(plan))
    sns.barplot(data=plan, y="unit_title", x="hours", hue="unit_title", palette=palette,
                legend=False, ax=ax, edgecolor="none")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f h", color=INK, padding=5, fontsize=9)
    ax.set_xlabel("Study hours")
    ax.set_ylabel("")
    ax.tick_params(axis="y", colors=INK, labelsize=10)
    ax.set_xlim(0, plan["hours"].max() * 1.25)
    return _uri(fig)




def events_chart(df):
    """Bar chart: how many events and notices in each category."""
    counts = df["category"].value_counts()
    order = counts.index.tolist()
    palette = [CATEGORY_COLORS.get(c, BLUE) for c in order]
    fig, ax = _new(6, max(2.4, 0.55 * len(order) + 1))
    sns.countplot(data=df, y="category", hue="category", order=order, palette=palette,
                  legend=False, ax=ax)
    for container in ax.containers:
        ax.bar_label(container, color=INK, padding=5, fontsize=9)
    ax.set_xlabel("Number of events and notices")
    ax.set_ylabel("")
    ax.tick_params(axis="y", colors=INK, labelsize=10)
    ax.set_xlim(0, counts.max() + 1)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    return _uri(fig)


def route_map(graph, path=None):
    """Draw the campus map. If a route is given, draw it in bright cyan."""
    fig = Figure(figsize=(7.2, 5.4))
    ax = fig.subplots()
    ax.set_facecolor("none")
    ax.set_aspect("equal")
    ax.axis("off")

    # 1. All the roads (each road drawn once)
    drawn = set()
    for a, neighbours in graph.adj.items():
        for b, _ in neighbours:
            if (b, a) in drawn:
                continue
            drawn.add((a, b))
            (x1, y1), (x2, y2) = graph.coords[a], graph.coords[b]
            ax.plot([x1, x2], [y1, y2], color="#3b4f8f", linewidth=6, alpha=.55,
                    solid_capstyle="round", zorder=1)

    # 2. All the places (junctions are small dots, real places are circles with a name)
    for pid, row in graph.places.iterrows():
        x, y = graph.coords[pid]
        if row["type"] == "Junction":
            ax.scatter(x, y, s=28, color="#5b72b8", zorder=3)
        else:
            ax.scatter(x, y, s=150, color="#12214d", edgecolor=CYAN, linewidth=1.6, zorder=3)
            ax.annotate(row["name"], (x, y), textcoords="offset points", xytext=(0, 12),
                        ha="center", color=INK, fontsize=8.5, fontweight="bold", zorder=5)

    # 3. The chosen route: glowing cyan line, green start, pink end
    if path:
        xs = [graph.coords[p][0] for p in path]
        ys = [graph.coords[p][1] for p in path]
        ax.plot(xs, ys, color=CYAN, linewidth=11, alpha=.18, solid_capstyle="round", zorder=2)
        ax.plot(xs, ys, color=CYAN, linewidth=3.6, solid_capstyle="round", zorder=4)
        ax.scatter(xs[0], ys[0], s=210, color="#3ddc84", edgecolor="white", linewidth=1.8, zorder=6)
        ax.scatter(xs[-1], ys[-1], s=210, color="#ff5fa2", edgecolor="white", linewidth=1.8, zorder=6)

    ax.margins(.14)
    return _uri(fig)



def intake_chart(depts):
    """Bar chart: number of seats in each department."""
    fig, ax = _new(6, 3.4)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color=GRID, alpha=.5, linewidth=.8)
    palette = sns.blend_palette([BLUE, CYAN], n_colors=len(depts))
    sns.barplot(data=depts, x="code", y="intake", hue="code", palette=palette, legend=False, ax=ax)
    for container in ax.containers:
        ax.bar_label(container, color=INK, padding=4, fontsize=9)
    ax.set_xlabel("")
    ax.set_ylabel("Seats (intake)")
    ax.tick_params(axis="x", colors=INK, labelsize=10)
    ax.set_ylim(0, depts["intake"].max() * 1.18)
    return _uri(fig)


def placement_chart(placement):
    """Line chart: percent of students placed in each year."""
    fig, ax = _new(6, 3.4)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color=GRID, alpha=.5, linewidth=.8)
    years = placement["year"].astype(str)
    values = placement["placed_percent"].to_numpy()
    ax.fill_between(years, values, color=CYAN, alpha=.12)
    ax.plot(years, values, color=CYAN, linewidth=3, marker="o", markersize=8,
            markerfacecolor="#06102e", markeredgewidth=2.2)
    for xv, yv in zip(years, values):
        ax.annotate(f"{yv}%", (xv, yv), textcoords="offset points", xytext=(0, 12),
                    ha="center", color=INK, fontsize=9)
    ax.set_ylim(max(0, values.min() - 15), min(100, values.max() + 12))
    ax.set_ylabel("Students placed (%)")
    ax.tick_params(axis="x", colors=INK, labelsize=10)
    return _uri(fig)


def fee_chart(years, amounts):
    """Bar chart: estimated cost of each year."""
    fig, ax = _new(6, 3.2)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color=GRID, alpha=.5, linewidth=.8)
    labels = [f"Year {y}" for y in years]
    palette = sns.blend_palette([BLUE, VIOLET], n_colors=len(labels))
    sns.barplot(x=labels, y=np.asarray(amounts), hue=labels, palette=palette, legend=False, ax=ax)
    ax.set_ylabel("Cost per year (Rs.)")
    ax.tick_params(axis="x", colors=INK, labelsize=10)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v/1000:.0f}k")
    return _uri(fig)



# ---------------------------------------------------------------- Academic
def difficulty_chart(units):
    """Bar chart: difficulty (1 to 5) of each unit of a subject."""
    fig, ax = _new(6, max(2.4, 0.55 * len(units) + 1))
    palette = sns.blend_palette([CYAN, VIOLET], n_colors=len(units))
    sns.barplot(data=units, y="unit_title", x="difficulty", hue="unit_title", palette=palette,
                legend=False, ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="%d / 5", color=INK, padding=5, fontsize=9)
    ax.set_xlabel("Difficulty (1 easy, 5 hard)")
    ax.set_ylabel("")
    ax.tick_params(axis="y", colors=INK, labelsize=10)
    ax.set_xlim(0, 5.8)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    return _uri(fig)




# ---------------------------------------------------------------- Time Table
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]


def timetable_chart(df):
    """Heatmap: weekly grid of days x periods. A filled cell is a class."""
    codes = df.pivot(index="day", columns="period", values="code").reindex(DAYS)
    codes = codes.reindex(columns=range(1, 7)).fillna("")
    filled = np.where(codes.to_numpy() == "", 0, 1)
    fig, ax = _new(7, 3.4)
    ax.grid(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    cmap = sns.blend_palette(["#0b1433", BLUE], as_cmap=True)
    sns.heatmap(filled, annot=codes.to_numpy(), fmt="", cmap=cmap, cbar=False, linewidths=3,
                linecolor="#06102e", annot_kws={"color": INK, "fontsize": 9, "fontweight": "bold"},
                xticklabels=[f"P{p}" for p in range(1, 7)], yticklabels=[d[:3] for d in DAYS], ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(colors=INK, labelsize=10, length=0)
    return _uri(fig)


def exam_chart(df):
    """Bar chart: days left for each coming exam (nearest on top)."""
    df = df.sort_values("exam_days")
    fig, ax = _new(6.5, max(2.6, 0.45 * len(df) + 1))
    colors = [CYAN if d <= 7 else BLUE if d <= 20 else VIOLET for d in df["exam_days"]]
    short = ["".join(w[0] for w in s.split() if w[0].isupper()) for s in df["subject"]]
    labels = [f"{a} · {e}" for a, e in zip(short, df["exam"])]
    ax.barh(labels, df["exam_days"].to_numpy(), color=colors)
    ax.invert_yaxis()
    for i, v in enumerate(df["exam_days"].to_numpy()):
        ax.text(v + 0.6, i, f"{v} d", va="center", color=INK, fontsize=9)
    ax.set_xlabel("Days left")
    ax.tick_params(axis="y", colors=INK, labelsize=10)
    ax.set_xlim(0, df["exam_days"].max() * 1.15)
    return _uri(fig)




# ---------------------------------------------------------------- Library
def library_chart(books):
    """Stacked bars: copies on the shelf and copies issued, for each subject."""
    g = (books.groupby("subject")[["copies", "available"]].sum()
         .assign(issued=lambda d: d["copies"] - d["available"])
         .sort_values("copies", ascending=False))
    short = ["".join(w[0] for w in s.replace("-", " ").split() if w[0].isupper()) for s in g.index]
    fig, ax = _new(6.5, 3.6)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color=GRID, alpha=.5, linewidth=.8)
    ax.bar(short, g["available"].to_numpy(), color=CYAN, label="On shelf")
    ax.bar(short, g["issued"].to_numpy(), bottom=g["available"].to_numpy(), color=VIOLET, label="Issued")
    ax.set_ylabel("Copies")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.tick_params(axis="x", colors=INK, labelsize=9)
    ax.legend(frameon=False, labelcolor=INK, fontsize=9)
    return _uri(fig)

