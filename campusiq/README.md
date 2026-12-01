# CampusIQ – AI Power Smart Campus Assistant

A black and blue glowing Flask website that answers common campus questions in one place:
study help, time table and exams, library, campus navigation, events and college information.
Every feature page has Python logic behind it. You type an input on the page and the output
appears on the same page.

Made by Satyanarayan, B.Tech CSE, GITAM Bhubaneswar.

## How to run

    pip install -r requirements.txt
    python app.py

Then open http://127.0.0.1:5000 in the browser (use Ctrl+F5 after a change).
Do not open the HTML files with Live Server. Flask must be running.

## Pages and the Python logic behind them

| Page | Route | Python logic |
|---|---|---|
| Home | / | Feature cards, About section |
| Study Help | /study | Pandas filter, NumPy cosine-similarity answers, NumPy study planner, Seaborn chart |
| Academic Queries | /academic | Pandas groupby, NumPy difficulty levels and assignment status, Seaborn chart |
| Time Table and Exams | /timetable | Pandas filter, today / now / next class, exam countdown with NumPy, Seaborn heatmap |
| Library | /library | Pandas book search, open / closed now, NumPy late fine, Matplotlib chart |
| Campus Navigation | /navigation | Dijkstra shortest path, NumPy distances and directions, Matplotlib map |
| Events and Notices | /events | Pandas filtering and dates, NumPy counts, Seaborn chart |
| College Info | /college | Pandas tables, FAQ search, NumPy fee growth, Seaborn charts |
| General Assistance | /assistant | Ask box using the chatbot, notices of the week, FAQ list |
| Chat | /chat | Rule-based chatbot with NumPy search (see below) |
| Contact | /contact | Form check, message saved to data/messages.csv with Pandas |

## The chatbot (logic/chatbot.py)

It is a rule + search bot, not a generative AI model. For every question it decides
which part should answer:

1. greeting / help
2. library, time table, exams, assignments (Pandas tables)
3. campus navigation (Dijkstra)
4. events and notices
5. college numbers (departments, placement)
6. study and college FAQ (NumPy cosine similarity in logic/retrieval.py)

Later, logic/retrieval.py can be replaced with a real ML model. The rest of the site will keep working.

## Folder structure

    app.py              routes (one function per page)
    logic/              chatbot, retrieval, graph (Dijkstra), planner, charts
    data/               all information as CSV files (sample data)
    templates/          HTML pages (Jinja)
    static/css/         base.css and app.css (pure CSS, no JavaScript)
    requirements.txt    Flask, Pandas, NumPy, Matplotlib, Seaborn

## Using real college data

All information is in data/*.csv and is sample data. Open a CSV file and replace the rows
with your college's real data. Dates in events, assignments and exams are stored as
"days from today", so they never go stale.

Messages from the Contact page are saved in data/messages.csv (created automatically).