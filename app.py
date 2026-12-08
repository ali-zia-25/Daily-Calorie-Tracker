"""AI Calorie Tracker - Streamlit + Groq"""
import json
import re
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import streamlit as st
from groq import Groq

DATA_FILE = Path(__file__).with_name("calorie_data.json")
CUSTOM = "Other (type my own)"
# name: (serving size, estimated calories per serving)
FOODS = {
    "Apple": ("1 medium", 95), "Banana": ("1 medium", 105),
    "Boiled egg": ("1 egg", 78), "Roti / chapati": ("1 medium", 120),
    "Paratha": ("1 medium", 260), "White bread": ("1 slice", 75),
    "Cooked rice": ("1 cup", 205), "Chicken biryani": ("1 plate", 500),
    "Chicken curry": ("1 bowl", 300), "Daal (lentils)": ("1 bowl", 200),
    "Milk (whole)": ("1 glass", 150), "Yogurt": ("1 cup", 150),
    "Tea with milk and sugar": ("1 cup", 90), "Samosa": ("1 piece", 260),
    "Burger": ("1 burger", 450), "Pizza": ("1 slice", 285),
}


def load_data():
    try:
        return json.loads(DATA_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"goal": 2000, "entries": []}


def save_data(data):
    DATA_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def ask_ai(prompt):
    """Send a prompt to Groq. Returns None if it fails."""
    try:
        client = Groq(api_key=st.secrets["GROQ_API_KEY"])
        model = st.secrets.get("GROQ_MODEL", "openai/gpt-oss-20b")
        reply = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=1024,
        )
        return reply.choices[0].message.content
    except Exception as error:
        st.error(f"AI is not available: {error}")
        return None


def delete_entry(entry_id):
    data = load_data()
    data["entries"] = [e for e in data["entries"] if e["id"] != entry_id]
    save_data(data)


st.set_page_config(page_title="Calorie Tracker", page_icon="🥗")
st.title("🥗 AI Calorie Tracker")
data = load_data()

with st.sidebar:
    today_pk = datetime.now(timezone(timedelta(hours=5))).date()  # Pakistan time
    day = st.date_input("Day", value=today_pk).isoformat()
    goal = st.number_input("Daily calorie goal (kcal)", 1200, 6000,
                           int(data["goal"]), 50)
    if goal != data["goal"]:
        data["goal"] = goal
        save_data(data)

    st.header("Backup")
    st.download_button("Download my data", json.dumps(data), "calorie_data.json")
    backup = st.file_uploader("Restore from backup", type="json")
    if backup and st.button("Restore"):
        try:
            restored = json.load(backup)
            int(restored["goal"])
            for e in restored["entries"]:
                e["id"], e["date"], e["food"], e["quantity"], e["calories"]
            save_data(restored)
            st.rerun()
        except (ValueError, KeyError, TypeError):
            st.error("This is not a valid backup file.")

# ---------- Add food ----------
st.subheader("Add food")
choice = st.selectbox("Food (type to search)", list(FOODS) + [CUSTOM])
if choice == CUSTOM:
    name = st.text_input("Food name").strip()
    if st.button("Estimate calories with AI", disabled=not name):
        answer = ask_ai(f"Estimate the calories in one typical serving of "
                        f"'{name}'. Reply with one whole number only.")
        number = re.search(r"\d+", (answer or "").replace(",", ""))
        if number:
            st.session_state.custom_kcal = min(int(number.group()), 3000)
        elif answer is not None:
            st.warning("AI gave no number. Please enter it yourself.")
    st.session_state.setdefault("custom_kcal", 100)
    per_serving = st.number_input("Calories per serving", 0, 3000, key="custom_kcal")
else:
    name = choice
    serving, per_serving = FOODS[choice]
    st.caption(f"{serving} is about {per_serving} kcal")

quantity = st.number_input("Number of servings", 0.25, 20.0, 1.0, 0.25)
calories = round(per_serving * quantity)
st.write(f"This adds **{calories} kcal**")

if st.button("Add food", type="primary"):
    if not name or calories <= 0:
        st.error("Enter a food name and calories above 0.")
    else:
        data["entries"].append({"id": uuid.uuid4().hex, "date": day, "food": name,
                                "quantity": quantity, "calories": calories})
        save_data(data)
        st.success("Food added.")

# ---------- Dashboard ----------
today = [e for e in data["entries"] if e["date"] == day]
total = sum(e["calories"] for e in today)
remaining = goal - total

st.subheader("Daily dashboard")
c1, c2, c3 = st.columns(3)
c1.metric("Consumed", f"{total} kcal", border=True)
c2.metric("Remaining" if remaining >= 0 else "Over goal",
          f"{abs(remaining)} kcal", border=True)
c3.metric("Goal", f"{goal} kcal", border=True)
st.progress(min(total / goal, 1.0))

# ---------- History ----------
st.subheader("Food history")
if not today:
    st.info("No food added for this day yet.")
for e in today:
    a, b, c, d = st.columns([4, 2, 2, 2])
    a.text(e["food"])
    b.text(f"x {e['quantity']:g}")
    c.text(f"{e['calories']} kcal")
    d.button("Delete", key=e["id"], on_click=delete_entry, args=(e["id"],))

# ---------- AI advice ----------
if today and st.button("Get AI feedback on my day"):
    foods = ", ".join(f"{e['food']} x{e['quantity']:g}" for e in today)
    advice = ask_ai(f"I ate: {foods}. Total {total} kcal, goal {goal} kcal. "
                    "Give 3 short, kind tips on food balance. "
                    "Never suggest skipping meals or eating very little.")
    if advice:
        st.markdown(advice)

st.caption("Calories and AI tips are estimates, not medical advice.")
