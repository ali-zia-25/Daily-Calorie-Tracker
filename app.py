"""
Calorie & Nutrition Tracker
Built with Streamlit and Groq.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

Streamlit Community Cloud:
    Add GROQ_API_KEY (and optionally GROQ_MODEL) in App -> Settings -> Secrets.
"""

import csv
import io
import json
import re
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import streamlit as st
from groq import Groq


# ---------------------------------------------------------------------
# Configuration and sample food database
# Nutrition values are approximate and depend on portion/recipe.
# Values are per serving: calories, protein, carbs, fat, fiber.
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="Calorie and Nutrition Tracker",
    page_icon="🥗",
    layout="wide",
)

DATA_FILE = Path(__file__).with_name("calorie_data.json")
CUSTOM_FOOD = "Custom food (enter details)"

FOODS = {
    "Apple": ("1 medium", 95, 0.5, 25, 0.3, 4.4),
    "Banana": ("1 medium", 105, 1.3, 27, 0.4, 3.1),
    "Boiled egg": ("1 egg", 78, 6.3, 0.6, 5.3, 0.0),
    "Roti / chapati": ("1 medium", 120, 3.5, 20, 3.0, 3.0),
    "Paratha": ("1 medium", 260, 5.0, 30, 13.0, 2.0),
    "White bread": ("1 slice", 75, 2.5, 14, 1.0, 0.8),
    "Cooked rice": ("1 cup", 205, 4.3, 45, 0.4, 0.6),
    "Chicken biryani": ("1 plate", 500, 25, 65, 16, 3),
    "Chicken curry": ("1 bowl", 300, 25, 8, 18, 2),
    "Daal (lentils)": ("1 bowl", 200, 12, 30, 4, 8),
    "Milk (whole)": ("1 glass", 150, 8, 12, 8, 0),
    "Yogurt": ("1 cup", 150, 8.5, 11, 8, 0),
    "Tea with milk and sugar": ("1 cup", 90, 2, 14, 3, 0),
    "Samosa": ("1 piece", 260, 5, 30, 14, 3),
    "Burger": ("1 burger", 450, 22, 45, 20, 3),
    "Pizza": ("1 slice", 285, 12, 36, 10, 2),
    "Orange": ("1 medium", 62, 1.2, 15.4, 0.2, 3.1),
    "Oatmeal": ("1 cup cooked", 154, 6, 27, 3, 4),
    "Almonds": ("28 g handful", 164, 6, 6, 14, 3.5),
    "Grilled chicken": ("100 g", 165, 31, 0, 3.6, 0),
    "Boiled potato": ("1 medium", 161, 4.3, 37, 0.2, 3.8),
    "Cucumber": ("1 cup", 16, 0.7, 3.6, 0.1, 0.5),
    "Mango": ("1 cup pieces", 99, 1.4, 25, 0.6, 2.6),
}


def default_data():
    return {
        "goal": 2000,
        "entries": [],
        "water": {},
        "custom_foods": {},
    }


def load_data():
    """Load existing data and add new fields without losing old entries."""
    try:
        loaded = json.loads(DATA_FILE.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            return default_data()
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return default_data()

    data = default_data()
    data.update(loaded)
    if not isinstance(data.get("entries"), list):
        data["entries"] = []
    if not isinstance(data.get("water"), dict):
        data["water"] = {}
    if not isinstance(data.get("custom_foods"), dict):
        data["custom_foods"] = {}

    # Upgrade older entries to the new structure.
    for entry in data["entries"]:
        entry.setdefault("id", uuid.uuid4().hex)
        entry.setdefault("meal", "Snack")
        entry.setdefault("protein", 0.0)
        entry.setdefault("carbs", 0.0)
        entry.setdefault("fat", 0.0)
        entry.setdefault("fiber", 0.0)
        entry.setdefault("quantity", 1.0)
        entry.setdefault("calories", 0)
        entry.setdefault("food", "Unknown food")
        entry.setdefault("date", date.today().isoformat())

    return data


def save_data(data):
    """Write safely to a temporary file, then replace the JSON file."""
    temp_file = DATA_FILE.with_suffix(".tmp")
    temp_file.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temp_file.replace(DATA_FILE)


def ask_ai(prompt):
    """Call Groq. Returns None if the key or service is unavailable."""
    try:
        api_key = st.secrets.get("GROQ_API_KEY", "")
        if not api_key:
            st.warning(
                "Groq API key not found. Add GROQ_API_KEY in "
                "Streamlit App Settings → Secrets."
            )
            return None

        client = Groq(api_key=api_key)
        model = st.secrets.get("GROQ_MODEL", "openai/gpt-oss-20b")
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a friendly general nutrition information "
                        "assistant. Be balanced, non-judgmental, and concise. "
                        "Do not prescribe diets, weight-loss plans, calorie "
                        "restriction, fasting, meal skipping, or supplements. "
                        "Do not tell users to reduce food intake. Explain that "
                        "nutrition estimates vary by recipe and portion. "
                        "For personal medical concerns, recommend speaking "
                        "with a qualified healthcare professional."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            max_completion_tokens=900,
        )
        return response.choices[0].message.content
    except Exception as error:
        st.error(f"AI service is unavailable: {error}")
        return None


def get_food_options(data):
    options = dict(FOODS)
    for food_name, details in data["custom_foods"].items():
        options[food_name] = tuple(details)
    return options


def entry_totals(entries):
    fields = ["calories", "protein", "carbs", "fat", "fiber"]
    return {
        field: sum(float(entry.get(field, 0) or 0) for entry in entries)
        for field in fields
    }


def delete_entry(entry_id):
    current = load_data()
    current["entries"] = [
        entry for entry in current["entries"] if entry["id"] != entry_id
    ]
    save_data(current)


def make_csv(entries):
    output = io.StringIO()
    columns = [
        "date", "meal", "food", "quantity", "calories",
        "protein", "carbs", "fat", "fiber",
    ]
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    for entry in entries:
        writer.writerow({key: entry.get(key, "") for key in columns})
    return output.getvalue().encode("utf-8-sig")


# ---------------------------------------------------------------------
# Load app data and sidebar
# ---------------------------------------------------------------------

data = load_data()
today_pk = datetime.now(timezone(timedelta(hours=5))).date()

st.title("🥗 AI Calorie & Nutrition Tracker")
st.caption(
    "Track meals, nutrition estimates, water intake, and food history. "
    "Food values are approximate, not medical measurements."
)

with st.sidebar:
    st.header("⚙️ Settings")
    selected_day = st.date_input("Select day", value=today_pk)
    day = selected_day.isoformat()

    st.number_input(
        "Daily calorie reference (kcal)",
        min_value=0,
        max_value=6000,
        step=50,
        key="daily_goal_widget",
        value=int(data.get("goal", 2000)),
        help=(
            "This is a personal tracking reference, not a recommended intake. "
            "Needs vary by age, growth, activity, and health."
        ),
    )
    if st.session_state.daily_goal_widget != data.get("goal", 2000):
        data["goal"] = int(st.session_state.daily_goal_widget)
        save_data(data)

    st.divider()
    st.subheader("💾 Backup and restore")
    st.download_button(
        "Download JSON backup",
        data=json.dumps(data, indent=2, ensure_ascii=False),
        file_name="calorie_data_backup.json",
        mime="application/json",
        use_container_width=True,
    )

    backup_file = st.file_uploader("Restore JSON backup", type=["json"])
    if backup_file and st.button("Restore backup", use_container_width=True):
        try:
            restored = json.load(backup_file)
            required = {"entries", "goal"}
            if not isinstance(restored, dict) or not required.issubset(restored):
                raise ValueError("Missing required backup fields.")
            if not isinstance(restored["entries"], list):
                raise ValueError("Entries must be a list.")
            restored.setdefault("water", {})
            restored.setdefault("custom_foods", {})
            save_data(restored)
            st.success("Backup restored.")
            st.rerun()
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            st.error(f"Invalid backup file: {error}")


# ---------------------------------------------------------------------
# Main navigation
# ---------------------------------------------------------------------

tab_add, tab_dashboard, tab_history, tab_foods, tab_ai = st.tabs(
    ["➕ Add meal", "📊 Dashboard", "📅 History & reports", "🍎 Food library", "🤖 AI assistant"]
)

# ---------------------------------------------------------------------
# Add meal
# ---------------------------------------------------------------------

with tab_add:
    st.subheader("Add food to your diary")

    food_options = get_food_options(data)
    selected_food = st.selectbox(
        "Search or select food",
        options=list(food_options.keys()) + [CUSTOM_FOOD],
    )

    if selected_food == CUSTOM_FOOD:
        food_name = st.text_input("Food name", placeholder="e.g. Homemade chicken sandwich")
        serving_text = st.text_input("Serving size", value="1 serving")
        col1, col2 = st.columns(2)
        with col1:
            calories_per = st.number_input("Calories per serving", 0, 3000, 100, 5)
            protein_per = st.number_input("Protein (g)", 0.0, 300.0, 0.0, 0.5)
            carbs_per = st.number_input("Carbs (g)", 0.0, 500.0, 0.0, 0.5)
        with col2:
            fat_per = st.number_input("Fat (g)", 0.0, 300.0, 0.0, 0.5)
            fiber_per = st.number_input("Fiber (g)", 0.0, 150.0, 0.0, 0.5)
    else:
        food_name = selected_food
        details = food_options[selected_food]
        serving_text, calories_per, protein_per, carbs_per, fat_per, fiber_per = details
        st.info(
            f"One serving ({serving_text}) is approximately "
            f"{calories_per} kcal."
        )

    col_a, col_b = st.columns(2)
    with col_a:
        quantity = st.number_input(
            "Number of servings", min_value=0.25, max_value=20.0,
            value=1.0, step=0.25,
        )
        meal_type = st.selectbox(
            "Meal category",
            ["Breakfast", "Lunch", "Dinner", "Snack"],
        )
    with col_b:
        st.write("**Estimated nutrition for this entry**")
        st.write(f"Calories: **{round(calories_per * quantity)} kcal**")
        st.write(f"Protein: **{protein_per * quantity:.1f} g**")
        st.write(f"Carbs: **{carbs_per * quantity:.1f} g**")
        st.write(f"Fat: **{fat_per * quantity:.1f} g**")
        st.write(f"Fiber: **{fiber_per * quantity:.1f} g**")

    if st.button("➕ Add meal", type="primary", use_container_width=True):
        if not str(food_name).strip():
            st.error("Please enter a food name.")
        elif calories_per <= 0:
            st.error("Please enter a calorie value greater than zero.")
        else:
            new_entry = {
                "id": uuid.uuid4().hex,
                "date": day,
                "meal": meal_type,
                "food": str(food_name).strip(),
                "serving_size": str(serving_text),
                "quantity": float(quantity),
                "calories": round(float(calories_per) * quantity),
                "protein": round(float(protein_per) * quantity, 2),
                "carbs": round(float(carbs_per) * quantity, 2),
                "fat": round(float(fat_per) * quantity, 2),
                "fiber": round(float(fiber_per) * quantity, 2),
            }
            data["entries"].append(new_entry)
            save_data(data)
            st.success(f"{food_name} added to {meal_type}.")
            st.rerun()

    st.divider()
    st.subheader("💧 Water tracker")
    current_water = float(data["water"].get(day, 0))
    water_col1, water_col2 = st.columns([2, 1])
    with water_col1:
        new_water = st.number_input(
            "Water consumed today (ml)",
            min_value=0,
            max_value=10000,
            value=int(current_water),
            step=250,
            key=f"water_{day}",
        )
    with water_col2:
        st.write("")
        st.write("")
        if st.button("Save water intake", use_container_width=True):
            data["water"][day] = int(new_water)
            save_data(data)
            st.success("Water intake saved.")
            st.rerun()


# ---------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------

with tab_dashboard:
    daily_entries = [e for e in data["entries"] if e.get("date") == day]
    totals = entry_totals(daily_entries)
    reference_goal = int(data.get("goal", 2000))

    st.subheader(f"Daily dashboard — {selected_day.strftime('%d %b %Y')}")
    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Food energy", f"{totals['calories']:.0f} kcal")
    metric2.metric("Meals recorded", len(daily_entries))
    metric3.metric("Water recorded", f"{data['water'].get(day, 0)} ml")

    if reference_goal > 0:
        st.write("Calorie reference progress")
        st.progress(min(totals["calories"] / reference_goal, 1.0))
        st.caption(
            f"{totals['calories']:.0f} of {reference_goal} kcal reference. "
            "This progress display is for tracking only."
        )

    st.markdown("#### Nutrition summary")
    macro_cols = st.columns(4)
    macro_cols[0].metric("Protein", f"{totals['protein']:.1f} g")
    macro_cols[1].metric("Carbohydrates", f"{totals['carbs']:.1f} g")
    macro_cols[2].metric("Fat", f"{totals['fat']:.1f} g")
    macro_cols[3].metric("Fiber", f"{totals['fiber']:.1f} g")

    if daily_entries:
        st.markdown("#### Meals today")
        daily_df = pd.DataFrame(daily_entries)
        meal_summary = (
            daily_df.groupby("meal", as_index=False)["calories"]
            .sum()
            .sort_values("calories", ascending=False)
        )
        st.bar_chart(meal_summary.set_index("meal"))
        for meal in ["Breakfast", "Lunch", "Dinner", "Snack"]:
            meal_entries = [e for e in daily_entries if e.get("meal") == meal]
            if meal_entries:
                with st.expander(f"{meal} ({sum(e['calories'] for e in meal_entries)} kcal)"):
                    for entry in meal_entries:
                        st.write(
                            f"• {entry['food']} × {entry['quantity']:g} "
                            f"— {entry['calories']} kcal"
                        )
    else:
        st.info("No meals recorded for this date yet.")


# ---------------------------------------------------------------------
# History, search, edit and reports
# ---------------------------------------------------------------------

with tab_history:
    st.subheader("Food history")
    search_text = st.text_input("Search food history", placeholder="Type a food name")
    meal_filter = st.selectbox(
        "Filter by meal",
        ["All meals", "Breakfast", "Lunch", "Dinner", "Snack"],
    )

    filtered_entries = [
        e for e in data["entries"]
        if (not search_text or search_text.lower() in e.get("food", "").lower())
        and (meal_filter == "All meals" or e.get("meal") == meal_filter)
    ]
    filtered_entries.sort(
        key=lambda item: (item.get("date", ""), item.get("food", "")),
        reverse=True,
    )

    if filtered_entries:
        history_df = pd.DataFrame(filtered_entries)
        visible_columns = [
            "date", "meal", "food", "quantity", "calories",
            "protein", "carbs", "fat", "fiber",
        ]
        st.dataframe(
            history_df[visible_columns],
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "⬇️ Export filtered history to CSV",
            data=make_csv(filtered_entries),
            file_name="calorie_history.csv",
            mime="text/csv",
        )
    else:
        st.info("No matching food entries.")

    st.divider()
    st.markdown("#### Edit or delete an entry")
    if data["entries"]:
        entry_labels = {
            f"{e.get('date')} | {e.get('meal', 'Snack')} | "
            f"{e.get('food')} | {e.get('calories')} kcal": e["id"]
            for e in data["entries"]
        }
        selected_label = st.selectbox("Choose an entry", list(entry_labels.keys()))
        selected_id = entry_labels[selected_label]
        selected_entry = next(
            e for e in data["entries"] if e["id"] == selected_id
        )

        with st.form("edit_entry_form"):
            edit_food = st.text_input("Food name", selected_entry.get("food", ""))
            edit_meal = st.selectbox(
                "Meal",
                ["Breakfast", "Lunch", "Dinner", "Snack"],
                index=["Breakfast", "Lunch", "Dinner", "Snack"].index(
                    selected_entry.get("meal", "Snack")
                    if selected_entry.get("meal", "Snack") in
                    ["Breakfast", "Lunch", "Dinner", "Snack"] else "Snack"
                ),
            )
            edit_date = st.date_input(
                "Entry date",
                value=date.fromisoformat(selected_entry.get("date", date.today().isoformat())),
            )
            edit_quantity = st.number_input(
                "Servings", min_value=0.25, max_value=20.0,
                value=float(selected_entry.get("quantity", 1.0)), step=0.25,
            )
            edit_calories = st.number_input(
                "Total calories", min_value=0, max_value=6000,
                value=int(selected_entry.get("calories", 0)),
            )
            edit_protein = st.number_input(
                "Protein (g)", min_value=0.0, max_value=1000.0,
                value=float(selected_entry.get("protein", 0)), step=0.5,
            )
            edit_carbs = st.number_input(
                "Carbs (g)", min_value=0.0, max_value=1000.0,
                value=float(selected_entry.get("carbs", 0)), step=0.5,
            )
            edit_fat = st.number_input(
                "Fat (g)", min_value=0.0, max_value=1000.0,
                value=float(selected_entry.get("fat", 0)), step=0.5,
            )
            edit_fiber = st.number_input(
                "Fiber (g)", min_value=0.0, max_value=500.0,
                value=float(selected_entry.get("fiber", 0)), step=0.5,
            )
            save_edit = st.form_submit_button("Save changes")
        if save_edit:
            for entry in data["entries"]:
                if entry["id"] == selected_id:
                    entry.update({
                        "food": edit_food.strip(),
                        "meal": edit_meal,
                        "date": edit_date.isoformat(),
                        "quantity": float(edit_quantity),
                        "calories": int(edit_calories),
                        "protein": float(edit_protein),
                        "carbs": float(edit_carbs),
                        "fat": float(edit_fat),
                        "fiber": float(edit_fiber),
                    })
                    break
            save_data(data)
            st.success("Entry updated.")
            st.rerun()

        if st.button("🗑️ Delete selected entry"):
            delete_entry(selected_id)
            st.success("Entry deleted.")
            st.rerun()
    else:
        st.caption("Add a meal first to edit or delete entries.")

    st.divider()
    st.markdown("#### Weekly report")
    week_start = selected_day - timedelta(days=selected_day.weekday())
    week_dates = [week_start + timedelta(days=i) for i in range(7)]
    weekly_rows = []
    for current_date in week_dates:
        current_iso = current_date.isoformat()
        day_entries = [e for e in data["entries"] if e.get("date") == current_iso]
        weekly_rows.append({
            "Date": current_date.strftime("%a %d"),
            "Calories": sum(int(e.get("calories", 0)) for e in day_entries),
            "Meals": len(day_entries),
        })
    weekly_df = pd.DataFrame(weekly_rows).set_index("Date")
    st.bar_chart(weekly_df["Calories"])
    st.dataframe(weekly_df, use_container_width=True)

    all_entries = data["entries"]
    if all_entries:
        monthly_df = pd.DataFrame(all_entries)
        monthly_df["month"] = monthly_df["date"].str.slice(0, 7)
        monthly_summary = (
            monthly_df.groupby("month", as_index=False)["calories"]
            .sum()
            .sort_values("month")
        )
        st.markdown("#### Monthly calorie totals")
        st.line_chart(monthly_summary.set_index("month"))


# ---------------------------------------------------------------------
# Custom food library
# ---------------------------------------------------------------------

with tab_foods:
    st.subheader("Your custom food library")
    st.write(
        "Save foods you eat often. Enter nutrition values from a food label "
        "or a reliable nutrition source when available."
    )

    with st.form("custom_food_form"):
        custom_name = st.text_input("Food name", placeholder="e.g. Homemade lentil soup")
        custom_serving = st.text_input("Serving size", value="1 serving")
        f1, f2, f3 = st.columns(3)
        with f1:
            custom_cal = st.number_input("Calories", 0, 3000, 150, 5)
        with f2:
            custom_protein = st.number_input("Protein (g)", 0.0, 300.0, 5.0, 0.5)
        with f3:
            custom_carbs = st.number_input("Carbs (g)", 0.0, 500.0, 20.0, 0.5)
        f4, f5 = st.columns(2)
        with f4:
            custom_fat = st.number_input("Fat (g)", 0.0, 300.0, 5.0, 0.5)
        with f5:
            custom_fiber = st.number_input("Fiber (g)", 0.0, 150.0, 2.0, 0.5)

        save_custom = st.form_submit_button("Save food to library")
    if save_custom:
        if not custom_name.strip():
            st.error("Please enter a food name.")
        else:
            data["custom_foods"][custom_name.strip()] = [
                custom_serving,
                int(custom_cal),
                float(custom_protein),
                float(custom_carbs),
                float(custom_fat),
                float(custom_fiber),
            ]
            save_data(data)
            st.success(f"{custom_name} saved in your food library.")
            st.rerun()

    if data["custom_foods"]:
        st.markdown("#### Saved foods")
        for saved_name, saved_values in list(data["custom_foods"].items()):
            row1, row2 = st.columns([5, 1])
            row1.write(
                f"**{saved_name}** — {saved_values[1]} kcal per {saved_values[0]}"
            )
            if row2.button("Remove", key=f"remove_{saved_name}"):
                del data["custom_foods"][saved_name]
                save_data(data)
                st.rerun()
    else:
        st.info("You have not saved any custom foods yet.")


# ---------------------------------------------------------------------
# AI nutrition assistant
# ---------------------------------------------------------------------

with tab_ai:
    st.subheader("🤖 AI Nutrition Assistant")
    st.write(
        "Ask general questions about food, nutrition labels, balanced meals, "
        "or how to understand nutrition information."
    )
    question = st.text_area(
        "Your question",
        placeholder="Example: What nutrients are commonly found in lentils?",
        height=100,
    )
    if st.button("Ask AI", type="primary", disabled=not question.strip()):
        with st.spinner("Getting an answer..."):
            ai_answer = ask_ai(question.strip())
        if ai_answer:
            st.markdown(ai_answer)

    st.divider()
    current_day_entries = [e for e in data["entries"] if e.get("date") == day]
    if current_day_entries and st.button("Get a balanced summary of today's food"):
        food_list = ", ".join(
            f"{e.get('meal', 'Meal')}: {e.get('food')} "
            f"(about {e.get('calories', 0)} kcal)"
            for e in current_day_entries
        )
        prompt = (
            f"Here is a food diary for one day: {food_list}. "
            "Give a brief, kind, non-judgmental description of the variety "
            "of foods and nutrients represented. Mention that entries are "
            "estimates. Do not judge the amount eaten, recommend calorie "
            "restriction, or suggest skipping meals."
        )
        with st.spinner("Reviewing today's food diary..."):
            summary = ask_ai(prompt)
        if summary:
            st.markdown(summary)


st.divider()
st.caption(
    "Nutrition and calorie values are estimates and can vary by brand, "
    "recipe, and serving size. This app is for general tracking and education, "
    "not medical advice or a substitute for individualized care."
)
