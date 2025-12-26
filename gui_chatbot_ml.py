# -*- coding: utf-8 -*-

import tkinter as tk
from tkinter import scrolledtext
import json
import random
import pickle
import re

# ---------------- LOAD MODEL & DATA ---------------- #

model = pickle.load(open("chatbot_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

with open("intents.json", encoding="utf-8") as f:
    data = json.load(f)

# ---------------- CHATBOT LOGIC ---------------- #

def get_response(user_text):
    user_text = user_text.lower().strip()

    # 🔢 Extract numbers from input
    numbers = list(map(int, re.findall(r'\d+', user_text)))

    # ➕ ADDITION
    if "add" in user_text or "sum" in user_text or "plus" in user_text:
        if len(numbers) >= 2:
            return f"The sum is {sum(numbers)}"
        return "Please enter at least two numbers to add."

    # ➖ SUBTRACTION
    if "subtract" in user_text or "minus" in user_text:
        if len(numbers) >= 2:
            result = numbers[0]
            for n in numbers[1:]:
                result -= n
            return f"The result is {result}"
        return "Please enter at least two numbers to subtract."

    # ✖ MULTIPLICATION
    if "multiply" in user_text or "times" in user_text:
        if len(numbers) >= 2:
            result = 1
            for n in numbers:
                result *= n
            return f"The product is {result}"
        return "Please enter at least two numbers to multiply."

    # ➗ DIVISION
    if "divide" in user_text:
        if len(numbers) >= 2:
            result = numbers[0]
            for n in numbers[1:]:
                if n == 0:
                    return "Division by zero is not allowed."
                result /= n
            return f"The result is {result}"
        return "Please enter at least two numbers to divide."

    # 🔢 ONLY NUMBERS (default → addition)
    if len(numbers) >= 2:
        return f"The sum is {sum(numbers)}"

    # 🤖 ML fallback (greeting, help, bye)
    X = vectorizer.transform([user_text])
    tag = model.predict(X)[0]

    for intent in data["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])

    return "I did not understand that."

# ---------------- GUI ---------------- #

root = tk.Tk()
root.title("Math Chatbot")
root.geometry("500x600")

chat_area = scrolledtext.ScrolledText(
    root, wrap=tk.WORD, font=("Arial", 12)
)
chat_area.config(state="disabled")
chat_area.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

entry = tk.Entry(root, font=("Arial", 14))
entry.pack(padx=10, pady=10, fill=tk.X)

def send_message():
    user = entry.get()
    if user.strip():
        chat_area.config(state="normal")
        chat_area.insert(tk.END, f"You: {user}\n")
        response = get_response(user)
        chat_area.insert(tk.END, f"Chatbot: {response}\n\n")
        chat_area.config(state="disabled")
        chat_area.yview(tk.END)
    entry.delete(0, tk.END)

send_btn = tk.Button(
    root, text="Send", command=send_message, font=("Arial", 12)
)
send_btn.pack(pady=5)

root.mainloop()
