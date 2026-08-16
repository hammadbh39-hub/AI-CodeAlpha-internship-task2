import tkinter as tk
from tkinter import ttk

import pandas as pd 

import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import string
from datetime import datetime

nltk.download("punkt")
nltk.download("stopwords")

nltk.download("punkt_tab")


df=pd.read_csv("faq.csv")
print(df)


def preprocess(text):
    text=text.lower()
    words=word_tokenize(text)
    words=[word for word in words if word not in string.punctuation]
    stop_words=set(stopwords.words("english"))
    words=[word for word in words if word not in stop_words]
    return " ".join(words)
question="What are the best ways to reflect on monthly progress?" 
print(preprocess(question))   

df["Processed_Question"]=df["Question"].apply(preprocess)
print(df[["Question","Processed_Question"]].head())

#for object
vectorizer=TfidfVectorizer()
#fit_transform
tfidf_matrix=vectorizer.fit_transform(df["Processed_Question"]) 
print(vectorizer.get_feature_names_out())

#for see number
print(tfidf_matrix.toarray())
 

   
root=tk.Tk()
root.title("FAQ Chatbot")
root.geometry("800x600")
root.configure(bg="#2C3E50")

heading=tk.Label(
    root,
    text="FAQ Chatbot",
    font=("Arial",22,"bold"),
    bg="#F0F8FF"
)
heading.pack(pady=10)

chat_area=tk.Text(
    root,
    width=80,
    height=20,
    font=("Arial",12),
    state="disabled",
    wrap="word"
)
chat_area.pack(pady=10)

chat_area.tag_config(
    "you",
    foreground="blue",
    font=("Arial",12,"bold")
)
chat_area.tag_config(
    "bot",
    foreground="green",
    font=("Arial",12,"bold")
)
chat_area.tag_config(
    "message",
    foreground="black",
    font=("Arial",12,"bold")
)

scroll=tk.Scrollbar(root)
scroll.pack(side="right",fill="y")
chat_area.config(yscrollcommand=scroll.set)
scroll.config(command=chat_area.yview)

question_entry=tk.Entry(
    root,
    width=70,
    font=("Arial",13)
)
question_entry.pack(pady=10)
# answer_entry=tk.Entry(
#     root,
#     width=90,
#     font=("Arial",13)
# )
# answer_entry.pack(pady=10)


def add_message(sender,message):
    current_time=datetime.now().strftime("%H,%M,%S")
    chat_area.config(state="normal")
    if sender=="You":
        chat_area.insert(tk.END,
                         f"You [{current_time}]:","you")
    else:
        chat_area.insert(tk.END,
                         f"Bot [{current_time}]:","bot")
    chat_area.insert(
        tk.END,
        message+"\n\n", "message"
    )
    chat_area.config(state="disabled")
    chat_area.see(tk.END)

def ask_question():
    user_question=question_entry.get()
    add_message("You",user_question)
    processed_user=preprocess(user_question)
    user_vector=vectorizer.transform([processed_user])
    similarity=cosine_similarity(
        user_vector,
        tfidf_matrix
    )
    best_match=similarity.argmax()
    if similarity.max()<0.90:
        answer=("Sorry, I don't understand your question.")
    else:
        answer=(df.iloc[best_match]["Answer"])
    add_message("Bot",answer)
    question_entry.delete(0,tk.END)

button_frame=tk.Frame(root,
                      bg="#2C3E50"
                      )
button_frame.pack(pady=10)
    
ask_button=tk.Button(
    button_frame,
    text="Ask",
    bg="#34DB58",
    fg="white",
    command=ask_question,
    font=("Arial",12)
)
ask_button.grid(row=0,column=0,padx=10)

def clear_chat():
    chat_area.config(state="normal")
    chat_area.delete(1.0,tk.END)
    chat_area.config(state="disabled")
    
clear_button=tk.Button(
    button_frame,
    text="Clear Chat",
    bg="#D8DB34",
    fg="white",
    command=clear_chat
)
clear_button.grid(row=0,column=1,padx=10)

exit_button=tk.Button(
    button_frame,
    text="Exit",
    bg="red",
    fg="white",
    command=root.destroy
)
exit_button.grid(row=0,column=2,padx=10)


root.mainloop()

