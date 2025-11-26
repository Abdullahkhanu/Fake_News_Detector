📰 Real-Time Fake News & Topic Classification Web App

DistilBERT-based web application that detects fake vs real news and classifies the topic of the text (World, Business, Sports, Sci/Tech) in real time.
________________________________________________________________________________________________________________
🔍 Overview

This project implements a lightweight, fully local fake news and topic classification system built around DistilBERT. The app:

Takes user input (typed or voice)

Predicts whether the news is Real or Fake

Predicts the topic of the news

Shows confidence scores and attention-based highlights for explainability

Logs predictions in a downloadable CSV for analysis

The entire pipeline is optimized to run on an 8 GB RAM machine without any cloud dependency.

________________________________________________________________________________________________________________
✨ Main Features

🧠 Dual Models

DistilBERT fake news classifier (binary)

DistilBERT topic classifier (World, Business, Sports, Sci/Tech)

📊 Visual Feedback

Confidence bars / donut chart for topic confidence

Attention-based word highlighting to show which tokens influenced the decision

🎙️ Voice Input

Voice-to-text via Web Speech API for hands-free usage

🧾 Prediction History + CSV Export

Session-based log of all predictions

One-click CSV download for further analysis

🔐 Local-Only & Privacy-Friendly

All processing on localhost

No external APIs, no data stored long-term

________________________________________________________________________________________________________________
📚 Datasets

Fake News Detection:

Kaggle Fake News dataset (news articles labelled as real or fake).

Topic Classification:

Manually cleaned and downsampled dataset (~300 samples, balanced) across 4 topics:

World

Sports

Business

Sci/Tech

Both datasets were heavily cleaned and tokenized for DistilBERT with a max sequence length of 128 tokens to respect hardware limits.
________________________________________________________________________________________________________________

🛠 Tech Stack

Backend: Python, Flask, PyTorch, Hugging Face Transformers (DistilBERT)

Frontend: HTML, CSS, JavaScript, Chart.js

Extras: Web Speech API (voice input), CSV logging