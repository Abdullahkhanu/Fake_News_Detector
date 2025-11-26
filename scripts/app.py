from flask import Flask, request, jsonify, render_template
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import torch
import webbrowser
import threading

app = Flask(__name__, static_folder="static", template_folder="templates")

# Load Fake News Detection model
fakenews_model_path = "distilbert_model_small"
fakenews_model = DistilBertForSequenceClassification.from_pretrained(fakenews_model_path, output_attentions=True)
fakenews_tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
fakenews_model.eval()

# Load Topic Classification model
topic_model_path = "topic_model"
topic_model = DistilBertForSequenceClassification.from_pretrained(topic_model_path)
topic_tokenizer = DistilBertTokenizerFast.from_pretrained(topic_model_path)
topic_model.eval()

# Topic label mapping
topic_labels = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech"
}

@app.route('/')
def index():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    text = data.get("text", "")

    # Tokenize input
    fn_inputs = fakenews_tokenizer(text, return_tensors="pt", truncation=True, padding="max_length", max_length=128, return_attention_mask=True)
    input_ids = fn_inputs["input_ids"]
    attention_mask = fn_inputs["attention_mask"]

    # Get real attention outputs from model
    with torch.no_grad():
        fn_outputs = fakenews_model(input_ids, attention_mask=attention_mask, output_attentions=True)
        fn_probs = torch.nn.functional.softmax(fn_outputs.logits, dim=1)[0]
        fn_label_idx = torch.argmax(fn_probs).item()
        fn_confidence = float(fn_probs[fn_label_idx])

    fn_label = "Real ✅" if fn_label_idx == 1 else "Fake ❌"

    # Process attention
    all_attentions = fn_outputs.attentions  # List of [batch_size, num_heads, seq_len, seq_len]
    last_layer_attn = all_attentions[-1][0]  # Get last layer, batch idx 0
    avg_attn = last_layer_attn.mean(dim=0)   # Average over heads → [seq_len, seq_len]
    cls_attn = avg_attn[0]                   # Attention from [CLS] token to all tokens

    # Normalize attention
    cls_attn = cls_attn / cls_attn.sum()

    tokens = fakenews_tokenizer.convert_ids_to_tokens(input_ids[0])
    word_attention = []

    for token, score in zip(tokens, cls_attn.tolist()):
        if token in ["[CLS]", "[SEP]", "[PAD]"]:
            continue
        clean_token = token.replace("▁", "").replace("##", "")
        if clean_token:  # Only non-empty tokens
            word_attention.append((clean_token, round(score, 4)))

    # Topic classification
    topic_inputs = topic_tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        topic_outputs = topic_model(**topic_inputs)
        topic_probs = torch.nn.functional.softmax(topic_outputs.logits, dim=1)[0]
        topic_idx = torch.argmax(topic_probs).item()
        topic_conf = float(topic_probs[topic_idx])
    topic_name = topic_labels.get(topic_idx, f"Class {topic_idx}")

    return jsonify({
        "label": fn_label,
        "confidence": fn_confidence,
        "topic": topic_name,
        "topicConfidence": topic_conf,
        "word_attention": word_attention
    })



def open_browser():
    webbrowser.open("http://127.0.0.1:5000")

if __name__ == '__main__':
    threading.Timer(1.5, open_browser).start()
    app.run(debug=False)
