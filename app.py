import matplotlib.pyplot as plt
import os
from flask import Flask, render_template, request
from transformers import pipeline

app = Flask(__name__)

# AI Sentiment Model Load
classifier = pipeline("sentiment-analysis")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    review = request.form['text']

    result = classifier(review)[0]

    sentiment = result['label']
    score = round(result['score'] * 100, 2)

    # Chart
    plt.figure(figsize=(4,4))
    plt.bar(["Sentiment"], [score])
    plt.ylim(0, 100)
    plt.title("Sentiment Confidence Score")
    plt.ylabel("Score (%)")

    if not os.path.exists("static"):
        os.makedirs("static")

    plt.savefig("static/chart.png")
    plt.close()

    return render_template(
        'result.html',
        review=review,
        sentiment=sentiment,
        score=score
    )

if __name__ == '__main__':
    app.run(debug=True)