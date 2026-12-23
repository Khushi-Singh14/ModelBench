
from flask import Flask, render_template, request
import requests
import time
import sqlite3
import json
import os

app = Flask(__name__)

OLLAMA_URL = "http://localhost:11434/api/generate"
DATABASE = "database/modelbench.db"

# Evaluation criteria for each use case
USE_CASES = {
    "customer_support": {
        "name": "Customer Support",
        "criteria": {
            "relevance": "Does the response address the customer's issue?",
            "accuracy": "Is the information accurate and reliable?",
            "helpfulness": "Is the response clear and helpful?",
            "resolution": "Does it provide a useful solution or next step?"
        }
    },

    "document_qa": {
        "name": "Document Question Answering",
        "criteria": {
            "relevance": "Does the answer address the question?",
            "accuracy": "Is the information factually correct?",
            "completeness": "Does the answer cover the important information?",
            "groundedness": "Is the answer supported by the provided document?"
        }
    }
}


# Initialize database
def init_db():

    os.makedirs("database", exist_ok=True)

    conn = sqlite3.connect(DATABASE)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS evaluations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model TEXT NOT NULL,
            prompt TEXT NOT NULL,
            response TEXT NOT NULL,
            rating INTEGER NOT NULL,
            feedback TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()


# Generate model response
def generate_response(model, prompt):

    start_time = time.time()

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": model,
            "prompt": prompt,
            "stream": False
        },
        timeout=180
    )

    response.raise_for_status()

    result = response.json()

    answer = result["response"]

    elapsed_time = round(time.time() - start_time, 2)

    return {
        "model": model,
        "answer": answer,
        "time": elapsed_time,
        "word_count": len(answer.split())
    }


# AI evaluation
def evaluate_response(prompt, answer, use_case, context=""):

    selected_case = USE_CASES[use_case]

    criteria = selected_case["criteria"]

    criteria_text = "\n".join(
        f"{key}: {description}"
        for key, description in criteria.items()
    )

    evaluation_prompt = f"""
    You are an AI evaluator assessing an LLM response.

    Evaluation Use Case:
    {selected_case["name"]}

    Original Question:
    {prompt}

    Reference Document or Context:
    {context if context else "No additional context provided."}

    AI Generated Response:
    {answer}

    Evaluate the response using these criteria:

    {criteria_text}

    Give each criterion an integer score between 1 and 10.

    Important:
    - Judge the response based on the selected use case.
    - Do not reward irrelevant or unsupported information.
    - For groundedness, check whether claims are supported
      by the provided context.
    - If no context is provided, do not assume that the
      response is grounded in a document.
    - Do not invent facts.

    Return ONLY valid JSON in this format:

    {{
        {", ".join(f'"{key}": 8' for key in criteria)}
    }}

    Do not include explanations or markdown.
    """

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": "llama3.2",
            "prompt": evaluation_prompt,
            "stream": False,
            "format": "json"
        },
        timeout=180
    )

    response.raise_for_status()

    scores = json.loads(response.json()["response"])

    validated_scores = {}

    for criterion in criteria:

        value = scores.get(criterion)

        if type(value) is not int or not 1 <= value <= 10:
            raise ValueError(
                f"Invalid score received for {criterion}"
            )

        validated_scores[criterion] = value

    overall_score = round(
        sum(validated_scores.values()) / len(validated_scores),
        1
    )

    return {
        "criteria": validated_scores,
        "overall": overall_score
    }


# Home page
@app.route("/", methods=["GET", "POST"])
def home():

    results = []
    prompt = ""
    context = ""
    use_case = "customer_support"
    form_error = ""

    if request.method == "POST":

        prompt = request.form.get("prompt", "").strip()

        context = request.form.get("context", "").strip()

        use_case = request.form.get(
            "use_case",
            "customer_support"
        )

        if use_case not in USE_CASES:
            use_case = "customer_support"

        if not prompt:

            form_error = "Please enter a prompt."

        elif use_case == "document_qa" and not context:

            form_error = "Please provide document context for Document Question Answering."

        else:

            models = ["llama3.2", "phi3"]

            for model in models:

                try:

                    output = generate_response(model, prompt)

                    try:

                        output["evaluation"] = evaluate_response(
                            prompt,
                            output["answer"],
                            use_case,
                            context
                        )

                    except (requests.RequestException, ValueError, KeyError):
                        output["evaluation_error"] = (
                            "AI evaluation could not be completed."
                        )

                    results.append(output)

                except requests.RequestException:

                    results.append({
                        "model": model,
                        "error": (
                            "Could not generate a response. "
                            "Check whether Ollama is running."
                        )
                    })

    return render_template(
        "index.html",
        results=results,
        prompt=prompt,
        context=context,
        use_case=use_case,
        use_cases=USE_CASES,
        form_error=form_error
    )


# Save manual user rating
@app.route("/rate", methods=["POST"])
def rate():

    model = request.form.get("model", "")
    prompt = request.form.get("prompt", "")
    answer = request.form.get("response", "")
    feedback = request.form.get("feedback", "")

    try:
        rating = int(request.form.get("rating", 0))
    except ValueError:
        return "Invalid rating.", 400

    if not 1 <= rating <= 10:
        return "Rating must be between 1 and 10.", 400

    with sqlite3.connect(DATABASE) as conn:

        conn.execute("""
            INSERT INTO evaluations
            (model, prompt, response, rating, feedback)
            VALUES (?, ?, ?, ?, ?)
        """, (model, prompt, answer, rating, feedback))

    return "Evaluation saved successfully!"


if __name__ == "__main__":

    init_db()

    app.run(debug=True)
