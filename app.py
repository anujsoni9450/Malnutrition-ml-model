from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
import uvicorn
import pandas as pd
import joblib

app = FastAPI(debug=True)

@app.get("/")
def serve_form():
    return FileResponse("index.html")

# Load your model
model_filename = "new_svm_with_grid_search.joblib"
loaded_pipeline = joblib.load(model_filename)

# BMI-based nutrition advice
def get_nutrition_advice(bmi):
    if bmi < 18.5:
        return (
            "Malnourished",
            "Underweight",
            """
            <ul>
                <li>Eat calorie-dense foods like nuts, bananas, and dry fruits.</li>
                <li>Include proteins: eggs, milk, lentils, paneer, chicken.</li>
                <li>Have 5-6 small meals per day.</li>
                <li>Use ghee and healthy oils in moderation.</li>
                <li>Consult a nutritionist if needed.</li>
            </ul>
            """,
        )
    elif bmi < 25:
        return (
            "Not Malnourished",
            "Normal",
            """
            <ul>
                <li>Maintain a balanced diet with grains, fruits, and vegetables.</li>
                <li>Include lean proteins and healthy fats.</li>
                <li>Stay active through walking or yoga.</li>
                <li>Keep yourself hydrated and avoid junk food.</li>
                <li>Get regular health checkups.</li>
            </ul>
            """,
        )
    else:
        return (
            "Not Malnourished",
            "Overweight",
            """
            <ul>
                <li>Limit fried foods, sugar, and excess salt.</li>
                <li>Eat more fiber: oats, fruits, vegetables.</li>
                <li>Exercise regularly: walking, cycling, or yoga.</li>
                <li>Control portion size and eat early dinners.</li>
                <li>Consult a dietitian for personalized guidance.</li>
            </ul>
            """,
        )

@app.get("/Predict")
def predict(Sex: str, Age: str, Height: str, Weight: str):
    try:
        Age = int(Age)
        Height = float(Height)
        Weight = float(Weight)
    except ValueError:
        return HTMLResponse("<h3>Error: Invalid input values.</h3>", status_code=400)

    Sex = Sex.lower().strip()
    sex_code = 1 if Sex == "male" else 0 if Sex == "female" else None
    if sex_code is None:
        return HTMLResponse("<h3>Error: Invalid gender.</h3>", status_code=400)

    # Prepare input for model
    input_df = pd.DataFrame(
        [{"Sex": sex_code, "Age": Age, "Height": Height, "Weight": Weight}]
    )
    try:
        model_pred = loaded_pipeline.predict(input_df)[0]
    except Exception:
        model_pred = "Prediction Error"

    bmi = round(Weight / ((Height / 100) ** 2), 2)
    status, bmi_category, nutrition_advice = get_nutrition_advice(bmi)

    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
      <meta charset="UTF-8">
      <meta name="viewport" content="width=device-width, initial-scale=1.0">
      <title>Malnutrition Prediction Result</title>
      <style>
        /* Center body with Flexbox */
        body {{
          margin: 0;
          overflow: hidden;
          background-color: #000;
          font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
          display: flex;
          justify-content: center;
          align-items: center;
          height: 100vh;
        }}

        canvas {{
          position: fixed;
          top: 0;
          left: 0;
          width: 100%;
          height: 100%;
          z-index: 0;
        }}

        .result-container {{
          position: relative;
          z-index: 1;
          background-color: rgba(255, 255, 255, 0.96);
          padding: 40px;
          border-radius: 14px;
          box-shadow: 0 10px 35px rgba(0, 0, 0, 0.3);
          width: 90%;
          max-width: 480px;
          text-align: center;
          animation: fadeIn 1s ease-out;
        }}

        @keyframes fadeIn {{
          from {{ opacity: 0; transform: translateY(-20px); }}
          to {{ opacity: 1; transform: translateY(0); }}
        }}

        h1 {{
          color: #1a2b49;
          font-size: 1.9em;
          margin-bottom: 10px;
          font-weight: 700;
        }}

        .bmi {{
          font-size: 1.1em;
          color: #333;
          margin-top: 8px;
        }}

        .bmi span {{
          font-weight: bold;
          color: {"#d32f2f" if bmi < 18.5 else "#388e3c" if bmi < 25 else "#f39c12"};
        }}

        .model-pred {{
          color: #0072ff;
          font-size: 1em;
          margin-top: 8px;
        }}

        .diet-section {{
          margin-top: 25px;
          text-align: left;
        }}

        .diet-section h3 {{
          color: #0072ff;
          margin-bottom: 10px;
          font-size: 1.1em;
        }}

        .diet-section ul {{
          padding-left: 18px;
          line-height: 1.6;
          color: #444;
        }}

        .back-btn {{
          display: inline-block;
          background-color: #28a745;
          color: white;
          text-decoration: none;
          padding: 14px 28px;
          border-radius: 8px;
          font-size: 1.05em;
          font-weight: 600;
          margin-top: 25px;
          transition: background-color 0.3s ease, transform 0.2s ease;
        }}

        .back-btn:hover {{
          background-color: #218838;
          transform: translateY(-2px);
        }}

        @media (max-width: 600px) {{
          .result-container {{
            padding: 25px;
          }}
        }}
      </style>
    </head>
    <body>
      <canvas id="bgCanvas"></canvas>
      <div class="result-container">
        <h1>Nutrition Status: {status}</h1>
        <div class="bmi">Your BMI: <span>{bmi}</span> ({bmi_category})</div>
        <div class="model-pred"><strong>Model Prediction:</strong> {model_pred}</div>
        <div class="diet-section">
          <h3>Recommended Diet:</h3>
          {nutrition_advice}
        </div>
        <a class="back-btn" href="/">← Back to Form</a>
      </div>

      <script>
        const canvas = document.getElementById('bgCanvas');
        const ctx = canvas.getContext('2d');
        canvas.width = window.innerWidth;
        canvas.height = window.innerHeight;

        class Ball {{
          constructor(x, y, radius, color, dx, dy) {{
            this.x = x;
            this.y = y;
            this.radius = radius;
            this.color = color;
            this.dx = dx;
            this.dy = dy;
          }}
          draw() {{
            ctx.beginPath();
            ctx.arc(this.x, this.y, this.radius, 0, 2 * Math.PI);
            ctx.fillStyle = this.color;
            ctx.fill();
            ctx.closePath();
          }}
          update() {{
            if (this.x + this.radius > canvas.width || this.x - this.radius < 0) this.dx *= -1;
            if (this.y + this.radius > canvas.height || this.y - this.radius < 0) this.dy *= -1;
            this.x += this.dx;
            this.y += this.dy;
            this.draw();
          }}
        }}

        const balls = [];
        for (let i = 0; i < 25; i++) {{
          const radius = Math.random() * 15 + 5;
          const x = Math.random() * (canvas.width - 2 * radius) + radius;
          const y = Math.random() * (canvas.height - 2 * radius) + radius;
          const dx = (Math.random() - 0.5) * 2;
          const dy = (Math.random() - 0.5) * 2;
          const color = `hsl(${{Math.random() * 360}}, 70%, 60%)`;
          balls.push(new Ball(x, y, radius, color, dx, dy));
        }}

        function animate() {{
          requestAnimationFrame(animate);
          ctx.clearRect(0, 0, canvas.width, canvas.height);
          balls.forEach(ball => ball.update());
        }}

        animate();

        window.addEventListener('resize', () => {{
          canvas.width = window.innerWidth;
          canvas.height = window.innerHeight;
        }});
      </script>
    </body>
    </html>
    """

    return HTMLResponse(content=html_content, status_code=200)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)


