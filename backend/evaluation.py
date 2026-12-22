SCENARIOS = [
 {"id":1,"name":"Baseline success rate","given":"184 successful resolutions from 200 questions","calculation":"184 / 200 × 100 = 92%; 200 − 184 = 16 unsuccessful; 16 / 200 × 100 = 8%.","result":"92% success · 16 unsuccessful · 8% failure"},
 {"id":2,"name":"Improving the success rate","given":"Current result: 184 / 200 (92%); target: 95%","calculation":"200 × 0.95 = 190 successful answers required. 190 − 184 = 6 additional successful answers.","result":"190 required · 6 additional answers"},
 {"id":3,"name":"Checking factual accuracy","given":"8 incorrect claims among 250 checked claims","calculation":"8 / 250 × 100 = 3.2%.","result":"3.2% hallucination rate"},
 {"id":4,"name":"Setting an error limit","given":"Maximum hallucination rate: 2%; claims checked: 500","calculation":"500 × 0.02 = 10 maximum incorrect claims.","result":"10 maximum incorrect claims"},
 {"id":5,"name":"Calculating processing cost","given":"2,000 input tokens at 0.001/unit and 500 output tokens at 0.002/unit","calculation":"(2,000 × 0.001) + (500 × 0.002) = 3 currency units.","result":"3 currency units"},
 {"id":6,"name":"Interpreting the results","given":"92% success; 8% failure; 3.2% hallucination; 2% maximum hallucination","calculation":"The actual success rate is 92%; it reaches 95% only if that target is configured. Hallucination exceeds the 2% maximum by 1.2 percentage points.","result":"Failure: 8% · Hallucination target missed · Improve retrieval, grounding, validation, escalation, and human review before scaling."},
]

def task_metrics(successful, total):
    return {"success_rate": successful / total * 100 if total else 0, "failure_rate": (total-successful) / total * 100 if total else 0, "failed": total-successful}

def hallucination_rate(incorrect, checked):
    return incorrect / checked * 100 if checked else 0

def cost_per_task(input_tokens, output_tokens, input_price, output_price):
    return input_tokens * input_price + output_tokens * output_price

def chained_reliability(single_step_rate, steps):
    return (single_step_rate / 100) ** steps * 100 if steps >= 0 else 0
