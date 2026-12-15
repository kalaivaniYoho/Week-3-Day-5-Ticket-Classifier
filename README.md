# Customer Support Ticket Classifier

## Dataset
The dataset contains 600 synthetic customer support tickets created using Python.
There are five categories with 120 tickets each and three priority levels with 200 tickets each.
Text was converted to lowercase, trimmed and checked for duplicates.
The stratified split contains 420 training, 90 validation and 90 test tickets.
The dataset uses repeated text patterns, so model accuracy may be higher than on real customer tickets.

## Model Selection
Both models achieved 100% accuracy and macro F1.
Logistic Regression was selected because of its lower computational cost and faster inference.
The baseline training time excludes hyperparameter search.
DistilBERT may offer advantages on more varied real-world tickets, but this was not demonstrated by our dataset.

## Running the API
Open the TASK_2 second half folder and run:

py -m uvicorn app:app --reload

API documentation: http://127.0.0.1:8000/docs

## Example Requests
curl.exe http://127.0.0.1:8000/health

curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"text\":\"I was charged twice\"}"

## Testing
Run py test_api.py to execute all five API tests.

The API returns category, priority and category confidence.
Batch prediction is available through POST /predict-batch.
All five API tests passed successfully.

## GitHub
Repository: https://github.com/kalaivaniYoho/Week-3-Day-5-Ticket-Classifier
Pull Request: https://github.com/kalaivaniYoho/Week-3-Day-5-Ticket-Classifier/pull/1

The complete DistilBERT model weights are included in the Google Drive submission.
