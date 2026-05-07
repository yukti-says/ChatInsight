# ChatInsight AI

A Flask-based web application for analyzing WhatsApp chat data. It provides insights on sentiment analysis, behavioral patterns, and generates detailed reports from uploaded chat files.

## Features

- Upload and analyze WhatsApp chat exports
- Sentiment analysis of messages
- Behavioral insights and patterns
- Report generation
- User authentication (login/signup)
- Dashboard for viewing analyses

## Installation

1. Clone the repository.
2. Create a virtual environment: `python -m venv venv`
3. Activate the virtual environment: `venv\Scripts\activate` (Windows) or `source venv/bin/activate` (Linux/Mac)
4. Install dependencies: `pip install -r requirements.txt`

## Usage

1. Run the application: `python app.py`
2. Open your browser and go to `http://localhost:5000`
3. Sign up or log in
4. Upload a WhatsApp chat file (.txt format)
5. View analysis results and reports

## Project Structure

- `app.py`: Main Flask application
- `analyzer.py`: Core analysis logic
- `sentiment.py`: Sentiment analysis module
- `behavior.py`: Behavioral analysis module
- `preprocessor.py`: Data preprocessing
- `report_generator.py`: Report generation
- `database.py`: Database interactions
- `insights.py`: Insights processing
- `templates/`: HTML templates
- `static/`: CSS, JS, and image files
- `uploads/`: Uploaded chat files
- `reports/`: Generated reports
- `analysis_cache/`: Cached analysis results

## License

This project is for educational purposes.