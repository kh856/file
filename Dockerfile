FROM python:3.12.2

WORKDIR /app

COPY . .

RUN python -m pip install --upgrade pip
RUN python -m pip install -r requirements.txt

EXPOSE 8000

CMD ["streamlit", "run", "clothdetection.py", "--server.port=8000", "--server.address=0.0.0.0"]
